"""Shared helpers for GROMACS tools."""

from __future__ import annotations

import os
import re
import tempfile
from collections import deque
from collections.abc import Iterator, Mapping
from pathlib import Path
from struct import pack, unpack_from

import numpy as np

from myrmidon.core.observable import Series
from myrmidon.core.tool import ToolContext
from myrmidon.engines import process
from myrmidon.engines.process import Completed
from myrmidon.engines.reading import Reading
from myrmidon.engines.registry import EnergySeries
from myrmidon.engines.structure import gro
from myrmidon.errors import EngineNotFoundError
from myrmidon.text import tail  # noqa: F401  (engines import it from here)

_TRR_HEADER = pack(">iii", 1993, 13, 12) + b"GMX_trn_file"


def _xdr_frame_end(data: bytes, pos: int, n_atoms: int, trr: bool) -> int:
    """Exclusive record end from XDR framing. A short header raises EOFError."""
    header = _TRR_HEADER if trr else pack(">ii", 1995, n_atoms)
    remaining = len(data) - pos
    if not data.startswith(header[:remaining], pos):
        raise ValueError("trajectory frame header or atom count differs from the topology")
    if trr:
        if remaining < 76:
            raise EOFError
        sizes = unpack_from(">10i", data, pos + 24)
        if unpack_from(">i", data, pos + 64)[0] != n_atoms:
            raise ValueError("trajectory frame atom count differs from the topology")
        # Current TRR stores only box, virial, pressure, coordinates, velocities and forces.
        ir, energy, box, virial, pressure, top, symbols, x, v, f = sizes
        width = box // 9 if box else (x or v or f) // (3 * n_atoms)
        if (width not in (4, 8) or any((ir, energy, top, symbols))
                or any(size not in (0, 9 * width) for size in (box, virial, pressure))
                or any(size not in (0, 3 * n_atoms * width) for size in (x, v, f))):
            raise ValueError("invalid or unsupported TRR frame layout")
        return pos + 76 + 2 * width + sum(sizes)

    if remaining < 56:
        raise EOFError
    if unpack_from(">i", data, pos + 52)[0] != n_atoms:
        raise ValueError("XTC coordinate count differs from the topology")
    if n_atoms <= 9:
        return pos + 56 + 12 * n_atoms
    if remaining < 92:
        raise EOFError
    length = unpack_from(">i", data, pos + 88)[0]
    if not 0 < length <= 4 * (int(3 * n_atoms * 1.2) - 3):
        raise ValueError("invalid XTC compressed frame length")
    return pos + 92 + ((length + 3) & ~3)


def live_frames(
    data: bytes, *, base: int, start_offset: int, n_atoms: int, max_frames: int, trr: bool,
) -> tuple[list[int], int, Iterator[tuple]]:
    """Locate contiguous XDR records and stream coordinates from the complete sample.

    Offsets and the exclusive end are relative to the bounded buffer. Preserve record
    indices when skipping TRR records that contain only velocities or forces.
    """
    pos = 0
    if base > start_offset and not trr and n_atoms <= 9:
        # Uncompressed XTC has a fixed stride from the verified segment boundary.
        pos = (start_offset - base) % (56 + 12 * n_atoms)
        if pos >= len(data):
            raise ValueError("no complete frame boundary within the bounded trajectory window")
    elif base > start_offset:
        header = _TRR_HEADER if trr else pack(">ii", 1995, n_atoms)
        pos = data.find(header)
        while pos != -1:
            if (base + pos - start_offset) % 4 == 0:
                try:
                    end = _xdr_frame_end(data, pos, n_atoms, trr)
                    # The next header corroborates the length at a discovered boundary.
                    if end <= len(data) and data.startswith(header[:len(data) - end], end):
                        break
                except (ValueError, EOFError):
                    # No data lost: a marker inside payload is only a candidate. If none
                    # verifies, the window is unavailable. Errors at known boundaries propagate.
                    pass
            pos = data.find(header, pos + 1)
        if pos == -1:
            raise ValueError("no complete frame boundary within the bounded trajectory window")
    offsets: deque[int] = deque(maxlen=max_frames)
    while pos < len(data):
        try:
            end = _xdr_frame_end(data, pos, n_atoms, trr)
        except EOFError:
            # No data lost: returning the short header's start marks the tail as pending.
            break
        if end > len(data):
            break
        offsets.append(pos)
        pos = end
    starts = list(offsets)
    return starts, pos, _coordinate_frames(data, starts, pos, n_atoms, trr)


def _coordinate_frames(
    data: bytes, starts: list[int], end: int, n_atoms: int, trr: bool,
) -> Iterator[tuple]:
    """Decode a private snapshot with the low-level reader, without generating an index."""
    from MDAnalysis.lib.formats.libmdaxdr import TRRFile, XTCFile

    if not starts:
        return
    opener = TRRFile if trr else XTCFile
    with tempfile.TemporaryDirectory() as directory:
        snapshot = Path(directory) / "frames"
        snapshot.write_bytes(memoryview(data)[starts[0]:end])
        with opener(str(snapshot)) as frames:
            if frames.n_atoms != n_atoms:
                raise ValueError("trajectory frame atom count differs from the topology")
            for index, boundary in enumerate([*starts[1:], end]):
                frame = frames.read()
                if frames._bytes_tell() != boundary - starts[0]:
                    raise ValueError("trajectory reader consumed an inconsistent frame length")
                if getattr(frame, "hasx", True):
                    yield index, int(frame.step), float(frame.time), frame.x, frame.box


def live_energy_series(rows: list, properties: Mapping[str, tuple[str, str]]) -> dict:
    """Preserve the logged label, quantity and clock of each instantaneous table entry."""
    series: dict = {}
    for step, time_ps, values in rows:
        for label, value in values.items():
            prop, unit = properties.get(label, (label, None))
            entry = series.setdefault(prop, {"term": label, "unit": unit, "values": [],
                                             "steps": [], "times_ps": []})
            entry["steps"].append(step)
            entry["times_ps"].append(time_ps)
            entry["values"].append(value)
    return series


def gmx_bin(ctx: ToolContext) -> str:
    info = ctx.engines.get("gromacs")
    if info is None or not info.available:
        hint = info.hint if info is not None else ""
        raise EngineNotFoundError("gromacs", hint)
    return info.path


def run_gmx(
    ctx: ToolContext,
    args: list[str],
    cwd: Path,
    stdin: process.Input = None,
    timeout: int = 600,
) -> Completed:
    """Run a quick, synchronous gmx subcommand (prep/analysis — never mdrun)."""
    return process.run(ctx, "gromacs", [gmx_bin(ctx), *args], cwd, stdin=stdin, timeout=timeout)


def read_gro_info(path: Path) -> tuple[int, tuple[float, float, float] | None]:
    """Atom count and the box line's first three numbers of a .gro file, as MDAnalysis
    reads it (`gro.read`); a file it cannot read raises ValueError with the reason."""
    structure = gro.read(path)
    if isinstance(structure, gro.GroUnread):
        raise ValueError(f"{structure.path}: {structure.reason}")
    box = structure.box_fields
    return structure.n_atoms, (box[0], box[1], box[2]) if len(box) >= 3 else None


def stage_topology(ctx: ToolContext, stage: Path, top: Path) -> Path:
    """Copy a topology and its same-directory includes into a stage, and return the copy.

    A topology should be edited where the study can see it happen, not where it was
    planted.

    gmx_solvate and gmx_genion edit the topology in place. Doing that to a planted file
    destroys the study's own starting point, and the input hash the ledger recorded no
    longer names a file that exists. Staging first leaves the planted original untouched.

    Relative includes shipped alongside the topology are staged too, or the copy's
    #include lines would not resolve from its new directory.
    """
    from myrmidon.core.access import SessionPolicy
    from myrmidon.engines.inputs import copy_input

    policy = SessionPolicy.of(ctx)
    staged = stage / top.name
    if staged.resolve() != top.resolve():
        copy_input(policy, top, staged)
        for line in top.read_text(errors="replace").splitlines():
            m = re.match(r'\s*#include\s+"([^"]+)"', line)
            if not m:
                continue
            inc = m.group(1)
            if "/" in inc:
                # directory-shipped force field (e.g. amber99sb-ildn.ff/forcefield.itp)
                top_dir = inc.split("/", 1)[0]
                src_dir = (top.parent / top_dir).resolve()
                if src_dir.is_dir() and not (stage / top_dir).exists():
                    copy_input(policy, src_dir, stage / top_dir)
            elif (top.parent / inc).exists():
                copy_input(policy, top.parent / inc, stage / inc)
    return staged


def extract_energy_series(ctx: ToolContext, edr: Path, terms: list[str], stage: Path
                          ) -> tuple[Path, Completed]:
    """``gmx energy`` for the named terms of an energy file, into an .xvg under ``stage``
    named after the energy file and never overwritten, so a report re-reads the file the
    ledger recorded; (the .xvg, the process). The name is reserved on disk before gmx runs,
    so two extractions at once never write one file; the file exists only when the process
    succeeded."""
    fd, name = tempfile.mkstemp(prefix=f"{edr.stem}_energy_", suffix=".xvg", dir=stage)
    os.close(fd)
    xvg = Path(name)
    from myrmidon.engines.gromacs.simulated import energy_series as simulated_series

    simulated = simulated_series(edr, terms)
    if simulated is not None:  # a simulated run's: its series are in its sidecar
        xvg.write_text(simulated)
        return xvg, Completed(["energy", "-f", str(edr)], 0, "", "")
    written = xvg.with_name(f"{xvg.stem}_written.xvg")
    proc = run_gmx(ctx, ["energy", "-f", str(edr), "-o", str(written)], cwd=stage,
                   stdin="\n".join(terms) + "\n\n")
    if proc.returncode == 0 and written.is_file():
        os.replace(written, xvg)
    else:
        xvg.unlink()
        written.unlink(missing_ok=True)
    return xvg, proc


def energy_series(ctx: ToolContext, edr: Path, terms: list[str], stage: Path) -> EnergySeries:
    """The named terms of an energy file as series, through ``gmx energy``'s .xvg."""
    return read_energy_series(*extract_energy_series(ctx, edr, terms, stage), terms)


def read_energy_series(xvg: Path, proc: Completed, terms: list[str]) -> EnergySeries:
    """The series of the .xvg ``gmx energy`` wrote for ``terms`` (``proc``), each by the
    label it was asked by; where it wrote none, the terms its menu offers when it selected
    none of those asked. An in-house reader: the Grace .xvg is GROMACS's own text format,
    which no library here reads with its legends."""
    if proc.returncode != 0 or not xvg.is_file():
        said = (proc.stderr or "") + "\n" + (proc.stdout or "")
        menu = energy_menu(said)
        absent = bool(menu) and "No energy terms selected" in said
        return EnergySeries({}, proc, available_terms=menu if absent else [])
    text = xvg.read_text()
    read = parse_xvg(text)
    data, legends = read.value
    found: dict[str, Series] = {}
    if data.ndim == 2 and data.shape[1] >= 2:
        time_ps = [float(v) for v in data[:, 0]]
        found = {name: Series(time_ps=time_ps, values=[float(v) for v in data[:, i]])
                 for i, name in enumerate(legends or terms, start=1) if i < data.shape[1]}
    return EnergySeries(_as_asked(found, terms), proc, unit=parse_xvg_unit(text), path=xvg,
                        unread=read.unread)


def parse_xvg(text: str) -> Reading[tuple[np.ndarray, list[str]]]:
    """(data, legends) of an .xvg; data column 0 is time. A data row that is not numbers,
    or holds another number of columns than the first one read (a run cut off while
    writing), is left unread."""
    legends: list[str] = []
    rows: list[list[float]] = []
    read: Reading[tuple[np.ndarray, list[str]]] = Reading((np.array([]), legends))
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("@"):
            m = re.match(r'@\s+s\d+\s+legend\s+"(.+)"', line)
            if m:
                legends.append(m.group(1))
            continue
        try:
            row = [float(x) for x in line.split()]
        except ValueError:
            read.skip("data", line, "not a row of numbers")
            continue
        if rows and len(row) != len(rows[0]):
            read.skip("data", line, f"{len(row)} columns where the first row has {len(rows[0])}")
            continue
        rows.append(row)
    read.value = (np.array(rows), legends)
    return read


def parse_xvg_unit(text: str) -> str:
    """The unit an .xvg states on its value axis: ``@ yaxis label "(kJ/mol)"`` is kJ/mol;
    "" when it states none."""
    found = re.search(r'^@\s+yaxis\s+label\s+"[^"(]*\(([^)]*)\)"', text, re.MULTILINE)
    return found.group(1).strip() if found else ""


def _as_asked(found: dict, terms: list[str]) -> dict:
    """The series an .xvg holds, by the names they were asked by: the menu labels
    (``Proper-Dih.``) where its legends spell them with spaces (``Proper Dih.``), else, the
    series being written in the order asked, by position; as the file names them where it
    holds another number of them."""
    asked = set(terms)
    named = {(n.replace(" ", "-") if n not in asked and n.replace(" ", "-") in asked else n): v
             for n, v in found.items()}
    if set(named) <= asked or len(found) != len(terms):
        return named
    return dict(zip(terms, found.values(), strict=True))


#: one label of gmx energy's selection menu: "  12  Total-Energy   "
_MENU_ENTRY = re.compile(r"(\d+)\s+([^\s\d][^\s]*)")
_MENU_LINE = re.compile(r"^\s*(?:\d+\s+[^\s\d][^\s]*\s*)+$")


def energy_menu(text: str) -> list[str]:
    """The term labels gmx energy printed, in menu order."""
    labels: list[str] = []
    for line in text.splitlines():
        if _MENU_LINE.match(line):
            labels += [label for _n, label in _MENU_ENTRY.findall(line)]
    return labels


def energy_terms(ctx: ToolContext, edr: Path) -> Reading[list[str]]:
    """The labels of the terms an energy file holds, as ``gmx energy`` lists them when asked
    for none (its menu); a simulated run's from its sidecar."""
    from myrmidon.engines.synthetic import written

    held = written(edr)
    if held is not None:
        return Reading(list(held.get("terms", {})))
    stage = ctx.workspace.stage("analysis")
    proc = run_gmx(ctx, ["energy", "-f", str(edr), "-o", str(stage / f"{edr.stem}_menu.xvg")],
                   cwd=stage, stdin="0\n")
    menu = energy_menu(proc.stderr + "\n" + proc.stdout)
    read = Reading(menu)
    if not menu:
        read.skip("energy menu", str(edr), f"gmx energy listed no term (exit {proc.returncode})")
    return read


def join_trajectories(ctx: ToolContext, paths: list[Path], out: Path, continuous: bool = False
                      ) -> Completed:
    """``gmx trjcat``: the trajectories one after another in the order given; the joined file
    exists only when the process succeeded. ``continuous``: the segments of one run, each
    re-timed to start where the one before it ended (``-settime``, ``c``), the frame they share
    at the join kept once; else every frame each holds kept with its own time (``-cat``)."""
    files = [str(p) for p in paths]
    if continuous:
        return run_gmx(ctx, ["trjcat", "-f", *files, "-settime", "-o", str(out)],
                       cwd=out.parent, stdin="0\n" + "c\n" * (len(files) - 1))
    return run_gmx(ctx, ["trjcat", "-f", *files, "-cat", "-o", str(out)], cwd=out.parent)


def bonded_structure(ctx: ToolContext, run_input: Path, structure: Path, out: Path
                     ) -> Reading[Path | None]:
    """Atoms and bonds as a PDB, with evidence when the conversion cannot be read."""
    atoms = _atoms_in(structure)
    read = Reading(None, atoms.unread)
    if atoms.value is None:
        return read
    if atoms.value > 99_999:  # PDB serials wrap and CONECT would name wrong atoms.
        read.skip("bonded_structure", str(atoms.value), "atom count exceeds PDB serial capacity")
        return read
    frame = ["-dump", "0"] if structure.suffix in (".xtc", ".trr") else []
    proc = run_gmx(ctx, ["trjconv", "-s", str(run_input), "-f", str(structure), "-o", str(out),
                         "-conect", *frame], cwd=out.parent, stdin="0\n")
    if proc.returncode == 0 and out.is_file():
        read.value = out
    else:
        read.skip("bonded_structure", tail(proc.stderr, 3),
                  f"structure conversion did not produce a file (exit {proc.returncode})")
    return read


def _atoms_in(path: Path) -> Reading[int | None]:
    """Atom count of a structure or trajectory, with unread/unsupported evidence."""
    if path.suffix.lower() in (".pdb", ".ent"):
        from myrmidon.engines.structure.prepare import atom_count

        return atom_count(path)
    read = Reading(None)
    if path.suffix not in (".gro", ".xtc", ".trr"):
        read.skip("atom_count", str(path), "unsupported atom-count format")
        return read
    try:
        if path.suffix == ".gro":
            read.value = read_gro_info(path)[0]
        else:
            import MDAnalysis as mda

            reader = {".xtc": mda.coordinates.XTC.XTCReader,
                      ".trr": mda.coordinates.TRR.TRRReader}[path.suffix]
            with reader(str(path)) as trajectory:
                read.value = trajectory.n_atoms
    except Exception as exc:  # Reader failures must reach callers as unread evidence.
        read.skip("atom_count", str(path), str(exc))
    return read
