"""Shared helpers for GROMACS tools."""

from __future__ import annotations

import os
import re
import tempfile
from collections.abc import Mapping
from pathlib import Path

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


def stage_topology(stage: Path, top: Path) -> Path:
    """Copy a topology and its same-directory includes into a stage, and return the copy.

    A topology should be edited where the study can see it happen, not where it was
    planted.

    gmx_solvate and gmx_genion edit the topology in place. Doing that to a planted file
    destroys the study's own starting point, and the input hash the ledger recorded no
    longer names a file that exists. Staging first leaves the planted original untouched.

    Relative includes shipped alongside the topology are staged too, or the copy's
    #include lines would not resolve from its new directory.
    """
    import shutil

    staged = stage / top.name
    if staged.resolve() != top.resolve():
        shutil.copy(top, staged)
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
                    shutil.copytree(src_dir, stage / top_dir)
            elif (top.parent / inc).exists():
                shutil.copy(top.parent / inc, stage / inc)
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
