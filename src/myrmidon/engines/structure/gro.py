"""A GROMACS coordinate file (.gro) as MDAnalysis reads and writes it.

MDAnalysis owns the format: atom identities, positions, velocities and residue numbers
continued past the five-digit column. This module adds the two things a caller needs that
MDAnalysis does not state: the box line as written (three or nine numbers, before any
conversion to lengths and angles) and the coordinate precision of the file.

A file is written by MDAnalysis's GRO writer at three decimals, with atom serials numbered
from 1; an input of another precision is refused, not rounded. Each writer reads its file
back and refuses, deleting it, when the atoms it holds are not the ones it was given.

MDAnalysis reads a file whole or not at all: a malformed coordinate, a box line that is
neither three nor nine numbers, a file of no atoms or with fewer rows than its count is
unread here as a whole, with MDAnalysis's own message. A caller that asks only the count line
or the box line reads them with `header`, which reads those two lines and no atom row. Rows of
two widths, some with velocities and some without, are read as GROMACS reads them: the
missing velocities are zero.
"""

from __future__ import annotations

import functools
import io
import math
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Gro:
    """The atoms of a .gro in file order. Arrays are read-only; positions in nm."""

    n_atoms: int
    #: MDAnalysis's residue number per atom: a 0 after the first atom (where the five-digit
    #: column wraps, or a residue numbered 0) is read as 100000 more than the number before
    resids: np.ndarray
    resnames: np.ndarray
    names: np.ndarray
    #: (n, 3), MDAnalysis's Å divided by 10
    positions_nm: np.ndarray
    #: (n, 3) in nm/ps; None when the file carries no velocities
    velocities_nm_ps: np.ndarray | None
    #: the 3 or 9 numbers of the box line, as written
    box_fields: tuple[float, ...]
    #: coordinate decimals of the file (3 for a standard .gro)
    decimals: int


@dataclass(frozen=True)
class GroUnread:
    path: str
    reason: str
    #: the line that could not be read, as written; "" when the reason is not one line
    row: str = ""


@dataclass(frozen=True)
class GroHeader:
    """The count line and the box line of a .gro, read without its atom rows."""

    #: the count line, a non-negative integer
    declared_atoms: int
    #: rows present after the count line, at most declared_atoms
    atom_rows: int
    #: the line at index declared_atoms + 2, as written; "" when the file is shorter
    box_row: str
    #: the box line's 3 or 9 finite numbers; None when it holds anything else
    box_fields: tuple[float, ...] | None


def header(path: Path) -> GroHeader | GroUnread:
    """The count and box lines of the file at `path`. The count line reads when the whole
    line is an integer that is not negative; a file that cannot be opened, or a count line
    that does not read, is GroUnread with that line. Never raises; not cached."""
    path = Path(path)
    row = ""
    try:
        with path.open(errors="replace") as fh:
            fh.readline()
            row = fh.readline().rstrip("\r\n")
            declared = int(row)
            if declared < 0:
                raise ValueError("negative atom count")
            rows, box_row = 0, ""
            for rows, line in enumerate(fh, start=1):
                if rows > declared:
                    box_row = line.rstrip("\r\n")
                    break
    except (OSError, ValueError) as exc:  # No data lost: the reason and row are returned
        return GroUnread(str(path), str(exc), row)
    return GroHeader(declared, min(rows, declared), box_row, _box_fields(box_row))


def _box_fields(row: str) -> tuple[float, ...] | None:
    try:
        fields = tuple(float(v) for v in row.split())
    except ValueError:  # No data lost: the row is kept as box_row, its fields None
        return None
    return fields if len(fields) in (3, 9) and all(map(math.isfinite, fields)) else None


def read(path: Path) -> Gro | GroUnread:
    """The file at `path`, or why it could not be read. Never raises."""
    path = Path(path)
    try:
        stat = path.stat()
    except OSError as exc:  # No data lost: the reason is returned as GroUnread
        return GroUnread(str(path), str(exc))
    return _read(str(path.resolve()), stat.st_ino, stat.st_mtime_ns, stat.st_ctime_ns,
                 stat.st_size)


@functools.lru_cache(maxsize=8)
def _read(path: str, inode: int, mtime_ns: int, ctime_ns: int, size: int) -> Gro | GroUnread:
    """Cached on the file's identity: a build reads one file several times."""
    try:
        text = Path(path).read_text(errors="replace")
        lines = text.splitlines()
        count = lines[1].strip() if len(lines) > 1 else ""
        if not count.isdigit():
            return GroUnread(path, f"atom count {count!r} is not a non-negative integer")
        n_atoms = int(count)
        if len(lines) < n_atoms + 3:
            return GroUnread(path, f"{len(lines) - 2} rows after the count line; "
                                   f"{n_atoms} atoms and a box line expected")
        import MDAnalysis as mda

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # its guesses of masses and types, unused here
            # Parse identities and coordinates from the same read as the header.
            universe = mda.Universe(io.StringIO(text), format="GRO", topology_format="GRO")
        box_fields = tuple(float(v) for v in lines[n_atoms + 2].split())
        decimals = _decimals(lines[2]) if n_atoms else 3
    except Exception as exc:  # No data lost: MDAnalysis's reason is returned as GroUnread
        return GroUnread(path, f"{type(exc).__name__}: {exc}")
    atoms, ts = universe.atoms, universe.trajectory.ts
    velocities = ts.velocities / 10.0 if ts.has_velocities else None
    arrays = [atoms.resids.copy(), atoms.resnames.copy(), atoms.names.copy(),
              atoms.positions.astype(float) / 10.0, velocities]
    for array in arrays:
        if array is not None:
            array.setflags(write=False)
    return Gro(n_atoms, *arrays, box_fields=box_fields, decimals=decimals)


def _decimals(row: str) -> int:
    """GROMACS's own rule: the distance between the first two decimal points after column
    20 of an atom row, less 5 (an %8.3f field puts them 8 apart)."""
    first = row.index(".", 20)
    return row.index(".", first + 1) - first - 5


#: a writer's refusals; each names its reason
UNREAD, PRECISION_NOT_KEPT, NOT_WRITTEN = (
    "GRO_UNREAD", "GRO_PRECISION_NOT_KEPT", "GRO_NOT_WRITTEN")


class GroNotWritten(ValueError):
    """A writer refused: `code` is one of UNREAD, PRECISION_NOT_KEPT, NOT_WRITTEN."""

    def __init__(self, code: str, reason: str):
        super().__init__(reason)
        self.code = code


def combine(host: Path | None, components: Sequence[Path], out: Path, title: str) -> Gro:
    """The host's atoms, then each component's in order, in one file. The host keeps its
    residue numbers; each component takes the next number after the last before it. The box
    is the host's (the first component's when there is no host); velocities are kept when
    every part has them, otherwise none are written."""
    paths = ([host] if host is not None else []) + list(components)
    parts = [_given(path) for path in paths]
    universes = [_universe(path) for path in paths]
    last = int(parts[0].resids[-1]) if host is not None and parts[0].n_atoms else 0
    for universe in universes[1 if host is not None else 0:]:
        last += 1
        universe.residues.resids = last
    import MDAnalysis as mda

    merged = mda.Merge(*[u.atoms for u in universes])
    return _write(merged.atoms, parts, parts[0].box_fields, out, title)


def subset(source: Path, spans: Sequence[tuple[int, int]], out: Path) -> Gro:
    """The atoms of `source` in 1-based inclusive spans, in span order: residue numbers,
    positions, velocities and the box kept, nothing moved."""
    part = _given(source)
    universe = _universe(source)
    picked = [i - 1 for first, last in spans for i in range(first, last + 1)]
    if not picked or min(picked) < 0 or max(picked) >= part.n_atoms:
        raise GroNotWritten(NOT_WRITTEN, f"spans {list(spans)} are not within the "
                                         f"{part.n_atoms} atoms of {source}")
    kept = universe.atoms[picked]
    return _write(kept, [_sliced(part, picked)], part.box_fields, out, title(source))


def with_box(source: Path, box_from: Path, out: Path) -> Gro:
    """The atoms of `source` in the box of `box_from`."""
    part = _given(source)
    box = read(box_from)
    if isinstance(box, GroUnread):
        raise GroNotWritten(UNREAD, f"{box.path}: {box.reason}")
    return _write(_universe(source).atoms, [part], box.box_fields, out, title(source))


def displaced(source: Path, shifts: Mapping[int, tuple[float, float, float]],
              out: Path) -> Gro:
    """The atoms of `source` with the atom at each 1-based position of `shifts` (its serial
    as MDAnalysis writes it) moved by its shift in nm; every other row, the velocities, the
    box, names and residue numbers kept. A position outside the file is refused."""
    part = _given(source)
    outside = sorted(k for k in shifts if not 1 <= k <= part.n_atoms)
    if outside:
        raise GroNotWritten(NOT_WRITTEN, f"atoms {outside[:5]} are not within the "
                                         f"{part.n_atoms} atoms of {source}")
    moved = part.positions_nm.copy()
    for serial, shift in shifts.items():
        moved[serial - 1] += shift
    universe = _universe(source)
    universe.atoms.positions = moved * 10.0
    return _write(universe.atoms, [replace(part, positions_nm=moved)], part.box_fields, out,
                  title(source))


def _given(path: Path) -> Gro:
    part = read(path)
    if isinstance(part, GroUnread):
        raise GroNotWritten(UNREAD, f"{part.path}: {part.reason}")
    if part.decimals != 3:
        raise GroNotWritten(PRECISION_NOT_KEPT, f"{path} has {part.decimals} coordinate "
                            "decimals; a .gro is written at 3 and nothing is rounded silently")
    return part


def _universe(path: Path):
    import MDAnalysis as mda

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return mda.Universe(str(path), format="GRO", topology_format="GRO")


def title(path: Path) -> str:
    """The first line of the file, as written."""
    with Path(path).open(errors="replace") as fh:
        return fh.readline().rstrip("\r\n")


def _sliced(part: Gro, picked: list[int]) -> Gro:
    v = part.velocities_nm_ps
    return Gro(len(picked), part.resids[picked], part.resnames[picked], part.names[picked],
               part.positions_nm[picked], None if v is None else v[picked],
               part.box_fields, part.decimals)


def _write(atoms, parts: list[Gro], box_fields: tuple[float, ...], out: Path,
           title: str) -> Gro:
    """MDAnalysis writes `atoms`; the title line is then set, and the file read back."""
    from MDAnalysis.lib.mdamath import triclinic_box

    moving = all(p.velocities_nm_ps is not None for p in parts)
    ts = atoms.universe.trajectory.ts
    if moving:
        ts.has_velocities = True
        atoms.velocities = np.vstack([p.velocities_nm_ps for p in parts]) * 10.0
    elif ts.has_velocities:
        ts.has_velocities = False
    f = list(box_fields) + [0.0] * (9 - len(box_fields))
    atoms.universe.dimensions = triclinic_box(
        np.array([f[0], f[3], f[4]]) * 10, np.array([f[5], f[1], f[6]]) * 10,
        np.array([f[7], f[8], f[2]]) * 10)
    out = Path(out)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        atoms.write(str(out))
    lines = out.read_text().splitlines(keepends=True)
    out.write_text(title.replace("\n", " ") + "\n" + "".join(lines[1:]))
    written = _read.__wrapped__(str(out.resolve()), 0, 0, 0, 0)  # the bytes just written
    wrong = _differs(written, parts, f)
    if wrong:
        out.unlink(missing_ok=True)
        raise GroNotWritten(NOT_WRITTEN, f"{out} read back {wrong}")
    return written


def _differs(written: Gro | GroUnread, parts: list[Gro], box: list[float]) -> str:
    if isinstance(written, GroUnread):
        return f"unread: {written.reason}"
    if written.n_atoms != sum(p.n_atoms for p in parts):
        return f"{written.n_atoms} atoms, not {sum(p.n_atoms for p in parts)}"
    if not np.allclose(written.positions_nm, np.vstack([p.positions_nm for p in parts]),
                       atol=5e-4):
        return "positions other than the parts'"
    given = [p.velocities_nm_ps for p in parts]
    if all(v is not None for v in given) and (written.velocities_nm_ps is None or not np.allclose(
            written.velocities_nm_ps, np.vstack(given), atol=5e-5)):
        return "velocities other than the parts'"
    got = list(written.box_fields) + [0.0] * (9 - len(written.box_fields))
    if not np.allclose(got, box, atol=1e-5):
        return f"box {written.box_fields}, not {tuple(box)}"
    return ""
