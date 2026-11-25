"""A GROMACS coordinate file (.gro) as MDAnalysis reads it.

MDAnalysis owns the format: atom identities, positions, velocities and residue numbers
continued past the five-digit column. This module adds the two things a caller needs that
MDAnalysis does not state: the box line as written (three or nine numbers, before any
conversion to lengths and angles) and the coordinate precision of the file.

MDAnalysis reads a file whole or not at all: a malformed row, a box line that is neither
three nor nine numbers, a file of no atoms or with fewer rows than its count is unread here
as a whole, with MDAnalysis's own message. A caller that must report the one row it could
not read keeps its own reader of that row.
"""

from __future__ import annotations

import functools
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Gro:
    """The atoms of a .gro in file order. Arrays are read-only; positions in nm."""

    n_atoms: int
    #: MDAnalysis's residue number per atom, continued past 99999 where the column wraps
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


def read(path: Path) -> Gro | GroUnread:
    """The file at `path`, or why it could not be read. Never raises."""
    path = Path(path)
    try:
        stat = path.stat()
    except OSError as exc:  # No data lost: the reason is returned as GroUnread
        return GroUnread(str(path), str(exc))
    return _read(str(path.resolve()), stat.st_mtime_ns, stat.st_size)


@functools.lru_cache(maxsize=8)
def _read(path: str, mtime_ns: int, size: int) -> Gro | GroUnread:
    """Cached on the file's identity: a build reads one file several times."""
    try:
        lines = Path(path).read_text(errors="replace").splitlines()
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
            universe = mda.Universe(path, format="GRO", topology_format="GRO")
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
