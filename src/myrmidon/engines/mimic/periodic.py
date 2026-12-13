"""A QM region made whole across the periodic box before prepqm reads its frame, and refused
where it is still split. prepqm copies each selected atom's coordinates as the frame holds
them and sizes the QM cell from their extent (mimicpy/core/prepare.py, ``qm_cell``), so a
region torn across a box face gives a cell as long as the box and bonded atoms a box apart::

    the frame (.gro), the topology's chemical bonds (no restraint: bond types 6 and 10 and
    constraint type 2 join no molecule), the QM atoms prepqm selected
      ──► each molecule holding a QM atom made whole: its atoms walked along its bonds from
          its first QM atom, each placed at the image nearest the atom it was reached from
      ──► each further such molecule moved by whole box vectors to the image whose QM atoms
          lie nearest those already placed
      ──► no atom moved ──► the frame is used as given
      ──► atoms moved   ──► a whole frame written beside the region (same atoms, same order,
                            only periodic images changed), prepqm run again on it
                              ──► other QM atoms selected ──► refused
      ──► each bond with a QM atom at either end, QM–QM or QM–MM, longer than
          BOND_TOLERANCE_NM in the frame prepqm read
            ├─ none ──► the region is whole
            └─ any  ──► refused: the region is split across the box
    no readable graph ──► nothing moved; a QM extent over half the box along an axis refuses
    no readable frame ──► nothing moved and nothing checked, said in the record

A coupled stage's run input is compiled on the same frame
(preparation.py::compile_structure), so GROMACS and CPMD hold the QM atoms in one image.
Nothing is translated or rotated and no atom outside those molecules moves, so position
restraints and every MM interaction, which GROMACS evaluates under periodic boundaries, are
unchanged."""

from __future__ import annotations

from collections import deque
from collections.abc import Collection, Iterable
from dataclasses import dataclass, field
from math import isclose
from pathlib import Path
from sys import float_info

import numpy as np

#: no covalent bond in a sane frame is longer; a bond a box apart is far beyond it
BOND_TOLERANCE_NM = 0.3
BOHR_PER_NM = 18.897259886


@dataclass
class GroFrame:
    """A .gro frame's text and what is read from it: positions (nm) and box rows a, b, c."""

    lines: list[str]
    positions: np.ndarray
    box: np.ndarray
    width: int = 8


def read_gro(path: Path) -> GroFrame:
    """The frame of a .gro file; ValueError when it is not one."""
    lines = path.read_text().splitlines()
    if len(lines) < 3:
        raise ValueError("a .gro frame has a title, an atom count and a box line")
    try:
        n = int(lines[1].strip())
    except ValueError as exc:
        raise ValueError(f"the second line is not an atom count: {lines[1][:40]!r}") from exc
    if n < 1 or len(lines) < n + 3:
        raise ValueError(f"the frame states {n} atoms but holds {max(len(lines) - 3, 0)} rows")
    first = lines[2]
    dots = [i for i, c in enumerate(first[20:], 20) if c == "."]
    width = dots[1] - dots[0] if len(dots) >= 2 else 8
    try:
        positions = np.array([[float(row[20 + k * width:20 + (k + 1) * width])
                               for k in range(3)] for row in lines[2:2 + n]])
        values = [float(v) for v in lines[2 + n].split()]
    except ValueError as exc:
        raise ValueError(f"a coordinate or box value is not a number: {exc}") from exc
    if len(values) not in (3, 9):
        raise ValueError("the box line holds neither 3 nor 9 values")
    box = np.zeros((3, 3))
    box[0, 0], box[1, 1], box[2, 2] = values[:3]
    if len(values) == 9:
        box[0, 1], box[0, 2], box[1, 0], box[1, 2], box[2, 0], box[2, 1] = values[3:]
    if min(box[0, 0], box[1, 1], box[2, 2]) <= 0:
        raise ValueError("the box has a non-positive edge")
    return GroFrame(lines, positions, box, width)


def write_gro(frame: GroFrame, positions: np.ndarray, path: Path) -> None:
    """``frame`` with ``positions``: only the coordinate fields of atoms that moved rewritten,
    in the frame's own precision; names, numbers, velocities and box as given."""
    w = frame.width
    out = list(frame.lines)
    moved = np.flatnonzero(np.abs(positions - frame.positions).max(axis=1) > 1e-9)
    for i in moved:
        row = out[2 + i]
        out[2 + i] = (row[:20] + "".join(f"{v:{w}.{w - 5}f}" for v in positions[i])
                      + row[20 + 3 * w:])
    path.write_text("\n".join(out) + "\n")


def nearest_image(d: np.ndarray, box: np.ndarray) -> np.ndarray:
    """``d`` (nm, any leading shape) reduced to its nearest periodic image in a GROMACS box
    (rows a, b, c; a lower-triangular matrix), along c, then b, then a."""
    d = np.array(d, dtype=float)
    for k in (2, 1, 0):
        d = d - np.round(d[..., k:k + 1] / box[k, k]) * box[k]
    return d


@dataclass
class Unwrapped:
    """Positions with the QM molecules whole and together, and the atoms (1-based) moved."""

    positions: np.ndarray
    moved: list[int] = field(default_factory=list)
    molecules: int = 0


def make_whole(positions: np.ndarray, box: np.ndarray, edges: Iterable[tuple[int, int]],
               qm: Collection[int]) -> Unwrapped:
    """The molecules holding a QM atom (1-based ids) made whole along ``edges`` (1-based
    bonded pairs) and placed in one image around the QM region; every other atom as given."""
    n = len(positions)
    neighbours: list[list[int]] = [[] for _ in range(n)]
    for a, b in edges:
        neighbours[a - 1].append(b - 1)
        neighbours[b - 1].append(a - 1)
    new = positions.astype(float).copy()
    molecule = np.full(n, -1)
    roots = sorted(a - 1 for a in qm)
    count = 0
    for root in roots:
        if molecule[root] >= 0:
            continue
        molecule[root] = count
        queue = deque([root])
        while queue:
            i = queue.popleft()
            for j in neighbours[i]:
                if molecule[j] < 0:
                    molecule[j] = count
                    new[j] = new[i] + nearest_image(positions[j] - positions[i], box)
                    queue.append(j)
        count += 1
    qm_index = np.array(roots, dtype=int)
    placed = qm_index[molecule[qm_index] == 0]
    for m in range(1, count):
        members = qm_index[molecule[qm_index] == m]
        d = new[members].mean(axis=0) - new[placed].mean(axis=0)
        new[molecule == m] += nearest_image(d, box) - d
        placed = np.concatenate([placed, members])
    moved = np.flatnonzero(np.abs(new - positions).max(axis=1) > 1e-6)
    return Unwrapped(new, [int(i) + 1 for i in moved], count)


def region_bonds(positions: np.ndarray, edges: Iterable[tuple[int, int]], qm: Collection[int]
                 ) -> tuple[list[dict], tuple[float, int, int] | None]:
    """Split bonds touching the region and its longest internal bond (nm, 1-based atoms).

    Measure directly in the prepared frame, without applying a minimum-image convention.
    """
    held = set(qm)
    split = []
    longest = None
    for a, b in sorted(edges):
        if a not in held and b not in held:
            continue
        distance = float(np.linalg.norm(positions[b - 1] - positions[a - 1]))
        internal = a in held and b in held
        if internal and (longest is None or distance > longest[0]):
            longest = (distance, a, b)
        if distance > BOND_TOLERANCE_NM:
            split.append({"atoms": [a, b], "distance_nm": round(distance, 3),
                          "kind": "QM-QM" if internal else "QM-MM"})
    return split, longest


def qm_extent_nm(positions: np.ndarray, qm: Collection[int]) -> list[float]:
    """The QM atoms' extent along x, y and z (nm) as the frame holds them."""
    held = positions[[a - 1 for a in sorted(qm)]]
    return [round(float(v), 3) for v in held.max(axis=0) - held.min(axis=0)]


def split_axes(positions: np.ndarray, box: np.ndarray, qm: Collection[int]) -> list[str]:
    """The axes along which the QM atoms extend over half the box: a region no bond holds
    together that is still split, where the bonds cannot be read."""
    extent = qm_extent_nm(positions, qm)
    return [axis for k, axis in enumerate("xyz") if extent[k] > box[k, k] / 2]


def checked_geometry(periodic: object, geometry: dict | None) -> bool:
    """Whether a partition checked its region, by its bonds or, where they are unread, by
    its extent within half the box, and the deck holds that region."""
    if (not isinstance(periodic, dict) or not geometry
            or ("unread" in periodic and periodic.get("checked_by") != "extent_within_half_box")
            or type(periodic.get("unwrapped")) is not bool
            or periodic.get("bond_tolerance_nm") != BOND_TOLERANCE_NM):
        return False
    if (periodic.get("qm_cell_bohr") != geometry["cell_bohr"]
            or periodic.get("qm_extent_bohr") != geometry["extent_bohr"]):
        return False
    box, extent = periodic.get("box_nm"), periodic.get("qm_extent_nm")
    cell = geometry["cell_bohr"]
    if not (_dimensions(box) and min(box) > 0 and _dimensions(extent)
            and _dimensions(cell) and min(cell) > 0):
        return False
    # A bond-checked region can span over half the MM box. Its atoms must still
    # fit inside the QM cell that prepqm sized from them.
    if any(size > edge for size, edge in zip(geometry["extent_bohr"], cell, strict=True)):
        return False
    # The frame extent is recorded to 0.001 nm and the deck extent to 0.001 bohr.
    tolerance = 0.0005 * (BOHR_PER_NM + 1)
    return all(isclose(nm * BOHR_PER_NM, bohr, rel_tol=0, abs_tol=tolerance)
               for nm, bohr in zip(extent, geometry["extent_bohr"], strict=True))


def _dimensions(values: object) -> bool:
    return (isinstance(values, list) and len(values) == 3
            and all(type(v) in (float, int) and 0 <= v <= float_info.max for v in values))
