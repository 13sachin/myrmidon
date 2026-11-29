"""The camera a focal group of atoms is framed with: its principal axes as the screen, seen
from the side fewer atoms stand on, and the residues still in front of it.

Coordinates in, a pose out; no viewer is asked. A pose maps a point to the screen as
``(p - center) @ rotation.T``: ``+X`` right, ``+Y`` up, ``+Z`` towards the viewer.
"""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel

from myrmidon.core.manifest import spans

#: the least half-width a view is given, and the gap beyond the focal atoms' nearest point
#: an atom must clear to count as standing in front of them
MIN_HALF_WIDTH_ANGSTROM = 6.5
CLEARANCE_ANGSTROM = 1.8


class CameraPose(BaseModel, frozen=True):
    """An orthographic view: a right-handed rotation (rows the screen axes in the system's
    frame, determinant +1) about ``center``, ``half_width_angstrom`` across half the screen."""

    name: str
    center: tuple[float, float, float]
    rotation: tuple[tuple[float, float, float], tuple[float, float, float],
                    tuple[float, float, float]]
    half_width_angstrom: float
    #: 1-based inclusive atom spans of the whole residues standing in front of the focal atoms
    occluder_spans: tuple[tuple[int, int], ...] = ()
    #: heavy atoms in the viewing cylinder in front of the focal atoms, and on the side
    #: the view was not taken from
    foreground_atoms: int = 0
    behind_atoms: int = 0

    def turned(self, degrees: float, name: str) -> CameraPose:
        """The same view turned about the screen's vertical: ``R_y(degrees) @ rotation``.
        What stands in front of it is another view's question, so it names no occluders."""
        c, s = float(np.cos(np.deg2rad(degrees))), float(np.sin(np.deg2rad(degrees)))
        turned = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]]) @ np.array(self.rotation)
        return CameraPose(name=name, center=self.center, rotation=_rows(turned),
                          half_width_angstrom=self.half_width_angstrom)


def _rows(matrix: np.ndarray) -> tuple:
    return tuple(tuple(float(v) for v in row) for row in matrix)


def _towards_positive(axis: np.ndarray) -> np.ndarray:
    """An SVD axis is defined up to sign: its largest component is made positive, so the
    same atoms give the same view on every machine."""
    return -axis if axis[np.argmax(np.abs(axis))] < 0 else axis


def auto_frame_camera(coords: np.ndarray, focal: list[int], residue_of: np.ndarray,
                      heavy: np.ndarray, *, margin: float = 1.45,
                      aspect: float = 4.0 / 3.0) -> CameraPose:
    """The front view of the atoms ``focal`` (1-based ordinals into ``coords``, in Å).

    Their first principal axis lies along the screen's horizontal and the second along its
    vertical. Of the two sides that leaves, the view is taken from the one with fewer other
    heavy atoms inside the cylinder the focal atoms fill; the residues (``residue_of`` gives
    each atom's residue, any labels) that still have a heavy atom there are the occluders,
    named as whole residues."""
    coords = np.asarray(coords, dtype=float)
    residue_of = np.asarray(residue_of)
    chosen = np.zeros(len(coords), dtype=bool)
    chosen[np.asarray(focal, dtype=int) - 1] = True
    center = coords[chosen].mean(axis=0)
    pts = coords[chosen] - center
    axes = np.linalg.svd(pts, full_matrices=True)[2]
    e1, e2 = _towards_positive(axes[0]), _towards_positive(axes[1])
    front = np.vstack([e1, e2, np.cross(e1, e2)])
    back = np.vstack([-e1, e2, -front[2]])  # X and Z turn together: the determinant stays +1

    others = np.asarray(heavy, dtype=bool) & ~np.isin(residue_of, residue_of[chosen])
    env = coords[others] - center
    in_plane = pts @ front[:2].T
    radius = max(float(np.percentile(np.linalg.norm(in_plane, axis=1), 95)) + 1.5, 4.0)

    def in_front(rotation: np.ndarray) -> np.ndarray:
        cam = env @ rotation.T
        nearest = float((pts @ rotation[2]).max()) + CLEARANCE_ANGSTROM
        return (cam[:, 0] ** 2 + cam[:, 1] ** 2 <= radius ** 2) & (cam[:, 2] > nearest)

    hits = {id(r): in_front(r) for r in (front, back)}
    rotation, other = ((back, front) if hits[id(back)].sum() < hits[id(front)].sum()
                       else (front, back))
    blocking = np.isin(residue_of, residue_of[others][hits[id(rotation)]])
    screen = np.abs(pts @ rotation[:2].T).max(axis=0)
    return CameraPose(
        name="front", center=tuple(float(v) for v in center), rotation=_rows(rotation),
        half_width_angstrom=max(float(max(screen[0], screen[1] * aspect)) * margin,
                                MIN_HALF_WIDTH_ANGSTROM),
        occluder_spans=tuple(spans(np.flatnonzero(blocking) + 1)),
        foreground_atoms=int(hits[id(rotation)].sum()),
        behind_atoms=int(hits[id(other)].sum()))
