"""Configurations picked from a trajectory for a stage to start from: frames by index, evenly
spaced or nearest a target value of a series, and structures with a pair of atoms displaced
to target distances; and how many frames a trajectory holds over what time."""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel, Field

from myrmidon.core.artifacts import ArtifactRef
from myrmidon.engines.reading import Reading
from myrmidon.engines.structure import gro


class Snapshots(BaseModel):
    """Configurations picked from a trajectory or made from a structure: the files, and the
    record of each. ``ok`` False with ``summary`` the reason when none could be."""

    ok: bool = True
    summary: str = ""
    artifacts: list[ArtifactRef] = Field(default_factory=list)

    def stated(self) -> dict:
        """The fields of its own that state something."""
        return self.model_dump(mode="json", exclude={"ok", "summary", "artifacts"},
                               exclude_none=True)


class PickedFrames(Snapshots):
    """Frames of a trajectory, each with its index, its time and the file it was written to."""

    frames: list[dict] = Field(default_factory=list)
    n_total: int | None = None
    trajectory_path: str | None = None


class DisplacedStructures(Snapshots):
    """Structures with a pair of atoms at each target distance."""

    windows: list[dict] = Field(default_factory=list)
    pair: list[int] = Field(default_factory=list)
    original_distance_a: float | None = None

def evenly_spaced(n_total: int, k: int, start: int = 0) -> list[int]:
    """``k`` indices evenly spaced over ``start`` to the last of ``n_total``."""
    k = min(k, n_total - start)
    return sorted({int(round(x)) for x in np.linspace(start, n_total - 1, k)}) if k > 0 else []


def closest_to_target(values: list[float], target: float, tail_fraction: float = 0.5) -> int:
    """The index of the value nearest ``target`` in the closing ``tail_fraction`` of a
    series of four values or more, so a ramp's pick falls after its approach; in the whole
    of a shorter one. The earliest such index on a tie."""
    start = int(len(values) * (1.0 - tail_fraction)) if len(values) >= 4 else 0
    return min(range(start, len(values)), key=lambda i: abs(values[i] - target))


def picked_frames(ctx, request) -> PickedFrames:
    """Frames of a trajectory by index or evenly spaced, as a .gro each or one trajectory in the
    order asked, its ``frames`` the record of what was picked."""
    import MDAnalysis as mda

    from myrmidon.engines.inputs import resolve_in_ws

    u = mda.Universe(str(resolve_in_ws(ctx, request.structure)),
                     str(resolve_in_ws(ctx, request.trajectory)))
    n_total = len(u.trajectory)
    indices = list(request.frames) or evenly_spaced(n_total, request.n_frames)
    past = [i for i in indices if i < 0 or i >= n_total]
    if past:
        return PickedFrames(ok=False, n_total=n_total, summary=f"frame index out of range "
                            f"{past}: the trajectory has {n_total} frames")
    stage = ctx.workspace.stage(request.output_stage)
    root = ctx.workspace.root
    frames, artifacts = [], []
    whole = stage / f"{request.prefix}.trr"
    if request.output == "trajectory":
        with mda.Writer(str(whole), n_atoms=len(u.atoms)) as writer:
            for i in indices:
                ts = u.trajectory[i]
                writer.write(u.atoms)
                frames.append({"index": i, "time_ps": float(ts.time),
                               "path": ctx.workspace.relpath(whole)})
        artifacts.append(ArtifactRef.from_path(whole, "trajectory", root=root))
    else:
        for i in indices:
            ts = u.trajectory[i]
            out = stage / f"{request.prefix}_{i}.gro"
            u.atoms.write(str(out))
            frames.append({"index": i, "time_ps": float(ts.time),
                           "path": ctx.workspace.relpath(out)})
            artifacts.append(ArtifactRef.from_path(out, "structure", root=root))
    return PickedFrames(
        frames=frames, artifacts=artifacts, n_total=n_total,
        summary=f"{len(frames)} of {n_total} frames: "
        + ", ".join(f"#{f['index']} at {f['time_ps']:g} ps" for f in frames),
        trajectory_path=ctx.workspace.relpath(whole) if request.output == "trajectory" else None)


def displaced_structures(ctx, request) -> DisplacedStructures:
    """Structures with a pair at each target distance: the restraint-free way to sample
    off-equilibrium geometries."""
    from myrmidon.engines.inputs import resolve_in_ws

    coords = resolve_in_ws(ctx, request.coords)
    source = gro.read(coords)
    if isinstance(source, gro.GroUnread):
        return DisplacedStructures(ok=False, summary=f"{request.coords}: {source.reason}")
    n_atoms = source.n_atoms
    if len(request.pair) != 2 or not all(1 <= s <= n_atoms for s in request.pair):
        return DisplacedStructures(ok=False, summary=f"pair {request.pair} outside 1..{n_atoms}")
    anchor, mobile = request.pair
    group = sorted(set(request.rigid_group))
    if group and mobile not in group:
        return DisplacedStructures(ok=False, summary="rigid_group must include the mobile "
                                   f"atom {mobile}")
    if anchor in group:
        return DisplacedStructures(ok=False, summary="rigid_group must not include the "
                                   f"anchor {anchor}")
    outside = [s for s in group if not 1 <= s <= n_atoms]
    if outside:
        return DisplacedStructures(ok=False, summary="rigid_group serials outside "
                                   f"1..{n_atoms}: {outside[:5]}")
    a, b = source.positions_nm[anchor - 1], source.positions_nm[mobile - 1]
    original = float(np.linalg.norm(b - a))
    if original < 1e-6:
        return DisplacedStructures(ok=False, summary="pair atoms coincide")
    stage = ctx.workspace.stage(request.output_stage)
    windows, artifacts = [], []
    for target in request.targets_a:
        out = stage / f"disp_{target:g}A.gro"
        # the mobile atom moved along the anchor->mobile axis to the target distance; a
        # rigid group (serials holding the mobile atom) moved by that same shift, so a
        # displaced single point carries no strain inside the group
        shift = tuple(float(v) for v in a + (b - a) / original * (target / 10.0) - b)
        try:
            gro.displaced(coords, {serial: shift for serial in group or [mobile]}, out)
        except gro.GroNotWritten as exc:
            return DisplacedStructures(ok=False, summary=f"{exc.code}: {exc}")
        windows.append({"label": f"{request.pair_label}@{target:g}A", "target_a": target,
                        "coords": ctx.workspace.relpath(out)})
        artifacts.append(ArtifactRef.from_path(out, "structure", root=ctx.workspace.root))
    return DisplacedStructures(
        summary=f"{len(windows)} displaced structure(s) for {request.pair_label} (atoms "
        f"{anchor}->{mobile}, original {original * 10:.3f} Å) at "
        + ", ".join(f"{t:g}" for t in request.targets_a) + " Å",
        artifacts=artifacts, windows=windows, pair=request.pair,
        original_distance_a=round(original * 10, 4))


def trajectory_span(path) -> Reading[dict | None]:
    """How many frames a trajectory file holds and the times of its first and last, read
    from the file by MDAnalysis without a topology; None, with why, for one it cannot read."""
    read = Reading(None)
    try:
        from MDAnalysis.coordinates.core import get_reader_for

        reader = get_reader_for(str(path))(str(path))
        try:
            n = reader.n_frames
            first, last = float(reader[0].time), float(reader[n - 1].time)
        finally:
            reader.close()
    except Exception as exc:  # noqa: BLE001 — any reader failure is a file it cannot take
        read.skip("trajectory header", str(path), f"{type(exc).__name__}: {exc}")
        return read
    read.value = {"frames": n, "time_span_ps": [first, last]}
    return read
