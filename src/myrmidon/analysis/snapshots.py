"""Configurations picked from a trajectory for a stage to start from: frames by index, evenly
spaced or nearest a target value of a series, and structures with a pair of atoms displaced
to target distances; and how many frames a trajectory holds over what time."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from pydantic import BaseModel, Field

from myrmidon.core.artifacts import ArtifactRef
from myrmidon.core.stage_run import StageRun, StageRunError
from myrmidon.engines.reading import Reading
from myrmidon.engines.registry import adapter, adapter_owning, adapter_running, adapters
from myrmidon.engines.structure import gro


class SnapshotSource(BaseModel):
    """One collected segment and the verified files from which a configuration is selected."""

    run_id: str
    stage: str
    segment: str
    collection: str
    status: str
    engine: str
    engine_ref: ArtifactRef
    files: dict[str, ArtifactRef]
    unavailable: dict[str, str] = Field(default_factory=dict)

    def verify(self, ws) -> None:
        """Hold the pinned files to their recorded bytes, even after another run arrives."""
        events = {e.event_id: e for e in ws.ledger.events()}
        collection, submission = events.get(self.collection), events.get(self.segment)
        if (collection is None or submission is None
                or f"collects:{self.segment}" not in collection.knowledge_refs):
            raise StageRunError("the selected source has no matching recorded collection")
        run = StageRun(self.stage, ws.root, ())
        held = [*collection.outputs, *submission.inputs, *submission.outputs]
        for artifact in [*self.files.values(), self.engine_ref]:
            if artifact not in held:
                raise StageRunError("the selected file is not recorded for this segment")
            run.verified(artifact)


def recorded_source(ws, stage: str = "", run: str = "", segment: str = "",
                    structure: str | None = None, *, temperature: bool = False,
                    time: bool = False) -> SnapshotSource:
    """The selected segment's files, including its own atom-order source, never today's system."""
    selected = StageRun.select_segment(ws, stage=stage, run=run, segment=segment)
    part = selected.segments[0]
    submission = next(e for e in ws.ledger.events() if e.event_id == part.submission)
    supplied = [*submission.outputs, *part.inputs]
    owners = [(a, ref) for a in adapters() for ref in supplied
              if ref.role.split(".")[-1] in a.run_input_kinds]
    engine = adapter_running([a.name for a, _ in owners])
    engine_ref = next((ref for a, ref in owners if engine and a.name == engine.name), None)
    if engine is None:
        from myrmidon.engines.registry import adapter_of_file

        engine_ref = part.file("log")
        engine = (adapter_of_file(ws.resolve(selected.verified(engine_ref).path))
                  if engine_ref is not None else None)
    if engine is None or engine_ref is None:
        raise StageRunError("the selected segment records no identifiable engine input or log")
    selected.verified(engine_ref)
    files = {}
    if engine.cut_snapshots:
        if structure:
            raise StageRunError("native snapshot names and atom order come from its recorded input")
        for role in engine.snapshot_inputs:
            candidates = [a for a in submission.outputs if a.role.split(".")[-1] == role]
            if not candidates:
                candidates = [a for a in part.inputs if a.role.split(".")[-1] == role]
            if len(candidates) != 1:
                raise StageRunError(f"selected native segment needs one recorded {role}")
            files[role] = selected.verified(candidates[0])
    else:
        trajectory = part.file("forces") or part.file("trajectory")
        if trajectory is None:
            raise StageRunError("the selected segment has no recorded trajectory")
        atoms = next((a for a in part.inputs if a.role.split(".")[-1] == "structure"),
                     part.file("structure"))
        if atoms is None:
            raise StageRunError("the selected segment records no atom-order structure")
        if structure and ws.resolve(structure) != ws.resolve(atoms.path):
            raise StageRunError("the supplied structure is not the selected "
                                "segment's atom-order source")
        files = {"trajectory": selected.verified(trajectory), "structure": selected.verified(atoms)}
    unavailable = {}
    roles = [(name, name) for name in engine.snapshot_files]
    if temperature:
        roles.append(("energies", "energies"))
    for name, role in roles:
        artifact = part.file(role)
        if artifact is not None:
            files[name] = selected.verified(artifact)
    missing = set(engine.snapshot_files) - files.keys()
    if missing:
        raise StageRunError(f"{engine.name} snapshot requires recorded {sorted(missing)}")
    clock = part.file("log") if engine.cut_snapshots is not None else None
    if clock is not None:
        try:
            files["clock_file"] = selected.verified(clock)
        except StageRunError as exc:
            # No data lost: an index pick can state that its clock is unavailable.
            if time and "qm_trajectory" in files:
                raise
            unavailable["clock_file"] = str(exc)
    return SnapshotSource(run_id=selected.run_id, stage=selected.stage,
                          segment=part.submission, collection=part.collection,
                          status=selected.status, engine=engine.name, engine_ref=engine_ref,
                          files=files, unavailable=unavailable)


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


def nearest_time(times: list[float], target: float) -> int:
    """The nearest stored time, earliest on a tie; outside or unavailable clocks refuse."""
    if (not times or not all(math.isfinite(t) for t in [*times, target])
            or target < min(times) or target > max(times)):
        raise ValueError("requested time is outside the available finite frame times")
    return min(range(len(times)), key=lambda i: (abs(times[i] - target), times[i], i))


def frame_state(ts) -> dict[str, str]:
    """State a coordinate writer can preserve from this actual frame, without electronic state."""
    return {"coordinates": "available" if ts.has_positions else "unavailable",
            "velocities": "available" if ts.has_velocities else "unavailable",
            "box": "available" if ts.dimensions is not None
            and np.isfinite(ts.dimensions).all() and all(ts.dimensions[:3] > 0)
            else "unavailable", "electronic_state": "not_included"}


def selection_record(request, index: int, time: float | None) -> dict:
    """The stored frame's time and selection mode, including a requested time's offset."""
    asked = getattr(request, "time_ps", None)
    time = time if time is not None and math.isfinite(time) else None
    record = {"index": index, "native_index": index, "time_ps": time,
              "time_origin": "segment_native_clock" if time is not None else "unavailable",
              "selection": "time" if asked is not None else "indices" if request.frames
              else "temperature" if request.target_temperature_k is not None else "evenly_spaced"}
    if asked is not None:
        record |= {"requested_time_ps": asked, "time_difference_ps": time - asked}
    return record


def output_directory(ctx, request) -> Path:
    """One exclusively created directory for this selection's outputs."""
    given = getattr(request, "_output_dir", None)
    return given if given is not None else ctx.workspace.run_dir(
        ctx.workspace.stage(request.output_stage), "snapshots")


def picked_frames(ctx, request) -> PickedFrames:
    """Frames of a trajectory by index or evenly spaced, as a .gro each or one trajectory in the
    order asked, its ``frames`` the record of what was picked."""
    import MDAnalysis as mda

    from myrmidon.engines.inputs import resolve_in_ws

    u = mda.Universe(str(resolve_in_ws(ctx, request.structure)),
                     str(resolve_in_ws(ctx, request.trajectory)))
    n_total = len(u.trajectory)
    source = getattr(request, "_source", None)
    named_engine = source.engine if source else getattr(request, "engine", "")
    engine = adapter(named_engine) if named_engine else adapter_owning(Path(request.trajectory))
    stored_clock = engine is not None and (
        Path(request.trajectory).suffix.lower() in engine.stored_time_suffixes)
    requested_time = getattr(request, "time_ps", None)
    try:
        times = [float(ts.time) for ts in u.trajectory] if stored_clock else []
        indices = ([nearest_time(times, requested_time)]
                   if requested_time is not None else
                   list(request.frames) or evenly_spaced(n_total, request.n_frames))
    except ValueError as exc:
        return PickedFrames(ok=False, n_total=n_total, summary=str(exc))
    past = [i for i in indices if i < 0 or i >= n_total]
    if past:
        return PickedFrames(ok=False, n_total=n_total, summary=f"frame index out of range "
                            f"{past}: the trajectory has {n_total} frames")
    stage = output_directory(ctx, request)
    root = ctx.workspace.root
    frames, artifacts = [], []
    whole = stage / f"{request.prefix}.trr"
    if request.output == "trajectory":
        with mda.Writer(str(whole), n_atoms=len(u.atoms)) as writer:
            for i in indices:
                ts = u.trajectory[i]
                writer.write(u.atoms)
                frames.append({**selection_record(request, i, times[i] if stored_clock else None),
                               "state": frame_state(ts), "path": ctx.workspace.relpath(whole)})
        artifacts.append(ArtifactRef.from_path(whole, "trajectory", root=root))
    else:
        for i in indices:
            ts = u.trajectory[i]
            out = stage / f"{request.prefix}_{i}.gro"
            u.atoms.write(str(out))
            frames.append({**selection_record(request, i, times[i] if stored_clock else None),
                           "state": frame_state(ts), "precision": "GRO coordinate precision",
                           "path": ctx.workspace.relpath(out)})
            artifacts.append(ArtifactRef.from_path(out, "structure", root=root))
    u.trajectory.close()
    return PickedFrames(
        frames=frames, artifacts=artifacts, n_total=n_total,
        summary=f"{len(frames)} of {n_total} stored frames",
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
    stage = output_directory(ctx, request)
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
