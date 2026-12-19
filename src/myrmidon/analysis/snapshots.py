"""Configurations picked from a trajectory for a stage to start from: frames by index, evenly
spaced or nearest a target value of a series, and structures with a pair of atoms displaced
to target distances (the ``snapshot_select`` step); and how many frames a trajectory holds
over what time."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field, PrivateAttr, model_validator

from myrmidon.core.artifacts import ArtifactRef
from myrmidon.core.contracts import Contract, Produces
from myrmidon.core.observation import Observation, ToolError, failed
from myrmidon.core.simulation import read_protocol
from myrmidon.core.stage_run import StageRun, StageRunError
from myrmidon.core.tool import ToolContext, recorded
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


class SnapshotSelectRequest(BaseModel):
    """Configurations picked for a stage to start from."""

    inputs: dict[str, str] = Field(default_factory=dict, description="raw native snapshot "
        "source roles declared by its engine; a coupled source needs cpmd_input and tpr")
    engine: str = Field(default="", description="raw files: engine whose snapshot reader to use; "
                       "recorded sources identify their engine themselves")
    run: str = Field(default="", description="exact run_id (<stage>@<event>); unset: latest")
    segment: str = Field(default="", description="submission event of one segment in that run")
    time_ps: float | None = Field(default=None, allow_inf_nan=False,
        description="nearest stored time on the selected segment's native physical clock, "
        "within its stored span; not accumulated time across continuations")
    clock_file: str | None = Field(default=None, description="recorded engine log defining "
        "a coupled trajectory's physical clock; explicit for raw coupled files")
    _source: SnapshotSource | None = PrivateAttr(default=None)
    _source_error: str = PrivateAttr(default="")
    _recorded: bool = PrivateAttr(default=False)
    _output_dir: object = PrivateAttr(default=None)

    stage: str = Field(default="", description="the stage whose collected run the frames come "
                       "from; its trajectory is found in the ledger")
    structure: str | None = Field(default=None, description="the structure defining atom order "
                                  "(.gro); default: the system's")
    trajectory: str | None = Field(default=None, description="a trajectory in place of a "
                                   "stage's (.trr/.xtc)")
    qm_trajectory: str | None = Field(default=None, description="filled from the stage's run: "
                                      "the QM engine's own frames")
    energies: str | None = Field(default=None, description="filled from the stage's run: the QM "
                                 "engine's temperatures by step")
    target_temperature_k: float | None = Field(
        default=None, allow_inf_nan=False,
        description="the frame of a coupled stage nearest this ionic "
        "temperature in the second half of its run, cut as a matched GEOMETRY and .gro")
    frames: list[int] = Field(default_factory=list, description="frame indices (0-based)")
    n_frames: int = Field(default=3, ge=1, description="evenly spaced frames, when no target or "
                          "indices are given")
    output: Literal["structures", "trajectory"] = Field(
        default="structures", description="'structures': a file per frame; 'trajectory': the "
        "frames in order as one .trr, its k-th frame the k-th index (what a rerun re-evaluates)")
    coords: str | None = Field(default=None, description="displace: the structure to displace")
    pair: list[int] = Field(default_factory=list, description="displace: [anchor, mobile] .gro "
                            "serials; the mobile atom moves along their axis")
    pair_label: str = Field(default="", description="displace: a name for the pair")
    targets_a: list[float] = Field(default_factory=list, description="displace: target distances "
                                   "in Å, one structure each")
    rigid_group: list[int] = Field(default_factory=list, description="displace: serials moved "
                                   "rigidly with the mobile atom, so no strain appears inside "
                                   "them; must hold the mobile atom, not the anchor")
    output_stage: str = Field(default="frames", description="where the snapshots are written")
    prefix: str = Field(default="frame")

    @model_validator(mode="after")
    def _selectors(self) -> SnapshotSelectRequest:
        if not self.prefix or self.prefix in (".", "..") or any(
                separator in self.prefix for separator in ("/", "\\")):
            raise ValueError("prefix is a filename component, without directory separators")
        modes = bool(self.frames) + (self.time_ps is not None) + (
            self.target_temperature_k is not None)
        if modes > 1 or (modes and "n_frames" in self.model_fields_set):
            raise ValueError("select frames, time, temperature, or evenly spaced n_frames")
        if self.segment and not (self.run or self.stage):
            raise ValueError("a segment belongs to a named run or stage")
        if self.historical() and (
                self.trajectory or self.qm_trajectory or self.energies or self.clock_file
                or self.engine or self.inputs):
            raise ValueError("historical selectors cannot override their recorded files")
        if (self.coords or self.targets_a or self.pair or self.rigid_group) and (
                self.stage or self.run or self.segment or self.trajectory or self.qm_trajectory
                or self.energies or self.clock_file or self.inputs or modes
                or "n_frames" in self.model_fields_set):
            raise ValueError("displacement and trajectory selection are separate modes")
        if not self.historical():
            reader = self.reader()
            allowed = set(reader.snapshot_inputs) if reader else set()
            if set(self.inputs) - allowed:
                raise ValueError(f"snapshot inputs accept only {sorted(allowed)}")
            if allowed - self.inputs.keys():
                raise ValueError(f"snapshot inputs require {sorted(allowed)}")
            if reader and reader.cut_snapshots and (self.structure or self.trajectory):
                raise ValueError("native snapshots use their TPR and native trajectory, not "
                                 "structure or sampled-MM trajectory overrides")
        return self

    def reader(self):
        """The pinned or explicitly chosen snapshot adapter; raw native ambiguity refuses."""
        named = self._source.engine if self._source else self.engine
        if named:
            try:
                return adapter(named)
            except KeyError as exc:
                raise ValueError(f"no snapshot engine {named}") from exc
        if self.qm_trajectory:
            candidates = [a for a in adapters() if a.cut_snapshots and a.snapshot_files
                          and all(getattr(self, name, None) for name in a.snapshot_files)]
            if len(candidates) != 1:
                raise ValueError("name the engine of these raw native files")
            return candidates[0]
        return None

    def historical(self) -> bool:
        """Whether this call names a recorded source rather than explicit files."""
        return self._recorded or bool(self.run or self.segment or (
            self.stage and not (self.trajectory or self.qm_trajectory)))

    def sized(self, ctx: ToolContext) -> SnapshotSelectRequest:
        """Resolve once before input hashing; a failed source stays a failure at execution."""
        made = self.model_copy()
        made._source, made._source_error = None, ""
        made._recorded = self.historical()
        if made._recorded:
            try:
                source = recorded_source(ctx.workspace, self.stage, self.run, self.segment,
                    self.structure, temperature=self.target_temperature_k is not None,
                    time=self.time_ps is not None)
            except StageRunError as exc:
                made._source_error = str(exc)
                return made
            engine = adapter(source.engine)
            made = made.model_copy(update={
                **{name: ref.path for name, ref in source.files.items()
                   if name not in engine.snapshot_inputs},
                "inputs": {name: source.files[name].path for name in engine.snapshot_inputs}})
            made._source = source
            return made
        if self.target_temperature_k is None:
            made = made.model_copy(update={"energies": None})
        reader = made.reader()
        if reader and reader.cut_snapshots:
            return made
        from myrmidon.engines.inputs import system_file

        spec = read_protocol(ctx.workspace)
        return made.model_copy(update={"structure": self.structure or (
            system_file(ctx, spec, "structure") if spec is not None else None)})


@recorded("snapshot_select", contract=Contract(by_kind="inputs", consumes={
    "structure": ("structure", "tpr"), "trajectory": "trajectory", "coords": "structure",
    "qm_trajectory": "qm_trajectory", "energies": "energies", "clock_file": "log"},
    produces=tuple(Produces(kind_of=lambda _, p, kind=k: kind if p.get("qm_trajectory") else None,
                            layout_of=lambda _: ("mapped", "atom_mapping"))
                   for k in ("geometry", "structure"))))
def select_snapshots(ctx: ToolContext, params: SnapshotSelectRequest) -> Observation:
    """Starting configurations picked from a stage's run or a trajectory: the frame nearest a
    temperature in the second half of a coupled run, evenly spaced frames or indices, a
    time on the segment's own clock, or a pair displaced to target distances; what was
    picked recorded beside them as ``snapshots.json``."""
    if params.historical():
        # resolved and verified when the call was sized; verified again here, so bytes changed
        # since are refused as a source that does not resolve to the run named
        try:
            if params._source is None:
                raise StageRunError(params._source_error or
                                    "the recorded source could not be resolved")
            params._source.verify(ctx.workspace)
        except StageRunError as exc:
            return failed("SNAPSHOT_SOURCE_UNRESOLVED", str(exc))
    if params.targets_a:
        if not (params.coords and params.pair):
            return failed("SNAPSHOT_DISPLACEMENT_INCOMPLETE", "displacing needs coords, a pair "
                          "and targets_a", "coords and pair, with targets_a")
        return _observed(displaced_structures(ctx, params))
    try:
        engine = params.reader()
    except ValueError as exc:
        return failed("SNAPSHOT_ENGINE_UNRESOLVED", str(exc))
    native = engine is not None and engine.cut_snapshots is not None
    if not native:
        if not params.trajectory:
            return failed("SNAPSHOT_SOURCE_MISSING", "no recorded or explicit trajectory")
        if not params.structure:
            return failed("SNAPSHOT_STRUCTURE_MISSING", "no structure defines the atom order")
    params._output_dir = output_directory(ctx, params)
    if engine is not None and engine.cut_snapshots:
        missing = [name for name in engine.snapshot_files if not getattr(params, name, None)]
        missing += sorted(set(engine.snapshot_inputs) - params.inputs.keys())
        if missing:
            return failed("SNAPSHOT_SOURCE_INCOMPLETE", f"{engine.name} needs {missing}")
        obs = engine.cut_snapshots(ctx, params)
    elif params.target_temperature_k is not None:
        return failed("SNAPSHOT_NO_TEMPERATURES", "a target temperature picks from a coupled "
                      "run's own temperatures, and this run wrote none",
                      "frames or n_frames in place of target_temperature_k")
    else:
        obs = _observed(picked_frames(ctx, params))
    if obs.ok:  # the record a report reads of what was picked
        if params._source is not None:
            for frame in obs.frames:
                frame["source"] = {"mode": "recorded",
                                   **params._source.model_dump(mode="json")}
            obs.inputs = list(params._source.files.values())
            if params._source.engine_ref not in obs.inputs:
                obs.inputs.append(params._source.engine_ref)
        else:
            for frame in obs.frames:
                frame["source"] = {"mode": "files", "engine": engine.name if engine else None,
                                   "trajectory": params.trajectory,
                                   "structure": params.structure,
                                   "qm_trajectory": params.qm_trajectory, "inputs": params.inputs,
                                   "clock_file": params.clock_file}
        record = params._output_dir / "snapshots.json"
        record.write_text(json.dumps(obs.frames, indent=1) + "\n")
        obs.artifacts = [*obs.artifacts, ArtifactRef.from_path(record, "snapshot",
                                                               root=ctx.workspace.root)]
    return obs


def _observed(found) -> Observation:
    """What a pick or a displacement found, as the tool's observation."""
    error = None if found.ok else ToolError(
        code="SNAPSHOT_FRAME_OUT_OF_RANGE" if isinstance(found, PickedFrames)
        else "SNAPSHOT_DISPLACEMENT_INVALID", message=found.summary)
    return Observation(ok=found.ok, summary=found.summary, artifacts=found.artifacts,
                       error=error, **found.stated())
