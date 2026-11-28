"""The analysis tools: inspect a stage's run, measure an observable, pick snapshots, join a
run's segments, and drive the viewer.

stage_inspect: what a stage's run left, read as a researcher reads it after the run
(analysis/inspection.py).

Every observable through one verb: a deliverable as the protocol states it, or an
Observable the call states (a property, its subsystems, the stage), resolved and measured on
the files that stage's run wrote (analysis/measure.py).

Starting configurations picked from what an earlier stage left, for a stage to start from: by
temperature in the second half of its run, evenly spaced, by index, or displaced along a pair.

A stage's run as one trajectory: the segments a continued run wrote into directories of
their own, joined in order as a recorded call whose inputs are each segment's trajectory.

Visualization tools: drive a live ChimeraX session, render grounded figures.

The protocol is a feedback loop, not a one-shot script: ``viz_open`` loads a
structure and reports what is actually in it (atoms, chains, ligands — parsed
from ChimeraX, never assumed), ``viz_command`` iterates on the scene with a
quick draft snapshot after every batch so the agent can look at what it did,
and ``viz_command`` with an ``output`` renders the final high-resolution figure
with a style preset. Every snapshot is an artifact in the ledger; the camera matrix is
recorded so the exact view can be restored.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, PrivateAttr, model_validator

from myrmidon.analysis.inspection import inspect_run
from myrmidon.analysis.measure import (
    MeasurementSpec,
    execute_measurement,
    resolve_measurement,
)
from myrmidon.analysis.observables import schema_words
from myrmidon.analysis.segments import joined
from myrmidon.analysis.series import DEFAULT_STATISTICS
from myrmidon.analysis.snapshots import (
    PickedFrames,
    SnapshotSource,
    displaced_structures,
    output_directory,
    picked_frames,
    recorded_source,
)
from myrmidon.analysis.viz import presets
from myrmidon.analysis.viz.commands import cxc_quote, next_draft, session_notes, view_matrix
from myrmidon.analysis.viz.session import CommandResult, VizSession
from myrmidon.core.artifacts import ArtifactRef, fresh_path
from myrmidon.core.contracts import Contract
from myrmidon.core.observable import Align, AtomFilter, Statistic, Window
from myrmidon.core.observation import Observation, ToolError, failed
from myrmidon.core.simulation import read_protocol
from myrmidon.core.stage_run import StageRun, StageRunError
from myrmidon.core.tool import FileReader, ToolContext, tool
from myrmidon.core.validation import Finding
from myrmidon.engines.facts import is_run_log
from myrmidon.engines.inputs import resolve_in_ws, system_file
from myrmidon.engines.registry import adapter, adapters
from myrmidon.errors import MyrmidonError


class StageInspectParams(BaseModel):
    stage: str = Field(default="", description="a stage: its latest run, as the ledger knows it, "
                       "else the latest log under its directory")
    log: str = Field(default="", description="a run's log to read, in place of a stage's")
    run: str = Field(default="", description="exact run_id (<stage>@<event_id>); unset: latest")
    detail: Literal["brief", "full"] = Field(default="brief", description="'brief' or 'full'")


@tool(
    "stage_inspect",
    report_params=('stage', 'log', 'run', 'detail'),
    description="Inspect a stage's ended run: its log as facts (finished, steps, targets, "
    "warnings, drift), which run it is and what it covers, its system, settings changed from "
    "the stage before, its measurements. ok=False when it did not finish. detail='full': "
    "trajectory frames and spans, every energy term.",
    tags={"analysis"},
    contract=Contract(consumes={"log": "log"}),
    reads=(FileReader("log", is_run_log, "a run's log"),),
)
def stage_inspect(ctx: ToolContext, params: StageInspectParams) -> Observation:
    return inspect_run(ctx, stage=params.stage, run=params.run, log=params.log,
                       detail=params.detail)


class MeasureParams(MeasurementSpec):
    """The measurement as the model states it (analysis/measure.py::MeasurementSpec)."""

    deliverable: str | None = Field(
        default=None, description="a deliverable the protocol names: measured as approved — "
        "its subsystems, superposition and statistics from the protocol, over the files its "
        "stage's run wrote, found in the ledger")
    stage: str = Field(default="", description="the stage whose run is measured (with property); "
                       "a deliverable's is its own")
    property: str = Field(default="", description="what to measure: " + schema_words())
    target: str = Field(default="", description="the subsystem measured: a component, group or "
                        "selection of the system's manifest, resolved as a deliverable's is")
    reference_subsystem: str = Field(default="", description="the second subsystem of a "
                                     "relation between two (min_distance, contacts, rdf)")
    atoms: AtomFilter | None = Field(default=None, description="the atoms of every subsystem "
                                     "measured: heavy (default), backbone, ca, all")
    align_to: Align | None = Field(default=None, description="rmsd, rmsf: the subsystem and "
                                   "atoms every frame is superposed on")
    reference_state: str = Field(default="", description="rmsd, rmsf: the state superposed "
                                 "to: stage_start, a stage's name, minimised, or a structure "
                                 "file")
    pairs: dict[str, tuple[int, int]] = Field(
        default_factory=dict, description="pair_distance: label -> (atom, atom), 1-based "
        "serials as in the structure file, e.g. {'C1-O1': [1, 2]}")
    cutoff_angstrom: float = Field(default=4.0, gt=0.0, description="contacts: the heavy-atom "
                                   "or atom-pair distance cutoff in Å")
    statistics: list[Statistic] = Field(default_factory=list, description="how its series "
                                        "is summarised, as a deliverable's are; unset: "
                                        + ", ".join(DEFAULT_STATISTICS))
    window: Window | None = Field(default=None, description="the part of the stage's run "
                                  "summarised: {last_ps} or {from_ps}; unset: the whole run")
    selection: str = Field(default="", description="a file with no manifest of its own: the "
                           "MDAnalysis selection measured (e.g. 'resname LIG and not name "
                           "H*'); a system's subsystems are named by target")
    structure: str | None = Field(default=None, description="topology-bearing file "
                                  "(.tpr/.gro/.pdb); a stage's is its run's .tpr")
    trajectory: str | None = Field(default=None, description="trajectory file (.xtc/.trr); "
                                   "a stage's is what its run wrote")
    reference_structure: str | None = Field(
        default=None, description="rmsd, rmsf over files named: a structure of the same atoms "
        "the frames are superposed to and measured from")
    reference: str | None = Field(
        default=None, description="pair_distance: a second trajectory of the same atoms (a "
        "reference ensemble); each pair's mean there, the difference, and the mean absolute "
        "difference over the pairs are reported beside this trajectory's")
    energy_file: str | None = Field(default=None, description="a quantity a run's energy "
                                    "file states: that file; a stage's is what its run wrote")
    topology: str | None = Field(default=None, description="force_rmse: the topology whose "
                                 "forces are compared; a stage's is what it ran on")
    forces: str | None = Field(default=None, description="force_rmse: the rerun trajectory "
                               "carrying those forces; a stage's is what its run wrote")
    fmdata: str | None = Field(default=None, description="force_rmse: the reference dataset; "
                               "default: the latest collected")
    qm_selection: str | None = Field(default=None, description="force_rmse: the QM selection "
                                     "file; default: the system's")
    frames: list[int] = Field(default_factory=list, description="force_rmse: the dataset "
                              "configuration each rerun frame is; empty: frame k is k")
    label: str = Field(default="", description="force_rmse: the topology's name in tables")
    log_file: str | None = Field(default=None, description="a quantity a coupled run's QM "
                                 "log states: that log; a stage's is what its run wrote")

    def sized(self, ctx: ToolContext) -> MeasurementSpec:
        """The call as what it measures is measured, so the ledger records that."""
        return resolve_measurement(ctx, MeasurementSpec.model_validate(
            self.model_dump(exclude_unset=True)))


@tool(
    "observable_measure",
    report_params=('deliverable',
     'property',
     'stage',
     'selection',
     'pairs',
     'topology'),
    description="Measure any observable: deliverable=<name> as the protocol states it, or "
    "stage=<name> property=<name> on that stage's latest run, its subsystems named as a "
    "deliverable's (target, ...), or over files you name. Harness-computed statistics, kept on "
    "the ledger with the file read: the report states them.",
    tags={"analysis"},
    contract=Contract(consumes={"structure": ("structure", "tpr"), "trajectory": "trajectory",
                                "reference_structure": "structure",
                                "reference": "trajectory", "energy_file": "energy",
                                "topology": "topology",
                                "forces": "trajectory", "fmdata": "reference_dataset",
                                "qm_selection": "qm_selection", "log_file": "qm_log"}),
)
def observable_measure(ctx: ToolContext, params: MeasureParams) -> Observation:
    return execute_measurement(ctx, params)


class SnapshotSelectParams(BaseModel):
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
    def _selectors(self) -> SnapshotSelectParams:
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

    def sized(self, ctx: ToolContext) -> SnapshotSelectParams:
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
        spec = read_protocol(ctx.workspace)
        return made.model_copy(update={"structure": self.structure or (
            system_file(ctx, spec, "structure") if spec is not None else None)})


@tool(
    "snapshot_select",
    report_params=('stage', 'run', 'segment', 'time_ps', 'target_temperature_k',
                   'n_frames', 'frames'),
    description="Pick starting configurations from a stage's run or a trajectory: the frame "
    "nearest a temperature in the second half of the run, evenly spaced frames or indices, "
    "or a pair displaced to target distances. A coupled stage's come as a matched GEOMETRY "
    "and .gro.",
    tags={"analysis"},
    contract=Contract(by_kind="inputs", consumes={
                                "structure": ("structure", "tpr"), "trajectory": "trajectory",
                                "coords": "structure", "qm_trajectory": "qm_trajectory",
                                "energies": "energies", "clock_file": "log"}),
)
def snapshot_select(ctx: ToolContext, params: SnapshotSelectParams) -> Observation:
    if params.historical():
        if params._source is None:
            return failed("SNAPSHOT_SOURCE_UNRESOLVED", params._source_error or
                          "the recorded source could not be resolved")
        try:
            params._source.verify(ctx.workspace)
        except StageRunError as exc:
            return failed("SNAPSHOT_SOURCE_CHANGED", str(exc))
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


class TrajectoryJoinParams(BaseModel):
    stage: str = Field(description="the stage whose latest run is joined, every segment of it "
                       "from its fresh start through each continuation")
    trajectories: list[str] = Field(default_factory=list, description="filled from the ledger: "
                                    "each segment's trajectory, oldest first")
    segments: list[str] = Field(default_factory=list, description="filled from the ledger: the "
                                "submission of each segment")

    def sized(self, ctx: ToolContext) -> TrajectoryJoinParams:
        """The call with the segments the ledger holds named, so it records each as an input."""
        try:
            run = StageRun.of(ctx.workspace, self.stage)
        except StageRunError:
            return self
        found = [(s.submission, s.file("trajectory")) for s in run.segments]
        found = [(sub, held.path) for sub, held in found if held is not None]
        return self.model_copy(update={"segments": [s for s, _ in found],
                                       "trajectories": [p for _, p in found]})


@tool(
    "trajectory_join",
    description="Join a stage's run into one trajectory: a continued run's segments one after "
    "another, every frame each wrote kept. observable_measure joins a stage it measures itself.",
    tags={"analysis"},
    contract=Contract(consumes={"trajectories": "trajectory"}),
)
def trajectory_join(ctx: ToolContext, params: TrajectoryJoinParams) -> Observation:
    try:
        found = joined(ctx, StageRun.of(ctx.workspace, params.stage), "trajectory")
    except StageRunError as exc:
        return failed("STAGE_RUN_NOT_COLLECTED", str(exc),
                      "stage: one whose run job_status has collected")
    if found.error:  # the engine that joins them ran and failed, or the segments are unread
        return failed("TRAJECTORY_JOIN_FAILED" if found.command else "TRAJECTORY_SEGMENTS_UNREAD",
                      found.error, command=found.command, log_tail=found.log_tail or None)
    if not found.joined:  # a run appended to one file holds every segment in it
        return Observation(ok=True, summary=f"{found.path} holds every segment of stage "
                           f"{params.stage}", trajectory=found.path,
                           segments=len(params.segments))
    count = len(found.parts)
    said = [Finding(
        id="TRAJECTORY_SEGMENTS_JOINED",
        message=f"stage {params.stage}'s {count} segments are joined in order, each "
        "re-timed to start where the one before ended; a segment stopped at its walltime wrote "
        "frames past its last restart point, which the next one runs again, so those are in "
        "the joined file twice")]
    return Observation(
        ok=True, summary=f"stage {params.stage}: {count} segments joined into {found.path}",
        command=found.command, trajectory=found.path, segments=count, refs=found.refs,
        findings=said, artifacts=[found.artifact])


def _session(ctx: ToolContext) -> tuple[VizSession, bool]:
    info = ctx.engines.get("chimerax")
    if info is None or not info.available:
        hint = getattr(info, "hint", "") or "chimerax not discovered on this machine"
        raise MyrmidonError(f"ChimeraX unavailable: {hint}")
    return VizSession.ensure(info.path, ctx.workspace.state_dir)


def _snapshot(ctx, session, stage, name: str, width: int, height: int | None,
              supersample: int = 1, transparent: bool = False) -> tuple[str, ArtifactRef]:
    out = stage / name
    cmd = f"save {cxc_quote(str(out))} width {width}"
    if height:
        cmd += f" height {height}"
    cmd += f" supersample {supersample}"
    if transparent:
        cmd += " transparentBackground true"
    result = session.run(cmd)
    if not result.ok or not out.exists():
        raise MyrmidonError(f"snapshot failed: {result.error or 'no file written'}")
    role = "figure" if supersample > 1 else "snapshot"
    return ctx.workspace.relpath(out), ArtifactRef.from_path(
        out, role, root=ctx.workspace.root
    )


class VizOpenParams(BaseModel):
    structure: str = Field(default="", description="structure file (.pdb/.gro/.cif), "
                           "workspace-relative")
    structures: list[str] = Field(default_factory=list, description="several structure files "
                                  "opened together, in order (an end state beside a start)")
    stage: str = Field(default="", description="a collected stage: the frames of its run's "
                       "trajectory given in `frames` are written as structures and opened")
    frames: list[int] = Field(default_factory=list, description="0-based frames of the stage's "
                              "trajectory, negative from its end; unset: the first and last")
    align: bool = Field(default=True, description="with more than one model opened afresh, "
                        "superpose each later one on the first (matchmaker) before the "
                        "snapshot")
    close_existing: bool = Field(
        default=True, description="close previously opened models first"
    )


def _stage_frames(ctx: ToolContext, params: VizOpenParams
                  ) -> tuple[list[Path], list[ArtifactRef], list[ArtifactRef]]:
    """(the frames of the stage's run written as .pdb files in viz/, the run's files they
    were read from, the written files). StageRunError when the stage left no run."""
    import MDAnalysis as mda

    from myrmidon.core.stage_run import StageRun

    run = StageRun.of(ctx.workspace, params.stage)
    structure = run.artifact("structure")
    trajectories = [run.verified(a) for a in run.files("trajectory")]
    if not trajectories:
        raise StageRunError(f"the run of stage {params.stage} left no trajectory")
    root = ctx.workspace.root
    u = mda.Universe(str(root / structure.path), [str(root / a.path) for a in trajectories])
    n = len(u.trajectory)
    asked = list(params.frames) or [0, -1]
    past = [f for f in asked if not -n <= f < n]
    if past:
        raise StageRunError(f"frame index out of range {past}: the run of stage "
                            f"{params.stage} has {n} frames")
    stage = ctx.workspace.stage("viz")
    written, made = [], []
    for frame in dict.fromkeys(f % n for f in asked):
        u.trajectory[frame]
        out = fresh_path(stage / f"{params.stage}_frame{frame}.pdb")
        u.atoms.write(str(out))
        written.append(out)
        made.append(ArtifactRef.from_path(out, "structure", root=root))
    return written, [structure, *trajectories], made


@tool(
    "viz_open",
    counts_as_work=False,
    description="Open structures in the live ChimeraX session: a file, several, or frames of "
    "a stage's trajectory, superposed on the first. Reports atom count, chains and "
    "non-polymer residues parsed from the files, plus a draft snapshot; build all "
    "selections from these reported identifiers.",
    tags={"viz"},
    requires={"chimerax"},
)
def viz_open(ctx: ToolContext, params: VizOpenParams) -> Observation:
    named = [p for p in ([params.structure] if params.structure else []) + params.structures]
    paths = [resolve_in_ws(ctx, p) for p in named]
    read: list[ArtifactRef] = [ArtifactRef.from_path(p, "structure", root=ctx.workspace.root)
                               for p in paths if p.is_file()]
    made: list[ArtifactRef] = []
    if params.stage:
        try:
            frames, of_run, made = _stage_frames(ctx, params)
        except StageRunError as exc:
            return failed("VIZ_STAGE_FRAMES_UNREAD", f"stage {params.stage}: {exc}",
                          "run and collect the stage, or set frames within its run")
        paths += frames
        read += of_run
    if not paths:
        return failed("VIZ_NOTHING_TO_OPEN", "name a structure, structures, or a stage",
                      "set structure, structures or stage")
    stage = ctx.workspace.stage("viz")
    session, started = _session(ctx)
    executed: list[str] = []
    if params.close_existing:
        session.run("close session")
        executed.append("close session")

    for path in paths:
        opened = session.run(f"open {cxc_quote(str(path))}")
        executed.append(opened.command)
        if not opened.ok:
            return failed(
                "VIZ_OPEN_FAILED", f"ChimeraX could not open {ctx.workspace.relpath(path)}: "
                f"{opened.error}", "set structure to a file ChimeraX reads (.pdb, .gro, .cif)",
                session_started=started,
                executed=executed,
                log_tail=session_notes([opened]) or None,
            )
    notes: list[Finding] = []
    if params.align and params.close_existing and len(paths) > 1:  # models #1..#n
        matched = session.run(f"matchmaker #2-{len(paths)} to #1")
        executed.append(matched.command)
        if not matched.ok:
            notes.append(Finding(id="VIZ_NOT_SUPERPOSED", message="the models are shown as "
                                 f"their files place them: matchmaker said {matched.error}"))

    models = session.run("info models attribute num_atoms")
    n_models, n_atoms = 0, 0
    for entry in models.json_values or [[]]:
        for model in entry if isinstance(entry, list) else []:
            if isinstance(model, dict) and isinstance(model.get("value"), int):
                n_models += 1
                n_atoms += model["value"]

    chains: dict[str, int] = {}
    chain_info = session.run("info chains")
    for entry in chain_info.json_values or [[]]:
        for chain in entry if isinstance(entry, list) else []:
            if isinstance(chain, dict) and chain.get("value"):
                chains[str(chain["value"])] = len(chain.get("residues") or [])

    ligands: list[str] = []
    # ``info residues`` reports attribute ``name`` by default: keep it next to
    # the spec so the agent can tell NAP from ICT without guessing.
    ligand_info = session.run("info residues ligand")
    for entry in ligand_info.json_values or [[]]:
        for res in entry if isinstance(entry, list) else []:
            if isinstance(res, dict) and res.get("spec"):
                name = res.get("value") if res.get("attribute") == "name" else None
                ligands.append(f"{res['spec']} {name}" if name else str(res["spec"]))
    executed += [models.command, chain_info.command, ligand_info.command]

    image, artifact = _snapshot(ctx, session, stage, next_draft(stage), 800, 600)
    chain_desc = ", ".join(f"{c} ({n} res)" for c, n in chains.items()) or "none parsed"
    shown = ", ".join(ctx.workspace.relpath(p) for p in paths)
    return Observation(
        ok=True,
        summary=f"Opened {shown}: {n_atoms or '?'} atoms, "
        f"chains {chain_desc}, {len(ligands)} ligand residue(s). "
        f"Draft snapshot at {image}.",
        session_started=started,
        n_models=n_models,
        n_atoms=n_atoms or None,
        chains=chains,
        ligands=ligands[:50],
        image=image,
        executed=executed,
        inputs=read,
        findings=notes,
        artifacts=[*made, artifact],
    )


class VizCommandParams(BaseModel):
    commands: list[str] = Field(
        default_factory=list,
        description="ChimeraX commands, run in order (e.g. 'color :AKG byhetero')",
    )
    preset: str | None = Field(
        default=None, description="apply a style preset first: paper | flat | qmmm"
    )
    qm_selection: str | None = Field(
        default=None, description="QM-region selection, required by the qmmm preset"
    )
    snapshot: bool = Field(default=True, description="render a png afterwards: a draft "
                           "(800 px) unless output is given")
    output: str | None = Field(
        default=None, description="render a publication figure to this filename (png/tiff) "
        "instead of a draft: width_px wide, supersampled, the camera matrix recorded so "
        "the exact view can be restored — pair with preset='paper'")
    width_px: int = Field(default=2400, description="figure width (2400 ≈ 8 in @ 300 dpi)")
    height_px: int | None = Field(default=None, description="figure height (default: aspect)")
    supersample: int = Field(default=3, description="figure antialiasing supersample factor")
    transparent_background: bool = Field(default=False)
    close_session: bool = Field(default=False, description="close the workspace's ChimeraX "
                                "session and its window instead of running anything")


@tool(
    "viz_command",
    counts_as_work=False,
    description="Drive the live ChimeraX session: run commands in order and return a draft "
                "snapshot (stops at the first failing command); with output=, render a publication"
                " figure with its camera recorded; close_session=true closes it.",
    tags={"viz"},
    requires={"chimerax"},
)
def viz_command(ctx: ToolContext, params: VizCommandParams) -> Observation:
    if params.close_session:
        session = VizSession.attach(ctx.workspace.state_dir)
        if session is None:
            return Observation(ok=True, summary="no live visualization session")
        session.close(ctx.workspace.state_dir)
        return Observation(ok=True, summary="ChimeraX session closed")
    stage = ctx.workspace.stage("viz")
    session, started = _session(ctx)
    commands = list(params.commands)
    if params.preset:
        commands = presets.resolve(params.preset, params.qm_selection) + commands
    if not commands and not params.snapshot and not params.output:
        return failed("VIZ_NOTHING_TO_DO", "nothing to do: no commands, no snapshot",
                      "set commands, preset, snapshot or output")

    executed: list[str] = []
    results: list[CommandResult] = []
    for command in commands:
        result = session.run(command)
        executed.append(command)
        results.append(result)
        if not result.ok:
            return failed(
                "VIZ_COMMAND_FAILED", f"command failed: '{command}' — {result.error} "
                f"({len(executed) - 1} command(s) before it succeeded)",
                "correct that command in commands; the ones before it have run",
                session_started=started,
                executed=executed,
                log_tail=session_notes(results) or None,
            )

    if params.output:
        image, artifact = _snapshot(
            ctx, session, stage, params.output,
            params.width_px, params.height_px,
            supersample=params.supersample,
            transparent=params.transparent_background,
        )
        return Observation(
            ok=True,
            summary=(f"{len(executed)} command(s) ran clean; " if executed else "")
            + f"figure rendered to {image} ({params.width_px} px wide, "
            f"supersample {params.supersample})",
            session_started=started,
            image=image,
            view_matrix=view_matrix(session),
            executed=executed,
            artifacts=[artifact],
        )
    image, artifacts = None, []
    if params.snapshot:
        image, artifact = _snapshot(ctx, session, stage, next_draft(stage), 800, 600)
        artifacts = [artifact]
    return Observation(
        ok=True,
        summary=f"{len(executed)} command(s) ran clean"
        + (f"; draft snapshot at {image}" if image else ""),
        session_started=started,
        image=image,
        executed=executed,
        artifacts=artifacts,
    )
