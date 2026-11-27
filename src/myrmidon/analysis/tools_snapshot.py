"""Starting configurations picked from what an earlier stage left, for a stage to start from: by
temperature in the second half of its run, evenly spaced, by index, or displaced along a pair."""

from __future__ import annotations

import json
from typing import Literal

from pydantic import BaseModel, Field, PrivateAttr, model_validator

from myrmidon.analysis.snapshots import (
    PickedFrames,
    SnapshotSource,
    displaced_structures,
    output_directory,
    picked_frames,
    recorded_source,
)
from myrmidon.core.artifacts import ArtifactRef
from myrmidon.core.contracts import Contract
from myrmidon.core.mandate import read_mandate
from myrmidon.core.observation import Observation, ToolError, failed
from myrmidon.core.stage_run import StageRunError
from myrmidon.core.tool import ToolContext, tool
from myrmidon.engines.inputs import system_file
from myrmidon.engines.registry import adapter, adapters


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
        mandate = read_mandate(ctx.workspace)
        return made.model_copy(update={"structure": self.structure or (
            system_file(ctx, mandate, "structure") if mandate is not None else None)})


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
