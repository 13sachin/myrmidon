"""Starting configurations picked from what an earlier stage left, for a stage to start from: by
temperature in the second half of its run, evenly spaced, by index, or displaced along a pair."""

from __future__ import annotations

import json
from typing import Literal

from pydantic import BaseModel, Field

from myrmidon.analysis.trajectory import PickedFrames, displaced_structures, picked_frames
from myrmidon.core.artifacts import ArtifactRef
from myrmidon.core.contracts import Contract
from myrmidon.core.mandate import read_mandate
from myrmidon.core.observation import Observation, ToolError, failed
from myrmidon.core.stage_run import StageRun, StageRunError
from myrmidon.core.tool import ToolContext, tool
from myrmidon.engines.inputs import system_file
from myrmidon.engines.registry import adapters


class SnapshotSelectParams(BaseModel):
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
        default=None, description="the frame of a coupled stage nearest this ionic "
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

    def sized(self, ctx: ToolContext) -> SnapshotSelectParams:
        """The call with what it read named, so the ledger holds the edge from each snapshot back
        to the run it was cut from: the stage's run's files, and the system's structure."""
        mandate = read_mandate(ctx.workspace)
        update: dict = {"structure": self.structure or (
            system_file(ctx, mandate, "structure") if mandate is not None else None)}
        try:
            run = (StageRun.of(ctx.workspace, self.stage)
                   if self.stage and not self.trajectory else None)
        except StageRunError:
            run = None
        if run is not None:  # the frames a rerun re-evaluates are the full-precision ones
            held = {role: run.file(role) for role in ("qm_trajectory", "energies")}
            update |= {role: a.path for role, a in held.items() if a is not None}
            frames = run.file("forces")
            update["trajectory"] = frames.path if frames is not None else None
        return self.model_copy(update=update)


@tool(
    "snapshot_select",
    report_params=('stage', 'target_temperature_k', 'n_frames', 'frames'),
    description="Pick starting configurations from a stage's run or a trajectory: the frame "
    "nearest a temperature in the second half of the run, evenly spaced frames or indices, "
    "or a pair displaced to target distances. A coupled stage's come as a matched GEOMETRY "
    "and .gro.",
    tags={"analysis"},
    contract=Contract(consumes={"structure": ("structure", "tpr"), "trajectory": "trajectory",
                                "coords": "structure", "qm_trajectory": "qm_trajectory",
                                "energies": "energies"}),
)
def snapshot_select(ctx: ToolContext, params: SnapshotSelectParams) -> Observation:
    if params.targets_a:
        if not (params.coords and params.pair):
            return failed("SNAPSHOT_DISPLACEMENT_INCOMPLETE", "displacing needs coords, a pair "
                          "and targets_a", "coords and pair, with targets_a")
        return _observed(displaced_structures(ctx, params))
    if params.stage and not params.trajectory:
        return failed("STAGE_RUN_NO_TRAJECTORY", f"no collected run of stage {params.stage} "
                      "wrote a trajectory", "trajectory: a file in place of the stage's")
    if not params.trajectory:
        return failed("SNAPSHOT_SOURCE_MISSING", "no stage and no trajectory to pick frames "
                      "from", "stage, or trajectory")
    if not params.structure:
        return failed("SNAPSHOT_STRUCTURE_MISSING", "no structure defines the atom order",
                      "structure: the .gro of the trajectory's atoms")
    if params.qm_trajectory and params.energies:
        cutter = next(a.cut_snapshots for a in adapters() if a.cut_snapshots)
        obs = cutter(ctx, params)
    elif params.target_temperature_k is not None:
        return failed("SNAPSHOT_NO_TEMPERATURES", "a target temperature picks from a coupled "
                      "run's own temperatures, and this run wrote none",
                      "frames or n_frames in place of target_temperature_k")
    else:
        obs = _observed(picked_frames(ctx, params))
    if obs.ok:  # the record a report reads of what was picked
        record = ctx.workspace.stage(params.output_stage) / "snapshots.json"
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
