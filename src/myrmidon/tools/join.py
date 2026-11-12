"""A stage's run as one trajectory: the segments a continued run wrote into directories of
their own, joined in order as a recorded call whose inputs are each segment's trajectory."""

from __future__ import annotations

from pydantic import BaseModel, Field

from myrmidon.analysis.segments import joined
from myrmidon.core.contracts import Contract
from myrmidon.core.observation import Observation
from myrmidon.core.stage_run import StageRun, StageRunError
from myrmidon.core.tool import ToolContext, tool
from myrmidon.core.validation import Finding


def segment_trajectory(outputs) -> str | None:
    """The trajectory a segment wrote that a measurement reads: its compressed one first."""
    found = [a.path for a in outputs if a.role == "trajectory"]
    return next((p for p in found if p.endswith(".xtc")), found[0] if found else None)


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
        return Observation(ok=False, summary=str(exc))
    if found.error:
        return Observation(ok=False, summary=found.error, command=found.command,
                           log_tail=found.log_tail or None)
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
