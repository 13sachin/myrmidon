"""The stage tools: render an engine file from an input set, prepare a protocol stage, run it,
and look at, collect or cancel its job.

Input-set tools: apply one to render an engine file.

A protocol stage as one step: what its run reads, compiled in one call, whichever engine
and job shape the stage comes to.

A protocol stage's run as one step: submitted in one call, whichever engine and job shape
the stage comes to; with ``through``, the approved stages walked in order.

Job tools: look at a tracked job, collect it once it has ended, cancel it.

Each tool is its schema and one call into the library (execution/prepare.py,
execution/jobs.py, orchestration/pipeline.py), with the researcher's locks the study's mandate
states passed down as the rules a compile or an engine's check defers to.
"""

from __future__ import annotations

from pydantic import ConfigDict, Field

from myrmidon.core.mandate import researcher_locks
from myrmidon.core.observation import Observation
from myrmidon.core.simulation import read_protocol
from myrmidon.core.tool import ToolContext, tool
from myrmidon.execution.jobs import (
    JobRequest,
    JobStatusRequest,
    StageRunRequest,
    cancel_job,
    job_status_of,
    submit_stage,
)
from myrmidon.execution.prepare import (
    InputSetRequest,
    StagePrepareRequest,
    apply_inputset,
    prepare_stage,
)
from myrmidon.orchestration.pipeline import run_through


class InputSetApplyParams(InputSetRequest):
    inputset: str = Field(default="", description="a site or project input set's id, from "
                          "catalog_lookup, for a run outside the protocol's stages; omit it "
                          "to render a protocol stage (stage=), which every shipped template "
                          "serves")


@tool(
    apply_inputset,
    description="Render a run-parameter file, recording where every value came from (the set, "
                "the system, or you); a stage's input complete, for a run outside the stages an "
                "input set. stage_prepare renders every file of a stage in one call. Never write "
                "an .mdp by hand.",
    tags={"knowledge", "inputsets", "files"},
)
def inputset_apply(ctx: ToolContext, params: InputSetApplyParams) -> Observation:
    return apply_inputset(ctx, params, rules=researcher_locks(ctx.workspace))


class StagePrepareParams(StagePrepareRequest):
    # a key this tool does not take is set aside and named in the reply, not refused
    model_config = ConfigDict(extra="allow")


@tool(
    prepare_stage,
    report_params=('stage', 'structure', 'topology', 'max_warn', 'recovery'),
    description="Prepare a stage's engine inputs with checks and value provenance. Compiled "
    "seeds are copied as approved, with overrides recorded as edits. With recovery=true, "
    "give only the assigned stage to prepare it again in a new directory for the "
    "replacement of its stopped attempt.",
    tags={"mandate", "run"},
)
def stage_prepare(ctx: ToolContext, params: StagePrepareParams) -> Observation:
    ignored = sorted(params.model_extra or {})
    if ignored:
        params = StagePrepareParams.model_validate(
            params.model_dump(exclude=set(ignored), exclude_unset=True))
    obs = prepare_stage(ctx, params, rules=researcher_locks(ctx.workspace))
    if ignored:
        obs.ignored_parameters = ignored
        obs.summary += f" (not parameters of stage_prepare, so not used: {', '.join(ignored)})"
    return obs


class StageRunParams(StageRunRequest):
    stage: str = Field(description="a stage the study's protocol names; stage_prepare it first, "
                       "or name through")
    snapshot: str | None = Field(default=None, description="a geometry snapshot_select wrote, for "
                                 "a coupled stage to start from in place of the restart's")


@tool(
    submit_stage,
    report_params=('stage', 'cores', 'walltime_min', 'continue_run', 'extend_ps'),
    description="Run an approved stage, or walk stages with through. A task or a compiled seed "
    "needs walltime_min; a compiled seed runs its approved bytes, its execution edits recorded. "
    "Returns job_id; job_status retains logs/errors and file_read reads them.",
    tags={"mandate", "run"},
)
def stage_run(ctx: ToolContext, params: StageRunParams) -> Observation:
    rules = researcher_locks(ctx.workspace)
    if params.walks():
        return run_through(ctx, params, read_protocol(ctx.workspace), rules=rules)
    return submit_stage(ctx, params, rules=rules)


class JobIdParams(JobRequest):
    pass


class JobStatusParams(JobStatusRequest):
    wait_seconds: int = Field(
        default=0,
        ge=0,
        le=600,
        description="wait up to this many seconds for a watch event or terminal state",
    )


@tool(
    job_status_of,
    description="Poll a tracked job for scheduler state and engine progress. Use its job_id "
    "with stage_inspect or observable_measure to read live samples. This call collects the "
    "job's evidence after it ends. A positive wait_seconds returns early for a watch event "
    "or a terminal job state.",
    tags={"jobs"},
)
def job_status(ctx: ToolContext, params: JobStatusParams) -> Observation:
    return job_status_of(ctx, params)


@tool(
    cancel_job,
    description="Request cancellation of a tracked job. Use job_status with the same job_id "
    "to confirm whether it stopped and collect its terminal evidence.",
    tags={"jobs"},
)
def job_cancel(ctx: ToolContext, params: JobIdParams) -> Observation:
    return cancel_job(ctx, params)
