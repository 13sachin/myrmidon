"""The stage tools: render an engine file from an input set, prepare a protocol stage, run it,
and look at, collect or cancel its job.

Input-set tools: apply one to render an engine file.

A protocol stage as one step: what its run reads, compiled in one call, whichever engine
and job shape the stage comes to.

A protocol stage's run as one step: submitted in one call, whichever engine and job shape
the stage comes to; with ``through``, the approved stages walked in order.

Job tools: look at a tracked job, collect it once it has ended, cancel it.

Each tool is its schema and one call into the library (execution/prepare.py,
execution/jobs.py, orchestration/walk.py), with the researcher's locks the study's mandate
states passed down as the rules a compile or an engine's check defers to.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from myrmidon.core.contracts import Contract, Produces
from myrmidon.core.mandate import researcher_locks
from myrmidon.core.observation import Observation
from myrmidon.core.simulation import read_protocol
from myrmidon.core.tool import ToolContext, precheck, tool
from myrmidon.engines.registry import adapters
from myrmidon.execution.jobs import (
    StageRunRequest,
    cancel_job,
    job_status_of,
    run_findings,
    submit_stage,
)
from myrmidon.execution.prepare import (
    InputSetRequest,
    StagePrepareRequest,
    apply_inputset,
    prepare_stage,
    rendered_kind,
)
from myrmidon.orchestration.walk import run_through


class InputSetApplyParams(InputSetRequest):
    inputset: str = Field(default="", description="a site or project input set's id, from "
                          "catalog_lookup, for a run outside the protocol's stages; omit it "
                          "to render a protocol stage (stage=), which every shipped template "
                          "serves")


@tool(
    "inputset_apply",
    description="Render a run-parameter file, recording where every value came from (the set, "
                "the system, or you); a stage's input complete, for a run outside the stages an "
                "input set. stage_prepare renders every file of a stage in one call. Never write "
                "an .mdp by hand.",
    tags={"knowledge", "inputsets", "files"},
    contract=Contract(produces=(Produces(kind_of=rendered_kind),)),
)
def inputset_apply(ctx: ToolContext, params: InputSetApplyParams) -> Observation:
    return apply_inputset(ctx, params, researcher_locks(ctx.workspace))


adapters()  # each engine registers what collects its jobs


class StagePrepareParams(StagePrepareRequest):
    pass


@tool(
    "stage_prepare",
    report_params=('stage', 'structure', 'topology', 'max_warn'),
    description="Prepare a protocol stage's engine inputs and checks, with value provenance, "
    "on its seed's decks where it has them; a compiled seed (a tpr, a complete CPMD input) "
    "is copied as approved, overrides set as recorded edits. overrides set any engine key, "
    "section or block.",
    tags={"mandate", "run"},
    expensive=True,
    contract=Contract(consumes={"structure": "structure", "topology": "topology",
                                "index": "index", "restraint_reference": "structure"},
                      reads={"mdp": "mdp"}),
)
def stage_prepare(ctx: ToolContext, params: StagePrepareParams) -> Observation:
    return prepare_stage(ctx, params, researcher_locks(ctx.workspace))


class StageRunParams(StageRunRequest):
    stage: str = Field(description="a stage the study's protocol names; stage_prepare it first, "
                       "or name through")
    snapshot: str | None = Field(default=None, description="a geometry snapshot_select wrote, for "
                                 "a coupled stage to start from in place of the restart's")


@tool(
    "stage_run",
    report_params=('stage', 'cores', 'walltime_min', 'continue_run', 'extend_ps'),
    description="Run an approved stage, or walk stages with through. A task or a compiled seed "
    "needs walltime_min; a compiled seed runs its approved bytes, its execution edits recorded. "
    "Returns job_id; job_status retains logs/errors and file_read reads them.",
    tags={"mandate", "run"},
    expensive=True,
    contract=Contract(by_kind="inputs", consumes={"snapshot": "geometry"}),
)
def stage_run(ctx: ToolContext, params: StageRunParams) -> Observation:
    precheck(ctx, run_findings(ctx, params, researcher_locks(ctx.workspace)))
    spec = read_protocol(ctx.workspace)
    return run_through(ctx, params, spec) if params.walks() else submit_stage(ctx, params, spec)


class JobIdParams(BaseModel):
    job_id: str = Field(description="id returned by an async submission tool")


class JobStatusParams(JobIdParams):
    wait_seconds: int = Field(
        default=0,
        ge=0,
        le=600,
        description="block up to this long, returning as soon as the job reaches a "
        "terminal state. USE THIS (e.g. 60-300) instead of polling in a loop — each "
        "poll otherwise costs a full model turn.",
    )


@tool(
    "job_status",
    description="One tracked job: its state and progress while it runs; once ended, the same call "
                "collects it (outputs hashed into the ledger, or the log's last lines and the "
                "scheduler's word on a failure). Pass wait_seconds to block until it ends instead "
                "of polling turn by turn.",
    tags={"jobs"},
)
def job_status(ctx: ToolContext, params: JobStatusParams) -> Observation:
    return job_status_of(ctx, params.job_id, params.wait_seconds)


@tool(
    "job_cancel",
    description="Cancel a tracked job (best effort).",
    tags={"jobs"},
)
def job_cancel(ctx: ToolContext, params: JobIdParams) -> Observation:
    return cancel_job(ctx, params.job_id)
