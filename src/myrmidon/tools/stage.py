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

from typing import ClassVar, Literal

from pydantic import BaseModel, Field, model_validator

from myrmidon.core.contracts import Contract, Produces
from myrmidon.core.mandate import prepared_under, read_mandate
from myrmidon.core.observation import Observation
from myrmidon.core.simulation import read_protocol
from myrmidon.core.tool import PREVIEW_HELP, ToolContext, precheck, tool
from myrmidon.engines.registry import adapters
from myrmidon.execution.backend import Resources
from myrmidon.execution.jobs import (
    cancel_job,
    job_status_of,
    run_findings,
    size_run,
    submit_stage,
)
from myrmidon.execution.prepare import apply_inputset, prepare_stage, rendered_kind
from myrmidon.orchestration.walk import WALK_SECONDS, run_through


def _locks(ctx: ToolContext) -> list:
    """The researcher's locks the study's mandate states (core/mandate.py::LockRule): what a
    stage's chemistry, an engine's check or a compile defers to as theirs; empty without a
    mandate."""
    mandate = read_mandate(ctx.workspace)
    return list(mandate.locks) if mandate is not None else []


class InputSetApplyParams(BaseModel):
    inputset: str = Field(default="", description="a site or project input set's id, from "
                          "catalog_lookup, for a run outside the protocol's stages; omit it "
                          "to render a protocol stage (stage=), which every shipped template "
                          "serves")
    method: str | None = Field(
        default=None,
        description="for a purpose input set, its method set: how interactions are computed. "
        "Default for GROMACS: the one covering the force field the topology includes")
    topology: str | None = Field(
        default=None, description="the topology the run uses: the force field, the solute's "
        "restraints and the coupling groups are read from it")
    index: str | None = Field(default=None, description="the index file the run uses: "
                              "coupling groups an index splits, the QM atoms' group")
    structure: str | None = Field(default=None, description="the structure the run starts "
                                  "from: whether it continues a run (carries velocities)")
    output: str | None = Field(
        default=None,
        description="workspace-relative path to write, e.g. '02_run/nvt.mdp'; omitted, every "
        "value is resolved with its origin and sources and nothing is written",
    )
    stage: str | None = Field(
        default=None,
        description="a stage the study's protocol names: its file is "
        "compiled from the stage's physical terms, the force field's method and the "
        "system's facts, whatever inputset the call names. The output's suffix names the "
        "engine (.mdp, .inp); topology and index default to the protocol's",
    )
    overrides: dict = Field(
        default_factory=dict,
        description="parameters to set yourself, each recorded as origin 'user' (a changed "
        "value as INPUTSET_VALUE_OVERRIDDEN), and what the input set lists as "
        "required_from_user",
    )
    materialize: bool = Field(
        default=False,
        description="if the output path goes through a symlink, replace that link with a "
        "private real copy before writing",
    )

    def sized(self, ctx: ToolContext) -> InputSetApplyParams:
        """A stage the study's protocol names is rendered from the protocol, whatever input
        set the call also names: its physical terms, not a set's, are what is approved."""
        if not (self.stage and self.inputset):
            return self
        spec = read_protocol(ctx.workspace)
        if spec is None or spec.stage(self.stage) is None:
            return self
        return self.model_copy(update={"inputset": ""})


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
    return apply_inputset(ctx, params, _locks(ctx))


adapters()  # each engine registers what collects its jobs


class StagePrepareParams(BaseModel):
    stage: str = Field(description="a stage the study's protocol names")
    structure: str | None = Field(
        default=None, description="what the stage starts from; default: the structure the run "
        "it starts from left, or for a coupled stage and the first stage the system's")
    topology: str | None = Field(default=None, description="default: the one the stage's "
                                 "parameters_from names, else the system's; another, to run "
                                 "this one render on it")
    index: str | None = Field(default=None, description="default: the system's")
    restraint_reference: str | None = Field(
        default=None, description="coordinates position restraints hold atoms at; default: the "
        "structure the stage starts from")
    overrides: dict = Field(default_factory=dict, description="engine keys to set yourself, "
                            "each recorded as origin 'user' and said; every other value is "
                            "the mandate's, the method's or the system's. A CPMD key is "
                            "'&SECTION/KEYWORD' with its value lines as one string (a block's "
                            "body, an &ATOMS sub-block); true for a keyword alone")
    max_warn: int = Field(default=0, description="warnings the compile of the run input may "
                          "suppress: each is a physics decision")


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
    return prepare_stage(ctx, params, _locks(ctx), prepared_under(ctx.workspace))


class StageRunParams(BaseModel):
    #: the fields this submission's cost is computed from
    RESOURCE_FIELDS: ClassVar[tuple[str, ...]] = ("cores", "walltime_min", "partition")

    preview: bool = Field(default=False, description=PREVIEW_HELP)
    stage: str = Field(description="a stage the study's protocol names; stage_prepare it first, "
                       "or name through")
    through: str | None = Field(
        default=None, description="run from `stage` through this stage in the protocol's "
        "order, preparing, submitting, collecting and measuring each stage's deliverables "
        "until a finding, refusal or a run that did not finish stops the walk")
    wait_seconds: int | None = Field(
        default=None, ge=0, le=WALK_SECONDS, description="seconds this call waits in all; "
        f"unset, none for one stage and {WALK_SECONDS} through several")
    walltime_min: int | None = Field(
        default=None, ge=1, description="scheduler time limit; unset, sized from the stage's "
        "length at the pace measured on this machine, within what the partition grants. "
        "Required for what no template prices: a task, a compiled seed")
    cores: int | None = Field(
        default=None, ge=1, description="cores to divide among the engine's ranks and threads; "
        "unset, one node of the partition, which is what a whole-node partition bills")
    partition: str | None = Field(default=None, description="scheduler partition for this run "
                                  "(default: the machine config's)")
    account: str | None = Field(default=None, description="scheduler account to bill for this "
                                "run, instead of the machine config's")
    fit_mode: Literal["both", "charges", "bonded"] = Field(
        default="both", description="a force_matching stage: what it fits, charges (DRESP), "
        "bonded parameters, or both; a stage that states its fit_mode runs that")
    continue_run: bool = Field(
        default=False, description="go on from what this stage's last run left: a run stopped at "
        "its walltime, or one a stage that starts from itself extends")
    extend_ps: float | None = Field(default=None, gt=0, description="with continue_run: how many "
                                    "ps further than the run's end; unset, to the end it states")
    frames: list[int] = Field(default_factory=list, description="a stage of single points over "
                              "frames: the frames this run computes (the first alone, a probe); "
                              "unset, every frame of its scan no run has computed")
    snapshot: str | None = Field(default=None, description="a geometry snapshot_select wrote, for "
                                 "a coupled stage to start from in place of the restart's")
    inputs: dict[str, str] = Field(
        default_factory=dict, description="files by kind, each read in place of what the ledger "
        "says the stage reads (trajectory, restart, geometry, ...); the rest are resolved. "
        "A seeded stage's supplied files hold only at their approved bytes or recorded edits")
    layout: dict = Field(default_factory=dict, description="filled by the harness: the ranks and "
                         "threads the engine's rules chose, and why")

    @model_validator(mode="after")
    def _one_stage_or_a_walk(self) -> StageRunParams:
        own = sorted(self.model_fields_set - {"stage", "through", "wait_seconds"})
        if self.walks() and any(getattr(self, name) != type(self).model_fields[name].default
                                and getattr(self, name) not in ([], {}) for name in own):
            raise ValueError(f"{', '.join(own)} is of one stage's run, and a walk sizes each "
                             "stage itself: leave out through and wait_seconds")
        return self

    def walks(self) -> bool:
        """Whether the call walks stages (``through``, or a wait on its one stage) in place
        of submitting one: it books nothing itself, each stage's own call does."""
        return self.through is not None or bool(self.wait_seconds)

    def resources(self) -> Resources:
        """What the run books: its layout's ranks and threads for its walltime."""
        return Resources(
            ntasks=(self.layout.get("ntasks", 1) + self.layout.get("partner_ntasks", 0)),
            cpus_per_task=self.layout.get("cpus_per_task", 1),
            walltime_min=self.walltime_min or 60,
            partition=self.partition, account=self.account)

    def sized(self, ctx: ToolContext) -> StageRunParams:
        """The call with what it leaves to the harness filled (execution/jobs.py)."""
        return size_run(ctx, self)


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
    precheck(ctx, run_findings(ctx, params, _locks(ctx)))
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
