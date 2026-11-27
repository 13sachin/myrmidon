"""A mandate stage's run as one step: submitted in one call, whichever engine and job shape
the stage comes to; with ``through``, the approved stages walked in order."""

from __future__ import annotations

import time
from pathlib import Path
from typing import ClassVar, Literal

from pydantic import BaseModel, Field, model_validator

from myrmidon.core.contracts import Contract
from myrmidon.core.lineage import stage_files
from myrmidon.core.mandate import read_mandate
from myrmidon.core.observation import Observation, ToolError
from myrmidon.core.stage_run import StageRun, StageRunError
from myrmidon.core.tool import PREVIEW_HELP, REGISTRY, ToolContext, precheck, tool
from myrmidon.core.validation import Finding, Precondition
from myrmidon.engines.registry import Layout, run_kinds
from myrmidon.execution.backend import Resources
from myrmidon.execution.jobs import submit_job
from myrmidon.execution.seed import COMPANION, companion_findings, stage_companions
from myrmidon.knowledge.methods import running_adapter

#: the longest one call of a walk waits, in all: within what a client lets a tool call take
WALK_SECONDS = 540

#: the states of a stage's latest run that a job still owes its collection
LIVE = ("queued", "running", "unknown", "ended, not collected")


class StageRunParams(BaseModel):
    #: the fields this submission's cost is computed from
    RESOURCE_FIELDS: ClassVar[tuple[str, ...]] = ("cores", "walltime_min", "partition")

    preview: bool = Field(default=False, description=PREVIEW_HELP)
    stage: str = Field(description="a stage the study's mandate names; stage_prepare it first, "
                       "or name through")
    through: str | None = Field(
        default=None, description="run from `stage` through this stage in the mandate's "
        "order, preparing, submitting, collecting and measuring each stage's deliverables "
        "until a finding, refusal or a run that did not finish stops the walk")
    wait_seconds: int | None = Field(
        default=None, ge=0, le=WALK_SECONDS, description="seconds this call waits in all; "
        f"unset, none for one stage and {WALK_SECONDS} through several")
    walltime_min: int | None = Field(
        default=None, ge=1, description="scheduler time limit; unset, sized from the stage's "
        "length at the pace measured on this machine, within what the partition grants. "
        "Required explicitly for native stages")
    cores: int | None = Field(
        default=None, ge=1, description="cores to divide among the engine's ranks and threads; "
        "unset, one node of the partition, which is what a whole-node partition bills")
    partition: str | None = Field(default=None, description="scheduler partition for this run "
                                  "(default: the machine config's)")
    account: str | None = Field(default=None, description="scheduler account to bill for this "
                                "run, instead of the machine config's")
    fit_mode: Literal["both", "charges", "bonded"] = Field(
        default="both", description="a parameter_fit: what it fits, charges (DRESP), bonded "
        "parameters, or both; a stage that states its fit_mode runs that")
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
        "Native stages accept only their approved inventory, without overrides")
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
        """The call with what it leaves to the harness filled: the files the ledger says the
        stage reads (so the gate holds each to the mandate), its layout on these cores, and its
        walltime within what the partition grants."""
        mandate = read_mandate(ctx.workspace)
        stage = mandate.method.stage(self.stage) if mandate is not None else None
        engine = _engine_of(stage)
        if engine is None or self.walks():
            return self
        if stage.native is not None and engine.prepare_native is None:
            return self
        if stage.native is not None:
            inputs, findings = engine.stage_inputs(
                ctx, mandate, stage, stage_files(ctx.workspace, stage.name), False)
            if self.inputs:
                findings.append(Precondition(id="NATIVE_INPUT_OVERRIDE",
                    needs=["inputs"],
                    suggestion="leave inputs unset; revise and approve the inventory "
                               "to replace files",
                    message="native inputs come only from the approved inventory; revise it "
                            "to replace a file"))
            files = {key: ctx.workspace.resolve(path) for key, path in inputs.items()}
            _, node = ctx.config.compute.billing(self.partition)
            cores = self.cores or node.cores_per_node
            reading = engine.layout_facts(files, stage)
            found = engine.resolve_layout(cores, reading.value)
            if found.cores > cores:
                findings.append(Precondition(id="NATIVE_LAYOUT_CAPACITY",
                    needs=["cores"],
                    message=f"native coupled layout requires {found.cores} cores, given {cores}"))
            return self.model_copy(update={"inputs": inputs, "cores": cores, "layout": {
                "ntasks": found.ntasks, "cpus_per_task": found.cpus_per_task,
                "partner_ntasks": found.partner_ntasks, "why": found.why,
                "findings": [f.model_dump(mode="json") for f in [
                    *findings, *found.findings, *reading.findings("native layout coverage")]]}})
        begins = mandate.method.starts_from(stage)
        # a stage that starts from itself extends a run that left something to extend; until one
        # has, its run is a first run
        continuing = self.continue_run or (
            begins is not None and begins.name == stage.name
            and _left_a_restart(ctx, stage.name))
        inputs = {**stage_files(ctx.workspace, stage.name), **self.inputs}
        supplied, input_findings = engine.stage_inputs(ctx, mandate, stage, inputs, continuing)
        inputs |= {**supplied, **self.inputs}
        snapshot = self.snapshot or self.inputs.get("geometry")
        if snapshot:
            inputs["geometry"] = snapshot
        inputs = {k: v for k, v in inputs.items()
                  if k in run_kinds() or k.startswith(COMPANION) or k in self.inputs}
        files = {k: ctx.workspace.resolve(v) for k, v in inputs.items()}
        _, node = ctx.config.compute.billing(self.partition)
        cores = self.cores or node.cores_per_node
        layout_reading = engine.layout_facts(files, stage)
        found = engine.resolve_layout(cores, layout_reading.value)
        minutes, why = self.walltime_min, ""
        if minutes is None and stage.kind != "task":  # a task's operation has no pace
            minutes, why = engine.size_walltime(ctx, stage, files, found, found.cores,
                                                self.extend_ps, continuing, self.frames)
            minutes = minutes or ctx.config.compute.unmeasured_walltime_min
            if node.max_walltime_min and minutes > node.max_walltime_min:
                minutes = node.max_walltime_min
                why += f"; capped at the {minutes} min the partition grants: continue the stage"
        # a scan's run names the frames it computes, so a run beside it computes others
        frames, frame_findings = (engine.scan_frames(ctx, stage, self.frames)
                                  if engine.scan_frames else (None, []))
        return self.model_copy(update={
            # what the stage states the fit moves, unless the call says otherwise, which is
            # refused
            "fit_mode": (self.fit_mode if "fit_mode" in self.model_fields_set
                         else stage.fit_mode or self.fit_mode),
            "frames": self.frames if frames is None else frames,
            "inputs": inputs, "cores": cores, "walltime_min": minutes,
            "continue_run": continuing, "snapshot": snapshot,
            "layout": {"ntasks": found.ntasks, "cpus_per_task": found.cpus_per_task,
                       "partner_ntasks": found.partner_ntasks, "why": found.why,
                       "walltime_why": why,
                       "findings": [f.model_dump(mode="json")
                                    for f in [*found.findings, *frame_findings, *input_findings,
                                              *layout_reading.findings("layout inputs")]]}})


def _left_a_restart(ctx: ToolContext, stage: str) -> bool:
    """Whether the latest run of ``stage``, however it ended, left a state to go on from."""
    try:
        left = StageRun.left(ctx.workspace, stage)
    except StageRunError:
        return False
    return any(left.file(role) is not None for role in ("checkpoint", "restart"))


def _engine_of(stage):
    """The adapter that runs this stage; None for no stage or one no template tells."""
    return running_adapter(stage) if stage is not None else None


def _run_findings(ctx: ToolContext, params: StageRunParams) -> list[Finding]:
    """Run checks plus the evidence sizing read, including on early refusals."""
    found = _run_checks(ctx, params)
    for value in params.layout.get("findings", []):
        finding = Finding.read(value)
        if finding not in found:
            found.append(finding)
    return found


def _run_checks(ctx: ToolContext, params: StageRunParams) -> list[Finding]:
    """What stops the stage's run: no such stage, or what its engine says of its inputs."""
    mandate = read_mandate(ctx.workspace)
    stage = mandate.method.stage(params.stage) if mandate is not None else None
    order = [s.name for s in mandate.method.stages] if mandate else []
    unknown = [n for n in (params.stage, params.through) if n is not None and n not in order]
    if unknown:
        return [Precondition(id="MANDATE_STAGE_UNKNOWN",
                             message=f"the mandate names no stage {unknown[0]!r}"
                             + (f"; its stages: {', '.join(order)}" if order else ""),
                             needs=["stage", "through"])]
    if params.walks():
        if params.through and order.index(params.through) < order.index(params.stage):
            return [Precondition(
                id="STAGE_WALK_ORDER", needs=["stage", "through"],
                message=f"{params.through} comes before {params.stage} in the mandate's "
                f"order ({', '.join(order)})")]
        return []
    engine = _engine_of(stage)
    if engine is None:
        return [Precondition(id="MANDATE_STAGE_TEMPLATE",
                             message=f"no engine here runs stage {stage.name} ({stage.kind}, "
                             f"{stage.regime})",
                             suggestion="doctor says which engines this machine has; name "
                             "the missing one to the researcher")]
    files = {k: ctx.workspace.resolve(v) for k, v in params.inputs.items()}
    if stage.native is not None:
        if engine.prepare_native is None:
            return [Precondition(id="NATIVE_TRANSPORT_UNAVAILABLE",
                suggestion="use this engine through a generated stage, or choose an adapter with "
                           "native transport in a revised mandate",
                message=f"{engine.name} has no native input transport")]
        found = []
        if params.walltime_min is None:
            found.append(Precondition(id="NATIVE_WALLTIME_REQUIRED",
                message="native execution has no measured sizing rule; specify walltime_min",
                needs=["walltime_min"]))
        if params.continue_run or params.extend_ps or params.snapshot or params.frames \
                or params.fit_mode != "both":
            found.append(Precondition(id="NATIVE_TRANSFORMATION_UNAVAILABLE",
                suggestion="leave continuation, extension, snapshot and frame overrides unset; "
                           "revise and approve the complete native input instead",
                message="native execution preserves the supplied initialization; approve a "
                        "revised bundle for restart, extension or snapshot instructions"))
        return [*found, *engine.job_findings(
            ctx, stage, files, params.walltime_min or 1, params.extend_ps, params.continue_run)]
    unknown = sorted(k for k in set(files) - run_kinds() if not k.startswith(COMPANION))
    prepared = stage_files(ctx.workspace, stage.name)  # a companion other than these is given
    seeded = companion_findings(ctx.workspace, stage, files, {
        k: v for k, v in params.inputs.items() if k.startswith(COMPANION) and v != prepared.get(k)})
    if stage.kind == "task" and params.walltime_min is None:
        seeded.append(Precondition(id="TASK_WALLTIME_REQUIRED", needs=["walltime_min"],
                                   message=f"stage {stage.name} runs an engine operation no "
                                   "template prices: state its walltime_min"))
    if seeded:
        return seeded
    if unknown:
        return [Precondition(id="STAGE_INPUT_UNKNOWN",
                             message=f"a stage's run reads no {', '.join(unknown)}; it reads "
                             + ", ".join(sorted(run_kinds())), needs=["inputs"])]
    missing = [Precondition(id=f"INPUT_MISSING_{kind.upper()}",
                            message=f"{kind} not found: {params.inputs[kind]}",
                            needs=["inputs"])
               for kind, path in files.items() if not path.is_file()]
    if missing:
        return missing
    scanned = stage.scan is not None and stage.scan.parameter == "frames"
    outside = sorted({int(f) for f in params.frames}
                     - ({int(f) for f in stage.scan.values} if scanned else set()))
    if outside:
        return [Precondition(id="STAGE_FRAMES_NOT_SCANNED",
                             message=f"frames {outside} are none of stage {stage.name}'s scan",
                             suggestion="name frames the stage's scan holds, or revise the "
                             "mandate's scan", needs=["frames"])]
    remaining, frame_findings = (engine.scan_frames(ctx, stage, [])
                                 if scanned and engine.scan_frames and not params.frames
                                 else (None, []))
    if remaining == []:
        return [Precondition(
            id="STAGE_NOTHING_TO_RUN",
            message=f"every frame of stage {stage.name}'s scan has been computed, or is in a "
            "job not yet collected", needs=["frames"],
            suggestion=f"job_status on a running one; dataset_collect stage={stage.name}; or "
            "name frames to compute again"), *frame_findings]
    if stage.fit_mode and params.fit_mode != stage.fit_mode:
        return [Precondition(
            id="STAGE_FIT_MODE",
            message=f"stage {stage.name} fits {stage.fit_mode}, as the mandate states; this "
            f"call asks for {params.fit_mode}", needs=["fit_mode"],
            suggestion="leave fit_mode out, or revise the mandate with the researcher's reason")]
    if params.extend_ps and not params.continue_run:
        return [Precondition(
            id="STAGE_EXTEND_WITHOUT_CONTINUE",
            message="extend_ps goes further than a run went, and this call starts one afresh",
            suggestion="continue_run: true, to extend the stage's last run",
            needs=["continue_run"])]
    if params.continue_run and not {"checkpoint", "restart"} & set(files):
        return [Precondition(
            id="STAGE_NOTHING_TO_CONTINUE",
            message=f"stage {stage.name} has left nothing to continue from: no run of it wrote a "
            "checkpoint or a restart, or its job has not been collected",
            suggestion=f"job_status on its job, or stage_run stage={stage.name} from the start")]
    return [*_source_findings(ctx, params, files), *engine.job_findings(
        ctx, stage, files, params.walltime_min or 60, params.extend_ps, params.continue_run)]


def _source_findings(ctx: ToolContext, params: StageRunParams, files: dict) -> list[Finding]:
    """Where the parameter files the run reads came from, and what was changed in them since
    they were rendered: said before the job, so a hand's edit is on the record."""
    from myrmidon.core.contracts import parameter_kinds
    from myrmidon.core.sourcing import parameter_source, sourced_finding, unsourced_finding
    from myrmidon.engines.file_origin import edit_findings

    named = [params.inputs[k] for k in files if k in parameter_kinds()]
    sources = [parameter_source(ctx.workspace, path) for path in named]
    found = [f for f in (unsourced_finding(sources), sourced_finding(sources)) if f is not None]
    for path in named:
        found += edit_findings(ctx, path)
    return found


@tool(
    "stage_run",
    report_params=('stage', 'cores', 'walltime_min', 'continue_run', 'extend_ps'),
    description="Run an approved stage, or walk stages with through. Native stages require "
    "walltime_min and preserve approved scientific bytes, recording execution-path edits. "
    "Returns job_id; job_status retains logs/errors and file_read reads them.",
    tags={"mandate", "run"},
    expensive=True,
    contract=Contract(by_kind="inputs", consumes={"snapshot": "geometry"}),
)
def stage_run(ctx: ToolContext, params: StageRunParams) -> Observation:
    precheck(ctx, _run_findings(ctx, params))
    mandate = read_mandate(ctx.workspace)
    if params.walks():
        return _run_through(ctx, params, mandate)
    stage = mandate.method.stage(params.stage)
    engine = _engine_of(stage)
    files = {k: ctx.workspace.resolve(v) for k, v in params.inputs.items()}
    layout = Layout(params.layout["ntasks"], params.layout["cpus_per_task"],
                    params.layout["partner_ntasks"], params.layout["why"])
    job = engine.build_job(ctx, stage, files, layout, params)
    job.artifacts += stage_companions(ctx.workspace, stage, files, Path(job.spec.cwd))
    job_id, est = submit_job(ctx, job.spec, kind=job.kind, label=job.label, meta=job.meta)
    walltime_why = params.layout.get("walltime_why")
    return Observation(
        ok=True,
        summary=f"stage {stage.name} submitted as {job_id}: {job.summary} ({layout.why}; booked "
        f"{est} core-h for {params.walltime_min} min"
        + (f": {walltime_why}" if walltime_why else "") + "). Poll with job_status.",
        command=job.spec.argv, artifacts=job.artifacts, findings=job.findings,
        job_id=job_id, state="QUEUED",
        core_h_estimate=est, refs=[f"stage:{stage.name}"])


def _stopping(obs: Observation) -> bool:
    """Whether a step of a walk is a judgment point: it failed, was refused or waits, or it
    carries a finding that stops a call or is the researcher's to accept."""
    return not obs.ok or any(f.severity in ("block", "warn") for f in obs.findings)


def _stop(code: str, message: str, hint: str) -> Observation:
    """A stage the walk does not carry on by itself: why, and the calls that follow."""
    return Observation(ok=False, summary=message,
                       error=ToolError(code=code, message=message, hint=hint))


def _inspected(ctx: ToolContext, stage: str, submission: str) -> bool:
    """Whether the stage's run was inspected since the call that submitted it."""
    after = False
    for ev in ctx.workspace.ledger.events():
        after = after or ev.event_id == submission
        if after and ev.tool == "stage_inspect" and ev.params.get("stage") == stage:
            return True
    return False


def _walk_stage(ctx: ToolContext, mandate, stage, deadline: float
                ) -> tuple[str, Observation | None, str | None]:
    """One stage taken from where it stands, as the study's position states it: (its line,
    the result that stops the walk, the job still running when the wait ended).

    A job of the stage in flight is waited on when it is the stage's present run under
    this mandate, and stops the walk when it is not (a stage prepared anew, a revised
    mandate): the stage is never submitted while a job of it is live. A run collected
    under this mandate is not run again; one that failed, or was made under an earlier
    mandate, stops the walk, for the model to say whether it runs again. Any other stage
    is prepared, unless it is for this mandate, and submitted through its own calls, each
    held at the gate. A run is inspected once, whoever collected it, and the stage's
    deliverables not yet measured are measured."""
    from myrmidon.orchestration.position import position

    name = stage.name
    at = next(s for s in position(ctx.workspace).stages if s.name == name)
    run = at.present
    current = run is not None and not at.prior_mandate
    flying = next((r for r in reversed(at.runs) if r.state in LIVE), None)
    if flying is not None and not (current and flying is run):
        return f"{name}: job {flying.job_id} of it is in flight", _stop(
            "STAGE_JOB_IN_FLIGHT", f"job {flying.job_id} of stage {name} is in flight, and "
            "the stage was prepared or the mandate revised since it was submitted: the walk "
            "neither waits on it nor submits beside it",
            f"job_status job_id={flying.job_id} to collect it, or job_cancel; then make "
            "this call again"), None
    if run is not None and at.prior_mandate:
        return f"{name}: ran under an earlier mandate", _stop(
            "STAGE_RAN_UNDER_EARLIER_MANDATE", f"stage {name}'s run was made under an earlier "
            "revision of the mandate: the walk does not run it again by itself",
            f"stage_run stage={name} alone runs it again under this mandate; to keep its "
            "run, start the walk at the next stage"), None
    if current and run.state == "collected, failed":
        return f"{name}: its run failed", _stop(
            "STAGE_RUN_FAILED", f"stage {name}'s run failed and is collected: the walk does "
            "not run it again by itself",
            f"stage_inspect stage={name} for the cause; then stage_run stage={name} alone, "
            "with continue_run where it left a restart"), None
    job_id, submission = (run.job_id, run.submission) if current else (None, None)
    if not current:
        if at.preparation.state != "prepared":
            prepared = REGISTRY.call("stage_prepare", ctx, {"stage": name})
            if _stopping(prepared):
                return f"{name}: stopped at its preparation", prepared, None
        submitted = REGISTRY.call("stage_run", ctx, {"stage": name})
        if _stopping(submitted):
            return f"{name}: stopped at its submission", submitted, None
        job_id, submission = submitted.job_id, submitted.provenance_id
    theirs = []  # what the collection left the researcher to accept, said once the stage is done
    if not current or run.state in LIVE:
        left = max(0, int(deadline - time.monotonic()))
        status = REGISTRY.call("job_status", ctx, {"job_id": job_id, "wait_seconds": left})
        if not status.ok:
            return f"{name}: its job {job_id} did not end as a run", status, None
        if status.state in ("QUEUED", "RUNNING", "UNKNOWN"):
            return f"{name}: job {job_id} {str(status.state).lower()}", None, job_id
        theirs = [f for f in status.findings if f.severity == "warn"]
    if current and run.state not in LIVE and not _inspected(ctx, name, submission):
        # collected before this walk (a job_status, the runner): what it left stands too
        collected = ctx.workspace.ledger.get(run.source_event)
        theirs = [f for f in (collected.findings if collected else []) if f.severity == "warn"]
    said = ""
    if not _inspected(ctx, name, submission):
        inspected = REGISTRY.call("stage_inspect", ctx, {"stage": name})
        if _stopping(inspected):
            return f"{name}: stopped at its inspection", inspected, None
        said = getattr(inspected, "headline", "") or ""
    measured = []
    done = set(run.measured) if current else set()
    for deliverable in mandate.deliverables:
        if deliverable.over != name or deliverable.name in done:
            continue
        result = REGISTRY.call("observable_measure", ctx, {"deliverable": deliverable.name})
        if _stopping(result):
            return f"{name}: stopped measuring {deliverable.name}", result, None
        measured.append(deliverable.name)
    line = (f"{name}: " + (f"job {job_id} collected" if job_id else "collected")
            + (f" ({said})" if said else "")
            + (f", measured {', '.join(measured)}" if measured else ""))
    if theirs:  # whether the next stage starts from this one is the scientist's to say
        stopped = _stop("STAGE_COLLECTED_WITH_A_FINDING", f"stage {name} is collected and "
                        "its run left a finding to decide on before the walk goes on: "
                        + "; ".join(f.message for f in theirs),
                        "stage_run with stage (and through) set from the next stage goes "
                        f"on from it; stage_run stage={name} alone runs this one again")
        stopped.findings = theirs
        return line, stopped, None
    return line, None, None


def _run_through(ctx: ToolContext, params: StageRunParams, mandate) -> Observation:
    """The stages from ``stage`` through ``through`` walked in the mandate's order under one
    deadline, each from where it stands (``_walk_stage``). The walk returns at the first
    step that needs judgment, with that step's result; when its wait ends with a job still
    running, with the job; and, once it has waited its time out, before it starts another
    stage. Made again, it goes on from there. The steps are the stages' own calls: this
    call writes no file, and no event of its own unless it stops."""
    order = [s.name for s in mandate.method.stages]
    first, last = order.index(params.stage), order.index(params.through or params.stage)
    seconds = WALK_SECONDS if params.wait_seconds is None else params.wait_seconds
    deadline = time.monotonic() + seconds
    again = ("A run that lands within minutes: make this call again. A longer one: say the "
             "job and end the turn; the same call, made later, goes on from there.")
    lines: list[str] = []
    for stage in mandate.method.stages[first:last + 1]:
        if lines and seconds and time.monotonic() >= deadline:
            return Observation(
                ok=True, record=False, walked=lines, next_stage=stage.name,
                summary="\n".join([*lines, f"this call's {seconds} s are used before "
                                   f"{stage.name}: make this call again to go on"]))
        line, stopped, running = _walk_stage(ctx, mandate, stage, deadline)
        lines.append(line)
        if stopped is not None:
            return Observation(
                ok=False, summary="\n".join([*lines, stopped.summary]), error=stopped.error
                or ToolError(code="STAGE_WALK_STOPPED", message=line,
                             hint="read the step's findings, decide, then make this call "
                             "again to go on"),
                findings=stopped.findings, walked=lines, stopped_at=stage.name,
                stopped_event=stopped.provenance_id, refs=[f"stage:{stage.name}"],
                # the step that stopped is on the record as its own call: this one is the
                # look that found it, never a second run of the stage
                kind="observe")
        if running is not None:
            return Observation(
                ok=True, record=False, walked=lines, job_id=running, running=stage.name,
                summary="\n".join([*lines, f"the wait of {seconds} s ended with job {running} "
                                   f"still in flight. {again}"]))
    return Observation(ok=True, record=False, summary="\n".join(lines), walked=lines)
