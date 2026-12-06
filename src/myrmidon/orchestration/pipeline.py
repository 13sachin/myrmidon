"""The protocol's stages walked in order by one stage_run call with ``through``: each stage
taken from where the study's position says it stands — prepared, submitted, waited on,
collected, inspected and its observables measured, each through the stage's own calls —
until a step needs judgment or the call's wait is used.
"""

from __future__ import annotations

import time
from collections.abc import Sequence

from myrmidon.analysis.inspection import RunInspectRequest, inspect_run
from myrmidon.analysis.measure import MeasurementSpec, execute_measurement
from myrmidon.core.observation import Observation, ToolError
from myrmidon.core.tool import ToolContext, precheck
from myrmidon.core.validation import Finding
from myrmidon.execution.jobs import (
    WALK_SECONDS,
    JobStatusRequest,
    StageRunRequest,
    job_status_of,
    left_a_restart,
    run_findings,
    submit_stage,
)
from myrmidon.execution.prepare import StagePrepareRequest, prepare_stage
from myrmidon.orchestration.position import position

#: the states of a stage's latest run that a job still owes its collection
LIVE = ("queued", "running", "unknown", "ended, not collected")


def _stopping(obs: Observation) -> bool:
    """Whether a step of a walk is a judgment point: it failed, was refused or waits, or it
    carries a finding that stops a call or is the researcher's to accept."""
    return not obs.ok or any(f.severity in ("block", "warn") for f in obs.findings)


def _stop(code: str, message: str, hint: str) -> Observation:
    """A stage the walk does not carry on by itself: why, and the calls that follow."""
    return Observation(ok=False, summary=message,
                       error=ToolError(code=code, message=message, hint=hint))


def _inspected(ctx: ToolContext, stage: str, submission: str) -> bool:
    """Whether the stage's run was inspected since the call that submitted it: a call on the
    stage that wrote its inspection."""
    after = False
    for ev in ctx.workspace.ledger.events():
        after = after or ev.event_id == submission
        if (after and ev.params.get("stage") == stage
                and any(a.role == "inspection" for a in ev.outputs)):
            return True
    return False


def _walk_stage(ctx: ToolContext, spec, stage, deadline: float, rules: Sequence,
                own: StageRunRequest | None = None
                ) -> tuple[str, Observation | None, str | None, list[Finding]]:
    """One stage taken from where it stands, as the study's position states it: (its line,
    the result that stops the walk, the job still running when the wait ended, the findings
    of its inspection that hold claims, which the walk carries on and reports).

    A job of the stage in flight is waited on when it is the stage's present run under
    this mandate, and stops the walk when it is not (a stage prepared anew, a revised
    mandate): the stage is never submitted while a job of it is live. A run collected
    under this mandate is not run again; one that failed, or was made under an earlier
    mandate, stops the walk, for the model to say whether it runs again. Any other stage
    is prepared, unless it is for this mandate, and submitted through its own calls, each
    held at the gate. A run is inspected once, whoever collected it, and the stage's
    deliverables not yet measured are measured; a scripted one is left to its own call.

    ``own`` is the call of one stage that states its run (a continuation, a walltime): with
    no job of the stage in flight it is submitted as stated, whatever run the stage holds,
    and what it measured before is measured again over the run it leaves."""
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
            "this call again"), None, []
    stated = own is not None and flying is None
    current = current and not stated
    if run is not None and at.prior_mandate and not stated:
        return f"{name}: ran under an earlier mandate", _stop(
            "STAGE_RAN_UNDER_EARLIER_MANDATE", f"stage {name}'s run was made under an earlier "
            "revision of the mandate: the walk does not run it again by itself",
            f"stage_run stage={name} alone runs it again under this mandate; to keep its "
            "run, start the walk at the next stage"), None, []
    if current and run.state == "collected, failed":
        return f"{name}: its run failed", _stop(
            "STAGE_RUN_FAILED", f"stage {name}'s run failed and is collected: the walk does "
            "not run it again by itself",
            f"stage_inspect stage={name} for the cause; then stage_run stage={name} alone, "
            "with continue_run where it left a restart"), None, []
    job_id, submission = (run.job_id, run.submission) if current else (None, None)
    if not current:
        if at.preparation.state != "prepared" and not (stated and own.continue_run):
            prepared = prepare_stage(ctx, StagePrepareRequest(stage=name), rules=rules)
            if _stopping(prepared):
                return f"{name}: stopped at its preparation", prepared, None, []
        submitted = submit_stage(ctx, own if stated else StageRunRequest(stage=name),
                                 rules=rules)
        if _stopping(submitted):
            return f"{name}: stopped at its submission", submitted, None, []
        job_id, submission = submitted.job_id, submitted.provenance_id
    theirs = []  # what the collection left the researcher to accept, said once the stage is done
    if not current or run.state in LIVE:
        left = max(0, int(deadline - time.monotonic()))
        status = job_status_of(ctx, JobStatusRequest(job_id=job_id, wait_seconds=left))
        if not status.ok:
            if status.error and status.error.code == "RUN_WALLTIME_REACHED" and left_a_restart(
                    ctx, name):  # the partition's walltime ended it: what it did stands
                return f"{name}: stopped at its walltime", _stop(
                    "STAGE_RUN_WALLTIME_REACHED", f"stage {name}'s run was stopped at its "
                    f"walltime and left a restart: {status.error.message}",
                    f"stage_run stage={name} continue_run=true runs the steps it left, "
                    "within the walltime the partition grants; the walk then goes on from it"
                    ), None, []
            return f"{name}: its job {job_id} did not end as a run", status, None, []
        if status.state in ("QUEUED", "RUNNING", "UNKNOWN"):
            return f"{name}: job {job_id} {str(status.state).lower()}", None, job_id, []
        theirs = [f for f in status.findings if f.severity == "warn"]
    if current and run.state not in LIVE and not _inspected(ctx, name, submission):
        # collected before this walk (a job_status, the runner): what it left stands too
        collected = ctx.workspace.ledger.get(run.source_event)
        theirs = [f for f in (collected.findings if collected else []) if f.severity == "warn"]
    said = ""
    noted: list[Finding] = []
    if not _inspected(ctx, name, submission):
        inspected = inspect_run(ctx, RunInspectRequest(stage=name))
        if _stopping(inspected):
            return f"{name}: stopped at its inspection", inspected, None, []
        said = getattr(inspected, "headline", "") or ""
        noted = [f for f in inspected.findings if f.holds_claims]
    measured = []
    done = set(run.measured) if current else set()
    for label, deliverable in spec.observables.items():
        if deliverable.over != name or label in done or not deliverable.property:
            continue
        result = execute_measurement(ctx, MeasurementSpec(deliverable=label))
        if _stopping(result):
            return f"{name}: stopped measuring {label}", result, None, []
        measured.append(label)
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
        return line, stopped, None, []
    return line, None, None, noted


def run_through(ctx: ToolContext, params: StageRunRequest, spec, *, rules: Sequence = ()
                ) -> Observation:
    """The stages from ``stage`` through ``through`` walked in the protocol's order under one
    deadline, each from where it stands (``_walk_stage``). The walk returns at the first
    step that needs judgment, with that step's result; when its wait ends with a job still
    running, with the job; and, once it has waited its time out, before it starts another
    stage. Made again, it goes on from there. The steps are the stages' own calls, each held
    to the researcher's lock ``rules`` (omitted, the locks are checked at each submission):
    this call writes no file, and no event of its own unless it stops."""
    precheck(ctx, run_findings(ctx, params, rules))
    order = [s.name for s in spec.stages]
    first, last = order.index(params.stage), order.index(params.through or params.stage)
    seconds = WALK_SECONDS if params.wait_seconds is None else params.wait_seconds
    deadline = time.monotonic() + seconds
    again = ("A run that lands within minutes: make this call again. A longer one: say the "
             "job and end the turn; the same call, made later, goes on from there.")
    # one stage whose call states its run is that run, submitted as stated and waited on
    own = (params.model_copy(update={"wait_seconds": None})
           if params.through is None and params.stated() else None)
    if own is not None:
        again = "job_status with this job_id waits on it and collects it."
    lines: list[str] = []
    findings: list[Finding] = []
    for stage in spec.stages[first:last + 1]:
        if lines and seconds and time.monotonic() >= deadline:
            return Observation(
                ok=True, record=False, walked=lines, next_stage=stage.name,
                findings=findings,
                summary="\n".join([*lines, f"this call's {seconds} s are used before "
                                   f"{stage.name}: make this call again to go on"]))
        line, stopped, running, noted = _walk_stage(ctx, spec, stage, deadline, rules, own)
        lines.append(line)
        findings.extend(noted)
        if stopped is not None:
            return Observation(
                ok=False, summary="\n".join([*lines, stopped.summary]), error=stopped.error
                or ToolError(code="STAGE_WALK_STOPPED", message=line,
                             hint="read the step's findings, decide, then make this call "
                             "again to go on"),
                findings=[*findings, *stopped.findings], walked=lines, stopped_at=stage.name,
                stopped_event=stopped.provenance_id, refs=[f"stage:{stage.name}"],
                # the step that stopped is on the record as its own call: this one is the
                # look that found it, never a second run of the stage
                kind="observe")
        if running is not None:
            return Observation(
                ok=True, record=False, walked=lines, job_id=running, running=stage.name,
                findings=findings,
                summary="\n".join([*lines, f"the wait of {seconds} s ended with job {running} "
                                   f"still in flight. {again}"]))
    return Observation(ok=True, record=False, summary="\n".join(lines), walked=lines,
                       findings=findings)
