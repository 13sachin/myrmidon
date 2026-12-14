"""The protocol's stages walked in order by one stage_run call with ``through``: each stage
taken from where the study's position says it stands — prepared, submitted, waited on,
collected, inspected and its observables measured, each through the stage's own calls —
until a step needs judgment or the call's wait is used.
"""

from __future__ import annotations

import json
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

from myrmidon.analysis.inspection import RunInspectRequest, inspect_run
from myrmidon.analysis.measure import MeasurementSpec, execute_measurement
from myrmidon.core import lineage
from myrmidon.core import mandate as mandates
from myrmidon.core.artifacts import sha256_cached
from myrmidon.core.lineage import stage_files, stage_preparations
from myrmidon.core.observation import JobState, Observation, ToolError
from myrmidon.core.simulation import read_protocol
from myrmidon.core.stage_run import StageRun, StageRunError
from myrmidon.core.tool import ToolContext, precheck
from myrmidon.core.validation import Finding
from myrmidon.execution.fitting import EvaluationCall, evaluate_frozen
from myrmidon.execution.jobs import (
    WALK_SECONDS,
    JobStatusRequest,
    StageRunRequest,
    collection_recorded,
    existing_jobstore,
    job_status_of,
    left_a_restart,
    run_findings,
    scheduler_poll_s,
    spent_under_mandates,
    submit_stage,
    watch_records,
)
from myrmidon.execution.prepare import StagePrepareRequest, prepare_stage
from myrmidon.orchestration import continuation
from myrmidon.orchestration.position import LedgerView, position

#: the states of a stage's latest run that a job still owes its collection
LIVE = ("queued", "running", "unknown", "ended, not collected")
#: the fractions of the poll interval waited after the first, second and later idle passes
BACKOFF = (1 / 6, 1 / 2, 1)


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
                own: StageRunRequest | None = None, *,
                active: bool = False,
                polls: dict[str, Observation] | None = None,
                ) -> tuple[str, Observation | None, Observation | None]:
    """One stage taken from where it stands, as the study's position states it: (its line,
    the result that stops the walk, the status of the job still in flight).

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
            "this call again"), None
    stated = own is not None and flying is None
    current = current and not stated
    if run is not None and at.prior_mandate and not stated:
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
        if at.preparation.state != "prepared" and not (stated and own.continue_run):
            prepared = prepare_stage(ctx, StagePrepareRequest(stage=name), rules=rules)
            if _stopping(prepared):
                return f"{name}: stopped at its preparation", prepared, None
        submitted = submit_stage(ctx, own if stated else StageRunRequest(stage=name),
                                 rules=rules)
        if _stopping(submitted):
            return f"{name}: stopped at its submission", submitted, None
        job_id, submission = submitted.job_id, submitted.provenance_id
    theirs = []  # what the collection left the researcher to accept, said once the stage is done
    if not current or run.state in LIVE:
        left = max(0, int(deadline - time.monotonic()))
        request = JobStatusRequest(job_id=job_id, wait_seconds=left)
        if active or polls is not None:
            status = job_status_of(ctx, request, active=True)
        else:
            status = job_status_of(ctx, request)
        if polls is not None:
            polls[job_id] = status
        if not status.ok:
            if status.error and status.error.code == "RUN_WALLTIME_REACHED" and left_a_restart(
                    ctx, name):  # the partition's walltime ended it: what it did stands
                return f"{name}: stopped at its walltime", _stop(
                    "STAGE_RUN_WALLTIME_REACHED", f"stage {name}'s run was stopped at its "
                    f"walltime and left a restart: {status.error.message}",
                    f"stage_run stage={name} continue_run=true runs the steps it left, "
                    "within the walltime the partition grants; the walk then goes on from it"
                    ), None
            return f"{name}: its job {job_id} did not end as a run", status, None
        if status.state in ("QUEUED", "RUNNING", "UNKNOWN"):
            return f"{name}: job {job_id} {str(status.state).lower()}", None, status
        theirs = [f for f in status.findings if f.severity == "warn"]
    if current and run.state not in LIVE and not _inspected(ctx, name, submission):
        # collected before this walk (a job_status, the runner): what it left stands too
        collected = ctx.workspace.ledger.get(run.source_event)
        theirs = [f for f in (collected.findings if collected else []) if f.severity == "warn"]
    said = ""
    if not _inspected(ctx, name, submission):
        inspected = inspect_run(ctx, RunInspectRequest(stage=name))
        if _stopping(inspected):
            return f"{name}: stopped at its inspection", inspected, None
        said = getattr(inspected, "headline", "") or ""
    measured = []
    done = set(run.measured) if current else set()
    for label, deliverable in spec.observables.items():
        if deliverable.over != name or label in done or not deliverable.property:
            continue
        result = execute_measurement(ctx, MeasurementSpec(deliverable=label))
        if _stopping(result):
            return f"{name}: stopped measuring {label}", result, None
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
        return line, stopped, None
    return line, None, None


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
    for stage in spec.stages[first:last + 1]:
        if lines and seconds and time.monotonic() >= deadline:
            return Observation(
                ok=True, record=False, walked=lines, next_stage=stage.name,
                summary="\n".join([*lines, f"this call's {seconds} s are used before "
                                   f"{stage.name}: make this call again to go on"]))
        line, stopped, running = _walk_stage(ctx, spec, stage, deadline, rules, own,
                                             active=seconds > 0)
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
            summary = running.summary if pending_watch(running) else "\n".join([
                *lines, f"the wait of {seconds} s ended with job {running.job_id} "
                f"still in flight. {again}"])
            return Observation(
                ok=True, record=False, walked=lines, job_id=running.job_id, running=stage.name,
                summary=summary, watch=running.watch)
    return Observation(ok=True, record=False, summary="\n".join(lines), walked=lines)


@dataclass(frozen=True)
class Advance:
    status: Literal["complete", "running", "needs_operator", "needs_lead", "needs_researcher"]
    stage: str = ""
    blocker: str = ""
    job_ids: tuple[str, ...] = ()
    watch: dict | None = None
    submission: str = ""
    operator_turns: int | None = None


def _held_by(stage: str, found: Sequence[Finding]) -> Advance:
    """A stage stopped on findings, each named with its message: the researcher's."""
    return Advance("needs_researcher", stage, "; ".join(f"{f.id}: {f.message}" for f in found))


def _stale_check(ws, spec, stage) -> bool:
    """Whether an NVE check of an annealing ran from an earlier state of it: its annealing's
    latest run, a continuation say, was collected after the check's latest run was
    submitted. Such a check is run again before anyone decides on it."""
    annealing = spec.checks_annealing(stage)
    if annealing is None:
        return False
    held = {s.name: s for s in position(ws).stages}
    check, anneal = held[stage.name].present, held[annealing.name].present
    if check is None or anneal is None or anneal.state in LIVE or check.state in LIVE:
        return False
    view = LedgerView.read(ws)
    collection = view.collections.get(anneal.submission)
    return (collection is not None
            and view.order[collection.event_id] > view.order[check.submission])


def _undecided(ws, spec, stage) -> Advance | None:
    """The lead's decision a collected NVE check of an annealing waits on (``needs_lead``):
    whether the structure the annealing left goes on to the stage after the check. A
    ``decision_record`` whose subject is the check, recorded after the check's latest
    collection, answers it; a check run again asks again. None for any other stage, a check
    whose run is not collected, failed or ran from an earlier state of its annealing
    (``_stale_check``), and one decided on."""
    from myrmidon.core.evidence import study_decisions
    from myrmidon.orchestration.position import LedgerView

    annealing = spec.checks_annealing(stage)
    if annealing is None:
        return None
    at = next(s for s in position(ws).stages if s.name == stage.name)
    if (at.present is None or at.present.state in LIVE
            or at.present.state == "collected, failed" or _stale_check(ws, spec, stage)):
        return None
    view = LedgerView.read(ws)
    collection = view.collections.get(at.present.submission)
    if collection is None:
        return None
    since = view.order[collection.event_id]
    if any(decision.subject == stage.name and view.order[event] > since
           for event, decision in study_decisions(view.events, forms=False)):
        return None
    return Advance("needs_lead", stage.name, (
        f"NVE check {stage.name} of annealing {annealing.name} is collected, with no decision "
        "on it since"))


def stage_rows(ctx: ToolContext) -> dict:
    """The board's row of each stage by its name, each with its end values."""
    from myrmidon.core.studies import studies_dir
    from myrmidon.orchestration.lab import study_board

    return {row.name: row for row in study_board(ctx, studies_dir(ctx)).stages}


def check_rows(ctx: ToolContext, stage: str, rows: dict | None = None) -> list:
    """The board's rows of the annealing an NVE check checks and of the check itself, in
    that order, each with its end values: what a decision at the check rests on. [] for a
    stage that checks no annealing. ``rows``: the board's rows where the caller has read
    them (``stage_rows``)."""
    spec = read_protocol(ctx.workspace)
    annealing = spec.checks_annealing(stage) if spec is not None else None
    if annealing is None:
        return []
    rows = rows if rows is not None else stage_rows(ctx)
    return [rows[annealing.name], rows[stage]]


def decided_checks(ctx: ToolContext, stage: str, rows: dict | None = None) -> list[dict]:
    """What the study decided at its other NVE checks of an annealing, oldest first: for
    each check but ``stage`` whose collected run a decision stands on (the latest whose
    subject is that check, recorded after its latest collection), the ``check`` and its
    ``annealing``, the decision's ``event``, ``choice``, ``by`` and ``basis`` sentence,
    and the board's ``rows`` of that annealing and check with their end values. A decision
    a later one on the same check replaced, one made before the check ran again and one on
    any other subject are not listed. ``rows``: the board's rows where the caller has read
    them (``stage_rows``)."""
    from myrmidon.core.evidence import study_decisions

    ws = ctx.workspace
    spec, view = read_protocol(ws), LedgerView.read(ws)
    present = {s.name: s.present for s in position(ws, view).stages}
    decisions = study_decisions(view.events, forms=False)
    found = []
    for other in spec.stages if spec is not None else []:
        annealing, run = spec.checks_annealing(other), present.get(other.name)
        collection = view.collections.get(run.submission) if run is not None else None
        if annealing is None or other.name == stage or collection is None:
            continue
        since = view.order[collection.event_id]
        standing = [(event, d) for event, d in decisions
                    if d.subject == other.name and view.order[event] > since]
        if standing:
            found.append((annealing.name, other.name, *standing[-1]))
    if not found:
        return []
    rows = rows if rows is not None else stage_rows(ctx)
    return [{"check": check, "annealing": annealing, "event": event, "choice": d.choice,
             "by": d.by, "basis": d.basis.says, "rows": [rows[annealing], rows[check]]}
            for annealing, check, event, d in sorted(found, key=lambda f: view.order[f[2]])]


def live_jobs(ws) -> tuple[str, ...]:
    """The study's jobs not yet ended, of any kind: a stage's run, a script, a build."""
    store = existing_jobstore(ws)
    return tuple(j.job_id for j in store.list(pending_only=True)) if store else ()


def collection_blocker(status: Observation) -> str:
    """Surface missing terminal evidence while leaving the job open for collection."""
    if not status.collection_pending:
        return ""
    error = status.error
    reason = f"{status.job_id} ({error.code}) {error.message}" if error else status.summary
    hint = error.hint if error and error.hint else (
        f"Retry job_status job_id={status.job_id} when the evidence is available.")
    return f"{reason} {hint}"


def _blocks(ws, spec, baseline):
    """Contiguous siblings with a common approved grouping and private output paths."""
    explicit = spec.parallel_groups()
    if explicit != (baseline.get("design") or {}).get("parallel_groups", {}):
        raise ValueError("parallel group membership differs from the approved protocol")
    names = [s.name for s in spec.stages]
    candidates = list(explicit.values())
    approved = baseline.get("matched_starts", [])
    for comparison in spec.comparisons.values():
        for start in comparison.matched_starts:
            if start.stages in approved:
                candidates.append(list(start.stages.values()))
    blocks = {}
    for members in candidates:
        indices = sorted(names.index(n) for n in members)
        if len(indices) < 2 or indices != list(range(indices[0], indices[-1] + 1)):
            continue
        stages = spec.stages[indices[0]:indices[-1] + 1]
        parents = {p.name if (p := spec.starts_from(s)) else "" for s in stages}
        if (parents | {s.parameters_from for s in stages}).intersection(members):
            if members in explicit.values():
                raise ValueError("parallel group contains an internal stage dependency")
            continue
        if len(parents) != 1 or any(sum(s.name in group for group in candidates) != 1
                                     for s in stages):
            continue
        paths = [ws.stage(s.name) for s in stages]
        if any(path.is_symlink() or any(child.is_symlink() for child in path.rglob("*"))
               for path in paths):
            continue
        if any(not ws.resolve(value).resolve().is_relative_to(path.resolve())
               for stage, path in zip(stages, paths, strict=True)
               for value in stage_files(ws, stage.name).values()):
            continue
        if len({path.resolve() for path in paths}) == len(stages):
            blocks[indices[0]] = stages
    at = 0
    while at < len(names):
        block = blocks.get(at, spec.stages[at:at + 1])
        yield block
        at += len(block)


def _recover_stage(ctx, stage, run, state, held):
    ws = ctx.workspace
    store = existing_jobstore(ws)
    job = store.get(run.job_id)
    root = state.chain.get(run.submission, run.submission)
    if changed := continuation.changed_receipts(job):
        return Advance("needs_researcher", stage.name,
                       "submitted inputs changed: " + ", ".join(changed))
    retry = continuation.transient_failure(job)
    continuing = job.state == JobState.TIMEOUT
    collection = ws.ledger.get(run.source_event)
    authority = (state.fixes < held.recovery.model_fixes + state.granted)
    diagnosis = "needs_operator" if authority else "needs_researcher"

    def diagnose(message):
        return Advance(diagnosis, stage.name, message, submission=run.submission)

    reason = run.error.message if run.error else f"{stage.name} ended {job.state.value}"
    if collection and any(f.id == "RECEIPT_INPUT_CHANGED" for f in collection.findings):
        return Advance("needs_researcher", stage.name, reason)
    if job.state is JobState.CANCELLED:
        reserved = state.operator_reservations.get(run.submission)
        if reserved is not None:
            turns = reserved.get("turns", 0)
            if turns >= continuation.OPERATOR_TURN_LIMIT:  # the approved spend on one recovery
                return Advance("needs_researcher", stage.name, (
                    f"The operator used {turns} of the {continuation.OPERATOR_TURN_LIMIT} turns "
                    f"one recovery may take on submission {run.submission} of stage "
                    f"{stage.name} (job {job.job_id}, {job.state.value}: {reason}). Its files "
                    f"are kept; stage_inspect stage={stage.name} reads them. The next step is "
                    "the researcher's: run the stage again, or grant another recovery."),
                    submission=run.submission)
            if blocker := operator_blocker(ctx, held.digest, stage.name, run.submission,
                                           preparing=True):
                return Advance("needs_researcher", stage.name, blocker)
            return Advance("needs_operator", stage.name, reason, submission=run.submission,
                           operator_turns=turns)
        cancellation = store.cancellation(job.job_id)
        if (run.source_event in state.handled or _dependency_cancelled(job, {}, cancellation)
                or not _watch_stop(ws, held, job, run.submission, cancellation)):
            return Advance("needs_researcher", stage.name, reason)
        if blocker := _watch_recovery_blocker(ctx, held, state, run.submission):
            return Advance("needs_researcher", stage.name, blocker)
        return diagnose(reason)
    if _dependency_cancelled(job, {}, None):
        return Advance("needs_researcher", stage.name, reason)
    resume: dict = {}
    if continuing:
        tracks = StageRun.all(ws, stage.name, include_failed=True)
        restarts = [(segment, found) for segment in (tracks[-1].segments if tracks else ())
                    if (found := segment.file("checkpoint") or segment.file("restart"))]
        if not restarts:
            return diagnose("walltime reached and no run of this stage recorded a restart")
        track = tracks[-1]
        segment, checkpoint = restarts[-1]
        if segment.collection != run.source_event:
            # This attempt recorded no restart of its own: continue from the latest recorded
            # one, and say so on the continuation.
            resume = {"inputs": {checkpoint.role: checkpoint.path}, "restart_segment": {
                "collection": segment.collection, "path": checkpoint.path,
                "attempt_collection": run.source_event}}
        try:
            track.verified(checkpoint)
        except StageRunError as exc:
            return Advance("needs_researcher", stage.name, str(exc))
        obs = inspect_run(ctx, RunInspectRequest(stage=stage.name, detail="full"))
        facts = obs.model_extra or {}
        steps = facts.get("stage_md_steps", facts.get("md_steps_completed"))
        end = facts.get("md_time_ps")
        previous = state.progress.get(stage.name, {})
        if previous.get("job") != job.job_id:
            if steps is not None:
                advanced = steps > previous.get("steps", 0)
            elif end is not None:
                advanced = end > previous.get("end", 0)
            elif not previous.get("checkpoint"):
                return diagnose("restart progress cannot be verified")
            else:
                advanced = checkpoint.sha256 != previous.get("checkpoint")
            stalls = 0 if advanced else previous.get("stalls", 0) + 1
            previous = {"job": job.job_id, "stalls": stalls,
                        "steps": steps or 0, "end": end or 0, "checkpoint": checkpoint.sha256}
            state.progress[stage.name] = previous
            state.save()
        if previous["stalls"] >= 2 or (stage.steps and steps is not None and steps >= stage.steps):
            return diagnose("walltime segments have no verified steps left")
        if stage.duration_ps and end is not None and end >= stage.duration_ps:
            return diagnose("requested sampling time already reached")
    elif not retry or state.reruns.get(root, 0) >= held.recovery.reruns:
        return diagnose(reason)
    prior = ws.ledger.get(run.submission)
    if prior is None:
        return Advance("needs_researcher", stage.name, "submission is missing from the ledger")
    params = StageRunRequest.model_validate(prior.params) if retry else StageRunRequest(
        stage=stage.name, continue_run=True, walltime_min=job.spec.resources.walltime_min,
        inputs=resume.get("inputs", {}))
    again = submit_stage(ctx, params, rules=held.locks, recovery={
        "root": root, "collection": run.source_event, "kind": "rerun" if retry else "continuation",
        **({"restart_segment": resume["restart_segment"]} if resume else {})})
    if not again.ok:
        if again.error and again.error.code == "MANDATE_CEILING" and live_jobs(ws):
            return Advance("running")
        return Advance("needs_researcher", stage.name, again.summary)
    state.reconcile_bookings(ws)
    state.save()
    return Advance("running", job_ids=(again.job_id,))


def _sealed_evaluation(ctx, spec):
    """Finish the selected, frozen revision before running its validation arms."""
    from myrmidon.core.artifacts import sha256_file
    from myrmidon.core.fitting import FrozenEvaluationSummary, digest

    if spec.force_matching is None:
        return None
    ws = ctx.workspace
    events = [ev for ev in ws.ledger.events() if isinstance(ev.result, FrozenEvaluationSummary)]
    identities = {(ev.result.dataset, ev.result.selected_fit, ev.result.bundle_manifest_sha256)
                  for ev in events}
    if len(identities) != 1:
        return Advance("needs_researcher", blocker="the approved design needs one frozen candidate")
    event = events[-1]
    result = event.result
    if result.design_digest and result.design_digest != digest(
            spec.force_matching.model_dump(mode="json")):
        return Advance("needs_researcher", blocker="the frozen candidate belongs to another design")
    bundle = ws.resolve(result.bundle)
    if any(not (bundle / path).is_file() or sha256_file(bundle / path) != checksum
           for path, checksum in result.bundle_files.items()):
        return Advance("needs_researcher", blocker="the frozen bundle has changed")
    if result.final and event.ok:
        return None
    if result.final_sha256:
        store = existing_jobstore(ws)
        job = next((j for j in store.list() if j.meta.get("event_id") == event.event_id), None
                   ) if store else None
        if not job or not event.ok or collection_recorded(ws, job):
            return Advance("needs_researcher", blocker="the sealed evaluation has no scored result")
        observed = job_status_of(ctx, JobStatusRequest(job_id=job.job_id))
    else:
        observed = evaluate_frozen(ctx, EvaluationCall(dataset=result.dataset,
                                                       selected_fit=result.selected_fit))
    if not observed.ok:
        return Advance("needs_researcher", blocker=observed.summary)
    return None if getattr(observed.result, "final", None) else Advance("running")


def _followup(ctx, spec, state, baseline):
    from myrmidon.core.evidence import study_decisions
    from myrmidon.orchestration.report import execution_digest

    chosen = [(cid, start) for cid, comparison in spec.comparisons.items()
              for start in comparison.matched_starts if start.followup
              and start.stages not in baseline.get("matched_starts", [])]
    if not chosen:
        return ""
    if len(chosen) > 1:
        return "only one additional matched start can run"
    cid, start = chosen[0]
    identity = {"comparison": cid, "start": start.model_dump(mode="json")}
    # the follow-up this mandate reserved, under the key the study's state was written with
    previous = next((held for key, held in state.progress.items()
                     if key.endswith(".followup")), None)
    if previous and previous["identity"] != identity:
        return "another follow-up was already reserved"
    approved = baseline.get("design") or {}
    comparison = approved.get("comparison") or {}
    allowed = {f["id"]: f["trigger"] for f in comparison.get("allowed_followups", [])}
    if cid != (approved.get("design") or {}).get("comparison") or start.followup not in allowed:
        return "the requested follow-up has no approved trigger"
    record = execution_digest(ctx, compact=False)
    evidence = record.get("claim_evidence", {}).get(cid, {})
    trigger = allowed[start.followup]
    arms = [a for a in evidence.get("arms", []) if a["value"] is not None and a["event"]]
    basis = [a["event"] for a in arms]
    # Trigger descriptions are scientific judgments. Require the recorded decision
    # to identify the approved trigger and cite both measured arms of a completed pair.
    pairs = [{a["event"] for a in arms if a["start"] == row["start"]
              and a["arm"] in evidence["contrast_arms"]} for row in evidence["per_start"]]
    confirmed = False
    for _, decision in study_decisions(ctx.workspace.ledger.events(), forms=False):
        if decision.subject != start.followup or decision.choice != trigger:
            continue
        cited = {r.ref for r in decision.basis.references if r.kind == "event"}
        if any(pair and pair <= cited for pair in pairs):
            confirmed = True
            break
    if not confirmed:
        return "the follow-up needs a decision citing both measured arms for its approved trigger"
    from myrmidon.execution.accounting import estimate_core_h

    # Include newly declared prerequisites; size each remaining booking with the
    # same prepared files, layout and walltime that its submission gate will use.
    members = set(start.stages.values()) | {s.name for s in spec.stages
                                           if s.name not in baseline["stages"]}
    cost = 0.0
    for at in position(ctx.workspace).stages:
        if at.name not in members or at.present and not at.prior_mandate:
            continue
        if at.preparation.state not in ("prepared", "awaiting run input"):
            prepared = prepare_stage(ctx, StagePrepareRequest(stage=at.name),
                                     rules=mandates.holding(ctx.workspace).locks)
            if _stopping(prepared):
                return prepared.summary
        sized = StageRunRequest(stage=at.name).sized(ctx)
        if sized.walltime_min is None:
            return f"the approved follow-up has no booking price for {at.name}"
        cost += estimate_core_h(sized.resources(), ctx.config.compute)
    left = record["core_h_ceiling"] - record["core_h_used"] - record["core_h_in_flight"]
    if cost > left + 1e-9:
        return "the approved follow-up has no remaining budget"
    if not previous:
        state.progress["workflow.followup"] = {"identity": identity, "trigger": trigger,
                                               "events": basis}
        state.save()
    return ""


def _watch_stop(ws, held, job, submission, cancellation_request):
    """The confirmed cancellation issued under this attempt's watch term."""
    grant = mandates.watch_terms(held)
    if (job.state is not JobState.CANCELLED or job.meta.get("mandate") != held.digest
            or grant is None or grant.cancel_no_step_share is None or cancellation_request is None
            or cancellation_request.actor != "watch" or not cancellation_request.result
            or cancellation_request.result.disposition != "accepted"
            or cancellation_request.approved_term != "cancel_no_step_share"):
        return None
    for event in watch_records(ws, job_id=job.job_id):
        if (event["event_id"] == cancellation_request.observation_ref
                and (event.get("cancellation") or {}).get("confirmed")
                and event["digest"] == held.digest and event["action"] == "cancel"
                and event["incident"].get("submission") == submission
                and cancellation_request.approved_term in event["terms"]):
            return event["event_id"]
    return None


def _watch_recovery_blocker(ctx, held, state, submission):
    root = state.chain.get(submission, submission)
    if state.reruns.get(root, 0) >= held.recovery.reruns:
        return "the assigned mandate has no retry allowance for this attempt"
    ws = ctx.workspace
    spent = spent_under_mandates(ws, mandates.approved_digests(ws), None, ctx.config.compute)
    if spent.used + spent.in_flight >= held.ceiling_core_h:
        return "the assigned mandate has no remaining compute allowance"
    return ""


def _recovery_prepared(view, submission) -> bool:
    """Whether the operator has prepared the stage again for this submission's replacement."""
    ref = f"{lineage.RECOVERY_SUBMISSION}{submission}"
    return any(ev.ok and ref in ev.knowledge_refs
               for ev in view.events)


def operator_blocker(ctx, mandate_digest, stage, submission, *, preparing=False,
                     walltime_min=None):
    """Recheck a reserved diagnostic under the tick lock immediately before its action."""
    ws = ctx.workspace
    held = mandates.holding(ws)
    if not held or held.digest != mandate_digest or continuation._past_deadline(ws, held):
        return "the assigned mandate, pinned inputs or deadline changed"
    inbox = continuation.Inbox(ws.root)
    state = continuation.State(ws.state_dir / continuation.RECOVERY_FILE, held.digest)
    continuation._read_answers(inbox, state)
    if state.stopped or any(q.entry_id in state.parked for q in inbox.open_questions()):
        return "the researcher has stopped or parked the study"
    at = next((s for s in position(ws).stages if s.name == stage), None)
    if (not at or not at.present or at.present.state != "collected, failed"
            or at.prior_mandate or at.present.submission != submission):
        return "the assigned stopped submission changed"
    reserved = state.operator_reservations.get(submission)
    if (not reserved or reserved.get("collection") != at.present.source_event
            or at.present.source_event not in state.handled
            or not 0 < state.fixes <= held.recovery.model_fixes + state.granted):
        return "the assigned operator wake has no active reservation"
    store = existing_jobstore(ws)
    job = store.get(at.present.job_id) if store else None
    if job is None or not job.state.terminal or job.meta.get("rejected"):
        return "the assigned attempt has no confirmed terminal job record"
    receipts = reserved.get("receipts")
    if receipts != job.meta.get("input_hashes", {}):
        return "the assigned submission's input receipt changed"
    if changed := continuation.changed_receipts(job):
        return "submitted input bytes changed: " + ", ".join(changed)
    collection = ws.ledger.get(at.present.source_event)
    if (not collection or collection.ok
            or any(f.id == "RECEIPT_INPUT_CHANGED" for f in collection.findings)):
        return "the assigned collection has no verified input receipt"
    cancellation = store.cancellation(job.job_id)
    records = store.list()
    dependencies = {record.job_id: record for record in records} if job.meta.get("after") else {}
    if _dependency_cancelled(job, dependencies, cancellation):
        return "the stopped dependency needs researcher authorization"
    if not preparing and job.state is not JobState.CANCELLED:
        return ""
    event = _watch_stop(ws, held, job, submission, cancellation)
    if not event or reserved.get("watch") != event:
        return "watch recovery requires a confirmed stop under the assigned watch grant"
    if not receipts:
        return "the assigned submission has no recorded input hashes"
    if walltime_min is not None:
        return "use stage_run with only the assigned stage for the watch replacement"
    if any(record.meta.get("recovery_parent") == submission
           and record.meta.get("mandate") == held.digest for record in records):
        return "a replacement is already reserved for this submission; inspect its job status"
    state.reconcile_bookings(ws)
    if blocker := _watch_recovery_blocker(ctx, held, state, submission):
        return blocker
    return ""


def _incident_path(ws, path, *, directory=False):
    """Keep the recorded path even if it is missing, without following a study fallback."""
    location = ws.root / path
    available = location.is_dir() if directory else location.is_file()
    return {"path": path, "status": "available" if available else "missing"}


def _incident_files(ws, refs):
    return [{**ref.model_dump(mode="json"), **_incident_path(ws, ref.path)} for ref in refs]


def _incident_attempt(ws, view, jobs, run):
    submission = view.by_id[run.submission]
    collection = view.collections.get(run.submission)
    job = jobs.get(run.job_id)
    return {
        "stage": run.stage, "state": run.state, "job_id": run.job_id,
        "submission": run.submission, "collection": collection.event_id if collection else None,
        "directory": (_incident_path(ws, ws.relpath(job.spec.cwd), directory=True)
                      if job else {"path": None, "status": "not recorded"}),
        "inputs": _incident_files(ws, submission.inputs),
        "submission_outputs": _incident_files(ws, submission.outputs),
        "outputs": _incident_files(ws, collection.outputs) if collection else [],
    }


def _incident_preparation(ws, view, submission, stage, receipt_inputs):
    """Follow the submitted file identities backward through the recorded writers."""
    needed = {(a.path, a.sha256) for a in [*submission.inputs, *submission.outputs]}
    needed.update(receipt_inputs.items())
    prepared = {e.event_id for e in stage_preparations(ws, stage, events=view.calls)}
    events = []
    upstream = set()
    collected = {e.event_id: sub for sub, e in view.collections.items()}
    for event in reversed(view.calls):
        if not event.ok or view.order[event.event_id] >= view.order[submission.event_id]:
            continue
        matching = needed.intersection((a.path, a.sha256) for a in event.outputs)
        if not matching:
            continue
        needed.difference_update(matching)
        needed.update((a.path, a.sha256) for a in event.inputs)
        if event.event_id in collected:
            upstream.add(collected[event.event_id])
        if event.event_id in prepared:
            row = {
                "event_id": event.event_id, "tool": event.tool, "params": event.params,
                "result": event.result.model_dump(mode="json") if event.result else None,
                "inputs": _incident_files(ws, event.inputs),
                "outputs": _incident_files(ws, event.outputs),
                "findings": [f.model_dump(mode="json") for f in event.findings],
            }
            records = {}
            for ref in event.outputs:
                if ref.role != "provenance":
                    continue
                path = ws.root / ref.path
                try:
                    if path.resolve().is_relative_to(ws.root) and sha256_cached(path) == ref.sha256:
                        data = json.loads(path.read_text())
                        if isinstance(data, dict) and "periodic" in data:
                            records[ref.path] = data["periodic"]
                except (OSError, ValueError):
                    continue  # the artifact remains linked with its recorded identity
            if records:
                row["periodic"] = records
            events.append(row)
    return list(reversed(events)), upstream


def _incident_terminal(ws, job, collection, watch, requests, jobs):
    """Describe the scheduler outcome and read facts from the verified collected log."""
    from myrmidon.analysis.live import LogWindow, SourceUnavailable
    from myrmidon.engines.facts import engine_log
    from myrmidon.engines.registry import adapter_of_file, live_history

    log = engine_log(job)
    path = ws.relpath(log)
    ref = next((a for a in collection.outputs if a.path == path), None)
    evidence = {"path": path, "status": "not collected"}
    facts = {}
    if ref is not None and log.resolve().is_relative_to(ws.root):
        evidence = _incident_files(ws, [ref])[0]
        if evidence["status"] == "available":
            try:
                if sha256_cached(log) != ref.sha256:
                    evidence["status"] = "changed"
                elif (engine := adapter_of_file(log)) is not None and engine.run_facts:
                    origin = job.meta.get("progress_origin") or {}
                    pinned = (LogWindow.pin(log, origin)
                              if origin.get("source") == log.name else None)
                    start = pinned.header_start if pinned is not None else 0
                    if pinned is not None and pinned.size != ref.size_bytes:
                        raise SourceUnavailable("the collected log has a different size")
                    with log.open("rb") as stream:
                        stream.seek(start)
                        content = stream.read(ref.size_bytes - start).decode(errors="replace")
                    if pinned is not None and not pinned.unchanged():
                        raise SourceUnavailable("the collected log changed while it was read")
                    facts = engine.run_facts(content).value
                    if pinned is not None and engine.live_histories:
                        history = live_history(job, log_text=pinned.data.decode(errors="replace"),
                                               header=pinned.header.decode(errors="replace"),
                                               offset=pinned.start)
                        for key in ("inner", "last_inner"):
                            if block := history.get(key):
                                facts[key] = {**block, "iterations": block["iterations"][-5:]}
                else:
                    evidence["status"] = "no engine reader"
            except SourceUnavailable as exc:
                evidence.update(status="unverified attempt boundary", reason=str(exc))
            except OSError:
                evidence["status"] = "unreadable"

    request = requests[-1] if requests else None
    trigger = {"cause": "run_failure", "reason": collection.error.message
               if collection.error else job.state.value}
    if job.state is JobState.TIMEOUT:
        trigger["cause"] = "walltime_limit"
    elif _dependency_cancelled(job, jobs, request):
        dependencies = job.meta["after"]
        trigger = {"cause": "dependency_cancelled", "dependencies": dependencies,
                   "failed_dependencies": [dep for dep in dependencies if dep in jobs
                                           and jobs[dep].state.terminal
                                           and jobs[dep].state is not JobState.COMPLETED]}
    elif job.state is JobState.CANCELLED:
        trigger["cause"] = "scheduler_cancelled"
        matching = next((r for r in reversed(watch)
                         if (r.get("cancellation") or {}).get("confirmed")), None)
        if matching:
            trigger = {"cause": "watch_cancelled", "event_id": matching["event_id"],
                       "terms": matching["terms"], "summary": matching["summary"],
                       "reason": request.reason if request else None}
        elif request and request.result and request.result.disposition == "accepted":
            trigger = {"cause": "user_cancelled", "reason": request.reason}
    billed = job.meta.get("core_h_billed")
    estimated = job.meta.get("core_h_estimate")
    return trigger, {
        "state": job.state.value, "exit_code": job.exit_code, "finished_at": job.finished_at,
        "backend": job.backend, "backend_detail": job.meta.get("backend_detail"),
        "exit_signal": job.meta.get("exit_signal"),
        "error": collection.error.model_dump(mode="json") if collection.error else None,
        "log": evidence, "facts": facts,
        "charge": {"billed_core_h": billed, "estimated_core_h": estimated},
        "cancellations": [r.model_dump(mode="json") for r in requests],
    }


def _dependency_cancelled(job, jobs, request):
    from myrmidon.execution.local import DEP_FAILED_EXIT

    return bool(job.meta.get("after")) and (
        (job.backend == "local" and job.exit_code == DEP_FAILED_EXIT)
        or "DependencyNeverSatisfied" in (job.meta.get("backend_detail") or "")
        or (job.backend == "simulated" and job.state is JobState.CANCELLED and not request
            and any(dep in jobs and jobs[dep].state.terminal
                    and jobs[dep].state is not JobState.COMPLETED for dep in job.meta["after"]))
    )


def reserve_operator(ctx, outcome, mandate_digest):
    """Reserve a diagnostic or resume a stopped watch attempt on its remaining turns."""
    ws = ctx.workspace
    lock = continuation._lock(ws.state_dir / continuation.LOCK_FILENAME, wait=True)
    if lock is None:
        return None
    try:
        held = mandates.holding(ws)
        if held is None or held.digest != mandate_digest or continuation._past_deadline(ws, held):
            return None
        state = continuation.State(ws.state_dir / continuation.RECOVERY_FILE, held.digest)
        inbox = continuation.Inbox(ws.root)
        continuation._read_answers(inbox, state)
        parked = any(q.entry_id in state.parked for q in inbox.open_questions())
        view = LedgerView.read(ws)
        stages = position(ws, view).stages
        at = next((s for s in stages if s.name == outcome.stage), None)
        if (state.stopped or parked or not at or not at.present
                or at.present.state != "collected, failed" or at.prior_mandate
                or (outcome.submission and at.present.submission != outcome.submission)):
            return None
        run = at.present
        reserved = state.operator_reservations.get(run.submission)
        if reserved is not None:
            turns = reserved.get("turns", 0)
            if (outcome.submission != run.submission or outcome.operator_turns != turns
                    or turns >= continuation.OPERATOR_TURN_LIMIT
                    or operator_blocker(ctx, mandate_digest, at.name, run.submission,
                                        preparing=True)):
                return None
        elif (outcome.operator_turns is not None or run.source_event in state.handled
              or state.fixes >= held.recovery.model_fixes + state.granted):
            return None
        store = existing_jobstore(ws)
        jobs = {job.job_id: job for job in store.list()} if store else {}
        job = jobs.get(run.job_id)
        collection = view.by_id.get(run.source_event)
        if (job is None or not job.state.terminal or job.meta.get("rejected")
                or collection is None or collection.ok
                or any(f.id == "RECEIPT_INPUT_CHANGED" for f in collection.findings)
                or continuation.changed_receipts(job)):
            return None
        cancellation = store.cancellation(job.job_id)
        if _dependency_cancelled(job, jobs, cancellation):
            return None
        watch_stop = _watch_stop(ws, held, job, run.submission, cancellation)
        if watch_stop:
            state.reconcile_bookings(ws)
            if (not job.meta.get("input_hashes")
                    or _watch_recovery_blocker(ctx, held, state, run.submission)):
                return None
        elif job.state is JobState.CANCELLED:
            return None
        submission = view.by_id[run.submission]
        receipt_inputs = {ws.relpath(Path(path)): digest
                          for path, digest in job.meta.get("input_hashes", {}).items()}
        watch = watch_records(ws, job_id=job.job_id)
        trigger, terminal = _incident_terminal(ws, job, collection, watch,
                                               store.cancellations(job.job_id), jobs)
        preparation, upstream = _incident_preparation(ws, view, submission, at.name,
                                                       receipt_inputs)
        earlier_stages = []
        for earlier in stages[:stages.index(at)]:
            previous = [r for r in earlier.runs
                        if view.order[r.submission] < view.order[run.submission]]
            relevant = [r for r in previous if r.submission in upstream] or previous[-1:]
            earlier_stages.append({"stage": earlier.name,
                                   "attempts": [_incident_attempt(ws, view, jobs, r)
                                                for r in relevant]})
        spent = spent_under_mandates(ws, mandates.approved_digests(ws), None, ctx.config.compute)
        remaining = round(held.ceiling_core_h - spent.used - spent.in_flight, 3)
        root = state.chain.get(run.submission, run.submission)
        if reserved is None:
            state.fixes += 1
            state.handled.append(run.source_event)
            reserved = state.operator_reservations[run.submission] = {
                "collection": run.source_event, "watch": watch_stop,
                "receipts": job.meta.get("input_hashes", {}),
            }
        state.save()
        return {
            "stage": outcome.stage, "submission": run.submission, "collection": run.source_event,
            "job_id": job.job_id, "blocker": outcome.blocker, "trigger": trigger,
            "terminal": terminal, "watch_records": watch,
            "log_tail": (collection.log_tail or "")[-4000:],
            "findings": [f.model_dump(mode="json") for f in collection.findings],
            "attempt": {**_incident_attempt(ws, view, jobs, run), "params": submission.params,
                        "command": submission.command,
                        "resources": job.spec.resources.model_dump(mode="json"),
                        "receipt_inputs": [{**_incident_path(ws, path), "sha256": digest}
                                           for path, digest in sorted(receipt_inputs.items())]},
            "preparation": preparation, "earlier_stages": earlier_stages,
            "same_stage_siblings": [_incident_attempt(ws, view, jobs, r) for r in at.runs
                                    if r.submission != run.submission],
            "core_h_remaining": remaining,
            "budget": {"ceiling_core_h": held.ceiling_core_h, "used_core_h": spent.used,
                       "reserved_core_h": spent.in_flight, "remaining_core_h": remaining},
            "recovery": {"operator_wakes_remaining": held.recovery.model_fixes + state.granted
                         - state.fixes, "reruns_remaining": max(0, held.recovery.reruns
                         - state.reruns.get(root, 0)), "deadline_h": held.recovery.deadline_h,
                         "requires_authorized_preparation": bool(watch_stop),
                         "prepared": _recovery_prepared(view, run.submission),
                         "operator_turns_used": reserved.get("turns", 0)},
        }
    finally:
        lock.close()


def _advance_once(ctx, mandate_digest, polls):
    ws = ctx.workspace
    held = mandates.holding(ws)
    if held is None:
        return Advance("needs_researcher", blocker=mandates.why_not_holding(ws))
    if mandate_digest and held.digest != mandate_digest:
        return Advance("needs_researcher", blocker="execution began under another mandate")
    spec = read_protocol(ws)
    if spec is None:
        return Advance("needs_researcher", blocker="approved study has no protocol")
    from myrmidon.orchestration.protocol import workflow_design_blocker
    baseline = mandates.approved_protocol(ws, held)
    if changed := workflow_design_blocker(spec, baseline):
        return Advance("needs_researcher", blocker=changed)
    state = continuation.State(ws.state_dir / continuation.RECOVERY_FILE, held.digest)
    inbox = continuation.Inbox(ws.root)
    continuation._read_answers(inbox, state)
    state.reconcile_bookings(ws)
    state.save()
    waiting = [q.question for q in inbox.open_questions() if q.entry_id in state.parked]
    if waiting or state.stopped or continuation._past_deadline(ws, held):
        for job_id in live_jobs(ws):
            job_status_of(ctx, JobStatusRequest(job_id=job_id))
        reason = ("; ".join(waiting) or ("the researcher stopped this study" if state.stopped
                  else "the mandate deadline expired"))
        reason += "; the study has no recorded authorization for partial synthesis"
        return Advance("needs_researcher", blocker=reason)
    try:
        blocks = list(_blocks(ws, spec, mandates.approved_protocol(ws, held)))
    except ValueError as exc:
        return Advance("needs_researcher", blocker=str(exc))
    # Jobs outside the stage walk still hold part of its ceiling. Reconcile them
    # before pricing a new stage, including attempts interrupted before ledger append.
    store = existing_jobstore(ws)
    tracked = {r.job_id for s in position(ws).stages for r in s.runs if r.job_id}
    for record in store.list() if store else ():
        if (record.job_id in tracked or record.meta.get("rejected")
                or collection_recorded(ws, record)):
            continue
        observed = job_status_of(ctx, JobStatusRequest(job_id=record.job_id))
        if missing := collection_blocker(observed):
            return Advance("needs_researcher", blocker=missing)
        if not record.handle and not store.get(record.job_id).handle:
            return Advance("needs_researcher", blocker=observed.summary)
        if (record.label or "").startswith("stage:") and not ws.ledger.get(
                record.meta.get("event_id", "")):
            return Advance("needs_researcher", blocker=f"{record.job_id} has no submission event")
    outstanding = _sealed_evaluation(ctx, spec)
    if outstanding:
        return outstanding
    followup = _followup(ctx, spec, state, mandates.approved_protocol(ws, held))
    if followup:
        return Advance("needs_researcher", blocker=followup)
    # a stage of a branch of the workflow's design (``Workflow.terminal``) that failed past
    # its recovery, with no model fix left to spend on it, is that stage's terminal status,
    # kept and recorded: the walk goes on with every other branch, and the stages of its
    # own after it are left unrun (``missing``)
    from myrmidon.core.study_spec import workflow

    owner = workflow(spec.workflow.kind) if spec.workflow is not None else None
    ended = {name for name, held_at in state.progress.items() if held_at.get("ended")}

    def branch_stages() -> dict[str, str]:
        """Each stage of a branch of the design, as it stands with the stages ended."""
        if owner is None or owner.terminal is None:
            return {}
        branches = owner.terminal(spec.workflow.design, dict.fromkeys(ended, "failed"))
        return {name: status for branch in branches.values()
                for name, status in branch["stages"].items()}

    def recovered(stage, run) -> Advance | None:
        result = _recover_stage(ctx, stage, run, state, held)
        if result.status == "needs_researcher" and stage.name in branch_stages():
            state.progress.setdefault(stage.name, {})["ended"] = run.submission
            state.save()
            ended.add(stage.name)
            return None
        return result

    for block in blocks:
        blocker = None
        deferred = False
        for stage in block:
            at = next(s for s in position(ws).stages if s.name == stage.name)
            if blocker and not (at.present and at.present.state in LIVE):
                continue
            if branch_stages().get(stage.name) == "missing":
                continue
            if at.present and at.present.state == "collected, failed" and not at.prior_mandate:
                result = recovered(stage, at.present)
                if result is not None and result.status != "running":
                    blocker = result
                elif result is not None:
                    deferred = True
                continue
            if at.present and at.present.state not in LIVE and not at.prior_mandate:
                from myrmidon.orchestration.report import open_findings

                pending = [f for _, f in open_findings(LedgerView.read(ws), spec, stage.name)
                           if f.severity in ("warn", "block")]
                if pending:
                    blocker = _held_by(stage.name, pending)
                    continue
            # a check its annealing moved past is run again from where the annealing ended
            again = StageRunRequest(stage=stage.name) if _stale_check(ws, spec, stage) else None
            _, stopped, _ = _walk_stage(ctx, spec, stage, time.monotonic(), held.locks,
                                        own=again, polls=polls)
            if stopped:
                if blocker:
                    continue  # only collect a sibling already in flight after a blocker
                if missing := collection_blocker(stopped):
                    blocker = Advance("needs_researcher", stage.name, missing)
                    continue
                if stopped.error and stopped.error.code == "MANDATE_CEILING" and live_jobs(ws):
                    deferred = True
                    continue
                at = next(s for s in position(ws).stages if s.name == stage.name)
                if at.present and at.present.state == "collected, failed" and not at.prior_mandate:
                    result = recovered(stage, at.present)
                    if result is not None and result.status != "running":
                        blocker = result
                    elif result is not None:
                        deferred = True
                else:
                    found = [f for f in stopped.findings if f.severity in ("warn", "block")]
                    blocker = (_held_by(stage.name, found) if stopped.ok and found else
                               Advance("needs_researcher", stage.name, stopped.summary))
            elif not blocker:
                blocker = _undecided(ws, spec, stage)
        if blocker:
            return blocker
        names = {m.name for m in block}
        if deferred or any(s.present and s.present.state in LIVE for s in position(ws).stages
               if s.name in names):
            return Advance("running")
    if live_jobs(ws):
        return Advance("running")
    # the workflow the pinned spec names evaluates once every stage is walked (its own
    # step, which opens what it seals); a step that fails is the researcher's
    from myrmidon.core.study_spec import workflow
    from myrmidon.orchestration.spec import pinned_spec

    pinned = pinned_spec(ws)
    named = workflow(getattr(pinned[1].design, "kind", "")) if pinned else None
    evaluated = named.evaluate(ctx) if named is not None and named.evaluate is not None else None
    if evaluated is not None and not evaluated.ok:
        return Advance("needs_researcher", blocker=evaluated.summary)
    return Advance("complete")


def poll_seconds_of(ctx: ToolContext) -> float:
    """The longest wait between passes over live work on this context's backend: a batch
    scheduler's poll interval, a second for a local or simulated run."""
    name = ctx.backend.name if ctx.backend is not None else ctx.config.backend
    return scheduler_poll_s(ctx, name) or 1.0


def pending_watch(status: Observation) -> dict | None:
    """A pending event belonging to the job whose current status was read."""
    event = (status.watch or {}).get("pending")
    return (event if event and event["job_id"] == status.job_id
            and status.state in (JobState.QUEUED, JobState.RUNNING, JobState.UNKNOWN)
            else None)


def poll_delay(seconds: float, observations: Iterable[Observation]) -> float:
    """Keep the caller's cadence unless a live observation schedules an earlier check."""
    for obs in observations:
        delay = (obs.watch or {}).get("next_check_s")
        if delay is not None and delay > 0:
            seconds = min(seconds, delay)
    return seconds


def watch_jobs(ctx: ToolContext, *, digest: str | None = None) -> tuple[str, ...]:
    """Live bookings under the current approved watch, for a client polling independently."""
    if ctx.workspace is None or ctx.backend is None:
        return ()
    held = mandates.holding(ctx.workspace)
    if (not held or mandates.watch_terms(held) is None
            or (digest is not None and held.digest != digest)):
        return ()
    store = existing_jobstore(ctx.workspace)
    return tuple(job.job_id for job in store.list(pending_only=True)
                 if job.meta.get("mandate") == held.digest
                 and job.spec.attempt_id == job.job_id
                 and (job.label or "").startswith("stage:")) if store else ()


def _refresh_view(ctx: ToolContext) -> None:
    """STATUS.md and the study's position see what a pass did, as they do after a tool call:
    a pass submits, collects and inspects stages without one."""
    from myrmidon.core.tool import REGISTRY

    if REGISTRY.result_finalizer is not None:
        REGISTRY.result_finalizer(ctx)(Observation(ok=True, summary="Approved work advanced."))


def advance(ctx: ToolContext, *, wait_seconds: float = 0, mandate_digest: str = "",
            poll_seconds: float | None = None) -> Advance:
    """Advance approved work without a model, dropping the shared lock between polls. A pass
    that submitted or collected a job is followed at once; while live jobs stand still the
    wait backs off to ``poll_seconds`` (the backend's own when unset)."""
    deadline = time.monotonic() + wait_seconds
    ctx = replace(ctx, person=None, unattended=True)
    poll = poll_seconds_of(ctx) if poll_seconds is None else poll_seconds
    idle, seen = 0, None
    polls: dict[str, Observation] = {}
    while True:
        lock = continuation._lock(ctx.workspace.state_dir / continuation.LOCK_FILENAME)
        if lock is None:
            return Advance("running", blocker="another tick holds this study",
                           job_ids=live_jobs(ctx.workspace))
        try:
            polls.clear()
            result = replace(_advance_once(ctx, mandate_digest, polls),
                             job_ids=live_jobs(ctx.workspace))
        finally:
            lock.close()
        if result.status != "running" or result.job_ids != seen:
            _refresh_view(ctx)
        for job_id, status in polls.items():
            if job_id in result.job_ids and pending_watch(status):
                return replace(result, watch=status.watch)
        if result.status != "running" or time.monotonic() >= deadline:
            return result
        idle, seen = (idle + 1 if result.job_ids == seen else 0), result.job_ids
        if idle:
            delay = poll_delay(poll * BACKOFF[min(idle, len(BACKOFF)) - 1], polls.values())
            time.sleep(min(delay, max(0, deadline - time.monotonic())))
