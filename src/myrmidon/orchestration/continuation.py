"""Unattended continuation under the mandate: collect, rerun, wake.

A tick reconciles the study's jobs with the backend and collects each one that ended. Every
failed collection in the ledger is handled once, whoever collected it — this tick, an
earlier one, the agent in a session or a wake. A node failure is rerun identically while
the mandate's `recovery.reruns` allow; a cancelled job is left as it was cancelled; anything
else, a rerun budget spent, every job ended with the study going on, or a newly approved
mandate wakes the agent: the same tools, the same gate, the same mandate, a few turns, with
the study, the log tail of what failed and what its engine says of its text inputs. The
wake is the model's turn exactly as in a session; nothing here interprets the study. Each
wake is written to `.myrmidon/wakes/index.jsonl` before it starts and again, with its
transcript's hash, when it ends. What a wake could not do because the gate refused it — the
ceiling, the system, a decision of the researcher's — becomes a question in the inbox, and
so do the mandate's deadline, its cap on the model's fixes, and a wake that left nothing
running and no report.

State is kept per approved mandate in `.myrmidon/recovery.json` and written before each
action it records, so a tick killed at any instant neither repeats a rerun nor loses a wake.

The study's inbox, ``inbox.jsonl``, holds the questions parked for the researcher with the
evidence and the options, and the answers, by option id (``myrmidon answer``); the next tick
carries an answer out. It lives in the study, appended and never rewritten, so no process
holds memory the study lacks.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import re
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from myrmidon.core import mandate as mandates
from myrmidon.core.artifacts import sha256_file
from myrmidon.core.evidence import study_decisions
from myrmidon.core.lineage import COLLECTS
from myrmidon.core.observation import JobState, Observation
from myrmidon.core.simulation import read_protocol
from myrmidon.core.tool import (
    REGISTRY,
    STEPS,
    RecoveryAssignment,
    ToolContext,
    ToolRegistry,
    contract_of,
    run_step,
)
from myrmidon.core.workspace import INBOX_FILENAME
from myrmidon.engines.file_origin import FileCheckRequest, check_file
from myrmidon.errors import JobNotFoundError
from myrmidon.execution.jobstore import open_jobstore
from myrmidon.orchestration.report import trace_lines


def now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class Option(BaseModel):
    id: str  # what a person types: "continue", "stop", "revise"
    text: str


class InboxEntry(BaseModel):
    """A parked question, or a notice (no options; nothing waits on it)."""

    entry_id: str = Field(default_factory=lambda: "in-" + uuid.uuid4().hex[:12])
    ts: str = Field(default_factory=now_iso)
    kind: Literal["question", "notice"] = "question"
    subject: str  # what it is about: "study", or a stage
    question: str
    evidence: list[str] = Field(default_factory=list)  # one line each; ids at the end
    options: list[Option] = Field(default_factory=list)
    cites: list[str] = Field(default_factory=list)  # ledger event ids
    # an answer line names the entry it answers and nothing else below is set
    answers: str | None = None
    option: str | None = None
    by: str | None = None  # a person's name


class _Jsonl:
    def __init__(self, path: Path, model: type[BaseModel]):
        self.path = path
        self.model = model

    def append(self, record: BaseModel) -> str:
        with self.path.open("a") as fh:
            fh.write(json.dumps(record.model_dump(mode="json"), sort_keys=True) + "\n")
        return next(iter(record.model_dump().values()))  # the id, every record's first field

    def all(self) -> list:
        if not self.path.exists():
            return []
        out = []
        with self.path.open() as fh:
            for line in fh:
                line = line.strip()
                if line:
                    out.append(self.model.model_validate_json(line))
        return out


class Inbox(_Jsonl):
    def __init__(self, root: Path):
        super().__init__(Path(root) / INBOX_FILENAME, InboxEntry)

    def ask(self, subject: str, question: str, evidence: list[str], options: list[Option],
            cites: list[str] | None = None) -> InboxEntry:
        entry = InboxEntry(subject=subject, question=question, evidence=evidence,
                           options=options, cites=list(cites or []))
        self.append(entry)
        return entry

    def notify(self, subject: str, text: str, evidence: list[str] | None = None,
               cites: list[str] | None = None) -> InboxEntry:
        entry = InboxEntry(kind="notice", subject=subject, question=text,
                           evidence=list(evidence or []), cites=list(cites or []))
        self.append(entry)
        return entry

    def answer(self, entry_id: str, option: str, by: str) -> InboxEntry:
        """Record an answer. The option must be one the question offered."""
        question = self.get(entry_id)
        if question is None or question.kind != "question":
            raise KeyError(f"no open question {entry_id} in the inbox")
        if option not in {o.id for o in question.options}:
            raise ValueError(f"{option!r} is not an option of {entry_id}: "
                             + ", ".join(o.id for o in question.options))
        if self.answered(entry_id) is not None:
            raise ValueError(f"{entry_id} is already answered")
        line = InboxEntry(subject=question.subject, question="", answers=entry_id,
                          option=option, by=by)
        self.append(line)
        return line

    def get(self, entry_id: str) -> InboxEntry | None:
        return next((e for e in self.all() if e.entry_id == entry_id and e.answers is None),
                    None)

    def answered(self, entry_id: str) -> InboxEntry | None:
        return next((e for e in self.all() if e.answers == entry_id), None)

    def open_questions(self) -> list[InboxEntry]:
        answered = {e.answers for e in self.all() if e.answers}
        return [e for e in self.all()
                if e.kind == "question" and e.answers is None and e.entry_id not in answered]

    def notices(self) -> list[InboxEntry]:
        return [e for e in self.all() if e.kind == "notice" and e.answers is None]


LOCK_FILENAME = "tick.lock"
RECOVERY_FILE = "recovery.json"
OPERATOR_TURN_LIMIT = 20
WAKES_DIR = "wakes"
#: the most turns one wake may take: a session's, as `myrmidon run` allows
WAKE_TURNS = 40
#: the study's last calls a wake is shown, so it need not look them up
RECENT_CALLS = 15
#: an input larger than this is not checked for the wake (trajectories, checkpoints)
SENSED_BYTES = 1_000_000

#: what the gate refuses that only the researcher can grant
THEIRS = ("MANDATE_CEILING", "MANDATE_SYSTEM", "MANDATE_DECISION", "MANDATE_ABSENT",
          "ALLOWANCE_MAX_JOB", "ALLOWANCE_CEILING")
CONTINUE = Option(id="continue",
                  text="wake the agent once more under the mandate as it stands")
STOP = Option(id="stop", text="leave the study where it is")
REVISE = Option(id="revise",
                text="revise the mandate in a session; its approval carries the study on")


@dataclass
class Report:
    blocked: str = ""
    collected: list[str] = field(default_factory=list)
    reran: list[str] = field(default_factory=list)
    running: list[str] = field(default_factory=list)
    woke: str = ""
    parked: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    done: bool = False

    def render(self) -> str:
        if self.blocked:
            return f"tick: {self.blocked}"
        lines = ["tick"]
        for label, items in (("collected", self.collected), ("reran", self.reran),
                             ("running", self.running), ("parked", self.parked)):
            lines += [f"  {label:<9} {item}" for item in items]
        if self.woke:
            lines.append(f"  woke      {self.woke}")
        if self.done:
            lines.append("the study's report is written after its last job: nothing to do")
        lines += [f"  warning   {warning}" for warning in self.warnings]
        return "\n".join(lines)


@dataclass
class WakeResult:
    transcript: Path | None
    stop: str
    answer: str = ""


#: (prompt, transcript directory, most turns) -> how the wake ended
Wake = Callable[[str, Path, int], WakeResult]
#: (context, the tool a failed submission was made with, its recorded parameters) -> the
#: identical rerun's observation, made as that tool's call is
Rerun = Callable[[ToolContext, str, dict], Observation]


@dataclass
class Failure:
    """A failed collection: the collecting event, the submission it collects, the job."""

    collection: object
    submission: object
    state: JobState
    exit_code: int | None
    transient: bool = False
    rerun: object = None  # the observation of a rerun that did not go through


class State:
    """What the continuation has done. Facts about the study persist across mandates: the
    failures handled and those a wake has yet to carry, the jobs a tick collected, the
    rerun chains, the collections a wake was told of. What a mandate allowed starts afresh
    with a newly approved one: the reruns and fix wakes spent, the wakes the researcher
    added, the questions asked and answered, whether the agent was woken or the researcher
    stopped."""

    STUDY = {"handled": [], "pending": [], "collected": [], "chain": {}, "shown": []}
    MANDATE = {"digest": "", "reruns": {}, "fixes": 0, "granted": 0,
               "progress": {}, "parked": [], "read": [], "stopped": False, "woke": False,
               "notified": False, "operator_reservations": {}}
    FIELDS = {**STUDY, **MANDATE}

    def __init__(self, path: Path, digest: str):
        self.path = path
        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError):
            data = {}
        if data.get("digest") != digest:
            data = {**{k: data[k] for k in self.STUDY if k in data}, "digest": digest}
        for key, default in self.FIELDS.items():
            setattr(self, key, data.get(key, json.loads(json.dumps(default))))

    def reconcile_bookings(self, ws):
        """Recover allowances from reservations if dispatch outlived the previous tick."""
        from myrmidon.execution.jobs import existing_jobstore

        store = existing_jobstore(ws)
        for job in store.list() if store else ():
            event = job.meta.get("event_id")
            if (not event or event in self.chain or job.meta.get("rejected")
                    or job.meta.get("mandate") != self.digest):
                continue
            parent = job.meta.get("recovery_parent")
            reservation = self.operator_reservations.get(parent, {})
            if action := job.meta.get("recovery"):
                root = action["root"]
                collection = action["collection"]
                rerun = action["kind"] == "rerun"
            elif parent and reservation.get("watch"):
                root = self.chain.get(parent, parent)
                collection = reservation["collection"]
                rerun = True
            else:
                continue
            self.chain[event] = root
            if collection and collection not in self.handled:
                self.handled.append(collection)
            if rerun:
                self.reruns[root] = self.reruns.get(root, 0) + 1

    def save(self) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({k: getattr(self, k) for k in self.FIELDS},
                                  indent=1, sort_keys=True))
        tmp.replace(self.path)


def _lock(path: Path, *, wait: bool = False):
    handle = open(path, "a+")  # noqa: SIM115 — closed by the caller
    try:
        fcntl.flock(handle, fcntl.LOCK_EX if wait else fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        handle.close()
        return None
    return handle


def release_unused_operator(ws, digest: str, submission: str, assignment_id: str) -> None:
    """Undo only a reservation made by an interrupted assignment before its first turn."""
    lock = _lock(ws.state_dir / LOCK_FILENAME, wait=True)
    if lock is None:
        return
    try:
        state = State(ws.state_dir / RECOVERY_FILE, digest)
        reserved = state.operator_reservations.get(submission, {})
        if reserved.get("assignment_id") != assignment_id or reserved.get("turns"):
            return
        state.handled.remove(reserved["collection"])
        del state.operator_reservations[submission]
        state.fixes -= 1
        state.save()
    finally:
        lock.close()


def claim_operator_turn(ws, digest: str, submission: str, *, through: int | None = None) -> bool:
    """Charge before inference or reconcile a settled total including precharged turns."""
    lock = _lock(ws.state_dir / LOCK_FILENAME, wait=True)
    if lock is None:
        return False
    try:
        state = State(ws.state_dir / RECOVERY_FILE, digest)
        reserved = state.operator_reservations.get(submission)
        if reserved is None:
            return True  # diagnostic calls have no authority without a reservation
        used = reserved.get("turns", 0)
        if through is None and used >= OPERATOR_TURN_LIMIT:
            return False
        reserved["turns"] = used + 1 if through is None else max(used, through)
        state.save()
        return True
    finally:
        lock.close()


def tick(ctx: ToolContext, *, wake: Wake | None = None, rerun: Rerun | None = None,
         registry: ToolRegistry = REGISTRY) -> Report:
    """One pass under the approved mandate. Nothing runs without one that holds; a second
    tick that finds the study locked returns at once saying so. Repeatable recorded steps
    supply their own runner. ``rerun`` handles other eligible submissions.
    ``registry`` attaches the study's view to what a tick observes."""
    ws = ctx.workspace
    report = Report()
    mandate = mandates.spend_approval(ws)
    if mandate is None:
        report.blocked = mandates.why_not_holding(ws) or "this study has no approved mandate"
        return report
    lock = _lock(ws.state_dir / LOCK_FILENAME)
    if lock is None:
        report.blocked = "another tick holds this study"
        return report
    was = ctx.unattended, ctx.person
    ctx.unattended, ctx.person = True, None
    state = State(ws.state_dir / RECOVERY_FILE, mandate.digest)
    try:
        _pass(ctx, mandate, state, report, wake, rerun, registry)
    finally:
        state.save()
        ctx.unattended, ctx.person = was
        lock.close()
    return report


def _pass(ctx, mandate, state: State, report: Report, wake, rerun, registry) -> None:
    ws = ctx.workspace
    inbox = Inbox(ws.root)
    state.reconcile_bookings(ws)
    _read_answers(inbox, state)
    if state.stopped:
        report.blocked = "the researcher stopped this study under this mandate"
        return
    waiting = [q for q in inbox.open_questions() if q.entry_id in state.parked]
    if waiting:
        report.parked = [f"{q.entry_id} {q.question}" for q in waiting]
        return
    _collect(ctx, state, report, registry)
    if _past_deadline(ws, mandate):
        _park(inbox, state, report, "The mandate's deadline has passed; nothing more runs "
              "under it.", [], [STOP, REVISE])
        return
    # failures a wake has yet to take, from an earlier tick that parked them, first
    waking = _failures(ws, state.pending)
    announced = len(waking)  # the failures already put to a wake or the researcher
    allowance = isinstance(mandate, mandates.Allowance)
    since = mandate.approved_at if allowance else _approved_at(ws)
    for failure in _failures(ws, state.handled, new=True):
        state.handled.append(failure.collection.event_id)
        state.save()  # handled once, even if the tick dies inside the rerun
        if allowance and failure.submission.mandate != mandate.digest:
            continue
        if since is not None and _stamp(failure.collection.timestamp) < since:
            continue  # failed before any mandate: the session that saw it dealt with it
        if failure.state == JobState.CANCELLED and not failure.submission.params.get("after"):
            continue  # cancelled by a person or by the agent: left as it was
        # a failure the agent collected is the agent's to fix: rerunning it could undo
        # the fix it has already submitted
        job_id = failure.collection.params.get("job_id")
        again = None
        if job_id in state.collected:
            job = open_jobstore(ws).get(job_id)
            if job.meta.get("repeatable"):
                again = repeat_step(ctx, job, state, mandate)
            elif rerun and _rerunnable(failure, state, mandate):
                prior = failure.submission
                again = _rerun(ws, state, prior.event_id, failure.collection.event_id,
                               rerun, ctx, prior.tool, dict(prior.params))
        if again is None:
            waking.append(failure)
            state.pending.append(failure.collection.event_id)
            continue
        if again.ok and getattr(again, "job_id", None) and again.provenance_id:
            report.reran.append(f"{failure.submission.tool} as {again.job_id}")
            report.running.append(again.job_id)
            continue
        if again.error is not None and again.error.code in THEIRS:
            state.pending.append(failure.collection.event_id)
            _park(inbox, state, report, f"The rerun of {failure.submission.tool} was refused: "
                  f"{again.error.message}", [again.summary], [CONTINUE, STOP, REVISE])
            return
        failure.rerun = again
        waking.append(failure)
        state.pending.append(failure.collection.event_id)
    unseen = [e.event_id for e in _collections(ws) if e.event_id not in state.shown
              and (since is None or _stamp(e.timestamp) >= since)]
    # while jobs run, only a failure the tick collected wakes the agent: one it collected
    # itself may already have its fix running
    if report.running and not any(f.collection.params.get("job_id") in state.collected
                                  for f in waking):
        return
    if not waking and state.woke and _reported(ws):
        report.done = True
        return
    if not waking and not unseen and state.woke and wake is not None:
        _park(inbox, state, report, "The agent's last turn left nothing running and no "
              "report.", _last_answer(ws), [CONTINUE, STOP, REVISE])
        return
    if waking and state.fixes >= mandate.recovery.model_fixes + state.granted:
        _park(inbox, state, report, "The mandate's model fixes are spent and a run still "
              "fails.", [_line(f) for f in waking], [CONTINUE, STOP, REVISE])
        return
    if wake is None:
        if unseen or waking[announced:] or not state.notified:
            inbox.notify("study", "The study waits on the agent and no wake model is "
                         "configured: open it in a session to carry it on.",
                         [_line(f) for f in waking])
        state.shown += unseen
        state.notified = True
        return
    _wake(ctx, mandate, state, report, wake, waking, unseen, inbox)


def changed_receipts(record) -> list[str]:
    changed = []
    for name, sha in record.meta.get("input_hashes", {}).items():
        path = Path(name)
        try:
            if path.is_file() and sha256_file(path) == sha:
                continue
        except OSError:
            pass
        changed.append(name)
    return changed


def transient_failure(record) -> bool:
    """A scheduler-confirmed node failure whose submitted input bytes still stand."""
    return (record.state == JobState.FAILED
            and bool(re.search(r"\bNODE_FAIL\b", record.meta.get("backend_detail") or ""))
            and not changed_receipts(record))


def _rerun(ws, state, submission, collection, run, *args):
    """Charge the chain from the reservation, even when dispatch outlives this pass."""
    from myrmidon.execution.jobs import RECOVERY_ACTION

    root = state.chain.get(submission, submission)
    token = RECOVERY_ACTION.set({"root": root, "collection": collection, "kind": "rerun"})
    try:
        return run(*args)
    finally:
        RECOVERY_ACTION.reset(token)
        state.reconcile_bookings(ws)
        state.save()


def repeat_step(ctx, job, state: State, mandate) -> Observation | None:
    """Replay a recorded step after a transient failure under the same approval.

    The gate checks the assignment again when reserving. The reservation carries the
    chain so the next driver can recover the count after an interrupted dispatch.
    """
    ws = ctx.workspace
    submission = job.meta["event_id"]
    prior = ws.ledger.get(submission)
    collection = ws.ledger.get(job.meta["collection_event"])
    root = state.chain.get(submission, submission)
    if (not prior or prior.mandate != mandate.digest or not collection or collection.ok
            or state.reruns.get(root, 0) >= mandate.recovery.reruns
            or any(f.id == "RECEIPT_INPUT_CHANGED" for f in collection.findings)
            or not transient_failure(job)):
        return None
    step = STEPS.get(prior.tool)
    if not step or not step.gate:
        return None
    request = step.request_model.model_validate(prior.params)
    assignment = RecoveryAssignment("", submission, mandate.digest, lambda: (
        "the deadline passed" if _past_deadline(ws, mandate) else ""))
    return _rerun(ws, state, submission, collection.event_id, run_step, step,
                  replace(ctx, recovery=assignment), request, step.fn)


def _rerunnable(failure: Failure, state: State, mandate) -> bool:
    """An identical rerun can only help a plain failure of a job that waits on nothing,
    within the mandate's reruns: a timeout repeats, a skipped dependant names the parent
    that failed, and one whose inputs changed under it would run the changed bytes."""
    root = state.chain.get(failure.submission.event_id, failure.submission.event_id)
    return (failure.transient and failure.state == JobState.FAILED
            and "RECEIPT_INPUT_CHANGED" not in failure.collection.knowledge_refs
            and not failure.submission.params.get("after")
            and state.reruns.get(root, 0) < mandate.recovery.reruns)


def _wake(ctx, mandate, state, report, wake, waking, unseen, inbox) -> None:
    ws = ctx.workspace
    prompt = compose(ctx, mandate, waking, unseen)
    directory = ws.state_dir / WAKES_DIR
    directory.mkdir(parents=True, exist_ok=True)
    started = {"ts": _now(), "fix": bool(waking), "prompt_sha256": _sha(prompt.encode())}
    _index(directory, {**started, "event": "started"})
    # the wake is counted before it runs: a tick killed inside it does not redo it free
    state.shown += unseen
    state.fixes += bool(waking)
    state.woke = True
    state.pending = []
    state.save()
    before = len(list(ws.ledger.events()))
    result = wake(prompt, directory, WAKE_TURNS)
    ended = {**started, "event": "ended", "stop": result.stop, "answer": result.answer[:2000]}
    if result.transcript is not None and result.transcript.is_file():
        ended |= {"transcript": result.transcript.name,
                  "sha256": _sha(result.transcript.read_bytes())}
    _index(directory, ended)
    report.woke = result.stop + (f": {result.answer[:160]}" if result.answer else "")
    refused = [e for e in list(ws.ledger.events())[before:]
               if e.kind == "gate_refused" and set(e.knowledge_refs) & set(THEIRS)]
    if refused:
        _park(inbox, state, report, "The agent needed what the mandate does not grant; a "
              "revision is the researcher's.",
              [f"{e.tool}: {', '.join(sorted(set(e.knowledge_refs) & set(THEIRS)))}"
               for e in refused], [STOP, REVISE])


def compose(ctx, mandate, waking: list[Failure], unseen: list[str]) -> str:
    """The wake's prompt, from the study alone: the mandate with its protocol compiled and
    priced and every decision the ledger records, where each stage stands, what ended since
    the last turn, and for a failure its log's last lines, what its engine says of its text
    inputs and where a diagnosis starts."""
    from myrmidon.execution.jobs import approval_spend
    from myrmidon.orchestration.position import LedgerView, position
    from myrmidon.orchestration.protocol import compiled

    ws = ctx.workspace
    events = list(ws.ledger.events())
    by_id = {e.event_id: e for e in events}
    spent = approval_spend(ws, mandate, ctx.backend, ctx.config.compute)
    spec = read_protocol(ws)
    decided = [d for _, d in study_decisions(events)]
    if isinstance(mandate, mandates.Allowance):
        locks = []
        approval = (f"Project allowance {mandate.digest[:12]}: "
                    f"{mandate.ceiling_core_h - spent.total:g} core-h left, "
                    f"at most {mandate.max_job_core_h:g} core-h per job.")
    else:
        locks = mandate.locks
        approval = mandates.render(mandate, spec, comp=compiled(ctx, spec, locks), spent=spent,
                                   detail=True, decided=decided)
    lines = [
        f"You are carrying on the study at {ws.root} unattended; it is open. No person is "
        "present: what its approved mandate does not grant — a bigger ceiling, a different "
        "system, a decision of the researcher's — is not yours. Say it and end the turn; "
        "it is put to them.",
        "", approval, "",
        f"Where each stage stands: {position(ws, LedgerView(events)).study}", "",
        "The study's last calls:"]
    lines += [*trace_lines(events, RECENT_CALLS), ""]
    lines.append("What ended since the last turn:" if unseen or waking
                 else "Nothing has run under it yet: begin with its first stage.")
    for event_id in unseen:
        event = by_id.get(event_id)
        if event is not None:
            lines.append(f"- {event.params.get('job_id', '')}: "
                         + ("collected" if event.ok else "failed"))
    for failure in waking:
        lines += ["", _line(failure)]
        if failure.rerun is not None:
            lines.append(f"Its identical rerun did not go through: {failure.rerun.summary}")
        tail = failure.collection.log_tail or ""
        if tail:
            lines += ["Its log ends:", *tail.splitlines()[-20:]]
        for art in failure.submission.inputs:
            if art.size_bytes > SENSED_BYTES:
                continue
            check = check_file(ctx, FileCheckRequest(path=art.path), rules=locks)
            seen = [f.message for f in check.findings]
            if seen:
                lines += [f"What its engine says of {art.path}:",
                          *(f"  - {m}" for m in seen[:8])]
    if waking:
        lines += ["", "To diagnose it: stage_inspect on the failed stage, "
                  "skill_lookup(skill=\"troubleshooting\"), and knowledge_search for what "
                  "its log says."]
    lines += ["", "Carry the study on toward the deliverables — the next stage, or a fix to "
              "what failed and its run — within the ceiling. When every deliverable is in "
              "hand, call study_report."]
    return "\n".join(lines)


def _line(failure: Failure) -> str:
    job = failure.collection.params.get("job_id", "")
    code = f", exit {failure.exit_code}" if failure.exit_code is not None else ""
    return f"{failure.submission.tool} ({job}) ended {failure.state.value}{code}"


#: what a result's finalizer says when a view of the study could not be written
VIEW_FAILURES = ("STATUS_UPDATE_FAILED", "INBOX_UPDATE_FAILED")


def _collect(ctx, state: State, report: Report, registry) -> None:
    """Every tracked job that has ended, collected through job_status; a job still
    running is named in the report."""
    from myrmidon.execution.jobs import (
        JobStatusRequest,
        collection_recorded,
        existing_jobstore,
        job_status_of,
        refresh,
    )

    store = existing_jobstore(ctx.workspace)
    if store is None:
        return
    for rec in store.list():
        if collection_recorded(ctx.workspace, rec):
            continue
        _, job_state, _, changed = refresh(ctx, rec.job_id)
        if not job_state.terminal:
            report.running.append(rec.job_id)
            if changed and registry.result_finalizer is not None:
                # This observation does not return through a tool call. Use the same
                # derived-view finalizer, after the job store has kept the observation.
                try:
                    observation = Observation(ok=True, summary='Job state observed.')
                    registry.result_finalizer(ctx)(observation)
                    report.warnings += [f'{f.id}: {f.message}' for f in observation.findings]
                except Exception as exc:
                    report.warnings.append(f'STATUS_UPDATE_FAILED: {exc}')
            continue
        state.collected.append(rec.job_id)
        state.save()  # recorded as the tick's before the collection, which may not return
        # STATUS.md and the inbox see the collection now, as a tool call's result would
        finish = None
        if registry.result_finalizer is not None:
            try:
                finish = registry.result_finalizer(ctx)
            except Exception as exc:
                report.warnings.append(f'STATUS_UPDATE_FAILED: {exc}')
        observation = job_status_of(ctx, JobStatusRequest(job_id=rec.job_id))
        if finish is not None:
            try:
                finish(observation)
                report.warnings += [f'{f.id}: {f.message}' for f in observation.findings
                                    if f.id in VIEW_FAILURES]
            except Exception as exc:
                report.warnings.append(f'STATUS_UPDATE_FAILED: {exc}')
        report.collected.append(f"{rec.job_id} {job_state.value.lower()}")


def _failures(ws, ids: list[str], new: bool = False) -> list[Failure]:
    """The failed collections of submissions the ledger records — those named in ``ids``,
    or with ``new`` every one not named there: whoever collected it."""
    events = list(ws.ledger.events())
    by_id = {e.event_id: e for e in events}
    store = open_jobstore(ws)
    out = []
    for event in events:
        if (not _is_collection(event) or event.ok
                or (event.event_id in ids) is new):
            continue
        ref = next((r for r in event.knowledge_refs if r.startswith(COLLECTS)), "")
        submission = by_id.get(ref.removeprefix(COLLECTS))
        if submission is None:
            continue
        try:
            record = store.get(event.params.get("job_id", ""))
        except JobNotFoundError:
            continue  # its record is gone: nothing to rerun or report
        out.append(Failure(event, submission, record.state, record.exit_code,
                           transient_failure(record)))
    return out


def _is_collection(event) -> bool:
    """A collection states which submission it collects; a poll or attempt alone does not."""
    return event.kind == "call" and any(
        ref.startswith(COLLECTS) and ref != COLLECTS for ref in event.knowledge_refs)


def _collections(ws) -> list:
    return [e for e in ws.ledger.events() if _is_collection(e)]


def _reported(ws) -> bool:
    """Whether the study's report was written after its last collection."""
    last = None
    for event in ws.ledger.events():
        if _is_collection(event):
            last = None
        elif event.ok and (contract := contract_of(event.tool)) is not None and any(
                output.role == produced.kind == "report"
                for output in event.outputs for produced in contract.produces):
            last = event
    return last is not None


def _last_answer(ws) -> list[str]:
    ended = [json.loads(line) for line in _index_lines(ws) if '"ended"' in line]
    return [f"the agent said: {ended[-1]['answer'][:400]}"] if ended and ended[-1].get(
        "answer") else []


def _stamp(moment: datetime) -> datetime:
    return moment if moment.tzinfo is not None else moment.replace(tzinfo=UTC)


def _approved_at(ws) -> datetime | None:
    """When the study's first mandate was approved: what failed before it was a session's."""
    first = next((a for a in mandates.approvals(ws) if a.timestamp is not None), None)
    return _stamp(first.timestamp) if first is not None else None


def _past_deadline(ws, mandate) -> bool:
    hours = mandate.recovery.deadline_h
    if isinstance(mandate, mandates.Allowance):
        stamp = mandate.approved_at
    else:
        approved = [a for a in mandates.approvals(ws) if a.digest == mandate.digest]
        stamp = approved[-1].timestamp if approved else None
    if not hours or stamp is None:
        return False
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=UTC)
    return (datetime.now(UTC) - stamp).total_seconds() > hours * 3600


def _park(inbox: Inbox, state: State, report: Report, question: str, evidence: list[str],
          options: list[Option]) -> None:
    entry = inbox.ask("study", question, evidence, options)
    state.parked.append(entry.entry_id)
    report.parked.append(f"{entry.entry_id} {question}")


def _read_answers(inbox: Inbox, state: State) -> None:
    """The researcher's answers to the questions asked under this mandate: `stop` ends
    it, `continue` adds one wake (a fix wake when one is needed), `revise` waits on the
    revision."""
    for line in inbox.all():
        if line.answers not in state.parked or line.answers in state.read:
            continue
        state.read.append(line.answers)
        if line.option == "stop":
            state.stopped = True
        elif line.option == "continue":
            state.granted += 1
            state.woke = False  # one more wake, even with nothing new to tell


def progress(ws) -> str:
    """One line on the continuation under the approved mandate, from its files: reruns,
    fix wakes against the mandate's, the last wake. Empty before any tick acted."""
    mandate = mandates.spend_approval(ws)
    path = ws.state_dir / RECOVERY_FILE
    if mandate is None or not path.is_file():
        return ""
    state = State(path, mandate.digest)
    if not (state.reruns or state.woke or state.fixes):
        return ""
    ended = [json.loads(line) for line in _index_lines(ws) if '"ended"' in line]
    last = f"; last wake {ended[-1]['ts']} ({ended[-1]['stop']})" if ended else ""
    return (f"continuation: {sum(state.reruns.values())} rerun(s), {state.fixes} of "
            f"{mandate.recovery.model_fixes + state.granted} fix wake(s){last}")


def _index_lines(ws) -> list[str]:
    try:
        return (ws.state_dir / WAKES_DIR / "index.jsonl").read_text().splitlines()
    except OSError:
        return []


def _index(directory: Path, record: dict) -> None:
    with (directory / "index.jsonl").open("a") as fh:
        fh.write(json.dumps(record, sort_keys=True) + "\n")


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()
