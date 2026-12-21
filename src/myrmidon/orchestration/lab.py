"""The lab read: every study under the studies root as one card, what waits on a person
across them, and one study's board.

Everything here is read from each study's own records: its manifest, ledger, protocol,
mandate, inbox, workflow journal and job store as last looked at. No model is asked, the scheduler
is never polled, and nothing is written: the job store is opened read-only, the hashes read are kept
in memory, and the active-study pointer is read and never moved. A count that a record
cannot give is None, never a zero.
"""

from __future__ import annotations

import json
import mmap
import shlex
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Literal, get_args

from pydantic import BaseModel, Field, ValidationError, create_model

from myrmidon.core.access import SessionPolicy
from myrmidon.core.artifacts import KEEP_HASHES
from myrmidon.core.observation import Observation, failed
from myrmidon.core.provenance import SESSION_START
from myrmidon.core.studies import SCRATCH_DIRNAME, iter_workspaces
from myrmidon.core.study_spec import workflow, workflows
from myrmidon.core.tool import Refused, ToolContext, recorded
from myrmidon.core.workspace import (
    INBOX_FILENAME,
    LEDGER_FILENAME,
    MANDATE_FILE,
    PROTOCOL_FILE,
    STATE_DIRNAME,
    Workspace,
    of_project,
)
from myrmidon.errors import WorkspaceError
from myrmidon.execution.jobstore import JOBSTORE_FILENAME
from myrmidon.orchestration.position import LedgerView, deliverable_measurement, run_positions

#: the states of a study, in the order the lab lists them
State = Literal["needs_you", "running", "blocked", "idle", "ready", "draft", "unknown",
                "reported"]
STATES = get_args(State)
#: what a run's latest state reads once its collection succeeded (``run_positions``)
COLLECTED = "collected, unmeasured"
#: What waits on a person, in the order a study's items are listed.
AttentionKind = Literal["sealed", "mandate", "review", "limit", "workflow", "approval", "inbox"]
KINDS = get_args(AttentionKind)
_JOBS = f"{STATE_DIRNAME}/{JOBSTORE_FILENAME}"
_INPUTS = "pinned inputs"
_REPORT = "report evidence"
_SHARED_RECORDS = (PROTOCOL_FILE, LEDGER_FILENAME, _JOBS, MANDATE_FILE)


class AttentionItem(BaseModel):
    """One thing a study waits on a person for: who, by which record, and the one command
    that answers it (named, never run)."""

    study: str
    name: str
    kind: AttentionKind
    subject: str
    owner: str
    source: str
    since: str | None = None
    hint: str

    @property
    def limits_evidence(self) -> bool:
        return self.kind == "sealed" and self.source in (*_SHARED_RECORDS, _INPUTS, _REPORT)


class JobLook(BaseModel):
    """One job as the store last recorded it: no backend is asked."""

    job_id: str
    stage: str = ""
    state: str
    #: when the backend was last asked about it; None where the store does not say
    observed_at: str | None = None


class Milestone(BaseModel):
    """The latest substantive ledger event: a collection, a measurement or a report."""

    what: str
    stage: str = ""
    event: str
    at: str


class Execution(BaseModel):
    """What ran: the stages collected and outstanding, the jobs not yet collected, and the
    latest milestone, each by the stage, job or event that records it."""

    collected: list[str] = Field(default_factory=list)
    outstanding: list[str] = Field(default_factory=list)
    jobs: list[JobLook] = Field(default_factory=list)
    last: Milestone | None = None


class Evidence(BaseModel):
    """What was measured: the protocol's deliverables measured and still owed, by name."""

    measured: list[str] = Field(default_factory=list)
    owed: list[str] = Field(default_factory=list)


class StudyCard(BaseModel):
    """One study, as the lab list shows it. Every field means the same on every surface."""

    path: str
    name: str
    scratch: bool
    active: bool
    origin: str
    question: str
    pipeline: list[str]
    state: State = "unknown"
    wait: str = ""
    jobs_live: int | None = None
    core_h_used: float | None = None
    core_h_booked: float | None = None
    core_h_ceiling: float | None = None
    stages_done: int | None = None
    stages_total: int | None = None
    deliverables_measured: int | None = None
    deliverables_owed: int | None = None
    figures: int | None = None
    report: Literal["absent", "present", "unknown"] = "unknown"
    last_event_at: str | None = None
    execution: Execution = Field(default_factory=Execution)
    evidence: Evidence = Field(default_factory=Evidence)
    attention: list[AttentionItem] = Field(default_factory=list)


@contextmanager
def _looking() -> Iterator[None]:
    """Hashes read while looking stay in memory: the study is left as it was found."""
    token = KEEP_HASHES.set(False)
    try:
        yield
    finally:
        KEEP_HASHES.reset(token)


def _relative(root: Path, studies_root: Path) -> str:
    try:
        return str(root.resolve().relative_to(studies_root.resolve()))
    except ValueError:
        return str(root)


def _stored_jobs(ws: Workspace) -> list | None:
    """The study's jobs as its store holds them: [] without a store, None where it cannot
    be read."""
    from myrmidon.execution.jobs import existing_jobstore

    try:
        store = existing_jobstore(ws)
        return store.list() if store is not None else []
    except (sqlite3.Error, ValueError):
        return None


def _sealed(ws: Workspace, path: str, source: str) -> AttentionItem:
    return AttentionItem(study=path or ws.root.name, name=ws.root.name, kind="sealed",
                         subject="A stop awaits the researcher. Its detail is sealed.",
                         source=source, owner="researcher", since=None, hint="")


def _protected_records(ctx: ToolContext, path: str = "", *, review=False) -> list[AttentionItem]:
    """Check each source independently. A pinned input uses the caller's file-read policy."""
    from myrmidon.core.mandate import read_mandate
    from myrmidon.core.simulation import read_protocol

    ws = ctx.workspace
    policy = SessionPolicy.of(ctx)
    protected = []

    def readable(name, target):
        try:
            policy.artifact(str(target))
        except (Refused, OSError, RuntimeError):
            protected.append(_sealed(ws, path, name))
            return False
        return True

    available = {name for name in _SHARED_RECORDS if readable(name, ws.root / name)}
    mandate = read_mandate(ws) if MANDATE_FILE in available else None
    if MANDATE_FILE in available and mandate is None and (ws.root / MANDATE_FILE).exists():
        protected.append(_sealed(ws, path, MANDATE_FILE))
    spec = read_protocol(ws) if PROTOCOL_FILE in available else None
    pins = list(mandate.system_pins) if mandate else []
    if spec:
        pins.extend([*spec.system.files, *spec.pins()])
    for name in dict.fromkeys(pin.path for pin in pins):
        if not readable(_INPUTS, ws.resolve(name)):
            break
    if review and LEDGER_FILENAME in available:
        # Only review currency depends on the report and figures as they stand.
        evidence = {ws.root / ref.path for event in ws.ledger.events()
                    for ref in event.outputs if ref.role in ("report", "figure")}
        for target in evidence:
            if not readable(_REPORT, target) or (
                    target.suffix == ".md" and not readable(_REPORT, target.with_suffix(".json"))):
                break
    return protected


def study_card(root: Path, studies_root: Path, *, active: Path | None = None,
               ctx: ToolContext | None = None) -> StudyCard:
    """The study at ``root`` as one card, from cheap reads of its records: no scheduler. A report
    review stop is checked against the evidence it read. ``active`` names the active study for the
    caller's project. A study whose records cannot be read is a card in state ``unknown``
    whose ``wait`` says why."""
    with _looking():
        return _card(root, studies_root, active, ctx=ctx)


def _card(root: Path, studies_root: Path, active: Path | None, *, ctx=None,
          receipt=False) -> StudyCard:
    from myrmidon.core.mandate import approvals, holding, read_mandate
    from myrmidon.core.simulation import read_protocol
    from myrmidon.execution.jobs import collection_recorded, spent_under_mandates
    from myrmidon.orchestration.report import write_study_report

    rel = _relative(root, studies_root)
    card = StudyCard(path=rel, name=root.name, scratch=Path(rel).parts[:1] == (SCRATCH_DIRNAME,),
                     active=active is not None and active.resolve() == root.resolve(),
                     origin="", question="", pipeline=[])
    try:
        ws = Workspace.open(root)
        card.attention = [] if receipt else study_attention(ws, rel, ctx=ctx)
        hidden = {i.source for i in card.attention if i.limits_evidence}
        mandate = read_mandate(ws) if MANDATE_FILE not in hidden else None
        spec = read_protocol(ws) if PROTOCOL_FILE not in hidden else None
        view = LedgerView.read(ws) if LEDGER_FILENAME not in hidden else None
    except (WorkspaceError, OSError, ValueError, ValidationError) as exc:
        card.wait = f"the study cannot be read: {exc}"
        return card
    meta = ws.meta
    card.name = str(meta.get("name") or root.name)
    card.origin = ws.origin
    card.question = mandate.question if mandate is not None else str(meta.get("description", ""))
    card.pipeline = [spec.workflow.kind] if spec and spec.workflow else ["open"]
    if mandate is not None:
        card.core_h_ceiling = mandate.ceiling_core_h
    if view is None:
        card.state, card.wait = "needs_you", card.attention[0].subject
        return card
    events = view.events
    card.last_event_at = events[-1].timestamp.isoformat() if events else None
    report_step = write_study_report.step.name
    card.report = ("present" if any(e.ok and e.kind == "call" and e.tool == report_step
                                    for e in view.calls) else "absent")
    card.figures = len({a.path for e in view.calls if e.ok for a in e.outputs
                        if a.role == "figure"})

    signed = approvals(ws)
    digests = {a.digest for a in signed}
    since = min((a.timestamp for a in signed if a.timestamp), default=None)
    jobs = _stored_jobs(ws) if _JOBS not in hidden else None
    if jobs is not None:
        card.jobs_live = sum(not j.state.terminal for j in jobs)
        if mandate is not None:
            spent = spent_under_mandates(ws, digests, None, None)
            card.core_h_used, card.core_h_booked = spent.used, round(spent.total, 3)
    stages = [s.name for s in spec.stages] if spec is not None else []
    latest = {r.stage: r for r in run_positions(view, jobs or [])}
    collected = [s for s in stages if s in latest and latest[s].state == COLLECTED]
    card.stages_total = len(stages) if spec is not None else None
    card.stages_done = len(collected) if spec is not None and jobs is not None else None
    stage_of = {r.job_id: r.stage for r in latest.values() if r.job_id}
    card.execution = Execution(
        collected=collected, outstanding=[s for s in stages if s not in collected],
        jobs=[JobLook(job_id=j.job_id, stage=stage_of.get(j.job_id, ""), state=j.state.value,
                      observed_at=j.meta.get("observed_at"))
              for j in jobs or [] if not j.state.terminal or not j.meta.get("collected")],
        last=_milestone(view, report_step))
    if spec is not None:
        measured = [name for name, d in spec.observables.items()
                    if deliverable_measurement(name, d, events, digests, since) is not None]
        card.evidence = Evidence(measured=measured,
                                 owed=[n for n in spec.observables if n not in measured])
        card.deliverables_measured = len(measured)
        card.deliverables_owed = len(card.evidence.owed)
    if hidden:
        card.state, card.wait = "needs_you", card.attention[0].subject
        return card
    try:
        if receipt:
            card.attention = _receipt_items(ws, card, mandate)
        blocker = "" if card.attention else _blocker(ws, view, spec, latest)
    except (OSError, ValueError, ValidationError) as exc:
        card.wait = f"the study's records cannot be read: {exc}"
        return card
    pending = None if jobs is None else [
        j for j in jobs if not j.meta.get("rejected") and (
            not j.state.terminal or j.meta.get("event_id") not in view.collections
            and not collection_recorded(ws, j))]
    card.state, card.wait = classify_state(
        card, pending=pending, blocker=blocker,
        mandate="none" if mandate is None else "holding" if holding(ws) else "not holding")
    return card


def _inbox(ws: Workspace):
    from myrmidon.orchestration.continuation import Inbox

    return Inbox(ws.root)


def _receipt_items(ws, card, mandate):
    """The original status fields bound by assignment receipts, never used for advice."""
    from myrmidon.core import mandate as mandates

    items = []

    def add(kind, subject, source, since, command):
        items.append(AttentionItem(study=card.path, name=card.name, kind=kind, subject=subject,
                                   owner="researcher", source=source, since=since,
                                   hint=f"{command} --study {ws.root}"))

    if (mandate and mandate.status == "ready" and mandate.digest
            and mandate.digest not in mandates.approved_digests(ws)
            and not mandates.pinned_changes(ws, mandate)
            and mandates.compute_digest(ws, mandate) == mandate.digest):
        add("approval", f"approve mandate revision {mandate.revision} "
            f"({mandate.digest[:12]}), at most {mandate.ceiling_core_h:g} core-h",
            MANDATE_FILE, None, "myrmidon approve")
    for q in _inbox(ws).open_questions():
        add("inbox", f"{q.subject}: {q.question}", q.entry_id, q.ts,
            f"myrmidon answer {q.entry_id} {'|'.join(o.id for o in q.options) or 'OPTION'}")
    return sorted(items, key=lambda i: (KINDS.index(i.kind), i.source))


def _workflow_stop(path: Path) -> dict:
    """Read only the end of the lead journal. A later assignment or reply retires a stop.
    A resume can repeat the same blocker without asking the reviewer again."""
    from myrmidon.orchestration.conductor import ALLOWANCE_CAP_EVENT, ALLOWANCE_EVENT

    try:
        if not path.stat().st_size:
            return {}
    except FileNotFoundError:
        return {}
    blocked = {}
    with path.open("rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as log:
        end = len(log)
        while end:
            start = log.rfind(b"\n", 0, end - 1) + 1
            event = json.loads(log[start:end])
            end = start
            if not isinstance(event, dict):
                raise ValueError("invalid journal event")
            kind = event.get("kind")
            if kind == "phase" and event.get("phase") == "needs_researcher":
                blocked = blocked or event
                continue
            if (kind in (ALLOWANCE_EVENT, "decision_uncounted", "trace", "resumed")
                    or kind == "phase" and event.get("phase") == "operator_finished"):
                continue
            if kind == "review_stop" and (not blocked or blocked["blocker"] == event["reason"]):
                if not all(isinstance(event.get(k), str)
                           for k in ("checkpoint", "digest", "reason")):
                    raise ValueError("incomplete review stop")
                return event
            if kind == ALLOWANCE_CAP_EVENT:
                return event
            if kind == "role_result" and event["result"]["outcome"] in (
                    "limit", "waiting_for_person"):
                return {**event, "blocker": blocked.get("blocker")}
            break
    return blocked


_RESUME = "myrmidon workflow --resume"
# The phase record predates mode-aware hints. Keep its value out of displayed reasons.
RECORDED_RESUME = f", then `{_RESUME}` carries the study on from where it stopped"


def _study_command(ws: Workspace, command: str) -> str:
    return f"{command} --study {shlex.quote(str(ws.root))}" if command else ""


def _resume_command(ws: Workspace, backend, *, reply=False) -> str:
    """A later read knows the run mode only from recorded bookings or simulated data."""
    from myrmidon.execution.simulated import SimulatedBackend

    if ws is None:
        return ""
    if backend is not None:
        simulated = isinstance(backend, SimulatedBackend)
    else:
        # A previous real booking does not establish that this run was real.
        simulated = (any(j.backend == SimulatedBackend.name for j in _stored_jobs(ws) or [])
                     or any(event.synthetic for event in ws.ledger.events()))
        if not simulated:
            return ""
    command = _RESUME + (" --mock" if simulated else "")
    return _study_command(ws, command + (' --reply "$REPLY"' if reply else ""))


@_looking()
def study_attention(ws: Workspace, path: str = "", *,
                    journal: Path | None = None, ctx: ToolContext | None = None
                    ) -> list[AttentionItem]:
    """The unanswered questions and stops shared by the board, status page and workflow."""
    from myrmidon.config import MyrmidonConfig
    from myrmidon.core import mandate as mandates
    from myrmidon.core.simulation import read_protocol
    from myrmidon.orchestration.mandate import answer_command
    from myrmidon.orchestration.protocol import compiled
    from myrmidon.orchestration.report import review_snapshot

    look = replace(ctx or ToolContext(), workspace=ws, backend=None,
                   config=ctx.config if ctx and ctx.config else MyrmidonConfig.load())
    policy = SessionPolicy.of(look)
    items = _protected_records(look, path, review=True)
    hidden = {i.source for i in items}

    def item(kind, subject, source, since, hint):
        items.append(AttentionItem(study=path or ws.root.name, name=ws.meta.get("name")
                                   or ws.root.name, kind=kind, subject=subject, owner="researcher",
                                   source=source, since=since, hint=hint))

    mandate = mandates.read_mandate(ws) if MANDATE_FILE not in hidden else None
    live = ctx.backend if journal and ctx else None
    journal = journal or ws.root / STATE_DIRNAME / "transcripts" / "lead.jsonl"
    source = str(journal.relative_to(ws.root)) if journal.is_relative_to(ws.root) else "workflow"
    try:
        stop = _workflow_stop(policy.artifact(str(journal)))
    except (Refused, OSError, ValueError, KeyError, TypeError, RuntimeError):
        items.append(_sealed(ws, path, source))
        stop = {}
    since = stop.get("ts")
    report_stop = stop.get("kind") == "review_stop" and stop["checkpoint"] == "post_analysis"
    resume = ""
    if stop and not hidden & {_JOBS, LEDGER_FILENAME}:
        resume = _resume_command(ws, live, reply=report_stop)
    if isinstance(stop.get("blocker"), str):
        stop["blocker"] = stop["blocker"].removesuffix(RECORDED_RESUME)
    if report_stop:
        if hidden:
            item("review", stop["reason"], source, since, "")
        elif stop["digest"] == review_snapshot(look, "post_analysis")["digest"]:
            item("review", stop["reason"], source, since, resume)
    elif stop.get("kind") == "role_result":
        result = stop["result"]
        kind = "limit" if result["outcome"] == "limit" else "workflow"
        reason = f"{stop['role']} stopped ({result['reason']})"
        if (detail := stop.get("blocker") or result.get("error")) and detail != result["reason"]:
            reason += f" — {detail}"
        item(kind, reason, source, since, resume)
    elif stop.get("blocker") and (hidden or stop["blocker"] != mandates.why_not_holding(ws)):
        if _JOBS in hidden:
            next(i for i in items if i.source == _JOBS).subject = stop["blocker"]
        else:
            item("workflow", stop["blocker"], source, since, resume)

    proposal_stop = stop.get("kind") == "review_stop" and stop["checkpoint"] == "pre_spend"
    review_reason = None
    signed = (mandate is not None and LEDGER_FILENAME not in hidden
              and mandate.digest in mandates.approved_digests(ws))
    if mandate is not None and hidden & {_INPUTS, PROTOCOL_FILE, LEDGER_FILENAME, _JOBS}:
        if mandate.status == "needs_input":
            item("mandate", " ".join(mandate.questions), MANDATE_FILE, None, "")
        if LEDGER_FILENAME not in hidden:
            review = mandates.proposal_review(ws, mandate)
            if reason := mandates.review_blocker(review, required=False):
                item("review", reason, review["event"], since, "")
    elif mandate is not None and (not signed or proposal_stop):
        spec = read_protocol(ws)
        decision = mandates.view(ws, mandate, compiled(look, spec, mandate.locks))
        review = decision["review"]
        for key, reason in decision["blockers"].items():
            if key == "review":
                latest = (review["later"] or [review])[-1] if review else None
                if latest:
                    review_reason = "; ".join(latest["findings"])
                item("review", reason, latest["event"] if latest else MANDATE_FILE, since, "")
            elif key == "ceiling":
                item("mandate", decision["preview"], MANDATE_FILE, None, "")
            elif key == "mandate" and mandate.status == "needs_input":
                item("mandate", " ".join(mandate.questions), MANDATE_FILE, None,
                     _study_command(ws, answer_command(ws, mandate)))
            else:
                item("mandate", reason, MANDATE_FILE, None, "")
        if not signed and not decision["blocked"]:
            item("approval", f"{mandates.why_not_holding(ws)} "
                 f"(at most {mandate.ceiling_core_h:g} core-h)", MANDATE_FILE,
                 None, _study_command(ws, "myrmidon approve"))
    if proposal_stop and stop["reason"] != review_reason and (
            hidden or stop["digest"] == review_snapshot(look, "pre_spend")["digest"]):
        item("review", stop["reason"], source, since, "")
    try:
        policy.artifact(INBOX_FILENAME)
        questions = _inbox(ws).open_questions()
    except (Refused, OSError, ValueError, RuntimeError):
        items.append(_sealed(ws, path, INBOX_FILENAME))
        questions = []
    for q in questions:
        options = '|'.join(o.id for o in q.options) or 'OPTION'
        item("inbox", f"{q.subject}: {q.question}", q.entry_id, q.ts,
             _study_command(ws, f"myrmidon answer {q.entry_id} {options}"))
    return sorted(items, key=lambda i: (KINDS.index(i.kind), i.source != source, i.source))


def _blocker(ws: Workspace, view: LedgerView, spec, latest: dict) -> str:
    """Why the study cannot go on without a repair, "" where nothing recorded says so: a
    mandate that does not hold for a reason other than an owed signature (a draft, a pinned
    file changed, a hand edit), a stage whose latest run's collection failed, or the
    researcher's answer to stop, given under the mandate that holds now."""
    from myrmidon.core.mandate import MANDATE_FILE, approvals, holding, why_not_holding
    from myrmidon.orchestration.continuation import STOP

    held = holding(ws)
    if held is None and (ws.root / MANDATE_FILE).is_file():
        return why_not_holding(ws)
    for stage in spec.stages if spec is not None else []:
        run = latest.get(stage.name)
        if run is not None and run.state == "collected, failed":
            code = f" ({run.error.code})" if run.error is not None else ""
            return f"the latest run of {stage.name} failed{code}: {run.source_event}"
    if held is not None:
        signed = max((a.timestamp for a in approvals(ws) if a.digest == held.digest),
                     default=None)
        stopped = [a for a in _inbox(ws).all()
                   if a.answers and a.option == STOP.id and signed is not None
                   and datetime.fromisoformat(a.ts) >= signed.replace(microsecond=0)]
        if stopped:
            return f"the researcher answered {stopped[-1].answers} with stop"
    return ""


def classify_state(card: StudyCard, *, pending: list | None, blocker: str,
                   mandate: Literal["none", "holding", "not holding"]) -> tuple[State, str]:
    """The study's state and, for one that waits, why: the first that holds of a request
    of a person (``needs_you``), a job not yet collected (``running``), a recorded blocker,
    a report written (``reported``), every stage collected and every deliverable measured
    under a holding mandate (``ready``), no mandate (``draft``), and under a holding mandate
    with work outstanding and nothing in flight, ``idle``. Records that say none of these,
    or a job store that cannot be read, give ``unknown``. Whether a report is current and
    reviewed is the board's to say, not the card's."""
    if card.attention:
        first = card.attention[0]
        return "needs_you", f"{first.kind}: {first.subject}"
    if pending:
        return "running", ""
    if blocker:
        return "blocked", blocker
    if card.report == "present":
        return "reported", ""
    if mandate == "none":
        return "draft", ""
    if pending is None or mandate != "holding":
        return "unknown", ""
    if not card.execution.outstanding and not card.deliverables_owed:
        return "ready", ""
    return "idle", ""


def _milestone(view: LedgerView, report_step: str) -> Milestone | None:
    """The latest collection, measurement or report the ledger records."""
    from myrmidon.core.lineage import named_stage
    from myrmidon.orchestration.position import measured_of

    collections = {c.event_id: sub for sub, c in view.collections.items()}
    for ev in reversed(view.calls):
        if not ev.ok:
            continue
        if ev.event_id in collections:
            submitted = view.by_id.get(collections[ev.event_id])
            what, stage = "collection", named_stage(submitted) if submitted else ""
        elif ev.tool == report_step:
            what, stage = "report", ""
        elif measured := measured_of(ev):
            what, stage = "measurement", str(measured.get("stage") or "")
        else:
            continue
        return Milestone(what=what, stage=stage or "", event=ev.event_id,
                         at=ev.timestamp.isoformat())
    return None


def study_cards(studies_root: Path, *, origin: str | None, scratch: bool = True,
                active: Path | None = None, ctx: ToolContext | None = None) -> list[StudyCard]:
    """A card for every study under ``studies_root`` (``iter_workspaces``): those made from
    the project ``origin`` names, or with ``origin`` None every study, a foreign one or one
    recording no origin included; ``scratch`` False leaves out those under ``_scratch``."""
    cards = []
    for root in iter_workspaces(studies_root):
        if origin is not None and not of_project(root, origin):
            continue
        if not scratch and Path(_relative(root, studies_root)).parts[:1] == (SCRATCH_DIRNAME,):
            continue
        cards.append(study_card(root, studies_root, active=active, ctx=ctx))
    return sorted(cards, key=lambda c: (STATES.index(c.state), c.path))


def attention_items(studies_root: Path, *, origin: str | None, scratch: bool = True,
                    active: Path | None = None, ctx: ToolContext | None = None
                    ) -> list[AttentionItem]:
    """What waits on a person across the studies ``study_cards`` lists, with the same
    filters: each card's items, in the lab's order. An empty list is an answer."""
    return [item for card in study_cards(studies_root, origin=origin, scratch=scratch,
                                          active=active, ctx=ctx) for item in card.attention]


# --- one study's board ----------------------------------------------------------------


class Line(BaseModel):
    """One line of the handoff, and the stage, event or file that records it."""

    text: str
    source: str = ""


#: how far a stage with no run got, as its row states it
NOT_RUN = "not run"


class StageRow(BaseModel):
    """A protocol stage: how far its latest run got, what it was set to run, the open
    findings its latest collection left, and what the inspection of the run that stands
    states of its end (``report.py::stage_end``): the engine's first ``values`` of such a
    run, each quantity over the ``window`` a criterion asks, and where it states neither,
    why (``values_reason``)."""

    name: str
    kind: str
    reached: str
    allowance_digest: str = Field(default="", exclude_if=lambda value: not value)
    target: str
    checks: list[str] = Field(default_factory=list)
    source: str | None = None
    values: list[dict] = Field(default_factory=list)
    window: list[dict] = Field(default_factory=list)
    values_reason: str = ""


class DeliverableRow(BaseModel):
    """A deliverable as the report's record states it: whether it was measured and, where
    it was, each quantity with its unit and statistics, the window it sampled, its
    uncertainty (None: not estimated) and the measuring event."""

    name: str
    property: str
    stage: str
    measured: bool
    quantities: list[dict] = Field(default_factory=list)
    window: dict | None = None
    uncertainty: float | None = None
    frames: int | None = None
    source: str = ""


class ReportReview(BaseModel):
    """The report as ``review_snapshot`` reads it: its status (``absent``, ``changed``,
    ``stale``, ``held`` or ``current``), its file and the digest of the evidence it is
    read against; a review stands only for that digest."""

    status: str = "absent"
    path: str = ""
    evidence_digest: str = ""
    findings: list[str] = Field(default_factory=list)


class Spend(BaseModel):
    used: float | None = None
    booked: float | None = None
    in_flight: float | None = None
    ceiling: float | None = None


class _BoardDetails(StudyCard):
    #: The configured adapter for this session. Older boards omit it.
    backend: str = Field(default="", exclude_if=lambda name: not name)
    #: the sandbox mode this configuration starts a client under, and those the sessions
    #: that reached the study ran under, as their ledger records state them
    sandbox: str = Field(default="", exclude_if=lambda mode: not mode)
    session_sandboxes: list[str] = Field(default_factory=list, exclude_if=lambda modes: not modes)
    mandate_digest: str = ""
    allowance_digest: str = Field(default="", exclude_if=lambda value: not value)
    #: whether a simulated run wrote any of the study's evidence
    synthetic: bool = False
    handoff: dict[str, Line] = Field(default_factory=dict)
    stages: list[StageRow] = Field(default_factory=list)
    deliverables: list[DeliverableRow] = Field(default_factory=list)


_BOARD_ROWS = {name: model for owner in workflows() for name, model in owner.board_rows.items()}
_BoardEvidence = create_model(
    "_BoardEvidence", __base__=_BoardDetails,
    **{name: (list[model], Field(default_factory=list)) for name, model in _BOARD_ROWS.items()})


class StudyBoard(_BoardEvidence):
    """One study opened: its card, the handoff (execution, last milestone, evidence,
    conclusion, decision), the stage ladder, the deliverables and evidence, what stands
    against trusting the answer, the spend and where to read further."""

    watch_events: list[dict] = Field(default_factory=list, exclude_if=lambda events: not events)
    deviations: list[dict] = Field(default_factory=list)
    open_findings: list[dict] = Field(default_factory=list)
    decisions: list[dict] = Field(default_factory=list)
    review: ReportReview = Field(default_factory=ReportReview)
    spend: Spend = Field(default_factory=Spend)
    links: dict[str, str] = Field(default_factory=dict)


def study_board(ctx, studies_root: Path) -> StudyBoard:
    """The board of the study ``ctx`` is in: its card, and the measured evidence, report
    status and spend as the report's own readers state them (``execution_digest``,
    ``review_snapshot``), read once with no backend to ask, so nothing is polled."""

    from myrmidon.core.mandate import project_allowance, read_mandate
    from myrmidon.core.simulation import read_protocol
    from myrmidon.execution.jobs import approval_spend, watch_records
    from myrmidon.orchestration.report import execution_digest, review_snapshot

    ws = ctx.workspace
    look = replace(ctx, backend=None)
    with _looking():
        card = _card(ws.root, studies_root, None, ctx=look)
        board = StudyBoard(**card.model_dump(), backend=getattr(ctx.config, "backend", ""),
                           sandbox=getattr(getattr(ctx.config, "sandbox", None), "mode", ""))
        if any(i.limits_evidence for i in card.attention):
            # The full evidence digest depends on protected files. Keep the independent
            # counts and terms already read from the ledger, mandate and job store.
            board.review.status = "unknown"
            board.spend = Spend(used=card.core_h_used, booked=card.core_h_booked,
                                ceiling=card.core_h_ceiling)
            return board
        try:
            view = LedgerView.read(ws)
        except (OSError, ValueError, ValidationError):
            return board
        board.session_sandboxes = list(dict.fromkeys(
            str(ev.params.get("sandbox", "")) for ev in ws.ledger.events()
            if ev.kind == SESSION_START))
        digest = execution_digest(look)
        board.watch_events = digest.get("watch_events", []) if digest else watch_records(ws)
        snapshot = review_snapshot(look, "post_analysis")
        spec = read_protocol(ws)
        mandate = read_mandate(ws)
    board.mandate_digest = mandate.digest[:12] if mandate is not None else ""
    board.synthetic = bool(digest.get("synthetic"))
    board.deliverables = [_deliverable_row(name, rec)
                          for name, rec in digest.get("deliverables", {}).items()]
    owner = workflow(spec.workflow.kind) if spec and spec.workflow else None
    if owner:
        for name, model in owner.board_rows.items():
            setattr(board, name, model.from_evidence(digest.get("claim_evidence", {})))
    board.deviations = digest.get("deviations", [])
    board.open_findings = digest.get("open_findings", [])
    board.stages = _stage_rows(ws, view, spec, _stored_jobs(ws) or [], board.open_findings)
    board.decisions = [{**{k: d.get(k) for k in ("category", "subject", "choice", "by", "event")},
                        "reason": (d.get("basis") or {}).get("says", "")}
                       for d in digest.get("decisions", [])]
    report = snapshot["report"]
    board.review = ReportReview(status=report["status"], path=report["path"],
                                evidence_digest=snapshot["digest"],
                                findings=report["findings"])
    board.spend = Spend(used=digest.get("core_h_used"), booked=digest.get("core_h_booked"),
                        in_flight=digest.get("core_h_in_flight"),
                        ceiling=digest.get("core_h_ceiling"))
    if grant := project_allowance(ws):
        board.allowance_digest = grant.digest
        spend = approval_spend(ws, grant, None, ctx.config.compute)
        board.spend = Spend(used=spend.used, booked=spend.total, in_flight=spend.in_flight,
                            ceiling=grant.ceiling_core_h)
    board.handoff = _handoff(board)
    if record := snapshot.get("workflow_record"):
        import json

        board.handoff["workflow"] = Line(text=json.dumps(record, separators=(",", ":")),
                                         source=record["event"])
    board.links = {"study": str(ws.root), "ledger": "myrmidon watch",
                   "report": report["path"] or "myrmidon report",
                   "mandate": "myrmidon plan show"}
    return board


def _stage_rows(ws: Workspace, view: LedgerView, spec, jobs: list, findings: list[dict]
                ) -> list[StageRow]:
    """Each protocol stage's latest run, its target length, as its checks the codes its
    collection surfaced and the open findings it raised (``open_findings``), and what the
    inspection of its run that stands states of its end."""
    from myrmidon.core.mandate import allowances
    from myrmidon.core.stage_run import StageRun
    from myrmidon.orchestration.report import stage_end

    rows = []
    grants = {a.digest for a in allowances(ws)}
    latest = {r.stage: r for r in run_positions(view, jobs)}
    stands = {r.stage: r for r in StageRun.all(ws)}
    for stage in spec.stages if spec is not None else []:
        run = latest.get(stage.name)
        end = stage_end(ws, view, stage, stands.get(stage.name))
        target = ", ".join(t for t in (f"{stage.steps} steps" if stage.steps else "",
                                       f"{stage.duration_ps:g} ps" if stage.duration_ps else "")
                           if t)
        rows.append(StageRow(name=stage.name, kind=stage.kind,
                             reached=run.state if run is not None else NOT_RUN,
                             allowance_digest=run.mandate if run and run.mandate in grants else "",
                             target=target, checks=list(dict.fromkeys(
                                 [*(run.findings if run else ()),
                                  *(f["id"] for f in findings
                                    if f.get("source_stage") == stage.name)])),
                             source=run.source_event if run is not None else None,
                             values=end["values"], window=end["window"],
                             values_reason=end["reason"]))
    return rows


#: why a collected stage's row states no end values, by ``report.py::stage_end``'s reason
_NOT_STATED = {
    "not_inspected": "no inspection of this run is recorded",
    "inspection_changed": "the inspection's record changed after it was written",
    "inspection_of_other_run": "the recorded inspection is of another run",
    "not_measured": "the inspection's record states none",
}


def stage_end_text(row: StageRow) -> str:
    """A stage's end values in words: each value with its label and unit, each quantity
    over the window a criterion asks with its time span and statistics, or why the row
    states none; "" for a stage with no run that stands."""
    said = [f"{v['label']} {_count(v['value'])}{' ' + v['unit'] if v['unit'] else ''}"
            for v in row.values]
    for m in row.window:
        if "not_measured" in m:
            said.append(f"{m['quantity']} over the closing {m['tail_fraction']} of the run "
                        f"not measured: {m['not_measured']}")
            continue
        units = m.get("units", {})
        stats = ", ".join(f"{k.replace('_', ' ')} {_count(m[k])}"
                          + (f" {units[k]}" if units.get(k) else "")
                          for k in ("mean", "standard_error", "effective_samples", "drift")
                          if m.get(k) is not None)
        said.append(f"{m['quantity']} over {_count(m['from_ps'])}–{_count(m['to_ps'])} ps "
                    f"(the closing {m['tail_fraction']} of the run): {stats}")
    if not said and row.values_reason in _NOT_STATED:
        return f"end values not stated: {_NOT_STATED[row.values_reason]}"
    return "; ".join(said)


def _deliverable_row(name: str, rec: dict) -> DeliverableRow:
    errors = [q["statistics"].get("standard_error") for q in rec.get("quantities", [])
              if "standard_error" in q.get("statistics", {})]
    return DeliverableRow(name=name, property=rec.get("property", ""),
                          stage=rec.get("stage", ""), measured=rec.get("measured", False),
                          quantities=rec.get("quantities", []), window=rec.get("window"),
                          uncertainty=errors[0] if errors else None,
                          frames=rec.get("frames"), source=rec.get("event", ""))


def _handoff(board: StudyBoard) -> dict[str, Line]:
    """The four questions in one line each, every line naming its record: what ran, what
    was measured, what is concluded, and who acts next. A stop with no record of its reason
    is said to be unknown."""
    ex = board.execution
    ran = (f"{board.stages_done}/{board.stages_total} stages collected"
           if board.stages_total is not None else "no protocol recorded")
    live = "; ".join(f"{j.stage or j.job_id} {j.state.lower()} ({j.job_id}, last check "
                     f"{j.observed_at or 'unknown'})" for j in ex.jobs)
    last = ex.last
    execution = Line(text=ran + (f"; {live}" if live else "") + (
        f". Last recorded: {last.what}{' of ' + last.stage if last.stage else ''} at {last.at}"
        if last else ". Nothing recorded yet"), source=last.event if last else "")
    owed, measured = board.evidence.owed, [d for d in board.deliverables if d.measured]
    said = [f"{d.name}: {_measured_text(d)}" for d in measured] + (
        ["owed: " + ", ".join(owed)] if owed else [])
    evidence = Line(text="; ".join(said) or "the protocol states no deliverable",
                    source=measured[-1].source if measured and not owed else "protocol.yaml")
    if board.review.status == "current":
        conclusion = Line(text=f"report current for the evidence as it stands "
                          f"({board.review.evidence_digest[:12]})", source=board.review.path)
    else:
        conclusion = Line(text=f"open: the report is {board.review.status}; nothing is "
                          "concluded from the runs alone", source=board.review.path)
    if board.attention:
        first = board.attention[0]
        decision = Line(text=f"{first.owner}: {first.kind} — {first.subject}"
                        + (f" (`{first.hint}`)" if first.hint else ""), source=first.source)
    elif board.state == "blocked":
        decision = Line(text=f"repair: {board.wait}")
    elif board.state == "running":
        decision = Line(text="none: jobs are in flight", source=ex.jobs[0].job_id
                        if ex.jobs else "")
    else:
        decision = Line(text="unknown: no record names a stop reason or who acts next")
    return {"execution": execution, "evidence": evidence, "conclusion": conclusion,
            "decision": decision}


# --- the situation a session is woken in ---------------------------------------------


def _names(items) -> str:
    return ", ".join(items) or "none"


def situation(ctx, purpose: str) -> str:
    """A short block of the study's recorded state, for the head of a request to a session
    that carries the study on: the stages collected and pending, the deliverables measured
    and owed, the findings open, the report and its path, the spend against the ceiling,
    whether the data is simulated, and ``purpose``, what this request is for. Read from the
    board, so it states what ``study_status`` states."""
    from myrmidon.core.studies import studies_dir

    if ctx.workspace is None:
        return f"SITUATION: no study is open yet.\nThis request is for: {purpose}\n\n"
    board = study_board(ctx, studies_dir(ctx))
    ex, ev, spend = board.execution, board.evidence, board.spend
    found = [f"{f['id']} on {f['stage']}" for f in board.open_findings]
    report = board.review.status + (f" ({board.review.path})" if board.review.path else "")
    return "\n".join([
        "SITUATION (recorded state of the study)",
        f"- stages collected: {_names(ex.collected)}; pending: {_names(ex.outstanding)}",
        f"- deliverables measured: {_names(ev.measured)}; outstanding: {_names(ev.owed)}",
        f"- findings open: {_names(found)}",
        f"- report: {report}",
        f"- core-hours: {_count(spend.used)} used, {_count(spend.booked)} booked, "
        f"{_count(spend.in_flight)} in flight, ceiling {_count(spend.ceiling)}",
        f"- data: {'simulated' if board.synthetic else 'from the engines'}",
        f"This request is for: {purpose}", "", ""])


#: the most characters of one line of a session's handoff (``handoff``): the latest items
#: that fit, the earlier ones counted with the call that reads them; the decisions' line
#: holds ``HANDOFF_DECISIONS``, as what the study decided outweighs older detail, and so
#: does the stages' line, which states each collected stage's end values
HANDOFF_LINE = 600
HANDOFF_DECISIONS = 3 * HANDOFF_LINE


def _latest(items: list[str], more: str, width: int = HANDOFF_LINE,
            each: int = HANDOFF_LINE // 2) -> str:
    kept: list[str] = []
    for item in reversed(items):
        item = one_line(item, each)
        if kept and len("; ".join([item, *kept])) > width:
            break
        kept.insert(0, item)
    left = len(items) - len(kept)
    return "; ".join([*([f"{left} earlier ({more})"] if left else []), *kept]) or "none"


def _stages_line(rows: list[StageRow]) -> str:
    """The stages in one line of ``HANDOFF_DECISIONS`` characters: each stage with a run,
    the latest of the protocol first, with how far it got and its end values
    (``stage_end_text``), as many as fit; then the count of the earlier ones with the call
    that reads them, and the count of the stages not run."""
    ran = [s for s in rows if s.reached != NOT_RUN]
    kept: list[str] = []
    for s in reversed(ran):
        item = one_line(f"{s.name} ({s.kind}): {s.reached}"
                        + (f", target {s.target}" if s.target else "")
                        + (f" [{said}]" if (said := stage_end_text(s)) else ""), HANDOFF_LINE)
        if kept and len("; ".join([*kept, item])) > HANDOFF_DECISIONS - 80:
            break
        kept.append(item)
    earlier, waiting = len(ran) - len(kept), len(rows) - len(ran)
    return "; ".join([*kept,
                      *([f"{earlier} earlier (study_status reads them)"] if earlier else []),
                      *([f"{waiting} not run"] if waiting else [])]) or "none"


def _mandate_line(ctx, spend: Spend) -> str:
    """The mandate in one line: its revision and whether an approval holds it, the ceiling
    with what is used, in flight and left of it, the criteria the claims are judged against
    and the watch terms in force."""
    from myrmidon.core import mandate as mandates
    from myrmidon.core.simulation import read_protocol
    from myrmidon.orchestration.report import criterion_value

    ws = ctx.workspace
    with _looking():
        mandate = mandates.read_mandate(ws)
        held = mandates.holding(ws) if mandate is not None else None
        spec = read_protocol(ws)
    if mandate is None:
        return "none"
    approved = held is not None and held.digest == mandate.digest
    used = (spend.used or 0) + (spend.in_flight or 0)
    left = mandate.ceiling_core_h - used
    criteria = ", ".join(f"{name} = {criterion_value(c.value)}"
                         for name, c in spec.criteria.criteria.items()) if (
        spec is not None and spec.criteria is not None) else ""
    watch = ", ".join(f"{k}={v}" for k, v in mandates.watch_view(mandate).items())
    return one_line(f"revision {mandate.revision}, {'approved' if approved else 'not approved'}; "
                    f"ceiling {_count(mandate.ceiling_core_h)} core-h: {_count(spend.used)} used, "
                    f"{_count(spend.in_flight)} in flight, {_count(left)} left; criteria: "
                    f"{criteria or 'none'}; watch terms: {watch or 'none'}", HANDOFF_LINE)


def handoff(ctx, review: list[str] | None = None) -> str:
    """The study as recorded, for the head of the first request of a new session that
    carries it on with none of the earlier sessions' messages; ``situation`` follows it with
    what is owed and open. The question, the mandate (``_mandate_line``), each comparison's
    planned design (``design_summary``), the workflow's record, the stages that ran, the latest
    first, with how far each got and its end values (``_stages_line``), the jobs not yet
    collected, the decisions recorded with the reason each states, the review of the
    proposal as the ledger records it (``_review_rows``) and ``review``, the issues of the
    last review as its caller recorded them. Read from the board, so it states what
    ``study_status`` states. The workflow bounds its own record. Other lines hold at most
    ``HANDOFF_LINE`` characters, the stages', decisions' and reviews' ``HANDOFF_DECISIONS``."""
    from myrmidon.core.mandate import design_summary
    from myrmidon.core.simulation import read_protocol
    from myrmidon.core.studies import studies_dir

    if ctx.workspace is None:
        return ""
    board = study_board(ctx, studies_dir(ctx))
    jobs = [f"{j.stage or j.job_id} {j.state.lower()} ({j.job_id})" for j in board.execution.jobs]
    decided = [f"{d['category']}/{d['subject']}: {d['choice']} ({d['by']}, {d['event']})"
               + (f", reason: {d['reason']}" if d.get("reason") else "")
               for d in board.decisions]
    with _looking():
        spec = read_protocol(ctx.workspace)
        reviewed = [row.removeprefix("- ") for row in _review_rows(ctx.workspace)]
    # what was declared before the runs first: it is what a line cut to its width keeps
    design = [facts["handoff"] for facts in design_summary(spec)[1]]
    record = board.handoff.get("workflow")
    return "\n".join([
        "STUDY RECORD (a new session: the messages of earlier sessions are not part of it)",
        f"- question: {one_line(board.question, HANDOFF_LINE)}",
        f"- mandate: {_mandate_line(ctx, board.spend)}",
        f"- design: {_latest(design, 'mandate_show reads them')}",
        *([f"- workflow: {record.text}"] if record else []),
        f"- stages: {_stages_line(board.stages)}",
        f"- jobs not collected: {_latest(jobs, 'study_ledger what=runs reads them')}",
        f"- decisions: "
        f"{_latest(decided, 'study_ledger what=decisions reads them', HANDOFF_DECISIONS)}",
        "- last review: " + _latest([*reviewed, *(review or [])],
                                    "study_ledger what=review reads them", HANDOFF_DECISIONS),
        "", ""])


# --- terminal text --------------------------------------------------------------------


def _count(value) -> str:
    return "?" if value is None else f"{value:g}" if isinstance(value, float) else str(value)


def _measured_text(d: DeliverableRow) -> str:
    """A measured deliverable as recorded: each quantity's statistics and unit (or that it
    is dimensionless), the window sampled and the uncertainty, unknown where not estimated."""
    values = "; ".join(
        f"{q.get('name')} " + ", ".join(f"{k} {v:g}" for k, v in q.get("statistics", {}).items())
        + (f" {q['unit']}" if q.get("unit") else " (dimensionless)") for q in d.quantities)
    window = (f"{d.window['start_ps']:g}–{d.window['end_ps']:g} ps sampled" if d.window
              else "window not recorded")
    error = "unknown" if d.uncertainty is None else f"{d.uncertainty:g}"
    return f"{values} · {window} · uncertainty {error}"


def render_cards(cards: list[StudyCard]) -> str:
    """The lab list: one row per study, attention first."""
    if not cards:
        return "no studies under the studies root (`myrmidon study create NAME` makes one)"
    lines = []
    for c in cards:
        flags = "".join(f for f, on in (("*", c.active), ("~", c.scratch)) if on)
        stages = f"{_count(c.stages_done)}/{_count(c.stages_total)} stages"
        evidence = (f"{_count(c.deliverables_measured)} measured, "
                    f"{_count(c.deliverables_owed)} owed")
        lines.append(f"{c.state:<9} {flags:<2} {c.path}  — {c.question}")
        lines.append(f"            {stages} · {evidence} · {_count(c.jobs_live)} live job(s)"
                     + (f" · {c.wait}" if c.wait else ""))
    return "\n".join(lines + ["", "* active  ~ scratch · jobs as last recorded; "
                              "`myrmidon status --study PATH` opens one"])


def render_attention(items: list[AttentionItem]) -> str:
    """The attention queue: each item, its record and the command that answers it."""
    if not items:
        return "nothing waits on you"
    return "\n".join(f"{i.kind:<8} {i.study}: {i.subject}\n         {i.source} · {i.owner}"
                     + (f" · {i.hint}" if i.hint else "") for i in items)


def render_board(board: StudyBoard, *, receipt=False) -> str:
    """The selected backend and the study's recorded state."""
    lines = [board.question or board.name, f"{board.path} · {board.state}"
             + (f" · mandate {board.mandate_digest}" if board.mandate_digest else "")]
    if board.allowance_digest:
        lines[-1] += f" · project allowance {board.allowance_digest[:12]}"
    if board.sandbox or board.session_sandboxes:
        ran = [m for m in board.session_sandboxes if m != "enforce"]
        lines.insert(0, f"Sandbox       {board.sandbox or 'not configured'}" + (
            f" · sessions here ran under {', '.join(board.session_sandboxes)}" if ran else ""))
    if board.backend:
        lines.insert(0, f"Backend       {board.backend}")
    for key in ("execution", "evidence", "workflow", "conclusion", "decision"):
        line = board.handoff.get(key)
        if line is not None:
            lines.append(f"{key.capitalize():<13} {line.text}"
                         + (f"  [{line.source}]" if line.source else ""))
    if board.attention:
        lines += ["", "WAITING ON YOU"]
        if receipt:
            lines += [f"  {i.kind} {i.source}: {i.hint}" for i in board.attention]
        else:
            lines.append(render_attention(board.attention))
    if board.stages:
        lines += ["", "STAGES"] + [f"  {s.name:<16} {s.reached}"
                                   + (f" · project allowance {s.allowance_digest[:12]}"
                                      if s.allowance_digest else "")
                                   + (f" · {s.target}" if s.target else "")
                                   + (f" · {', '.join(s.checks)}" if s.checks else "")
                                   + (f" · {said}" if (said := stage_end_text(s)) else "")
                                   for s in board.stages]
    if board.watch_events:
        from myrmidon.orchestration.report import watch_lines

        lines += ["", "RUNNING-JOB WATCH", *watch_lines(board.watch_events)]
    if board.deliverables:
        lines += ["", "EVIDENCE"]
        for d in board.deliverables:
            if not d.measured:
                lines.append(f"  {d.name:<16} owed ({d.property} over {d.stage})")
                continue
            lines.append(f"  {d.name:<16} {_measured_text(d)}  [{d.source}]")
    for name in _BOARD_ROWS:
        lines.extend(row.render() for row in getattr(board, name))
    lines += ["", "HONESTY", f"  report {board.review.status}"
              + (f" ({board.review.path})" if board.review.path else ""),
              f"  {len(board.deviations)} deviation(s), {len(board.open_findings)} open "
              f"finding(s), {len(board.decisions)} decision(s)",
              "", f"SPEND  {_count(board.spend.used)} used · {_count(board.spend.in_flight)} "
              f"in flight · {_count(board.spend.ceiling)} ceiling core-h",
              "", "jobs as last recorded (`myrmidon status --refresh` asks the backend); "
              "Ctrl-C never stops a cluster job; deeper: `myrmidon watch`, `myrmidon report`, "
              "`myrmidon plan show`"]
    return "\n".join(lines)


# --- the same reads as recorded steps, for the tools -----------------------------------


class LabRequest(BaseModel):
    all: bool = Field(default=False, description="every study under the studies root, "
                      "other projects' and those recording none too; default: this "
                      "project's")
    scratch: bool = Field(default=True, description="with the studies under _scratch/")


class StudyStatusRequest(BaseModel):
    path: str = Field(default="", description="the study's path, or its name under the "
                      "studies root; empty: the active study. Naming one does not make it "
                      "active.")


def _scope(ctx, request: LabRequest) -> dict:
    """The filters ``myrmidon studies`` applies from where it runs, from where the server
    runs: this project unless ``all``, and the study the active pointer names for it."""
    from myrmidon.core.studies import active_workspace_path, project_dir, studies_dir

    root = studies_dir(ctx)
    return {"ctx": ctx, "studies_root": root, "origin": None if request.all else str(project_dir()),
            "scratch": request.scratch, "active": active_workspace_path(root, Path.cwd())}


@recorded("study_list", navigation=True, needs_workspace=False)
def list_studies(ctx, request: LabRequest) -> Observation:
    """Every study as a card (``study_cards``), as ``myrmidon studies --json`` lists them;
    a read, kept off the ledger."""
    cards = study_cards(**_scope(ctx, request))
    return Observation(ok=True, record=False, summary=render_cards(cards),
                       console=[c.model_dump(mode="json") for c in cards])


@recorded("study_attention", navigation=True, needs_workspace=False)
def list_attention(ctx, request: LabRequest) -> Observation:
    """What waits on a person across the studies (``attention_items``), as ``myrmidon
    attention --json`` lists it; a read, kept off the ledger."""
    items = attention_items(**_scope(ctx, request))
    return Observation(ok=True, record=False, summary=render_attention(items),
                       console=[i.model_dump(mode="json") for i in items])


@recorded("study_status", navigation=True, needs_workspace=False)
def show_study(ctx, request: StudyStatusRequest) -> Observation:
    """One study's board (``study_board``), as ``myrmidon status --json`` shows it: the
    study named, opened for this read alone, else the active one; a read, kept off the
    ledger, that moves no pointer."""

    from myrmidon.core.studies import resolve_study_path, studies_dir

    root = studies_dir(ctx)
    ws = ctx.workspace
    if request.path:
        ws = Workspace.open(resolve_study_path(root, request.path))
    if ws is None:
        return failed("NO_STUDY", "no study is active and none was named",
                      hint="study_list names the studies; give one as path")
    board = study_board(replace(ctx, workspace=ws), root)
    obs = Observation(ok=True, record=False, summary=render_board(board),
                      console=board.model_dump(mode="json"))
    if ctx.tool_scope and board.attention and not any(
            i.limits_evidence or i.kind == "sealed" and i.source == INBOX_FILENAME
            for i in board.attention):
        # The receipt predates the workflow queue. Reuse the board's evidence and
        # restore only the fields affected by the queue and its rendering.
        with _looking():
            card = _card(ws.root, root, None, receipt=True)
        original = board.model_copy(update={"attention": card.attention, "state": card.state,
                                            "wait": card.wait, "handoff": board.handoff.copy()})
        original.handoff["decision"] = _handoff(original)["decision"]
        obs.recorded_fields = dict(summary=render_board(original, receipt=True),
                                   console=original.model_dump(mode="json"))
    return obs


ATOM_NAMES = ("Use A:GLY10.CA for a selected atom, protein A:10 CA for a built residue, "
              "or topology molecule#copy atom, e.g. LIG#1 C1, SOL#1 OW or NA#1 NA. "
              "Copies start at 1.")


class LedgerQueryRequest(BaseModel):
    what: Literal["findings", "review", "runs", "decisions", "digest", "atom_origin"] = Field(
        description="findings: those the stages' collections and inspections recorded, open "
        "or resolved; review: the pre-run review's points and what the researcher accepted "
        "of them; runs: each stage's run, job state, simulated or real data and core-hours; "
        "decisions: the choices recorded, by whom, and why; digest: one section of the "
        "execution digest whole, as JSON (without section: each section's name and size)")
    section: str = Field(default="", description="the digest's section (digest)")
    stage: str = Field(default="", description="only this stage's rows (findings, runs)")
    status: Literal["", "open", "resolved"] = Field(
        default="", description="only findings in this state")
    limit: int = Field(default=20, ge=1, le=100, description="the most rows returned")
    event: str = Field(default="", description="selection, build or extraction event (atom_origin)")
    output: str = Field(default="", description="structure or geometry on that event (atom_origin)")
    run: str = Field(default="", description="stage@root submission instead of event and output")
    atom: str = Field(default="", description=ATOM_NAMES)
    origin: Literal["position", "parameter"] = Field(
        default="position", description="Trace the coordinate or the parametrised atom row.")


def _mapped_output(ws, policy, event, layout, output, maps):
    """Check the map and its requested target against the producer's ledger entries."""
    from myrmidon.core.contracts import AtomMapping

    ref = next((a for a in event.outputs if a.role == "atom_mapping"
                and a.path == layout.get("mapping") and a.sha256 == layout.get("mapping_sha256")),
               None)
    if not ref:
        return None
    key = ref.path, ref.sha256
    if key not in maps:
        maps[key] = AtomMapping.read(policy.artifact(ref.path), ref.sha256)
    mapping = maps[key]
    if mapping.study != ws.root.name or mapping.producer != event.event_id:
        return None
    target = next((t for t in mapping.targets if t.target == output), None)
    if target is None:
        return None
    return mapping, target, ref


def _build_manifest(ws, policy, event, ref, mapping, digest: str, library):
    """Check the sealed layout and both endpoints before resolving a row."""
    from myrmidon.core.artifacts import sha256_cached
    from myrmidon.core.manifest import FileRead, mapped_manifest
    from myrmidon.core.simulation import PINNED_DIR
    from myrmidon.core.tool import Refused

    top = mapping.topology or next((a for a in event.outputs if a.role == "topology"), None)
    structure = mapping.targets[-1].target
    if not top or top not in event.outputs or structure not in event.outputs:
        return None
    pinned = ws.root / PINNED_DIR / f"{digest}.system.json" if digest else None
    manifest = mapped_manifest(ws, policy, top, structure, pinned=pinned)
    if not manifest or manifest.status != "resolved" or (digest and manifest.digest != digest):
        return None
    if any(sha256_cached(policy.artifact(a.path)) != a.sha256 for a in (top, structure)):
        return None
    # Local includes are staged independently of the original input files.
    for i, item in enumerate(manifest.files):
        if item.role != "include" or not item.sha256:
            continue
        path = Path(top.path).parent / item.path
        if path.is_absolute() and not path.is_relative_to(ws.root) and (
                i in mapping.inactive_includes or library and path.is_relative_to(library)):
            continue  # Unused conditional directive or installed force-field data.
        try:
            staged = policy.artifact(str(path))
        except Refused:
            # A protected dependency cannot certify the layout.
            return None
        if sha256_cached(staged) != item.sha256:
            return None
    if FileRead(role=ref.role, path=ref.path, sha256=ref.sha256) not in manifest.atom_mappings:
        return None
    return manifest


def _ordinal(manifest, atom, chains=None) -> int | None:
    from myrmidon.analysis.selection import SelectionFinding, resolve
    from myrmidon.core.manifest import NamedAtom

    if isinstance(atom, list):
        return atom[0] if len(atom) == 1 and manifest.atom(atom[0]) else None
    try:
        named = NamedAtom.model_validate(atom)
    except ValidationError:
        return None
    deposit = manifest.correspondence.get("deposit")
    if ":" in named.residue and deposit and deposit.status == "absent":
        # Without a deposit, a chain explicitly named in the topology qualifies
        # the structure's own residue numbers.
        chain, _, number = named.residue.partition(":")
        matches = [c.id for c in manifest.components
                   if c.kind == named.of and (chains or {}).get(c.id, c.chain) == chain and chain]
        if len(matches) != 1 or not number.isdigit():
            return None
        named = named.model_copy(update={"of": matches[0], "residue": number})
    found = resolve(manifest, named.selection())
    if isinstance(found, SelectionFinding):
        return None
    rows = found.atoms()
    return rows[0] if len(rows) == 1 else None


def _run_build(ws, policy, name: str, evidence: list[dict], *, snapshot=None, mapping=None):
    """Follow the root or extracted segment to the build supplying both compile inputs."""
    from itertools import takewhile

    from myrmidon.analysis.inspection import run_input_record
    from myrmidon.core.artifacts import sha256_cached
    from myrmidon.core.manifest import read_manifest
    from myrmidon.core.simulation import PINNED_DIR
    from myrmidon.core.stage_run import StageRun
    from myrmidon.execution.jobs import run_preparation, submit_stage

    submission = mapping.source_event if mapping else name.rpartition("@")[2]
    if not submission:
        return None
    if not snapshot:
        evidence.append(dict(event=submission, operation=submit_stage.step.name))
    run = StageRun.select_segment(ws, run=name, segment=submission,
                                  stage=snapshot.params.get("stage", "") if snapshot else "")
    if name and run.run_id != name:
        return None
    if snapshot:
        part, = run.segments
        if mapping.source not in snapshot.inputs:
            return None
        collected = ws.ledger.get(part.collection)
        for art in part.outputs:
            if art in snapshot.inputs:
                path = policy.artifact(art.path)
                evidence.append(dict(event=part.collection, operation=collected.tool,
                                     sha256=art.sha256, output=art.path))
                if sha256_cached(path) != art.sha256:
                    return None
        evidence.append(dict(event=submission, operation=submit_stage.step.name))
        for art in snapshot.inputs:
            if art == mapping.source or art in part.outputs:
                continue
            if (art not in (*part.inputs, *part.staged)
                    or sha256_cached(policy.artifact(art.path)) != art.sha256):
                return None
    held = run_preparation(ws, policy, run, extracted=mapping.source if mapping else None)
    if not held:
        return None
    prepared, launched = held
    evidence[-1]["sha256"] = launched.sha256
    evidence.append(dict(event=prepared.event_id, operation=prepared.tool, sha256=launched.sha256))
    record = run_input_record(ws, launched)
    digest = record.get("manifest")
    compiled = record.get("run_input", {})
    if (not prepared.result.atom_manifest or not digest or record.get("layout") != "verified"
            or compiled.get("sha256") != launched.sha256):
        return None
    checked = read_manifest(policy.artifact(f"{PINNED_DIR}/{digest}.system.json"))
    if not checked or checked.digest != digest:
        return None
    files = {a.role: a for a in prepared.inputs}
    structure, topology = files.get("structure"), files.get("topology")
    if not structure or compiled.get("structure") != str(ws.root / structure.path):
        return None
    earlier = takewhile(lambda ev: ev.event_id != prepared.event_id, ws.ledger.events())
    builds = [ev for ev in earlier if ev.ok and structure in ev.outputs
              and topology in ev.outputs]
    if len(builds) != 1:
        return None
    return builds[0], structure.path, prepared.result.atom_manifest, checked


def _atom_origin(ctx, request: LedgerQueryRequest) -> Observation:
    """Follow the named output through its recorded producers to the first gap."""
    from itertools import takewhile

    from myrmidon.analysis.snapshots import select_snapshots
    from myrmidon.core.access import SessionPolicy
    from myrmidon.core.artifacts import sha256_cached
    from myrmidon.core.contracts import MappedAtoms
    from myrmidon.core.lineage import kind_read
    from myrmidon.engines.facts import data_dir_of
    from myrmidon.engines.structure.prepare import (
        deposit_origins,
        select_structure,
        selected_ordinals,
    )

    target = (not request.event and not request.output if request.run
              else request.event and request.output)
    if not request.atom or not target:
        return failed("INVALID_PARAMS", "give an atom with a run or with an event and output",
                      hint=ATOM_NAMES)
    ws = ctx.workspace
    policy = SessionPolicy.of(ctx)
    policy.artifact(str(ws.ledger.path))
    evidence = []

    def answer(status, origins=(), **details):
        return Observation(ok=True, record=False, summary=f"Atom {request.origin} origin {status}",
                           status=status, origin=request.origin,
                           other_origin="parameter" if request.origin == "position" else "position",
                           origins=list(origins), evidence=evidence, **details)

    def unknown(reason):
        if not evidence:
            evidence.append(dict(event=request.event, operation=query_ledger.step.name))
        return answer("unknown", reason=reason)

    def pinned_input(path, digest):
        """Match both the file and its bytes, including project-relative pins."""
        from myrmidon.core.mandate import read_mandate
        from myrmidon.core.workspace import MANDATE_FILE

        policy.artifact(MANDATE_FILE)
        mandate = read_mandate(ws)
        if not mandate or not path or not digest:
            return None
        target = policy.artifact(path)
        return next((pin for pin in mandate.system_pins if pin.sha256 == digest
                     and ws.resolve(pin.path).resolve() == target), None)

    def recorded_input(event, parent):
        """A map can witness rows, but cannot by itself establish an input."""
        source = parent.source
        if source in event.inputs:
            return True
        return (parent.supplied and not parent.source_event
                and pinned_input(source.path, source.sha256) is not None)

    def supplied(source, rows):
        if not topology or any(sha256_cached(policy.artifact(a.path)) != a.sha256
                               for a in topology):
            return unknown("The supplied topology or an include could not be verified.")
        return answer("exact" if len(rows) == 1 else "ambiguous",
                      [dict(supplied=True, sha256=source.sha256, row=i) for i in rows])

    unresolved = "The name does not identify one atom. " + ATOM_NAMES

    name, atom = request.output, request.atom
    digest = ""
    topology = []
    maps = {}
    try:
        if request.run:
            build = _run_build(ws, policy, request.run, evidence)
            if not build:
                return unknown("The run could not be linked to a verified preparation and build.")
            event, name, digest, _ = build
        else:
            event = ws.ledger.get(request.event)
        seen = set()
        while event and event.ok and (event.event_id, name) not in seen:
            seen.add((event.event_id, name))
            after = policy.artifact(name)
            hop = dict(event=event.event_id, operation=event.tool, output=name)
            evidence.append(hop)
            layout = next((r for r in event.layouts if r.get("output") == name), None)
            output = next((a for a in event.outputs if a.path == name
                           and a.role in ("structure", "geometry", "itp", "bonded_structure")),
                          None)
            if not layout or not output or output.sha256 != layout.get("sha256"):
                return unknown("The event has no matching output and atom layout.")
            if sha256_cached(after) != output.sha256:
                return unknown("The output digest differs from the recorded digest.")
            hop["sha256"] = output.sha256
            if layout.get("relation") == "preserves":
                name, sha = layout.get("source"), layout.get("source_sha256")
                source = next((a for a in event.inputs if a.role == "structure"
                               and a.path == name and a.sha256 == sha), None)
                starting = layout.get("supplied") and isinstance(atom, list)
                if source is None and starting:
                    source = pinned_input(name, sha)
                if source is None or sha256_cached(policy.artifact(name)) != source.sha256:
                    return unknown("The preserved input or its digest could not be verified.")
                hop["source"] = name
                if starting:
                    return supplied(source, atom)
                parent = ws.ledger.producer(source, before=event.event_id)
                event = ws.ledger.get(parent) if parent else None
                continue
            if layout.get("relation") != "mapped":
                return unknown("The operation recorded no atom correspondence for this output.")
            held = _mapped_output(ws, policy, event, layout, output, maps)
            if held is None:
                return unknown("The atom map does not match the recorded producer and output.")
            mapping, target, ref = held
            hop["sha256"] = ref.sha256
            if request.origin == "parameter" and topology and mapping.topology:
                # A structure may have been paired with another export's topology.
                # Follow only the parameter file actually pinned by the consumer.
                pinned = {(a.path, a.sha256) for a in topology}
                if ((mapping.topology.path, mapping.topology.sha256) not in pinned
                        or mapping.molecule and not any(
                            a.role == "topology" and (a.path, a.sha256) in pinned
                            for a in event.outputs)):
                    return unknown("The build used a different parameter file.")
                topology = []
            if event.tool == select_snapshots.step.name:
                build = _run_build(ws, policy, event.params.get("run", ""), evidence,
                                   snapshot=event, mapping=mapping)
                if not build:
                    return unknown("The snapshot could not be linked to a verified run.")
                event, name, digest, compiled = build
                source = _ordinal(compiled, atom)
                if not source:
                    return unknown(unresolved)
                if compiled.n_atoms != mapping.source_atoms:
                    return unknown("The snapshot and run have different atom counts.")
                ordinal = target.permuted_ordinal(source)
                if not ordinal or target.sources(ordinal) != [source]:
                    return unknown("The recorded permutation does not identify one source row.")
                hop.update(ordinal=ordinal, source=mapping.source.path, source_ordinal=source)
                atom = [source]
                continue
            if event.tool == select_structure.step.name:
                if not recorded_input(event, mapping):
                    return unknown("The selection source is missing from the recorded inputs.")
                before = policy.artifact(mapping.source.path)
                if sha256_cached(before) != mapping.source.sha256:
                    return unknown("The selection source digest has changed.")
                ordinals = selected_ordinals(after, target, atom)
                if not ordinals:
                    return unknown(unresolved)
                supported = [target.sources(i) for i in ordinals]
                if supported == [[]]:
                    return answer("created", [dict(event=event.event_id, output=name,
                                                   ordinal=ordinals[0])])
                if not all(supported):
                    return unknown("The selection has no complete correspondence for these rows.")
                rows = [row for group in supported for row in group]
                earlier = takewhile(lambda ev, stop=event.event_id: ev.event_id != stop,
                                    ws.ledger.events())
                writers = [ev for ev in earlier if ev.ok and any(
                    a.path == mapping.source.path for a in ev.outputs)]
                if mapping.supplied and not writers and not mapping.source_event:
                    origins = deposit_origins(before, mapping, rows)
                    break
                if (len(writers) != 1 or writers[0].event_id != mapping.source_event
                        or mapping.source not in writers[0].outputs):
                    return unknown("The selection source has no unique matching producer.")
                hop["source"] = name = mapping.source.path
                event, atom = writers[0], rows
                continue
            if mapping.molecule:
                # The single-molecule export is checked as a pair. Neither file
                # alone establishes the correspondence of its atom indices.
                if any(t.target not in event.outputs or
                       sha256_cached(policy.artifact(t.target.path)) != t.target.sha256
                       for t in mapping.targets):
                    return unknown("The recorded molecular products could not be verified.")
                ordinals = atom if isinstance(atom, list) else [
                    i for i, label in enumerate(mapping.atom_names, 1)
                    if atom == f"{mapping.molecule}#1 {label}"]
                if (not ordinals or isinstance(atom, str) and len(ordinals) != 1
                        or any(not 1 <= i <= len(mapping.atom_names) for i in ordinals)):
                    return unknown(unresolved)
            else:
                manifest = _build_manifest(ws, policy, event, ref, mapping, digest,
                                           data_dir_of(ctx.engines))
                if manifest is None:
                    return unknown("The system layout or its recorded files could not be verified.")
                ordinal = _ordinal(manifest, atom, mapping.chains)
                if ordinal is None:
                    return unknown(unresolved if isinstance(atom, str) else
                                   "The source rows do not resolve to one atom in this layout.")
                ordinals = [ordinal]
            ordinal = ordinals[0]
            if len(ordinals) == 1:
                hop["ordinal"] = ordinal
            if target.copy_of:
                if target.copy_of not in event.outputs or target.copy_of.sha256 != output.sha256:
                    return unknown("The recorded copy does not match its original.")
                hop["source"] = name = target.copy_of.path
                hop["source_ordinal"] = ordinal
                atom = [ordinal]
                continue
            parameter_rows = request.origin == "parameter" and target.parameters is not None
            if parameter_rows:
                target = MappedAtoms(target=output, ranges=target.parameters)
            elif ordinal in target.copied:
                hop["copied_row"] = target.copied[ordinal]
            supported = [target.sources(i) for i in ordinals]
            if any(group is None for group in supported):
                return unknown("The map has no correspondence for this row.")
            rows = sorted({row for group in supported for row in group})
            if len(ordinals) > 1 and not all(supported):
                if rows:
                    return unknown("The rows mix added and retained atoms.")
                return answer("ambiguous", [dict(event=event.event_id, output=name, ordinal=i)
                                            for i in ordinals])
            block = target.block(ordinal)
            parent = block.parent if block and block.parent else mapping
            source = parent.source
            internal = parent.source_event == event.event_id
            if not (source in event.outputs if internal else recorded_input(event, parent)):
                return unknown("The map source is missing from the recorded artifacts.")
            if sha256_cached(policy.artifact(source.path)) != source.sha256:
                return unknown("The source digest has changed.")
            if not rows:
                if ordinal in target.replacements:
                    hop["replaces"] = dict(source=source.path, span=target.replacements[ordinal])
                return answer("created", [dict(event=event.event_id, output=name, ordinal=ordinal)])
            hop["source"] = name = source.path
            if len(rows) == 1:
                hop["source_ordinal"] = rows[0]
            atom = rows
            # One map can describe several intermediate products. Use its pin
            # until the trail crosses into a different map.
            if not internal or not any(t.target == source for t in mapping.targets):
                digest = ""
            if not internal:
                # A preceding order-preserving operation can predate the first
                # pairing with a topology. Keep that pair across those copies.
                topology = [a for a in event.inputs if a.role in ("topology", "topology.include")
                            and source.role == "structure"]
                if request.origin == "parameter" and any(
                        sha256_cached(policy.artifact(a.path)) != a.sha256 for a in topology):
                    return unknown("The input topology or an include could not be verified.")
                if parent.supplied and not parent.source_event:
                    if Path(source.path).suffix.lower() == ".pdb":
                        origins = deposit_origins(policy.artifact(source.path), parent, rows)
                        for origin in origins:
                            origin["supplied"] = True
                        break
                    if mapping.molecule:
                        return answer("exact" if len(rows) == 1 else "ambiguous",
                                      [dict(supplied=True, sha256=source.sha256, row=i)
                                       for i in rows])
                    return supplied(source, rows)
                if not parent.source_event:
                    return unknown("No supplied origin or unique producer was recorded.")
                role = "itp" if kind_read(event.tool, source.role) == "itp" else "structure"
                event = ws.ledger.get(parent.source_event)
                written = (source if source.role == "bonded_structure" else
                           source.model_copy(update={"role": role}))
                if not event or written not in event.outputs:
                    return unknown("The recorded producer did not write this source.")
        else:
            if not evidence:
                evidence.append(dict(event=request.event,
                                     operation=event.tool if event else query_ledger.step.name))
            return unknown("The producing event is missing, unsuccessful or repeated.")
    except OSError:
        return unknown("A recorded file could not be read.")
    except ValueError:
        return unknown("The recorded correspondence is invalid or its digest has changed.")
    if not origins:
        return unknown("The source rows could not be verified in the deposit.")
    return answer("exact" if len(origins) == 1 else "ambiguous", origins)


def one_line(text, width: int = 300) -> str:
    """``text`` on one line of at most ``width`` characters, its cut marked."""
    text = " ".join(str(text or "").split())
    return text if len(text) <= width else text[:width - 1] + "…"


def _review_rows(ws: Workspace) -> list[str]:
    """The review of the proposal the ledger records (``core/mandate.py::proposal_review``):
    its decision with whose acceptance of its points and the reason given, each finding,
    and each later review not accepted with its findings; [] where none is recorded."""
    from myrmidon.core import mandate as mandates

    mandate = mandates.read_mandate(ws)
    review = mandates.proposal_review(ws, mandate) if mandate is not None else None
    if review is None:
        return []
    said = review["accepted"]
    head = f"review {review['event']}: {review['decision']}"
    if said is not None:
        head += (f"; the researcher {said['approver']} accepted its points "
                 f"({said['event']}): {one_line(said['reason'])}")
    later = [row for ev in review["later"] for row in (
        f"later review {ev['event']}: {ev['decision']}, not accepted",
        *(f"- {one_line(point)}" for point in ev["findings"]))]
    return [head, *(f"- {one_line(point)}" for point in review["findings"]), *later]


def _ledger_rows(ctx, request: LedgerQueryRequest) -> tuple[list[str], list[str]]:
    """(the rows asked for, notes after them), read from the readers the board and the
    report use, so that no second account of the study stands beside theirs."""

    from myrmidon.core.simulation import read_protocol
    from myrmidon.orchestration.report import decision_rows, execution_digest, finding_rows

    ws = ctx.workspace
    if request.what == "digest":
        import json

        # the digest the workflow's request summarises (``digest_summary``), so that each
        # section is as long as ``section_chars`` states
        with _looking():
            digest = execution_digest(replace(ctx, backend=None), (
                ctx.operator_events() if ctx.operator_events else ()))
        if request.section in digest:
            return [json.dumps(digest[request.section], default=str)], []
        sizes = "; ".join(f"{name} ({len(json.dumps(value, default=str))} characters)"
                          for name, value in digest.items())
        return ([f"sections: {sizes}"] if digest else []), (
            [f"no section {request.section!r}"] if request.section and digest else [])
    view, spec = LedgerView.read(ws), read_protocol(ws)
    if request.what == "review":
        rows = _review_rows(ws)
        return rows, [] if rows else ["no review of the proposal is recorded"]
    if request.what == "decisions":
        rows = decision_rows(view.events)[1]
        return [f"{d['event']} {d['category']}/{d['subject']}: {one_line(d['choice'])} "
                f"({d['by']}{', superseded' if d.get('superseded') else ''})"
                + (f" — {one_line(d['basis']['says'])}" if d.get("basis", {}).get("says") else "")
                for d in rows], []
    if spec is None:
        return [], ["the study records no protocol"]
    stages = [s.name for s in spec.stages if request.stage in ("", s.name)]
    if request.what == "findings":
        rows = [r for r in finding_rows(view, spec) if r["stage"] in stages
                and request.status in ("", r["status"])]
        return [f"{r['status']} {r['id']} on {r['stage']} ({r['severity']}, {r['event']}): "
                f"{one_line(r['message'])}" for r in rows], []
    with _looking():
        digest = execution_digest(replace(ctx, backend=None))
    jobs = _stored_jobs(ws) or []
    latest = {r.stage: r for r in run_positions(view, jobs)}
    facts = {row["stage"]: row for row in digest.get("stages", [])}
    rows = []
    for name in stages:
        run, row = latest.get(name), facts.get(name, {})
        data = ("simulated" if row.get("synthetic") else "engine") if row else "unknown"
        rows.append(f"{name}: {run.state if run else 'not run'}"
                    + (f" (job {run.job_id})" if run and run.job_id else "")
                    + f"; data {data}; reached {row.get('reached', '—')}; "
                    f"{_count(row.get('core_h_booked'))} core-h booked")
    spend = f"core-h: {_count(digest.get('core_h_used'))} used, " \
            f"{_count(digest.get('core_h_booked'))} booked, " \
            f"{_count(digest.get('core_h_in_flight'))} in flight, " \
            f"ceiling {_count(digest.get('core_h_ceiling'))}"
    return rows, [spend] if digest else []


@recorded("study_ledger", navigation=True, isolated_read=lambda p: p.get("what") == "atom_origin")
def query_ledger(ctx, request: LedgerQueryRequest) -> Observation:
    """A bounded, read-only look at what the study's ledger records of one kind, from the
    readers the report and the board use (``finding_rows``, ``proposal_review``,
    ``run_positions`` and the execution digest, ``decision_rows``); a read, kept off the
    ledger."""
    if request.what == "atom_origin":
        with _looking():
            return _atom_origin(ctx, request)
    rows, notes = _ledger_rows(ctx, request)
    kept = rows[-request.limit:]
    if len(kept) < len(rows):
        notes = [f"{len(rows) - len(kept)} earlier row(s) left out: narrow with stage= or "
                 "status=, or raise limit", *notes]
    text = "\n".join([*kept, *notes]) or f"no {request.what} recorded"
    return Observation(ok=True, record=False, summary=text)
