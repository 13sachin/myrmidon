"""The lab read: every study under the studies root as one card, what waits on a person
across them, and one study's board.

Everything here is read from each study's own records: its manifest, ledger, protocol,
mandate, inbox and job store as last looked at. No model is asked, the scheduler is never
polled, and nothing is written: the job store is opened read-only, the hashes read are kept
in memory, and the active-study pointer is read and never moved. A count that a record
cannot give is None, never a zero.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, ValidationError

from myrmidon.core.artifacts import KEEP_HASHES
from myrmidon.core.studies import SCRATCH_DIRNAME, iter_workspaces
from myrmidon.core.workspace import Workspace, of_project
from myrmidon.errors import WorkspaceError
from myrmidon.orchestration.position import LedgerView, deliverable_measurement, run_positions

#: the states of a study, in the order the lab lists them
State = Literal["needs_you", "running", "blocked", "idle", "ready", "draft", "unknown",
                "reported"]
#: the guided designs a protocol states, by the field that states each
PIPELINES = ("active_site", "force_matching", "cryoem_pose")
#: what a run's latest state reads once its collection succeeded (``run_positions``)
COLLECTED = "collected, unmeasured"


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


def study_card(root: Path, studies_root: Path, *, active: Path | None = None) -> StudyCard:
    """The study at ``root`` as one card, from cheap reads of its records: no full digest,
    no review, no scheduler. ``active`` is the study the active pointer names for the
    caller's project. A study whose records cannot be read is a card in state ``unknown``
    whose ``wait`` says why."""
    with _looking():
        return _card(root, studies_root, active)


def _card(root: Path, studies_root: Path, active: Path | None) -> StudyCard:
    from myrmidon.core.mandate import approvals, read_mandate
    from myrmidon.core.simulation import read_protocol
    from myrmidon.execution.jobs import spent_under_mandates
    from myrmidon.orchestration.report import write_study_report

    rel = _relative(root, studies_root)
    card = StudyCard(path=rel, name=root.name, scratch=Path(rel).parts[:1] == (SCRATCH_DIRNAME,),
                     active=active is not None and active.resolve() == root.resolve(),
                     origin="", question="", pipeline=[])
    try:
        ws = Workspace.open(root)
        view = LedgerView.read(ws)
    except (WorkspaceError, OSError, ValueError, ValidationError) as exc:
        card.wait = f"the study cannot be read: {exc}"
        return card
    meta = ws.meta
    mandate, spec = read_mandate(ws), read_protocol(ws)
    card.name = str(meta.get("name") or root.name)
    card.origin = ws.origin
    card.question = mandate.question if mandate is not None else str(meta.get("description", ""))
    card.pipeline = [p for p in PIPELINES if spec is not None and getattr(spec, p) is not None
                     ] or ["open"]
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
    if mandate is not None:
        card.core_h_ceiling = mandate.ceiling_core_h
    jobs = _stored_jobs(ws)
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
    return card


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
                active: Path | None = None) -> list[StudyCard]:
    """A card for every study under ``studies_root`` (``iter_workspaces``): those made from
    the project ``origin`` names, or with ``origin`` None every study, a foreign one or one
    recording no origin included; ``scratch`` False leaves out those under ``_scratch``."""
    cards = []
    for root in iter_workspaces(studies_root):
        if origin is not None and not of_project(root, origin):
            continue
        if not scratch and Path(_relative(root, studies_root)).parts[:1] == (SCRATCH_DIRNAME,):
            continue
        cards.append(study_card(root, studies_root, active=active))
    return cards
