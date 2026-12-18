"""Show the records of the session's study at the requested depth."""

from dataclasses import replace
from typing import Literal

from pydantic import BaseModel, Field

from myrmidon.console.contract import VERBS, Action, Out, Thing
from myrmidon.console.session import session
from myrmidon.core.access import SessionPolicy, authorize, visible
from myrmidon.core.mandate import read_mandate
from myrmidon.core.simulation import read_protocol
from myrmidon.core.studies import studies_dir
from myrmidon.core.tool import ToolContext, no_study
from myrmidon.core.workspace import MANDATE_FILE, PROTOCOL_FILE, STATE_DIRNAME, STUDY_RECORDS
from myrmidon.execution.jobs import stage_start
from myrmidon.execution.jobstore import JOBSTORE_FILENAME
from myrmidon.orchestration.lab import StudyBoard, StudyCard, study_board, study_card


class StatusRequest(BaseModel, extra="forbid"):
    depth: Literal["brief", "full"] = Field(
        "brief", description="Full adds stage records, deliverables, report review and spend.")


def _read(ctx: ToolContext, *, full=False) -> StudyCard | None:
    """Confine records before checking seals, which themselves read the protocol.
    Retain the session's full policy for seals shared with other studies.
    """
    ws = ctx.workspace
    own = SessionPolicy(study=ws.root)
    records = [ws.root / name for name in STUDY_RECORDS]
    records.append(ws.root / STATE_DIRNAME / JOBSTORE_FILENAME)
    for path in records:
        authorize(own, path, "read")
    policy = SessionPolicy.of(ctx)
    if not all(visible(policy, path) for path in records):
        return None
    mandate = read_mandate(ws)
    for pin in mandate.system_pins if mandate else ():
        path = ws.resolve(pin.path)
        if path.exists():
            authorize(own, path, "read")

    def show_pin(name):
        return visible(policy, ws.resolve(name))

    root = studies_dir(ctx)
    return (study_board(ctx, root, show_pin=show_pin) if full
            else study_card(ws.root, root, show_pin=show_pin))


def _work(card: StudyCard, ctx: ToolContext) -> dict:
    """Show outstanding work and its recorded dependencies. No submission is tested."""
    pending = card.execution.outstanding
    spec = read_protocol(ctx.workspace) if pending else None
    waits = {name: parent for name in pending
             if (parent := stage_start(ctx, spec, name).prerequisite) in pending}
    return dict(stages_done=card.stages_done, stages_total=card.stages_total,
                outstanding=pending, waits_for=waits, owed=card.evidence.owed,
                jobs_live=card.jobs_live, jobs=[job.model_dump() for job in card.execution.jobs],
                last=card.execution.last.model_dump() if card.execution.last else None,
                last_event_at=card.last_event_at, report=card.report,
                attention=[item.model_dump(include={"kind", "owner", "source", "since"})
                           for item in card.attention])


def _details(board: StudyBoard) -> dict:
    return dict(stages=[row.model_dump(include={"name", "kind", "reached", "target", "source",
                                                "checks"}) for row in board.stages],
                deliverables=[row.model_dump(include={"name", "stage", "measured", "source"})
                              for row in board.deliverables],
                review=board.review.status, synthetic=board.synthetic,
                spend=board.spend.model_dump())


def status(ctx: ToolContext, **counters) -> Thing:
    """Read the study and its recorded charges without consulting a scheduler."""
    ctx = replace(ctx, backend=None)
    accounting = session(ctx, **counters)
    ws = ctx.workspace
    card = None

    def state(out):
        nonlocal card
        if ws is None:
            return {"study": None}
        # Describe and refusals read the same records as show.
        current, card = card, None
        try:
            current = current or _read(ctx)
            unread = (current is None or current.jobs_live is None or current.state == "unknown"
                      or current.stages_total is None and (ws.root / PROTOCOL_FILE).exists()
                      or (ws.root / MANDATE_FILE).exists() and read_mandate(ws) is None)
        except Exception:
            unread = True
        if unread:
            failure = Out.raised("status", "STUDY_VIEW_FAILED")
            out.values.update(failure.values)
            out.messages = failure.messages
            out.findings = (*failure.findings, *out.findings)
            lifecycle = "blocked" if current and current.state == "blocked" else "unknown"
            return dict(study=".", lifecycle=lifecycle, wait=failure.messages[0])
        wait = current.attention[0].source if current.attention else current.wait
        return dict(study=".", lifecycle=current.state, wait=wait)

    def show(args):
        nonlocal card
        if ws is None:
            return Out(findings=tuple(no_study("status").findings))
        card = _read(ctx, full=args.depth == "full")
        if card is None:
            return Out()
        values = _work(card, ctx)
        if isinstance(card, StudyBoard):
            return Out(values={**values, **_details(card)}, units={"spend": "core-h"})
        return Out(values=values)

    return Thing("status", {
        "show": Action("Show the study's outstanding work, waits, jobs and latest milestone.",
                       show, StatusRequest, valid={}, refused={"depth": "other"}),
        **dict.fromkeys(VERBS - {"show", "describe"}, "Status only reads recorded study facts."),
    }, state={}, ctx=ctx, read_state=state, read_cost=accounting.read_cost, show_paths=False)
