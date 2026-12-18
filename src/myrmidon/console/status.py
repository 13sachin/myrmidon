"""Show the records of the session's study at the requested depth."""

from dataclasses import replace
from typing import Literal

from pydantic import BaseModel, Field

from myrmidon.console.contract import VERBS, Action, Out, Thing
from myrmidon.console.session import session
from myrmidon.core.mandate import schema_refusal
from myrmidon.core.simulation import read_protocol
from myrmidon.core.studies import studies_dir
from myrmidon.core.tool import ToolContext, no_study
from myrmidon.execution.jobs import stage_start
from myrmidon.orchestration.lab import StudyBoard, StudyCard, study_board, study_card


class StatusRequest(BaseModel, extra="forbid"):
    depth: Literal["brief", "full"] = Field(
        "brief", description="Full adds stage records, deliverables, report review and spend.")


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

    def state():
        nonlocal card
        if ws is None:
            return {"study": None}
        # Use the same read as show. Describe and refusals take a fresh look.
        current, card = card or study_card(ws.root, studies_dir(ctx)), None
        # Inbox questions and diagnostics can quote arbitrary text.
        wait = ""
        if current.attention:
            wait = current.attention[0].source
        elif current.state == "blocked":
            problem = schema_refusal(ws)
            wait = problem.means if problem else current.wait
        elif current.wait:
            wait = "The study records could not be read."
        return dict(study=".", lifecycle=current.state, wait=wait)

    def show(args):
        nonlocal card
        if ws is None:
            return Out(findings=tuple(no_study("status").findings))
        root = studies_dir(ctx)
        card = study_board(ctx, root) if args.depth == "full" else study_card(ws.root, root)
        values = _work(card, ctx)
        if isinstance(card, StudyBoard):
            return Out(values={**values, **_details(card)}, units={"spend": "core-h"})
        return Out(values=values)

    return Thing("status", {
        "show": Action("Show the study's outstanding work, waits, jobs and latest milestone.",
                       show, StatusRequest, valid={}, refused={"depth": "other"}),
        **dict.fromkeys(VERBS - {"show", "describe"}, "Status only reads recorded study facts."),
    }, state={}, ctx=ctx, read_state=state, read_cost=accounting.read_cost, show_paths=False)
