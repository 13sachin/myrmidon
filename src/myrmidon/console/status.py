"""Show the records of the session's study at the requested depth."""

from dataclasses import replace
from typing import Literal

from pydantic import BaseModel, Field

from myrmidon.console.contract import Action, Out, Thing
from myrmidon.console.session import approval_visible, session
from myrmidon.core.access import SessionPolicy, authorize, visible
from myrmidon.core.artifacts import memory_hashes
from myrmidon.core.mandate import pinned_changes, read_mandate
from myrmidon.core.simulation import read_protocol
from myrmidon.core.studies import studies_dir
from myrmidon.core.tool import ToolContext, no_study
from myrmidon.core.workspace import MANDATE_FILE, PROTOCOL_FILE, STATE_DIRNAME, STUDY_RECORDS
from myrmidon.execution.jobs import stage_start
from myrmidon.execution.jobstore import JOBSTORE_FILENAME
from myrmidon.orchestration.lab import StudyBoard, StudyCard, show_study, study_board, study_card

_FULL = {
    "stages": {"__all__": {"name", "kind", "reached", "target", "source", "checks"}},
    "deliverables": {"__all__": {"name", "stage", "measured", "source"}},
    "review": {"status"},
    "synthetic": True,
    "spend": True,
}


class StatusRequest(BaseModel, extra="forbid"):
    depth: Literal["brief", "full"] = Field(
        "brief", description=f"Full adds {', '.join(_FULL)}.")


def _read(ctx: ToolContext, *, full=False, changed=None) -> StudyCard | None:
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

    def show_file(path):
        return visible(own, path) and visible(policy, path)

    if not approval_visible(ctx):
        # A visible pin can still explain a change without verifying the approval.
        if changed is not None and (mandate := read_mandate(ws)):
            with memory_hashes():
                changed.extend(pinned_changes(ws, mandate, show_file=show_file))
        return None

    root = studies_dir(ctx)
    return (study_board(ctx, root, show_file=show_file) if full
            else study_card(ws.root, root, show_file=show_file))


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
    values = board.model_dump(include=_FULL)
    values["review"] = values["review"]["status"]
    return values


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
        changed = []
        try:
            current = current or _read(ctx, changed=changed)
            unread = (current is None or current.jobs_live is None or current.state == "unknown"
                      or current.stages_total is None and (ws.root / PROTOCOL_FILE).exists()
                      or (ws.root / MANDATE_FILE).exists() and read_mandate(ws) is None)
        except Exception:
            unread = True
        if unread:
            if out.values.get("provenance_id"):
                out.view_failed()
                return dict(study=".", lifecycle="unknown")
            failure = Out.raised("status", "STUDY_VIEW_FAILED")
            out.values.update(failure.values)
            out.messages = failure.messages
            out.findings = (*failure.findings, *out.findings)
            lifecycle = "blocked" if current and current.state == "blocked" else "unknown"
            wait = "Changed input: " + ", ".join(changed) if changed else failure.messages[0]
            return dict(study=".", lifecycle=lifecycle, wait=wait)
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
        "show": Action(__doc__, show, StatusRequest, valid=StatusRequest().model_dump(),
                       refused=dict.fromkeys(StatusRequest.model_fields)),
    }, state={}, ctx=ctx, read_state=state, read_cost=accounting.read_cost,
        steps=(show_study.step,), show_paths=False)
