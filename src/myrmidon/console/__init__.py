"""Things a session can inspect and operate."""

from collections.abc import Collection

from myrmidon.console.contract import RESEARCHER_ONLY, Answer, Did, Out
from myrmidon.console.design import design
from myrmidon.console.machine import machine
from myrmidon.console.script import script
from myrmidon.console.session import session
from myrmidon.console.stage import stage
from myrmidon.console.status import status
from myrmidon.core.tool import ToolContext
from myrmidon.core.validation import Precondition

THINGS = {"session": session, "script": script, "status": status, "design": design,
          "stage": stage, "machine": machine}


def ask(ctx: ToolContext, thing: str, action: str, arguments: dict, *,
        available: Collection[str], **counters) -> Answer:
    """Resolve a request within the things this session offers."""
    names = sorted(THINGS.keys() & available)
    if thing not in names:
        accounting = session(ctx, **counters)
        details = dict(received=thing, expected=names)
        steps = {f"{name} describe": None for name in names}
        suggestion = next(iter(steps), None)
        if action in RESEARCHER_ONLY:
            details["who"] = "researcher"
            steps[action] = RESEARCHER_ONLY[action]
        finding = Precondition(
            id="THING_UNAVAILABLE",
            message=RESEARCHER_ONLY.get(action, f"This session does not offer {thing!r}."),
            details=details, suggestion=suggestion)
        out = Out(findings=(finding,))
        return Answer.present(ctx, Did(thing, action, arguments), out, accounting.state,
                              accounting.read_cost(action, out), steps)

    subject = THINGS[thing](ctx, **counters)
    subject.actions.update(RESEARCHER_ONLY)
    answer = subject.ask(action, **arguments)
    if action == "describe" and not answer.out.findings:
        answer.out.values["things"] = names
    return answer
