"""Things a session can inspect and operate."""

from collections.abc import Collection
from types import MappingProxyType

from myrmidon.console.contract import RESEARCHER_ONLY, Answer, Did, Out
from myrmidon.console.script import script
from myrmidon.console.session import session
from myrmidon.core.tool import ToolContext
from myrmidon.core.validation import Precondition, received_value

THINGS = {"session": session, "script": script}


def ask(ctx: ToolContext, thing: str, action: str, arguments: dict, *,
        available: Collection[str], **counters) -> Answer:
    """Resolve a request within the things this session offers."""
    names = sorted(THINGS.keys() & available)
    if thing not in names:
        accounting = session(ctx, **counters)
        details = dict(received=thing, expected=names)
        steps = {f"{name} describe": None for name in names}
        if action in RESEARCHER_ONLY:
            details["who"] = "researcher"
            steps[action] = RESEARCHER_ONLY[action]
        finding = Precondition(
            id="THING_UNAVAILABLE",
            message=RESEARCHER_ONLY.get(action, f"This session does not offer {thing!r}."),
            means="Only the listed things can be used in this session.",
            details=details, suggestion="session describe")
        out = Out(findings=(finding,))
        did = Did(thing, action, {k: received_value(v, k) for k, v in arguments.items()})
        return Answer(did, out, MappingProxyType(accounting.state),
                      accounting.read_cost(action, out), MappingProxyType(steps))

    subject = THINGS[thing](ctx, **counters)
    subject.actions.update(RESEARCHER_ONLY)
    answer = subject.ask(action, **arguments)
    if action == "describe" and not answer.out.findings:
        answer.out.values["things"] = names
    return answer
