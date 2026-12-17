from dataclasses import asdict
from typing import Literal

import pytest
from pydantic import BaseModel, Field

from myrmidon.console import THINGS
from myrmidon.console.contract import VERBS, Action, Answer, Out, Thing
from myrmidon.core.validation import Finding


class Selection(BaseModel):
    region: str


class Read(BaseModel):
    unit: Literal["nm", "pm"] = Field("nm", description="Length unit")
    selection: Selection | None = None


def example(ctx):
    return Thing("length", {
        "show": Action("Read a length", lambda args: Out(units={"length": args.unit}),
                       Read, rules=("A selection requires nm.",)),
        **dict.fromkeys(VERBS - {"show", "describe"}, "Only reading is supported."),
    }, state={"available": True})


@pytest.mark.parametrize("build", [example, *THINGS.values()])
@pytest.mark.parametrize("verb", sorted(VERBS))
def test_every_action(ctx, build, verb):
    thing = build(ctx)
    assert set(thing.actions) == VERBS
    descriptions = thing.ask("describe").out.values["actions"]
    assert set(descriptions) == VERBS
    answer = thing.ask(verb)
    assert isinstance(answer, Answer)
    assert set(asdict(answer)) == {"did", "out", "state", "cost", "next"}
    assert (answer.did.thing, answer.did.action) == (thing.name, verb)
    assert set(answer.next) == VERBS
    action = thing.actions[verb]
    if isinstance(action, str):
        assert action.strip() and answer.next[verb] == action
        assert answer.out.findings[0].message == action
        assert descriptions[verb]["closed"] == action
    else:
        assert descriptions[verb]["description"].strip()
        assert "arguments" in descriptions[verb]
    for finding in answer.out.findings:
        assert isinstance(finding, Finding)
        assert answer.next["describe"] is None


def test_describe_preserves_schema_and_marks_unwritten_meanings():
    show = example(None).ask("describe").out.values["actions"]["show"]
    schema = show["arguments"]
    unit = schema["properties"]["unit"]
    assert (unit["type"], unit["enum"], unit["description"]) == (
        "string", ["nm", "pm"], Read.model_fields["unit"].description)
    region = schema["$defs"]["Selection"]["properties"]["region"]
    assert region["type"] == "string" and region["description"] is None
    assert show["rules"] == example(None).actions["show"].rules


def test_resolved_arguments_distinguish_explicit_values_from_defaults():
    thing = example(None)
    answer = thing.ask("show")
    assert answer.did.arguments == {"unit": "nm", "selection": None}
    assert answer.did.defaults == {"unit": "Read.unit", "selection": "Read.selection"}
    assert thing.ask("show", unit="nm").did.defaults == {"selection": "Read.selection"}
    refused = thing.ask("show", unit="s")
    assert refused.out.findings[0].needs == ["unit"]
    assert refused.next["describe"] is None
