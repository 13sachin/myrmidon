from dataclasses import fields
from typing import Literal

import pytest
from pydantic import BaseModel, Field

from myrmidon.console import THINGS
from myrmidon.console.contract import VERBS, Action, Answer, Out, Thing
from myrmidon.core.validation import Finding


class Selection(BaseModel, extra="forbid"):
    region: str
    index: int = 0


class Read(BaseModel, extra="forbid"):
    unit: Literal["nm", "pm"] = Field("nm", description="Length unit")
    selection: Selection | None = None


def example(ctx):
    return Thing("length", {
        "show": Action("Read a length", lambda args: Out(units={"length": args.unit}),
                       Read, valid={"unit": "pm"}, refused={"unit": "s"},
                       rules=("A selection requires nm.",)),
        **dict.fromkeys(VERBS - {"show", "describe"}, "Only reading is supported."),
    }, state={"available": True}, ctx=ctx)


@pytest.mark.parametrize("build", [example, *THINGS.values()])
@pytest.mark.parametrize("verb", sorted(VERBS))
def test_every_action(ws_ctx, build, verb):
    if build is THINGS["stage"] and verb == "show":
        from tests.conftest import nvt_study

        from myrmidon.execution.prepare import StagePrepareRequest, prepare_stage

        args = build(ws_ctx).actions[verb].valid
        nvt_study(ws_ctx, args["stage"])
        assert prepare_stage(ws_ctx, StagePrepareRequest(**args)).ok
    if build is THINGS["design"] and verb in {"check", "preview", "do"}:
        from tests.unit.console.test_design import prepared

        prepared(ws_ctx)
    ws_ctx.process.answer("script")
    _exercise(ws_ctx, build, verb)


def _exercise(ctx, build, verb):
    thing = build(ctx)
    assert set(thing.actions) == VERBS
    descriptions = thing.ask("describe").out.values["actions"]
    assert set(descriptions) == VERBS
    action = thing.actions[verb]
    if isinstance(action, str):
        answer = thing.ask(verb)
        _check_answer(thing, verb, answer, refused=True)
        assert action.strip() and answer.next[verb] == action
        assert answer.out.findings[0].message == action
        assert descriptions[verb]["closed"] == action
    else:
        assert descriptions[verb]["description"].strip()
        assert "arguments" in descriptions[verb]
        _check_answer(thing, verb, thing.ask(verb, **action.valid), refused=False)
        fresh = build(ctx)
        _check_answer(fresh, verb, fresh.ask(verb, **action.refused), refused=True)


def _check_answer(thing, verb, answer, *, refused):
    assert isinstance(answer, Answer)
    assert {f.name for f in fields(answer)} == {"did", "out", "state", "cost", "next"}
    assert (answer.did.thing, answer.did.action) == (thing.name, verb)
    assert set(answer.next) == VERBS
    assert answer.state == thing.state
    assert isinstance(answer.out, Out)
    assert answer.cost.core_h_left is not None and answer.cost.tokens_left is not None
    assert all(isinstance(f, Finding) for f in answer.out.findings)
    assert any(f.kind != "info" for f in answer.out.findings) == refused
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
    nested = thing.ask("show", selection={"region": "chain"})
    assert nested.did.defaults == {"unit": "Read.unit", "selection.index": "Selection.index"}
    assert nested.did.arguments["selection"]["index"] == 0


@pytest.mark.parametrize(("verb", "arguments", "field", "suggestion"), [
    ("show", {"unit": "s"}, "unit", "length describe"),
    ("show", {"units": "pm"}, "units", "length show unit"),
    ("show", {"selection": {"region": "chain", "indx": 2}}, "selection.indx",
     "length show selection.index"),
    ("describe", {"unit": "nm"}, "unit", "length describe"),
])
def test_invalid_arguments_are_findings(verb, arguments, field, suggestion):
    refused = example(None).ask(verb, **arguments)
    assert refused.did.arguments == arguments
    assert refused.out.findings[0].needs == [field]
    assert refused.next["describe"] is None
    assert refused.out.findings[0].suggestion == suggestion


def test_action_examples_reach_the_handler(ctx):
    from myrmidon.execution.jobs import StageRunRequest

    def broken(_):
        raise RuntimeError("handler reached")

    thing = example(ctx)
    action = Action("Run a stage", broken, StageRunRequest, valid={"stage": "nvt"}, refused={})
    thing.actions["do"] = action
    answer = thing.ask("do", **action.valid)
    assert answer.out.findings[0].id == "RAISED"
    assert answer.out.findings[0].suggestion == "length describe"


def test_refused_preserves_findings_and_recomputes_availability():
    from myrmidon.core.tool import Refused
    from myrmidon.core.validation import Precondition

    thing = example(None)
    reasons = [Precondition(id="MISSING_INPUT", message="No input"),
               Finding(id="SOURCE", message="File")]

    def refuse(_):
        thing.actions["show"] = "Input required"
        raise Refused(reasons)

    thing.actions["show"].run = refuse
    answer = thing.ask("show")
    assert answer.out.findings == tuple(reasons)
    assert answer.next["show"] == thing.actions["show"]
    assert answer.next["describe"] is None


def test_post_action_snapshot():
    thing = example(None)
    thing.state["changes"] = []
    show = thing.actions["show"]
    thing.actions["show"] = "No input"

    def change(_):
        thing.state["changes"].append("saved")
        thing.actions["show"] = show
        return Out()

    thing.actions["do"] = Action("Save input", change, valid={}, refused={"extra": 1})
    first = thing.ask("do")
    thing.ask("do")
    assert first.next["show"] is None
    assert tuple(first.state["changes"]) == ("saved",)
    with pytest.raises(TypeError):
        first.state["changes"][0] = "changed"
    with pytest.raises(TypeError):
        first.next["show"] = "closed"


@pytest.mark.parametrize("arguments", [{"walltime_mni": 20}, {"walltime_min": "20"}, {}])
def test_script_arguments(ctx, arguments):
    from myrmidon.execution.scripts import ScriptRequest

    ctx.config.session.max_minutes = 5
    thing = example(ctx)
    thing.actions["check"] = Action("Size a script", lambda args: Out(
        values={"minutes": args.walltime_min}), ScriptRequest,
        valid={}, refused={"walltime_mni": 20})
    answer = thing.ask("check", **arguments)
    if arguments:
        finding, = answer.out.findings
        assert finding.needs == list(arguments)
        if "walltime_mni" in arguments:
            assert finding.suggestion == "length check walltime_min"
    else:
        assert answer.did.arguments["walltime_min"] == answer.out.values["minutes"] == 5
        assert answer.did.defaults["walltime_min"] == "ScriptRequest.sized"


def test_repairs_name_the_nearest_nested_field_and_a_value_it_accepts():
    thing = example(None)
    finding, = thing.ask("show", selection={"region": "chain", "indx": 3}).out.findings
    assert finding.means and finding.details["nearest"] == "index"
    assert finding.details["received"] == 3
    assert not thing.ask("show", selection={
        "region": "chain", "index": finding.details["example"]}).out.findings
    closed, = thing.ask("shwo").out.findings
    assert closed.means and closed.details["nearest"] == "show"


@pytest.mark.parametrize("action", ["approve", "allowance", "answer"])
def test_researcher_actions_are_described_and_closed(ws_ctx, action):
    from myrmidon.console import ask

    before = ws_ctx.workspace.ledger.path.read_bytes()
    description = ask(ws_ctx, "session", "describe", {}, available=THINGS)
    closed = description.out.values["actions"][action]
    assert closed["who"] == "researcher"
    answer = ask(ws_ctx, "session", action, {"person": "researcher"}, available=THINGS)
    finding, = answer.out.findings
    assert finding.kind == "block" and finding.details["who"] == closed["who"]
    assert answer.next[action] == finding.message == closed["closed"]
    assert answer.next["describe"] is None
    assert before == ws_ctx.workspace.ledger.path.read_bytes()


@pytest.mark.parametrize("thing", ["script", "shell"])
def test_an_unavailable_thing_offers_only_available_descriptions(ws_ctx, thing):
    from myrmidon.console import ask

    answer = ask(ws_ctx, thing, "do", {"code": "pass"}, available={"session"})
    assert answer.did.thing == thing
    finding, = answer.out.findings
    assert finding.kind == "block" and finding.details["expected"] == ["session"]
    assert finding.suggestion in answer.next
    assert not ws_ctx.process.calls


def test_answer_fields_share_display_limits(ws_ctx):
    thing = example(ws_ctx)
    long = "x" * 2048
    private = {"api_key": "hidden"}
    thing.actions["show"].run = lambda _: Out(
        values={"sample": private}, messages=(long,),
        findings=(Finding(id="SOURCE", message=long, details=private),))
    thing.actions["do"] = long
    answer = thing.ask("show")
    assert "hidden" not in repr(answer) and long not in repr(answer)
    assert answer.out.values["sample"]["api_key"] == {"type": "str", "length": 6}


def test_schema_descriptions_share_display_limits():
    thing = example(None)
    thing.name = "design"
    description = "Authorization: Basic withheld"
    thing.details = {"schema": {"properties": {"x": {"description": description}}}}
    schema = thing.ask("describe").out.values["schema"]
    assert schema["properties"]["x"]["description"] == {"type": "str", "length": len(description)}


def test_cost_failure_is_a_finding(tmp_path):
    def broken(*_):
        raise RuntimeError(str(tmp_path))

    thing = example(None)
    thing.read_cost = broken
    answer = thing.ask("show")
    assert str(tmp_path) not in repr(answer)
    assert answer.out.findings[0].id == "RAISED"
    assert answer.next["describe"] is None
