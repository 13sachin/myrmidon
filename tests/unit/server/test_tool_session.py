"""Access through a conducted assignment and through an interactive tool client."""

import asyncio
import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Event

import pytest
from jsonschema import Draft202012Validator

from myrmidon.config import RoleSettings
from myrmidon.core.tool import REGISTRY
from myrmidon.core.workspace import Workspace
from myrmidon.orchestration.conductor import assignment, study_gaps
from myrmidon.orchestration.roles import Journal
from myrmidon.server.tool_session import _catalogue, _parameters, tool_session
from myrmidon.tools.profiles import ALL, profiles, tool_schemas

ROLES = ["lead", "critic", "operator"]
CHOICE = {"category": "analysis", "subject": "window", "choice": "last half",
          "basis": "Exclude equilibration."}


def task(ctx, role, **kwargs):
    phase = {"lead": "setup", "critic": "pre_spend", "operator": "running"}[role]
    return assignment(ctx, role, phase, "", "", round=1, study_tokens=1000,
                      session_tokens=500, model_calls=3, **kwargs)


@pytest.fixture
def sibling(ws_ctx):
    ws = ws_ctx.workspace
    other = Workspace.create(ws.root.parent / "other", "other", "Another study", origin=ws.origin)
    (other.root / "note").write_text("private observation")
    (ws.root / "link").symlink_to(other.root / "note")
    return other


@pytest.mark.parametrize("role", ROLES)
@pytest.mark.parametrize("name,args", [
    ("study_open", {"path": "other"}), ("study_status", {"path": "other"}),
    ("study_list", {}), ("study_attention", {}),
    ("study_create", {"name": "new", "description": "New study"}),
    ("file_read", {"path": "other/note"}), ("file_read", {"path": "../other/note"}),
    ("file_read", {"path": "link"}),
    ("decision_record", {**CHOICE, "by": "researcher", "said": "Use the last half."}),
    ("decision_record", {**CHOICE, "by": "default"}),
    ("decision_record", {**CHOICE, "by": "operator"}),
])
def test_one_study_and_one_author(ws_ctx, sibling, role, name, args):
    ws = ws_ctx.workspace
    with tool_session(ws_ctx, task(ws_ctx, role), Event()) as request:
        obs = request.channel.call(name, args)
        assert not obs.ok and obs.failure == "gate_refused"
        event = ws.ledger.get(obs.provenance_id)
        assert (event.kind, event.tool, event.inputs) == ("gate_refused", name, [])
        assert not list(sibling.ledger.events())


@pytest.mark.parametrize("role", ROLES)
@pytest.mark.parametrize("name", ["mandate_approve", "allowance_approve", "answer"])
def test_only_the_researcher_can_decide(ws_ctx, role, name):
    with tool_session(ws_ctx, task(ws_ctx, role), Event()) as request:
        obs = request.channel.call(name, {})
        assert obs.error.code == "PERSON_ONLY"
        assert obs.findings[0].details["who"] == "researcher"
        assert ws_ctx.workspace.ledger.get(obs.provenance_id).kind == "gate_refused"


@pytest.mark.parametrize("role", ROLES)
def test_role_reads_only_its_study(ws_ctx, sibling, role):
    (ws_ctx.workspace.root / "note").write_text("local observation")
    with tool_session(ws_ctx, task(ws_ctx, role), Event()) as request:
        opened = request.channel.call("study_open", {})
        assert opened.ok and not opened.studies
        assert request.channel.call("file_read", {"path": "note"}).ok


@pytest.mark.parametrize("role", ["lead", "operator"])
def test_model_records_its_own_choice(ws_ctx, role):
    with tool_session(ws_ctx, task(ws_ctx, role), Event()) as request:
        obs = request.channel.call("decision_record", CHOICE)
        assert obs.ok and obs.result.by == "model"


@pytest.mark.parametrize("role,name,args", [
    ("lead", "stage_run", {"stage": "test"}),
    ("critic", "file_write", {"path": "workspace/note", "content": "new"}),
    ("operator", "stage_prepare", {"stage": "other", "recovery": True}),
    ("operator", "stage_run", {"stage": "test", "through": "other"}),
    ("lead", "script_run", {"studies": ["other"]}),
    ("lead", "decision_record", {**CHOICE, "said": "Use the last half."}),
    ("lead", "ligand_parametrize", {"by": "researcher", "said": "Use this form."}),
])
def test_assignment_cannot_be_extended(ws_ctx, role, name, args):
    with tool_session(ws_ctx, task(ws_ctx, role, stage="test", submission="attempt"),
                      Event()) as request:
        request.tools[0]["function"]["name"] = name
        obs = request.channel.call(name, args)
        assert obs.error.code == "ASSIGNMENT_SCOPE"
        assert not ws_ctx.workspace.ledger.get(obs.provenance_id).ok


def test_a_role_reads_only_the_skills_its_settings_list(ws_ctx):
    ws_ctx.config.roles = {"critic": RoleSettings(skills=["classical-md"])}

    def lookup(role, **args):
        with tool_session(ws_ctx, task(ws_ctx, role), Event()) as request:
            return request.channel.call("skill_lookup", args)

    assert [s.name for s in lookup("critic").skills] == ["classical-md"]
    assert "trajectory-analysis" not in lookup("critic").content
    assert lookup("critic", skill="classical-md").ok
    withheld = lookup("critic", skill="Trajectory Analysis")
    assert (withheld.error.code, withheld.failure) == ("SKILL_OUTSIDE_ROLE", "gate_refused")
    assert lookup("critic", topic="study-review").ok
    assert lookup("lead", skill="trajectory-analysis").ok


def test_a_failure_repeated_until_the_study_advances_is_a_gap(ws_ctx):
    journal = Journal(ws_ctx.workspace.state_dir / "transcripts/lead.jsonl")
    work = replace(task(ws_ctx, "lead"), journal=journal)
    turn = iter(range(1, 10))

    def asked(*calls):
        """The calls of one model turn."""
        journal.emit("relay_reservation", assignment_id=work.assignment_id, call=next(turn),
                     usage={})
        for name, args in calls:
            request.channel.call(name, args)

    absent, invalid = ("file_read", {"path": "absent"}), ("decision_record", {})
    with tool_session(ws_ctx, work, Event()) as request:
        asked(absent, absent)  # one turn, one failure
        asked(absent, invalid)
        asked(("study_open", {}), absent)  # a look advances nothing
        asked(("decision_record", CHOICE))
        asked(absent)
        asked(absent)
    assert [(e["name"], e["gap"]["kind"], e["gap"]["count"]) for e in journal.events()
            if e.get("gap")] == [("file_read", "repeated", n) for n in (2, 3, 2)]
    journal.emit("role_assignment", assignment_id=work.assignment_id, role="lead")
    gap, = study_gaps(ws_ctx.workspace)
    assert gap["count"] == 5


@pytest.mark.parametrize("name", ["job_status", "job_cancel", "stage_inspect"])
def test_watch_job_is_fixed_before_the_runner_receives_it(ws_ctx, name):
    watch = {"event_id": "wake", "job_id": "assigned"}
    work = replace(task(ws_ctx, "lead", watch_event=watch), phase="running")
    with tool_session(ws_ctx, work, Event()) as request:
        assert name in {s["function"]["name"] for s in request.tools}
        request.watch_event["job_id"] = "other"
        obs = request.channel.call(name, {"job_id": "other"})
        assert obs.error.code == "ASSIGNMENT_SCOPE"


def test_interactive_client_can_open_and_read_another_study(ws_ctx, sibling):
    from myrmidon.server.mcp_server import build_server

    server = build_server(ctx=ws_ctx)
    assert {"study_list", "study_attention", "study_create"} <= {
        tool.name for tool in asyncio.run(server.list_tools())}

    def call(name, args):
        result = asyncio.run(server.call_tool(name, args))
        return json.loads(result.content[0].text)

    assert call("study_open", {})["data"]["studies"]
    assert call("study_open", {"path": str(sibling.root)})["ok"]
    assert ws_ctx.workspace.root == sibling.root
    assert call("file_read", {"path": "note"})["ok"]


def test_nested_dispatch_cannot_borrow_the_callers_authority(ws_ctx, monkeypatch):
    attempted = []

    def finalizer(ctx):
        def finish(obs):
            if not attempted:
                attempted.append(ctx)
                attempted.append(REGISTRY.call("decision_record", ctx, CHOICE))
        return finish

    monkeypatch.setattr(REGISTRY, "result_finalizer", finalizer)
    with tool_session(ws_ctx, task(ws_ctx, "critic"), Event()) as request:
        assert request.channel.call("study_open", {}).ok
    ctx, refused = attempted
    assert ctx.unattended and ctx.person is None
    assert refused.failure == "gate_refused"
    assert REGISTRY.call("study_open", ctx, {}).error.code == "ASSIGNMENT_REVOKED"


def test_in_flight_call_finishes_before_the_session_closes(ws_ctx, monkeypatch):
    entered, release, closed = Event(), Event(), Event()

    def finalizer(ctx):
        entered.set()
        assert release.wait(5)
        return lambda obs: None

    def serve(pool):
        with tool_session(ws_ctx, task(ws_ctx, "lead"), Event()) as request:
            pending = pool.submit(request.channel.call, "decision_record", CHOICE)
            assert entered.wait(5)
        closed.set()
        return pending.result(), request.channel

    monkeypatch.setattr(REGISTRY, "result_finalizer", finalizer)
    with ThreadPoolExecutor(max_workers=2) as pool:
        future = pool.submit(serve, pool)
        assert entered.wait(5)
        assert not closed.is_set()
        release.set()
        result, channel = future.result()
    assert result.ok and channel.provenance_ids == [result.provenance_id]
    assert channel.call("decision_record", CHOICE).error.code == "ASSIGNMENT_REVOKED"


def test_other_studies_are_not_sources_of_evidence(ws_ctx, sibling):
    reference = {"kind": "file", "ref": "other/note", "claim": "Observation"}
    basis = {"says": "Recorded elsewhere", "references": [reference]}
    with tool_session(ws_ctx, task(ws_ctx, "lead"), Event()) as request:
        obs = request.channel.call("decision_record", {**CHOICE, "basis": json.dumps(basis)})
        assert obs.failure == "gate_refused"
        assert not ws_ctx.workspace.ledger.get(obs.provenance_id).inputs


def test_seals_still_cover_a_local_alias(ws_ctx, sibling):
    sibling.restrict_access(("note",), blinded=False)
    (ws_ctx.workspace.root / "alias").hardlink_to(sibling.root / "note")
    with tool_session(ws_ctx, task(ws_ctx, "critic"), Event()) as request:
        obs = request.channel.call("file_read", {"path": "alias"})
        assert obs.error.code == "FILE_SEALED"


def test_no_job_can_be_cancelled_without_a_watch(ws_ctx):
    work = replace(task(ws_ctx, "lead"), phase="running")
    with tool_session(ws_ctx, work, Event()) as request:
        assert "job_cancel" not in {s["function"]["name"] for s in request.tools}
        obs = request.channel.call("job_cancel", {"job_id": "unassigned"})
        assert obs.error.code == "ASSIGNMENT_SCOPE"


def test_conducted_lead_cannot_supply_another_actor(ws_ctx):
    with tool_session(ws_ctx, task(ws_ctx, "lead"), Event()) as request:
        obs = request.channel.call("decision_record", {**CHOICE, "actor": "critic"})
        assert obs.failure == "gate_refused"


def test_binding_survives_clearing_the_cancellation_signal(ws_ctx):
    from myrmidon.orchestration.conductor import conduct

    class Runner:
        def run(self, request, cancel):
            cancel.set()
            cancel.clear()
            self.result = request.channel.call("decision_record", CHOICE)
            raise KeyboardInterrupt

    runner = Runner()
    with pytest.raises(KeyboardInterrupt):
        conduct(ws_ctx, "Review the window.", runner=runner)
    assert runner.result.error.code == "ASSIGNMENT_REVOKED"


def test_confined_script_receives_only_the_assigned_study(ws_ctx, sibling):
    ws_ctx.config.sandbox.mode = "enforce"
    ws_ctx.process.answer("script", stdout="done")
    with tool_session(ws_ctx, task(ws_ctx, "lead"), Event()) as request:
        obs = request.channel.call("script_run", {"code": "pass", "walltime_min": 2})
        assert obs.ok, obs
    policy, = ws_ctx.workspace.state_dir.glob("sandbox-*.json")
    read = json.loads(policy.read_text())["read"]
    assert str(ws_ctx.workspace.root) in read
    assert str(sibling.root) not in read and ws_ctx.workspace.origin not in read


def test_native_rejection_identifies_the_person_who_can_approve(ws_ctx, tmp_path):
    from tests.unit.server.agent.test_loop import FakeMessage, FakeToolCall, scripted

    from myrmidon.server.agent.loop import NativeRunner
    from myrmidon.server.agent.session import build_loop

    reply = scripted(FakeMessage(tool_calls=[FakeToolCall("mandate_approve", {})]),
                     FakeMessage(content="Waiting."))
    runner = NativeRunner(build_loop(ws_ctx, "fake", tool_profile="critic",
                                     completion_fn=reply, transcript_dir=tmp_path))
    cancel = Event()
    with tool_session(ws_ctx, runner.prepare(task(ws_ctx, "critic")), cancel) as request:
        result = runner.run(request, cancel)
    assert result.binding is None
    response, = [json.loads(m["content"]) for m in runner.loop.messages if m["role"] == "tool"]
    assert not response["ok"] and response["who"] == "researcher"


def _example(field, definitions):
    """Supply a witness for each required JSON type in the registered tools."""
    if "$ref" in field:
        return _example(definitions[field["$ref"].split("/")[-1]], definitions)
    if "anyOf" in field:
        return _example(field["anyOf"][0], definitions)
    if "enum" in field:
        return field["enum"][0]
    if "const" in field:
        return field["const"]
    if "items" in field:
        return [_example(field["items"], definitions)] * field.get("minItems", 1)
    if "prefixItems" in field:
        return [_example(item, definitions) for item in field["prefixItems"]]
    if field.get("type") == "object":
        if isinstance(field.get("additionalProperties"), dict):
            key = field.get("propertyNames", {}).get("enum", ["A"])[0]
            return {key: _example(field["additionalProperties"], definitions)}
        return {key: _example(field["properties"][key], definitions)
                for key in field.get("required", [])}
    return {"string": "A", "number": 1.0, "integer": 1, "boolean": True,
            "null": None, None: None}[field.get("type")]


def _assert_schema_keywords(schema):
    if isinstance(schema, bool):
        return
    assert schema.keys() <= {
        "$defs", "$ref", "additionalProperties", "anyOf", "const", "default", "description",
        "enum", "exclusiveMaximum", "exclusiveMinimum", "items", "maxItems", "maxLength",
        "maximum", "minItems", "minLength", "minimum", "oneOf", "pattern", "prefixItems",
        "properties", "propertyNames", "required", "title", "type",
    }
    for key in ("$defs", "properties"):
        for child in schema.get(key, {}).values():
            _assert_schema_keywords(child)
    for key in ("anyOf", "oneOf", "prefixItems"):
        for child in schema.get(key, []):
            _assert_schema_keywords(child)
    for key in ("items", "additionalProperties", "propertyNames"):
        if key in schema:
            _assert_schema_keywords(schema[key])


def test_catalogue_defers_only_fields_that_save_space():
    full = {
        "type": "object",
        "$defs": {
            "Small": {"type": "object"},
            "Large": {"type": "object", "properties": {
                key: {"type": "string"} for key in ("first", "second", "third", "fourth")}},
        },
        "properties": {
            "large": {"type": "array", "items": {"$ref": "#/$defs/Large"}},
            "small": {"type": "array", "items": {"$ref": "#/$defs/Small"}},
            "nested": {"type": "array", "items": {"type": "array", "items": {"type": "string"}}},
        },
    }
    shown = _parameters("example", full)
    assert shown["$defs"] == {"Small": full["$defs"]["Small"]}
    assert shown["properties"] == {
        **full["properties"],
        "large": {"type": "array", "description":
                  'For the full structure, call catalog_lookup(kind="schema", query="example").'},
    }
    assert len(json.dumps(shown)) < len(json.dumps(full))
    Draft202012Validator(shown).validate({"large": [{"first": "A"}], "small": [{}],
                                        "nested": [["A"]]})


def test_a_tool_in_outline_states_every_field_a_call_may_give(ctx):
    engines = {name: ctx.engines["gromacs"] for spec in REGISTRY.specs() for name in spec.requires}
    offered = {s["function"]["name"]: s["function"]
               for s in tool_schemas(REGISTRY, engines, ALL)}
    whole = {s["function"]["name"]: s["function"] for s in _catalogue(offered)}
    outlined = {s["function"]["name"]: s["function"] for s in _catalogue(offered, offered)}
    assert outlined.keys() == offered.keys()
    assert outlined["catalog_lookup"] == whole["catalog_lookup"]
    shorter = [name for name in offered if outlined[name] != whole[name]]
    assert "system_build" in shorter
    for name in shorter:
        full, brief = offered[name]["parameters"], outlined[name]["parameters"]
        assert len(json.dumps(outlined[name])) < len(json.dumps(whole[name]))
        assert outlined[name]["description"].startswith(offered[name]["description"])
        Draft202012Validator.check_schema(brief)
        assert brief["properties"].keys() == full["properties"].keys()
        assert brief.get("required") == full.get("required")
        definitions = full.get("$defs", {})
        call = {k: _example(field, definitions) for k, field in full["properties"].items()}
        for k, value in call.items():  # null leaves a field unset, as omitting it does
            assert value is None or Draft202012Validator(brief["properties"][k]).is_valid(value)
    # without the lookup that explains them, no tool is given in outline
    alone = {"system_build": offered["system_build"]}
    assert _catalogue(alone, alone) == _catalogue(alone, (), alone) == _catalogue(alone)


def test_a_tool_given_by_name_is_found_by_one_lookup_and_called_as_before(ws_ctx):
    with tool_session(ws_ctx, task(ws_ctx, "lead"), Event()) as request:
        call = request.channel.call
        tools = {s["function"]["name"]: s["function"] for s in request.tools}
        assert tools["study_ledger"]["parameters"] == {"type": "object", "properties": {}}
        found = call("catalog_lookup", {"kind": "schema", "query": "study_ledger"}).tool_schema
        assert found == {"name": "study_ledger",
                         "description": REGISTRY.get("study_ledger").description,
                         "parameters": REGISTRY.params_model("study_ledger").model_json_schema()}
        assert call("study_ledger", {"what": "runs"}).ok
        unread = call("file_write", {"file": "a.txt"})
        assert unread.failure == "invalid_params" and unread.tool_schema["name"] == "file_write"
        assert call("stage_run", {"stage": "relax"}).error.code == "ASSIGNMENT_SCOPE"


@pytest.mark.parametrize("profile", [ALL, *profiles()])
def test_catalogue_preserves_call_signatures(ctx, profile):
    # Include tools gated on optional engines even when the fixture lacks a renderer.
    engines = {name: ctx.engines["gromacs"] for spec in REGISTRY.specs() for name in spec.requires}
    tools = tool_schemas(REGISTRY, engines, profile)
    offered = {s["function"]["name"]: s["function"] for s in tools}
    catalogue = _catalogue(offered)
    assert [s["function"]["name"] for s in catalogue] == sorted(offered)
    for entry in catalogue:
        fn = entry["function"]
        real = offered[fn["name"]]
        assert fn["description"] == real["description"]
        full, shown = real["parameters"], fn["parameters"]
        Draft202012Validator.check_schema(shown)
        _assert_schema_keywords(shown)
        assert full.get("required") == shown.get("required")
        assert full["properties"].keys() == shown["properties"].keys()
        sentence = ('For the full structure, call '
                    f'catalog_lookup(kind="schema", query="{fn["name"]}").')
        deferred = []
        for name, field in full["properties"].items():
            visible = shown["properties"][name]
            lookup_kind = (fn["name"], name) == ("catalog_lookup", "kind")
            if visible != field and not lookup_kind:
                deferred.append(name)
                assert visible["description"] == " ".join(filter(None, [
                    field.get("description"), sentence]))
                if '"$ref"' not in json.dumps(field):
                    assert len(json.dumps(visible)) < len(json.dumps(field))
            else:
                assert visible.get("description") == field.get("description")
            for actual, view in zip(field.get("anyOf", [field]),
                                    visible.get("anyOf", [visible]), strict=True):
                if view == actual:
                    continue
                if "$ref" in actual:
                    actual = full["$defs"][actual["$ref"].split("/")[-1]]
                assert view["type"] == actual["type"]
                assert view.get("enum", []) == actual.get("enum", []) + (
                    ["schema"] if lookup_kind else [])
                for key in ("items", "additionalProperties"):
                    child = actual.get(key)
                    if isinstance(child, dict) and child.get("type") in (
                            "string", "number", "integer", "boolean", "null"):
                        assert view[key] == child
        if deferred:
            assert len(json.dumps(shown)) < len(json.dumps(full))
            if profile == ALL:
                print(f'{fn["name"]}: {", ".join(deferred)}')
        definitions = full.get("$defs", {})
        call = {k: _example(full["properties"][k], definitions) for k in full.get("required", [])}
        source, presented = Draft202012Validator(full), Draft202012Validator(shown)
        source.validate(call)
        presented.validate(call)
        for key, field in full["properties"].items():
            if "anyOf" in field or field.get("type") in ("array", "object"):
                for value in (None, {}, [], ["A"]):
                    candidate = {**call, key: value}
                    if source.is_valid(candidate):
                        presented.validate(candidate)
                for branch in field.get("anyOf", [field]):
                    if "$ref" in branch:
                        branch = definitions[branch["$ref"].split("/")[-1]]
                    if branch.get("type") in ("array", "object"):
                        candidate = {**call, key: _example(branch, definitions)}
                        source.validate(candidate)
                        presented.validate(candidate)


def test_schema_lookup_describes_only_offered_tools_and_cannot_act(ws_ctx):
    from myrmidon.orchestration.roles import Journal

    before = list(ws_ctx.workspace.ledger.events())
    work = task(ws_ctx, "lead")
    lookup = {"kind": "schema", "query": "decision_record"}
    with tool_session(ws_ctx, work, Event()) as request:
        call = request.channel.call
        tools = {s["function"]["name"]: s["function"] for s in request.tools}
        assert "schema" in tools["catalog_lookup"]["parameters"]["properties"]["kind"]["enum"]
        stages = tools["protocol_write"]["parameters"]["properties"]["stages"]
        assert stages["anyOf"][0] == {"type": "array"}
        assert stages["description"].endswith(
            'For the full structure, call catalog_lookup(kind="schema", query="protocol_write").')
        assert not call("catalog_lookup", {**lookup, "arguments": CHOICE}).ok
        description = call("catalog_lookup", lookup)
        assert description.ok and description.tool_schema == {
            "name": "decision_record", "description": REGISTRY.get("decision_record").description,
            "parameters": REGISTRY.params_model("decision_record").model_json_schema()}
        assert list(ws_ctx.workspace.ledger.events()) == before
        action = call("decision_record", CHOICE)
        assert action.ok and request.channel.provenance_ids == [action.provenance_id]
        assert ws_ctx.workspace.ledger.get(action.provenance_id).tool == "decision_record"

    journal = Journal(ws_ctx.workspace.state_dir / "transcripts" / "lead.jsonl")
    critic = replace(task(ws_ctx, "critic"), journal=journal)
    with tool_session(ws_ctx, critic, Event()) as request:
        denied = request.channel.call("catalog_lookup", lookup)
        assert not denied.ok and denied.tool_schema is None
        assert denied.error.code == "UNKNOWN_TOOL"
        event = ws_ctx.workspace.ledger.get(denied.provenance_id)
        assert event.error.code == "ASSIGNMENT_SCOPE"
        receipt, = journal.events()
        assert receipt["refusal"] == {**event.error.model_dump(), "argument_names": sorted(lookup)}
    assert call("catalog_lookup", lookup).error.code == "ASSIGNMENT_REVOKED"
    assert REGISTRY.call("catalog_lookup", ws_ctx, lookup).failure == "invalid_params"


def test_native_schema_delivery_and_repeated_lookup(ws_ctx, tmp_path):
    from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart, ToolReturnPart
    from pydantic_ai.models.function import FunctionModel

    from myrmidon.server.agent.loop import NativeRunner
    from myrmidon.server.agent.pydantic_adapter import PydanticCompletion
    from myrmidon.server.agent.session import build_loop

    before = list(ws_ctx.workspace.ledger.events())
    lookup = {"kind": "schema", "query": "protocol_write"}
    replies = iter([
        [ToolCallPart("protocol_write", {"stages": 42})],
        [ToolCallPart("catalog_lookup", lookup), ToolCallPart("decision_record", CHOICE)],
        [ToolCallPart("protocol_write", {"stages": 42}),
         ToolCallPart("protocol_write", {"stages": 43})],
        [ToolCallPart("file_read", {}),
         ToolCallPart("catalog_lookup", {"kind": "schema", "query": "file_read"}),
         ToolCallPart("catalog_lookup", lookup)],
        *[[ToolCallPart("catalog_lookup", lookup)] for _ in range(10)],
        [TextPart("Done.")],
    ])
    sent = []

    def answer(messages, info):
        sent.append((info.function_tools, [json.loads(p.content)
                     for m in messages for p in m.parts if isinstance(p, ToolReturnPart)]))
        return ModelResponse(parts=next(replies))

    runner = NativeRunner(build_loop(
        ws_ctx, "fake", opening=None, transcript_dir=tmp_path,
        completion_fn=PydanticCompletion(model=FunctionModel(answer))))
    work = assignment(ws_ctx, "lead", "setup", "Inspect.", "Read.", study_tokens=100000,
                      session_tokens=100000, model_calls=18)
    cancel = Event()
    with tool_session(ws_ctx, runner.prepare(work), cancel) as request:
        result = runner.run(request, cancel)
    assert result.final_text == "Done.", result.error
    for definitions, _ in sent:
        assert [(d.name, d.description, d.parameters_json_schema) for d in definitions] == [
            (f["name"], f["description"], f["parameters"])
            for f in (s["function"] for s in request.tools)]
    invalid, = sent[1][1]
    assert invalid["error"]["code"] == "INVALID_PARAMS"
    schema = REGISTRY.params_model("protocol_write").model_json_schema()
    assert invalid["data"]["tool_schema"]["parameters"] == schema
    for _, results in sent[2:]:
        # A refusal still explains its error even when a later call supplies the schema.
        detail, = [r["data"]["tool_schema"] for r in results
                   if r.get("data", {}).get("tool_schema", {}).get("name") == "protocol_write"]
        assert detail["parameters"] == schema
        assert all(r["error"]["code"] == "INVALID_PARAMS" for r in results if not r["ok"])
    assert len(sent[2][1]) == 3
    assert len(sent[3][1]) == 5
    later = sent[3][1][-2:]
    assert all("tool_schema" not in r.get("data", {}) for r in later)
    assert all(r["error"]["hint"] != invalid["error"]["hint"] for r in later)
    # An explicit lookup returns even a schema that also fits in the catalogue.
    assert sent[4][1][-2]["data"]["tool_schema"]["name"] == "file_read"
    assert all(len(results) == 7 for _, results in sent[4:])
    # The channel itself sends one automatic copy, even before history is compacted.
    original = [json.loads(m["content"]) for m in runner.loop.messages if m["role"] == "tool"]
    assert [r.get("data", {}).get("tool_schema", {}).get("name")
            for r in original if not r["ok"]] == ["protocol_write", None, None, "file_read"]
    action, = list(ws_ctx.workspace.ledger.events())[len(before):]
    assert action.tool == "decision_record" and action.ok


def test_unsettled_dispatch_blocks_progress_without_hanging(ws_ctx, monkeypatch):
    from myrmidon.orchestration.conductor import Conductor
    from myrmidon.orchestration.roles import CANCEL_SECONDS, Journal, RoleResult

    entered, release = Event(), Event()

    def hold(ctx):
        entered.set()
        assert release.wait(5)
        return lambda obs: None

    class Runner:
        def run(self, request, cancel):
            self.pending = pool.submit(request.channel.call, "decision_record", CHOICE)
            assert entered.wait(2)
            return RoleResult("completed", "", "Done.", dict(prompt_tokens=0, completion_tokens=0),
                              request.assignment_id)

    monkeypatch.setattr(REGISTRY, "result_finalizer", hold)
    runner = Runner()
    conductor = Conductor(ws_ctx, journal=Journal(ws_ctx.workspace.state_dir / "lead.jsonl"),
                          bind=lambda r: (runner, r))
    with ThreadPoolExecutor(max_workers=1) as pool:
        try:
            started = time.monotonic()
            result = conductor._assign(task(ws_ctx, "lead"))
            assert 2 * CANCEL_SECONDS <= time.monotonic() - started < 3 * CANCEL_SECONDS
            assert (result.outcome, result.reason) == ("failed", "tool_unsettled")
            assert not runner.pending.done()
        finally:
            release.set()
        assert runner.pending.result().ok


@pytest.mark.parametrize("name,args", [
    ("catalog_lookup", {"kind": "schema", "query": "absent"}),
    ("script_run", {}),
    ("script_run", {"script": "count.py"}),
])
def test_assignment_hashes_recorded_refusal(ws_ctx, name, args):
    import hashlib

    from myrmidon.orchestration.roles import Journal

    ws = ws_ctx.workspace
    (ws.root / "count.py").write_text("print(1)")
    journal = Journal(ws.state_dir / "transcripts" / "lead.jsonl")
    with tool_session(ws_ctx, replace(task(ws_ctx, "lead"), journal=journal), Event()) as request:
        reply = request.channel.call(name, args)
    event = ws.ledger.get(reply.provenance_id)
    receipt, = journal.events()
    # The ledger sorts object keys. The original observation uses assignment order.
    if event.findings[0].details == request.binding:
        event.findings[0].details = request.binding
    original = reply.model_copy(update={
        "summary": f"{name} refused: {event.error.message}",
        "error": event.error, "findings": event.findings})
    data = original.model_dump_json().encode()
    assert receipt["result_sha256"] == hashlib.sha256(data).hexdigest()


def test_assignment_hashes_mandate_before_preview(ws_ctx):
    import hashlib

    from myrmidon.orchestration.mandate import MandateStatement, write_mandate
    from myrmidon.orchestration.roles import Journal

    ws = ws_ctx.workspace
    (ws.root / "system").write_text("coordinates")
    written = write_mandate(ws_ctx, MandateStatement(
        question="Relax", system_files=["system"], ceiling_core_h=1))
    journal = Journal(ws.state_dir / "transcripts" / "lead.jsonl")
    work = replace(task(ws_ctx, "lead"), journal=journal, runner_info={"runner": "scripted"})
    with tool_session(ws_ctx, work, Event()) as request:
        reply = request.channel.call("mandate_show", {})
    assert reply.ok
    receipt, = journal.events()
    original = reply.model_copy(update={
        "summary": f"mandate revision 1, not approved: {written.why_not}; "
                   "0 core-h used, 0 in flight, of 1",
        "text": written.text})
    data = original.model_dump_json().encode()
    assert receipt["result_sha256"] == hashlib.sha256(data).hexdigest()


@pytest.mark.parametrize("sealed", [False, True])
def test_assignment_status_digest_excludes_workflow_stop(ws_ctx, sealed):
    import hashlib

    from myrmidon.orchestration.roles import Journal

    ws = ws_ctx.workspace
    journal = Journal(ws.state_dir / "transcripts" / "lead.jsonl")
    work = replace(task(ws_ctx, "lead"), journal=journal, runner_info={"runner": "scripted"})
    with tool_session(ws_ctx, work, Event()) as request:
        before = request.channel.call("study_status", {})
        journal.emit("phase", phase="needs_researcher", blocker="Select the interval")
        if sealed:
            ws.restrict_access((str(journal.path),), blinded=False)
        after = request.channel.call("study_status", {})
    assert before.ok and after.ok and not before.console["attention"] and after.console["attention"]
    before.freshness = after.freshness
    data = before.model_dump_json().encode()
    assert journal.events()[-1]["result_sha256"] == hashlib.sha256(data).hexdigest()
