"""What a model can see, call and leave on the ledger in each interface."""

import asyncio
import json
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

from myrmidon.core import provenance, tool
from myrmidon.core.tool import REGISTRY
from myrmidon.core.workspace import LEDGER_FILENAME
from myrmidon.server.agent.loop import AgentLoop, tool_schemas
from myrmidon.server.mcp_server import Session, _RegistryServer, build_server
from myrmidon.tools.profiles import exposed


def _listed(server):
    return [spec.model_dump_json().encode() for spec in asyncio.run(server.list_tools())]


def _call(server, name, **arguments):
    result = asyncio.run(server.call_tool(name, arguments))
    return json.loads(result.content[0].text)


@pytest.mark.parametrize("profile", ["study", "all", "operator"])
def test_default_tools_match_the_typed_registry_byte_for_byte(ws_ctx, profile, monkeypatch):
    ctx = ws_ctx
    ctx.config.tool_profile = profile
    reference = _RegistryServer("typed", ctx, None, Session())
    for spec in exposed(REGISTRY, ctx.engines, profile, blinded=ctx.blinded):
        reference.register(spec)
    expected = tool_schemas(exposed(REGISTRY, ctx.engines, profile, operator_dispatch=True,
                                    blinded=ctx.blinded), profile)
    server = build_server(ctx=ctx)
    assert _listed(server) == _listed(reference)
    assert json.dumps(AgentLoop("fake", ctx)._all_tools()).encode() == json.dumps(expected).encode()

    # Hold the clock and event identity fixed so the actual JSON lines are comparable.
    now = datetime.now(UTC)
    monkeypatch.setattr(provenance, "datetime", SimpleNamespace(now=lambda zone: now))
    monkeypatch.setattr(tool, "time", SimpleNamespace(monotonic=lambda: 0))
    monkeypatch.setattr(tool, "new_event_id", lambda: "ev-read")
    ledger = ctx.workspace.ledger.path
    REGISTRY.call("skill_lookup", ctx, {})
    line = ledger.read_bytes().splitlines(keepends=True)[-1]
    assert _call(server, "skill_lookup")["ok"]
    assert ledger.read_bytes().splitlines(keepends=True)[-1] == line


def test_console_is_local_to_the_session_and_reads_relay_usage(ws_ctx, tmp_path):
    typed = _listed(build_server(ctx=ws_ctx))
    usage = tmp_path / "usage.json"
    ws_ctx.config.session.console = True
    server = build_server(ctx=ws_ctx, usage=usage)
    assert {s.name for s in asyncio.run(server.list_tools())} == {
        "command", "describe", "skill_lookup"}
    usage.write_text(json.dumps({"tokens": 31, "limit": 73}))
    result = _call(server, "command", thing="session", action="show")
    data = result["data"]
    assert set(data) == {"did", "out", "state", "cost", "next"}
    assert data["state"]["route"] == "client"
    assert {"thing": "session", "action": "show"} in data["next"]["command"]
    assert data["out"]["values"]["ceilings"]["billed"]["unspent"] == 42
    event = ws_ctx.workspace.ledger.get(result["provenance_id"])
    assert event.tool == "command" and event.params == {
        "thing": "session", "action": "show", "arguments": {}}
    assert _call(server, "skill_lookup")["ok"]
    ws_ctx.config.session.console = False
    assert _listed(build_server(ctx=ws_ctx)) == typed


@pytest.mark.parametrize("action", ["approve", "allowance", "answer"])
def test_the_model_cannot_act_as_the_researcher(ws_ctx, action):
    ws_ctx.config.session.console = True
    server = build_server(ctx=ws_ctx)
    description = _call(server, "describe")["data"]["out"]["values"]
    assert description["actions"][action]["who"] == "researcher"
    result = _call(server, "command", thing="session", action=action,
                   arguments={"person": "researcher"})
    assert not result["ok"]
    assert action not in {step["action"] for step in result["data"]["next"]["command"]}
    assert result["findings"][0]["details"]["who"] == "researcher"
    assert ws_ctx.workspace.ledger.get(result["provenance_id"]).kind == "gate_refused"


@pytest.mark.parametrize("profile", ["critic", "operator"])
def test_the_command_cannot_reach_a_script_outside_its_profile(ws_ctx, profile):
    ws_ctx.config.session.console = True
    ws_ctx.config.tool_profile = profile
    server = build_server(ctx=ws_ctx)
    data = _call(server, "describe")["data"]
    assert data["out"]["values"]["things"] == ["machine", "session", "status"]
    assert {step["thing"] for step in data["next"]["command"]} == {"machine", "session", "status"}
    refusal = _call(server, "command", thing="script", action="do", arguments={"code": "pass"})
    assert not refusal["ok"] and refusal["error"]["code"] == "THING_UNAVAILABLE"
    assert not ws_ctx.process.calls


@pytest.mark.parametrize("minutes,ok", [(1, True), (10, False)])
def test_script_dispatch_uses_one_gated_record_without_person_authority(ws_ctx, minutes, ok):
    ws_ctx.config.session.console = True
    ws_ctx.process.answer("script", stdout="done")
    server = build_server(ctx=ws_ctx)
    result = _call(server, "command", thing="script", action="do",
                   arguments={"code": "print('done')", "walltime_min": minutes})
    event, = (e for e in ws_ctx.workspace.ledger.events() if e.tool in {"script_run", "command"})
    assert event.tool == "script_run" and result["ok"] == event.ok == ok
    assert event.event_id == result["provenance_id"] == result["data"]["state"]["event"]
    assert bool(ws_ctx.process.calls) == ok
    if not ok:
        assert result["error"]["code"] == event.error.code == "MANDATE_ABSENT"
        assert event.kind == "gate_refused" and not event.warnings_acknowledged


def test_closed_command_does_not_consume_a_file_named_in_its_arguments(ws_ctx):
    ws_ctx.config.session.console = True
    (ws_ctx.workspace.root / "held").write_text("reserved")
    ws_ctx.workspace.restrict_access(("held",), blinded=False)
    result = _call(build_server(ctx=ws_ctx), "command", thing="shell", action="do",
                   arguments={"script": "held"})
    assert not result["ok"] and result["data"]["next"]
    assert not ws_ctx.workspace.ledger.get(result["provenance_id"]).inputs


def test_script_description_fits_without_losing_arguments(ws_ctx):
    from myrmidon.console import script
    from myrmidon.server.agent.loop import RESULT_BUDGET

    ws_ctx.config.session.console = True
    server = build_server(ctx=ws_ctx, delivery_budget=RESULT_BUDGET)
    result = _call(server, "describe", thing="script")
    assert RESULT_BUDGET.size(result) <= RESULT_BUDGET.limit
    assert "delivery_notice" not in result
    assert not _unavailable(json.dumps(result), {s.name for s in asyncio.run(server.list_tools())})
    actions = result["data"]["out"]["values"]["actions"]
    for name in ("check", "preview", "do"):
        schema = actions[name]["arguments"]
        if "$ref" in schema:
            target = result
            for key in schema["$ref"].split("/")[1:]:
                target = target[key]
            schema = target
        expected = script(ws_ctx).actions[name].describe()["arguments"]
        for field, prop in expected["properties"].items():
            if _unavailable(prop["description"] or "", set()):
                shown = schema["properties"][field]["description"]
                assert shown and shown in prop["description"]
                prop["description"] = shown
        assert schema == expected


def test_researcher_authority_is_explicit_even_for_an_unavailable_thing(ws_ctx):
    ws_ctx.config.session.console = True
    result = _call(build_server(ctx=ws_ctx), "command", thing="mandate", action="approve")
    assert result["findings"][0]["details"]["who"] == "researcher"
    assert not result["ok"]
    assert "approve" not in {s["action"] for s in result["data"]["next"]["command"]}


@pytest.mark.parametrize("code,exit_code,failure", [
    ("raise SystemExit(1)", 1, None),
    ("if :", None, "gate_refused"),
])
def test_command_outcome(ws_ctx, code, exit_code, failure):
    from myrmidon.server.console import session_tools

    ws_ctx.config.session.console = True
    ws_ctx.process.answer("script", returncode=exit_code, stderr="ValueError: hidden-value")
    registry, _ = session_tools(ws_ctx, counters={})
    env = {"MODE": "hidden-value", "PREFIX": "ev", "STATUS": "SCRIPT_FAILED"}
    result = registry.call("command", ws_ctx, dict(
        thing="script", action="do", arguments={"code": code, "label": "x" * 2048, "env": env}))
    assert "hidden-value" not in result.model_dump_json()
    event = ws_ctx.workspace.ledger.get(result.provenance_id)
    assert event.tool == "script_run" and not event.ok and not result.ok
    assert result.error.code == event.error.code == result.out["values"]["error"]["code"]
    assert result.provenance_id == result.out["values"]["provenance_id"] == result.state["event"]
    assert result.failure == failure
    assert result.out["values"].get("exit_code") == event.exit_code == exit_code


@pytest.mark.parametrize("inputs", [["abc\0def"], []], ids=["inputs", "process"])
def test_action_exception(ws_ctx, inputs):
    def broken(*args, **kwargs):
        raise RuntimeError(__file__)

    ws_ctx.process = broken
    ws_ctx.config.session.console = True
    result = _call(build_server(ctx=ws_ctx), "command", thing="script", action="do",
                   arguments={"code": "pass", "inputs": inputs})
    assert not result["ok"] and "log_tail" not in result
    assert result["data"]["out"]["findings"][0]["id"] == result["error"]["code"]
    assert {"thing": "script", "action": "describe"} in result["data"]["next"]["command"]
    assert __file__ not in json.dumps(result)
    assert "log_tail" not in result["data"]["out"]["values"]


@pytest.mark.parametrize("action", ["check", "preview", "do"])
def test_answer_bounds(ws_ctx, action):
    ws_ctx.config.session.console = True
    value = "x" * 2048
    ws_ctx.process.answer("script", stdout="hidden " + value,
                          writes={"values.json": '{"sample": "hidden", "code": "hidden"}'})
    result = _call(build_server(ctx=ws_ctx), "command", thing="script", action=action,
                   arguments={"code": "pass  # hidden",
                              "env": {"API_KEY": "hidden", "MODE": "script"},
                              "args": [value], "results": "values.json"})
    assert result["ok"]
    assert "hidden" not in json.dumps(result) and value not in json.dumps(result)
    args = result["data"]["did"]["arguments"]
    assert result["data"]["did"]["thing"] == "script" and args["code"].startswith("pass")
    assert args["env"] == {"type": "dict", "length": 2}
    assert args["args"][0]["length"] == len(value)


@pytest.mark.parametrize("action", ["describe", "preview", "do"])
def test_answer_paths(ws_ctx, action):
    import sys

    ws_ctx.config.session.console = True
    ws_ctx.process.answer("script")
    server = build_server(ctx=ws_ctx)
    result = (_call(server, "describe", thing="script") if action == "describe" else
              _call(server, "command", thing="script", action=action, arguments={"code": "pass"}))
    assert result["ok"]
    shown = json.dumps(result)
    assert sys.executable not in shown
    assert str(ws_ctx.workspace.root) not in shown and ws_ctx.workspace.origin not in shown
    assert result["data"]["state"]["study"] == "."


@pytest.mark.parametrize("thing,arguments,ok", [
    ("script", {"code": "pass"}, True), ("design", {}, True),
    ("script", {"code": "if :  # hidden-value", "env": {"API_KEY": "hidden-value"}}, False),
    ("design", {"spec": {}}, False), ("script", [], False),
])
@pytest.mark.parametrize("action", ["check", "preview"])
def test_rehearsal_leaves_no_records(ws_ctx, thing, arguments, ok, action):
    from tests.unit.console.test_design import prepared
    from tests.unit.console.test_script import _contents

    from myrmidon.server.agent.loop import RESULT_BUDGET

    prepared(ws_ctx)
    ws_ctx.config.session.console = True
    session = Session()
    server = build_server(ctx=ws_ctx, session=session, delivery_budget=RESULT_BUDGET)
    before = _contents(ws_ctx.workspace)
    result = _call(server, "command", thing=thing, action=action, arguments=arguments)
    session.close(None)
    assert result["ok"] == ok and "hidden-value" not in json.dumps(result)
    assert _contents(ws_ctx.workspace) == before


@pytest.mark.parametrize("profile,booking", [("study", {"command"}), ("critic", set())])
def test_command_booking(ctx, profile, booking):
    from myrmidon.server.console import session_tools

    ctx.config.session.console = True
    _, specs = session_tools(ctx, profile=profile, counters={})
    assert {s.name for s in specs if tool.books(s)} == booking
    assert {s.name for s in specs if s.expensive} == booking


def _unavailable(text, names):
    import re

    return {s.name for s in REGISTRY.specs()}.difference(names) & set(re.findall(r"\w+", text))


@pytest.mark.parametrize("fixture,error", [("ctx", "NO_STUDY"), ("nvt_system", None)])
def test_command_guidance(ctx, request, fixture, error):
    from myrmidon.console import THINGS

    request.getfixturevalue(fixture)
    ctx.config.session.console = True
    server = build_server(ctx=ctx)
    names = {s.name for s in asyncio.run(server.list_tools())}
    result = _call(server, "command", thing="script", action="do",
                   arguments={"code": "pass", "walltime_min": ctx.config.session.max_minutes + 1})
    assert result.get("error", {}).get("code") == error
    assert bool(result["data"]["out"]["values"].get("job_id")) == (error is None)
    assert not _unavailable(json.dumps(result), names)
    assert result["data"]["next"]["try"] == THINGS["script"](ctx).actions["try"]
    for step in result["data"]["next"]["command"]:
        description = _call(server, "describe", thing=step["thing"])["data"]["out"]["values"]
        assert "arguments" in description["actions"][step["action"]]


@pytest.mark.parametrize("phase", [None, "analysis"])
def test_console_system(ws_ctx, tmp_path, phase):
    from myrmidon.server.agent.prompts import workflow_system_prompt

    ws_ctx.config.session.console = True
    loop = AgentLoop("fake", ws_ctx, transcript_dir=tmp_path)
    loop.phase = phase
    loop.start(workflow_system_prompt() if phase else None)
    names = {s["function"]["name"] for s in loop._all_tools()}
    system = loop.messages[0]["content"]
    assert not _unavailable(system, names)
    assert names <= set(system.split())
    loop.start(messages=[{"role": "system", "content": workflow_system_prompt()}])
    assert not _unavailable(loop.messages[0]["content"], names)


def test_partial_exception(ws_ctx, nvt_system):
    ws_ctx.config.session.console = True
    result = _call(build_server(ctx=ws_ctx), "command", thing="script", action="check",
                   arguments={"code": "pass", "inputs": ["a\0b"], "walltime_min": 10, "bad": 1})
    assert "log_tail" not in result
    assert {f["id"] for f in result["data"]["out"]["findings"]} >= {
        "INVALID_ARGUMENT", "GATE_RAISED"}


@pytest.mark.parametrize("tool_name,request_args,error,events", [
    ("command", {"action": "show"}, None, []),
    ("describe", {}, None, []),
    ("command", {"action": "approve"}, "ACTION_CLOSED", ["gate_refused"]),
    ("command", {"action": "show", "arguments": {"path": "another"}},
     "INVALID_ARGUMENT", ["gate_refused"]),
    ("command", {"action": "show", "arguments": []}, "INVALID_PARAMS", []),
])
def test_status_accounting(ws_ctx, tool_name, request_args, error, events):
    ws_ctx.config.session.console = True
    session = Session()
    server = build_server(ctx=ws_ctx, session=session)
    ledger = ws_ctx.workspace.ledger
    before = len(list(ledger.events()))
    result = _call(server, tool_name, thing="status", **request_args)
    session.close(None)
    recorded = list(ledger.events())[before:]
    assert result.get("error", {}).get("code") == error
    assert [e.kind for e in recorded] == ["session_start", *events, "session_end"]
    assert [e.event_id for e in recorded[1:-1]] == (
        [result["provenance_id"]] if events else [])


@pytest.mark.parametrize("path,action", [("", "show"), ("absent", "approve")])
def test_status_record(ws_ctx, path, action):
    from myrmidon.server.console import session_tools

    typed = REGISTRY.call("study_status", ws_ctx, {"path": path})
    ws_ctx.config.session.console = True
    registry, _ = session_tools(ws_ctx, counters={})
    console = registry.call("command", ws_ctx, {"thing": "status", "action": action})
    assert (console.ok, console.record) == (typed.ok, typed.record)


def test_invalid_command(ws_ctx):
    from myrmidon.server.console import session_tools

    ws_ctx.config.session.console = True
    registry, _ = session_tools(ws_ctx, counters={})
    result = registry.call("command", ws_ctx, [])
    assert not result.ok and result.failure == "invalid_params"


@pytest.mark.parametrize("record,contents,state", [
    ("protocol.yaml", b"schema: key=withheld", "unknown"),
    ("protocol.yaml", b"key=withheld", "unknown"),
    ("mandate.yaml", b"schema: key=withheld", "blocked"),
    ("inbox.jsonl", b"key=withheld", "unknown"),
    (LEDGER_FILENAME, b"key=withheld\xff\n", "unknown"),
])
@pytest.mark.parametrize("action", ["show", "describe"])
def test_unreadable_record(ws_ctx, record, contents, state, action):
    ws_ctx.config.session.console = True
    (ws_ctx.workspace.root / record).write_bytes(contents)
    result = _call(build_server(ctx=ws_ctx), "command", thing="status", action=action)
    assert "withheld" not in json.dumps(result) and "log_tail" not in result
    assert not result["ok"] and result["findings"][0]["suggestion"]
    assert result["data"]["state"]["lifecycle"] == state
    assert result["provenance_id"]


@pytest.mark.parametrize("depth", ["brief", "full"])
def test_unreadable_job(ctx, tmp_path, depth):
    import sqlite3

    from tests.conftest import planted_run, planted_study

    from myrmidon.execution.backend import JobState
    from myrmidon.execution.jobstore import JOBSTORE_FILENAME

    ctx.config.session.console = True
    ws = ctx.workspace = planted_study(ctx.config.studies_root, "motion", origin=tmp_path,
                                       stages=["sample"])
    planted_run(ws, "sample", job=JobState.RUNNING, collected=False)
    with sqlite3.connect(ws.state_dir / JOBSTORE_FILENAME) as db:
        db.execute("UPDATE jobs SET state = 'key=withheld'")
    result = _call(build_server(ctx=ctx), "command", thing="status", action="show",
                   arguments={"depth": depth})
    assert "withheld" not in json.dumps(result) and "log_tail" not in result
    assert str(tmp_path) not in json.dumps(result)
    assert not result["ok"] and result["findings"][0]["suggestion"]
    assert result["data"]["cost"]["core_h_left"] == "unknown"
    assert not ws.ledger.get(result["provenance_id"]).ok


def test_design_reads_without_writing_then_returns_the_workflows_record(ws_ctx):
    from tests.unit.console.test_design import prepared
    from tests.unit.console.test_script import _contents

    from myrmidon.server.agent.loop import RESULT_BUDGET
    from myrmidon.server.console import session_tools

    prepared(ws_ctx)
    ws_ctx.config.session.console = True
    registry, _ = session_tools(ws_ctx, counters={})
    ws = ws_ctx.workspace
    before = _contents(ws)
    for action in ("check", "preview"):
        result = registry.call("command", ws_ctx, {"thing": "design", "action": action})
        assert result.ok and result.next
    assert _contents(ws) == before
    server = build_server(ctx=ws_ctx, delivery_budget=RESULT_BUDGET)
    form = _call(server, "command", thing="design", action="describe",
                 arguments={"kind": "qmmm", "section": "QMMMDesign"})
    assert "delivery_notice" not in form
    section = form["data"]["out"]["values"]["schema"]
    assert section["properties"]["contrasts"]["description"]
    result = registry.call("command", ws_ctx, {"thing": "design", "action": "do"})
    assert result.ok
    calls = [e for e in ws.ledger.events() if e.kind == "call" and e.tool != "study_create"]
    assert [e.tool for e in calls] == ["protocol_write", "mandate_write"]
    assert result.provenance_id == calls[-1].event_id


def test_status_requires_its_step(ctx, tmp_path):
    from tests.conftest import planted_study

    from myrmidon.server.console import session_tools

    ctx.config.session.console = True
    ctx.workspace = planted_study(ctx.config.studies_root, "motion", origin=tmp_path,
                                  stages=["sample"])
    registry, _ = session_tools(ctx, counters={}, phase_tools=set())
    result = registry.call("command", ctx, dict(thing="status", action="show"))
    assert not result.ok and result.error.code == "THING_UNAVAILABLE"
    assert "outstanding" not in result.out["values"]
    assert all(step["thing"] != "status" for step in result.next["command"])
    limited, _ = session_tools(ctx, counters={}, phase_tools={"file_check"})
    answer = limited.call("command", ctx, dict(thing="stage", action="describe"))
    assert "lifecycle" not in answer.state
    session = registry.call("command", ctx, dict(thing="session", action="show"))
    assert "calls" not in session.out["values"]


def test_a_phase_without_preparation_cannot_build_a_design(ws_ctx):
    from myrmidon.server.console import session_tools

    ws_ctx.config.session.console = True
    registry, _ = session_tools(ws_ctx, counters={},
                                phase_tools={"protocol_write", "mandate_write"})
    answer = registry.call("command", ws_ctx, {"thing": "design", "action": "do"})
    assert answer.error.code == "THING_UNAVAILABLE"


@pytest.mark.parametrize("arguments", [{"spec": {}}, []], ids=["spec", "arguments"])
def test_refused_preview(ws_ctx, arguments):
    from tests.unit.console.test_script import _contents

    from myrmidon.server.console import session_tools
    from myrmidon.server.delivery import prepare_delivery

    ws_ctx.config.session.console = True
    registry, _ = session_tools(ws_ctx, counters={})
    before = _contents(ws_ctx.workspace)
    result = registry.call("command", ws_ctx, dict(
        thing="design", action="preview", arguments=arguments))
    assert not result.ok and _contents(ws_ctx.workspace) == before
    prepare_delivery(result, ws_ctx.workspace, None)
    assert _contents(ws_ctx.workspace) == before


def test_large_preview(ws_ctx):
    from tests.unit.console.test_script import _contents
    from tests.unit.workflows.test_force_matching import calibration_spec

    from myrmidon.server.agent.loop import RESULT_BUDGET

    ws_ctx.config.session.console = True
    spec = calibration_spec()
    spec["sampling"]["starts"] = [f"s{i}" for i in range(20)]
    server = build_server(ctx=ws_ctx, delivery_budget=RESULT_BUDGET)
    before = _contents(ws_ctx.workspace)
    result = _call(server, "command", thing="design", action="preview", arguments={"spec": spec})
    assert result["ok"] and _contents(ws_ctx.workspace) == before


def _calibration(ctx, phase_tools=None, registry=REGISTRY):
    import shutil

    from tests.conftest import GROMACS_FIXTURES, compiles
    from tests.unit.execution.test_fitting import FM
    from tests.unit.workflows.test_force_matching import calibration_spec

    from myrmidon.server.console import session_tools

    ctx.config.session.console = True
    shutil.copytree(FM, ctx.workspace.root / "inputs")
    compiles(ctx.process, GROMACS_FIXTURES / "grompp_pp_acetone_equilibrated.top")
    registry, _ = session_tools(ctx, counters={}, phase_tools=phase_tools, registry=registry)
    return registry, dict(thing="design", action="do", arguments={"spec": calibration_spec()})


@pytest.mark.parametrize("subset", [False, True], ids=["phase", "registry"])
def test_phase(ws_ctx, subset):
    allowed = {"study_status", "system_build", "protocol_write", "mandate_write"}
    registry, call = _calibration(ws_ctx, allowed, REGISTRY.select(allowed) if subset else REGISTRY)
    answer = registry.call("command", ws_ctx, call)
    events = list(ws_ctx.workspace.ledger.events())
    assert not [e.tool for e in events if e.tool == "force_matching_dataset"]
    assert not answer.ok and answer.error.code == "THING_UNAVAILABLE"


def test_dataset_retry(ws_ctx):
    from tests.unit.console.test_design import prepared

    registry, call = _calibration(ws_ctx)
    result = registry.call("command", ws_ctx, call)
    assert not result.ok
    assert ws_ctx.workspace.ledger.get(result.provenance_id).tool == "force_matching_dataset"
    prepared(ws_ctx)
    assert registry.call("command", ws_ctx, dict(thing="design", action="do")).ok


def test_provenance(ws_ctx):
    from tests.unit.workflows.test_force_matching import calibration_spec

    from myrmidon.server.console import session_tools

    ws_ctx.config.session.console = True
    registry, _ = session_tools(ws_ctx, counters={})
    result = registry.call("command", ws_ctx, dict(
        thing="design", action="do", arguments={"spec": calibration_spec()}))
    failures = [e for e in ws_ctx.workspace.ledger.events() if not e.ok]
    event, = failures
    assert event.tool == "protocol_write" and result.provenance_id == event.event_id
    assert result.error.code == event.error.code == "MANDATE_SYSTEM_FILE_MISSING"


@pytest.mark.parametrize("given", [
    {"tool": "system_build", "params": {"bad": 1}}, {"property": "absent"}, {"pairs": {}},
], ids=["params", "property", "pairs"])
def test_measurement_form(ws_ctx, given):
    from tests.unit.console.test_script import _contents

    from myrmidon.console import THINGS

    _, call = _calibration(ws_ctx)
    data = call["arguments"]["spec"]
    data["measure"]["contact"].update(given)
    before = _contents(ws_ctx.workspace)
    for verb in ("check", "preview", "do"):
        answer = THINGS["design"](ws_ctx).ask(verb, spec=data)
        assert any(f.needs == ["measure.contact"] for f in answer.out.findings)
    assert _contents(ws_ctx.workspace) == before


def test_prepared_parameters_reach_the_session_without_a_write(ws_ctx, nvt_system):
    from tests.unit.console.test_script import _contents

    from myrmidon.execution.prepare import StagePrepareRequest, prepare_stage
    from myrmidon.server.agent.loop import RESULT_BUDGET

    assert prepare_stage(ws_ctx, StagePrepareRequest(stage="nvt")).ok
    ws_ctx.config.session.console = True
    server = build_server(ctx=ws_ctx, delivery_budget=RESULT_BUDGET)
    assert _call(server, "describe", thing="stage")["ok"]
    before = _contents(ws_ctx.workspace)
    result = _call(server, "command", thing="stage", action="show", arguments={"stage": "nvt"})
    assert result["ok"] and "delivery_notice" not in result
    assert RESULT_BUDGET.size(result) <= RESULT_BUDGET.limit
    values = result["data"]["out"]["values"]
    assert len(values["parameters"]) == values["total"] > 0 and values["next_offset"] is None
    assert all(row["effective"] is None for row in values["parameters"])
    assert values["sources"]["gromacs"]["status"] == "unattested"
    assert _contents(ws_ctx.workspace) == before


@pytest.mark.parametrize(("key", "value", "expected"), [
    pytest.param("define", "-DFOO=1 -DAPI_KEY=withheld", {"type": "str", "length": 26},
                 id="credential"),
    pytest.param("define", "-DFOO=1 -DAPI_KEY=" + "x" * 600, {"type": "str", "length": 618},
                 id="long"),
    pytest.param("include", "-I/other/path/inc", "-I<path>", id="path"),
])
def test_stage_display(ws_ctx, nvt_system, key, value, expected):
    from myrmidon.execution.prepare import StagePrepareRequest, prepare_stage

    prepared = prepare_stage(ws_ctx, StagePrepareRequest(stage="nvt"))
    path = ws_ctx.workspace.resolve(prepared.files["mdp"])
    path.write_text(path.read_text() + f"\n{key} = {value}\n")
    ws_ctx.config.session.console = True
    result = _call(build_server(ctx=ws_ctx), "command", thing="stage", action="show",
                   arguments={"stage": "nvt", "parameter": key})
    assert "withheld" not in json.dumps(result) and "/other/path" not in json.dumps(result)
    row, = result["data"]["out"]["values"]["parameters"]
    assert row["requested"] == expected


@pytest.fixture
def unsettled(ws_ctx, nvt_system, monkeypatch):
    from myrmidon.core.mandate import holding
    from myrmidon.execution.backend import JobSpec, JobState
    from myrmidon.execution.jobstore import open_jobstore

    def unexpected(*args, **kwargs):
        pytest.fail("A refusal or machine read must not contact the scheduler")

    ws_ctx.config.session.console = True
    ws = ws_ctx.workspace
    approval = holding(ws)
    store = open_jobstore(ws)
    job = store.add(ws_ctx.backend.name, "first", JobSpec(argv=[], cwd=ws.root),
                    meta={"mandate": approval.digest, "core_h_estimate": 2})
    store.update(job, JobState.COMPLETED)
    monkeypatch.setattr("myrmidon.execution.billing.read_partitions", unexpected)
    monkeypatch.setattr(ws_ctx.backend, "elapsed_s", unexpected)
    ws_ctx.config.backend = "slurm"
    return approval


@pytest.mark.parametrize("phase,thing,action,arguments,code", [
    (set(), "machine", "show", {}, "THING_UNAVAILABLE"),
    (set(), "script", "do", {}, "THING_UNAVAILABLE"),
    (set(), "session", "do", {}, "ACTION_CLOSED"),
    (set(), "session", "show", {"extra": 1}, "INVALID_ARGUMENT"),
    (None, "script", "preview", {"code": "if :", "walltime_min": 60}, "SCRIPT_SYNTAX"),
    (None, "script", "check", {"code": "pass", "extra": 1, "walltime_min": 60},
     "INVALID_ARGUMENT"),
], ids=["machine", "script", "closed", "invalid", "preview", "partial"])
def test_offline_refusal(ws_ctx, unsettled, phase, thing, action, arguments, code):
    from myrmidon.server.console import session_tools

    registry, _ = session_tools(ws_ctx, phase_tools=phase, counters={})
    result = registry.call("command", ws_ctx, dict(thing=thing, action=action, arguments=arguments))
    assert result.error.code == code
    assert result.next["command"]


def test_machine_reads_recorded_balances_without_writing(ws_ctx, unsettled):
    from tests.unit.console.test_script import _contents

    from myrmidon.server.agent.loop import RESULT_BUDGET

    ws = ws_ctx.workspace
    before = _contents(ws)
    session = Session()
    server = build_server(ctx=ws_ctx, session=session, delivery_budget=RESULT_BUDGET)
    for result in (_call(server, "describe", thing="machine"),
                   _call(server, "command", thing="machine", action="show")):
        assert result["ok"] and "delivery_notice" not in result
        cost = result["data"]["cost"]
        assert cost["core_h_spent"] == cost["tokens_spent"] == 0
        assert cost["core_h_left"] == "unknown"
    refused = _call(server, "command", thing="machine", action="show", arguments={"offset": -1})
    assert not refused["ok"] and refused["data"]["next"]["command"]
    session.close(None)
    assert _contents(ws) == before


def test_direct_refusal(ws_ctx, unsettled):
    from myrmidon.console import THINGS

    answer = THINGS["script"](ws_ctx).ask("check", code="if :", walltime_min=60)
    assert "SCRIPT_SYNTAX" in {finding.id for finding in answer.out.findings}
    assert answer.cost.core_h_left == "unknown"


def test_private_field_description(ctx, monkeypatch):
    from myrmidon.console.machine import MachineRequest
    from myrmidon.server.console import session_tools

    description = "Authorization: Basic withheld"
    schema = MachineRequest.model_json_schema()
    schema["properties"]["offset"]["description"] = description
    monkeypatch.setattr(MachineRequest, "model_json_schema", lambda: schema)
    ctx.config.session.console = True
    registry, _ = session_tools(ctx, counters={})
    result = registry.call("describe", ctx, {"thing": "machine"})
    assert result.ok
    show = result.out["values"]["actions"]["show"]
    assert show["arguments"]["properties"]["offset"]["description"] == {
        "type": "str", "length": len(description)}
