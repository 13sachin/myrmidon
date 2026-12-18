"""What a model can see, call and leave on the ledger in each interface."""

import asyncio
import json
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

from myrmidon.core import provenance, tool
from myrmidon.core.tool import REGISTRY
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
    assert data["state"]["route"] == "client" and data["next"]["show"] is None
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
    assert not result["ok"] and result["data"]["next"][action]
    assert result["findings"][0]["details"]["who"] == "researcher"
    assert ws_ctx.workspace.ledger.get(result["provenance_id"]).kind == "gate_refused"


@pytest.mark.parametrize("profile", ["critic", "operator"])
def test_the_command_cannot_reach_a_script_outside_its_profile(ws_ctx, profile):
    ws_ctx.config.session.console = True
    ws_ctx.config.tool_profile = profile
    server = build_server(ctx=ws_ctx)
    assert _call(server, "describe")["data"]["out"]["values"]["things"] == ["session"]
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
    actions = result["data"]["out"]["values"]["actions"]
    for name in ("check", "preview", "do"):
        schema = actions[name]["arguments"]
        if "$ref" in schema:
            target = result
            for key in schema["$ref"].split("/")[1:]:
                target = target[key]
            schema = target
        assert schema == script(ws_ctx).actions[name].describe()["arguments"]


def test_researcher_authority_is_explicit_even_for_an_unavailable_thing(ws_ctx):
    ws_ctx.config.session.console = True
    result = _call(build_server(ctx=ws_ctx), "command", thing="mandate", action="approve")
    assert result["findings"][0]["details"]["who"] == "researcher"
    assert not result["ok"] and result["data"]["next"]["approve"]


@pytest.mark.parametrize("code,exit_code,failure", [
    ("raise SystemExit(1)", 1, None),
    ("if :", None, "gate_refused"),
])
def test_command_outcome(ws_ctx, code, exit_code, failure):
    from myrmidon.server.console import session_tools

    ws_ctx.config.session.console = True
    ws_ctx.process.answer("script", returncode=exit_code)
    registry, _ = session_tools(ws_ctx, counters={})
    result = registry.call("command", ws_ctx, dict(
        thing="script", action="do", arguments={"code": code, "label": "x" * 2048}))
    event = ws_ctx.workspace.ledger.get(result.provenance_id)
    assert event.tool == "script_run" and not event.ok and not result.ok
    assert result.error.code == event.error.code == result.out["values"]["error"]["code"]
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
    assert result["data"]["next"]["describe"] is None
    assert __file__ not in json.dumps(result)
    assert "log_tail" not in result["data"]["out"]["values"]


@pytest.mark.parametrize("action", ["check", "preview", "do"])
def test_answer_bounds(ws_ctx, action):
    ws_ctx.config.session.console = True
    value = "x" * 2048
    ws_ctx.process.answer("script", stdout="hidden " + value)
    result = _call(build_server(ctx=ws_ctx), "command", thing="script", action=action,
                   arguments={"code": "pass", "env": {"API_KEY": "hidden", "MODE": "s"},
                              "args": [value]})
    assert result["ok"]
    assert "hidden" not in json.dumps(result) and value not in json.dumps(result)
    args = result["data"]["did"]["arguments"]
    assert result["data"]["did"]["thing"] == "script" and args["code"] == "pass"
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


def test_command_record_bounds(ws_ctx):
    from myrmidon.orchestration.report import render_report

    ws_ctx.config.session.console = True
    result = _call(build_server(ctx=ws_ctx), "command", thing="script", action="check",
                   arguments={"code": "if :", "env": {"API_KEY": "hidden-value"}})
    assert not result["ok"] and "hidden-value" not in json.dumps(result)
    event = ws_ctx.workspace.ledger.get(result["provenance_id"])
    assert event.params["arguments"]["env"] == {"type": "dict", "length": 1}
    assert "hidden-value" not in render_report(ws_ctx.workspace)
