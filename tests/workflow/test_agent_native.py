"""What a researcher or agent can learn from the command line and tool replies."""

import json
import re
from threading import Event

import pytest
from tests.conftest import sign, write_study
from tests.unit.server.test_tool_session import task
from tests.workflow import test_conductor as recorded
from typer.testing import CliRunner

from myrmidon.cli import app
from myrmidon.core.observation import model_view
from myrmidon.core.tool import REGISTRY
from myrmidon.orchestration.conductor import conduct
from myrmidon.server.tool_session import tool_session

study = recorded.study
ISSUE = "Which time window should the report use?"


@pytest.fixture
def review(study, tmp_path, cli_env):
    ctx, files, _ = study
    root = ctx.workspace.root
    setup = [recorded.script(files)[2], ([], recorded.verdict("approve"))]
    conduct(ctx, recorded.QUESTION, runner=recorded.ScriptedRunner(setup, tmp_path, root))
    sign(ctx)
    report = [recorded.script(files)[4], ([], recorded.verdict("needs_researcher", ISSUE))]
    conduct(ctx, recorded.QUESTION, runner=recorded.ScriptedRunner(report, tmp_path, root),
            resume=True)


def command(*args):
    return CliRunner().invoke(app, list(args), catch_exceptions=False)


VIEWS = [("attention",), ("status", "--study", "test-study")]


def gap(step, reason):
    return pytest.mark.xfail(strict=True, raises=AssertionError, reason=f"Step {step}: {reason}")


def waiting(view):
    output = " ".join(command(*view).output.split())
    assert "test-study" in output and "researcher" in output.lower()
    assert "nothing waits on you" not in output.lower()
    return output


@gap(1, "the report review needs a researcher reply")
@pytest.mark.parametrize("view", VIEWS, ids=["attention", "status"])
def test_step1_review(review, view):
    output = waiting(view)
    assert ISSUE in output
    assert re.search(r"myrmidon workflow (?=[^`]*--resume\b)(?=[^`]*--reply[ =]\S+)"
                     r"[^`]*--study[ =]\S*test-study\b", output)


@pytest.fixture
def unanswered(ws_ctx, cli_env):
    (ws_ctx.workspace.stage("input") / "conf.gro").write_text("acetone in water\n")
    write_study(ws_ctx, {"question": "Equilibrate the box",
                         "system_files": [{"path": "01_input/conf.gro", "kind": "structure"}]})


@gap(1, "the mandate needs a ceiling from the researcher")
@pytest.mark.parametrize("view", VIEWS, ids=["attention", "status"])
def test_step1_mandate(unanswered, view):
    output = waiting(view)
    assert "How many core-hours may this study book at most?" in output
    assert re.search(r"myrmidon call mandate_write (?=[^`]*ceiling_core_h=\S+)"
                     r"[^`]*--study[ =]\S*test-study\b", output)


@pytest.fixture
def preview(study, cli_env):
    ctx, files, _ = study

    def show(ceiling):
        proposal = recorded.proposal(files, 500)
        proposal.pop("workflow")
        write_study(ctx, {**proposal, "question": recorded.QUESTION, "ceiling_core_h": ceiling})
        return command("approve", "--show", "--study", "test-study")

    return show


@pytest.mark.parametrize("ceiling,exit_code", [(0.001, 1), (0.168, 0)])
def test_step2_preview_outcome(preview, ceiling, exit_code):
    shown = preview(ceiling)
    assert shown.exit_code == exit_code
    assert f"{ceiling} core-h" in shown.output and "0.168 core-h" in shown.output


@gap(2, "explain the block and the smallest ceiling that covers both bookings")
def test_step2_over_ceiling(preview):
    text = " ".join(preview(0.001).output.lower().split())
    assert re.search(r"cannot be approved|can.t be approved|approval.{0,18}(block|refus)", text)
    assert re.search(r"(over|exceed|above|more than|higher than).{0,35}ceiling|ceiling too low",
                     text)
    # Two whole-node bookings of 0.084 core-h each.
    assert re.search(r"(minimum|smallest|at least|raise the ceiling to|>=|≥).{0,36}"
                     r"0\.168 core-h", text)
    assert "book" in text and re.search(r"sum|total|add", text)
    assert re.search(r"not (the )?(expected|predicted|actual) (use|usage|consumption|spend)", text)


@gap(2, "say when approval can proceed")
def test_step2_within_ceiling(preview):
    text = preview(1).output.lower()
    assert re.search(r"can be approved|ready for approval|approval (would|can) (pass|proceed|"
                     r"succeed)|approvable", text)


@pytest.fixture
def call(ws_ctx):
    with tool_session(ws_ctx, task(ws_ctx, "lead"), Event()) as request:
        yield lambda name, args: model_view(request.channel.call(name, args))


@pytest.fixture(params=["source", "results"])
def script_error(request, ws_ctx, call):
    (ws_ctx.workspace.root / "count.py").write_text(
        """open("count.json", "w").write('{"count": 1}')\n""")
    if request.param == "source":
        return call("script_run", {}), "SCRIPT_SOURCE_MISSING"
    reply = call("script_run", {"script": "count.py", "kind": "analysis"})
    return reply, "SCRIPT_ANALYSIS_NO_RESULTS"


def test_step3_script_outcome(script_error):
    reply, code = script_error
    assert reply["ok"] is False and reply["error"]["code"] == code


@gap(3, "show the missing argument in a valid script_run call")
def test_step3_script_example(script_error):
    reply, code = script_error
    explanation = reply["error"]["message"].lower()
    # Accept an example in prose or a structured next call. Field names alone do not help.
    examples = [json.dumps(item["script_run"]) for item in reply.get("next_call", [])
                if "script_run" in item]
    for line in (reply["summary"], explanation, reply["error"].get("hint", "")):
        examples.extend(re.findall(r"\bscript_run(?:\(| +(?=\w+=))([^`\n]+)", line))
    source = r"""\b(?:script|code)["']?\s*[:=]\s*["']?[^\s"'),}]+"""
    results = r"""\bresults["']?\s*[:=]\s*["']?[\w./-]+\.json\b"""
    if code == "SCRIPT_SOURCE_MISSING":
        assert "script" in explanation and "code" in explanation
        assert any(re.search(source, args) for args in examples)
    else:
        assert "results" in explanation
        assert any(re.search(source, args) and re.search(results, args) for args in examples)


def test_step3_inline_script_still_allowed(ws_ctx, call):
    ws_ctx.process.answer("script", stdout="done")
    assert call("script_run", {"code": "print('done')", "walltime_min": 2})["ok"] is True


def schema(call, name):
    return call("catalog_lookup", {"kind": "schema", "query": name})


def test_step3_schema_outcomes(call):
    assert schema(call, "ligand_placement")["ok"] is False
    offered = schema(call, "decision_record")
    assert offered["ok"] is True and offered["data"]["tool_schema"]["name"] == "decision_record"
    denied = call("stage_run", {"stage": "relax"})
    assert denied["ok"] is False and denied["error"]["code"] == "ASSIGNMENT_SCOPE"


@gap(3, "distinguish a wrong tool name from a permission refusal")
def test_step3_unknown_name(call):
    reply = schema(call, "ligand_placement")
    assert not re.search("SCOPE|PERMISSION|DENIED|FORBIDDEN|UNAUTHORIZED", reply["error"]["code"])
    text = json.dumps(reply).lower()
    assert "ligand_placement" in text
    assert re.search(r"not (an? )?(offered )?tool|unknown tool|no such tool|not offered", text)
    assert ("decision_record" in text and "file_read" in text
            or re.search(r"(see|list|check|choose from|look at).{0,40}tools", text))


def test_step3_wait_bound(ws_ctx):
    reply = model_view(REGISTRY.call("stage_run", ws_ctx, {"stage": "relax", "wait_seconds": 600}))
    assert reply["ok"] is False and reply["error"]["code"] == "INVALID_PARAMS"
    assert all(value in reply["error"]["message"] for value in ("wait_seconds", "540", "600"))
