"""Researcher actions at recorded workflow stops."""

import shlex

import pytest
from tests.conftest import sign, write_study
from tests.workflow import test_conductor as recorded

from myrmidon.orchestration.conductor import conduct
from myrmidon.orchestration.lab import study_card

study = recorded.study


def test_simulated_resume(study, tmp_path):
    ctx, files, _ = study
    root = ctx.workspace.root
    setup = [recorded.script(files)[2], ([], recorded.verdict("approve"))]
    conduct(ctx, recorded.QUESTION, runner=recorded.ScriptedRunner(setup, tmp_path, root))
    sign(ctx)
    report = [recorded.script(files)[4], ([], recorded.verdict("needs_researcher", "Which run?"))]
    result = conduct(ctx, recorded.QUESTION, runner=recorded.ScriptedRunner(report, tmp_path, root),
                     resume=True)
    item, = result.attention
    assert "--mock" in shlex.split(item.hint)
    assert study_card(root, root.parent).attention == [item]


@pytest.mark.parametrize("ceiling,expected", [(0.001, ["mandate"]), (0.168, ["approval"])])
def test_approval_matches_preview(study, cli_env, ceiling, expected):
    ctx, files, _ = study
    root = ctx.workspace.root
    proposal = recorded.proposal(files, 500)
    proposal.pop("workflow")
    written = write_study(ctx, {**proposal, "question": recorded.QUESTION,
                                "ceiling_core_h": ceiling})
    assert written.estimate_core_h == 0.168
    items = study_card(root, root.parent).attention
    assert [i.kind for i in items] == expected
    assert all(("myrmidon approve" in i.hint) == (i.kind == "approval") for i in items)


def test_design_before_approval(study, tmp_path):
    ctx, files, _ = study
    root = ctx.workspace.root
    proposal = recorded.proposal(files, 500)
    proposal.pop("workflow")
    setup = [([("protocol_write", proposal), ("mandate_write", {
        "question": recorded.QUESTION, "ceiling_core_h": 1})], "Proposed."), ([], "Unchanged.")]
    result = conduct(ctx, recorded.QUESTION, runner=recorded.ScriptedRunner(setup, tmp_path, root))
    assert result.blocker and not result.guided
    assert result.attention[0].subject == result.blocker
    assert [i.kind for i in result.attention] == ["review", "approval"]

    from myrmidon.core import mandate

    mandate.record_review(ctx.workspace, decision="revise", issues=["Check the interval"],
                          digest="review")
    items = study_card(root, root.parent, ctx=ctx).attention
    assert items[0].subject == result.blocker
    assert "Check the interval" in items[1].subject
    assert all(not i.hint for i in items)


def test_all_approval_blockers(study, cli_env):
    from myrmidon.core import mandate
    from myrmidon.core.simulation import read_protocol
    from myrmidon.orchestration.protocol import compiled

    ctx, files, _ = study
    ws = ctx.workspace
    proposal = recorded.proposal(files, 500)
    proposal.pop("workflow")
    write_study(ctx, {**proposal, "question": recorded.QUESTION, "ceiling_core_h": 0.001})
    mandate.record_review(ws, decision="revise", issues=["Check the interval"], digest="review")
    held = mandate.read_mandate(ws)
    preview = mandate.view(ws, held, compiled(ctx, read_protocol(ws), held.locks))
    items = study_card(ws.root, ws.root.parent).attention
    assert [i.kind for i in items] == ["mandate", "review"]
    assert all(i.subject in preview["preview"] and "approve" not in i.hint for i in items)


@pytest.mark.parametrize("old_booking", [False, True])
def test_simulated_stop_before_booking(ws_ctx, old_booking):
    import sqlite3

    from tests.unit.orchestration.test_lab import _legacy_store

    from myrmidon.orchestration.conductor import Conductor, WorkflowResult
    from myrmidon.orchestration.roles import Journal

    ws = ws_ctx.workspace
    if old_booking:
        path = ws.state_dir / "jobs.sqlite"
        _legacy_store(path)
        with sqlite3.connect(path) as db:
            db.execute("UPDATE jobs SET backend = 'local', state = 'COMPLETED'")
    log = Journal(ws.state_dir / "transcripts" / "lead.jsonl")
    log.emit("phase", phase="needs_researcher", blocker="Select an interval")
    conductor = Conductor(ws_ctx, journal=log, bind=None)
    result = conductor._closed(WorkflowResult(status="needs_researcher"))
    assert "--mock" in shlex.split(result.attention[0].hint)
    reopened, = study_card(ws.root, ws.root.parent).attention
    assert not reopened.hint or "--mock" in shlex.split(reopened.hint)


def test_revision_does_not_offer_blocked_approval(ws_ctx):
    from myrmidon.core import mandate
    from myrmidon.orchestration.mandate import MandateStatement, write_mandate

    ws = ws_ctx.workspace
    (ws.root / "system").write_text("coordinates")
    terms = MandateStatement(question="Relax", system_files=["system"], ceiling_core_h=1)
    write_mandate(ws_ctx, terms)
    mandate.record_review(ws, decision="revise", issues=["Check the interval"], digest="review")
    again = write_mandate(ws_ctx, terms)
    assert again.ok and "myrmidon approve" not in again.summary


def test_mandate_previews_hide_sealed_questions(ws_ctx, cli_env):
    from typer.testing import CliRunner

    from myrmidon.cli import app
    from myrmidon.core.tool import REGISTRY
    from myrmidon.orchestration.mandate import MandateStatement, write_mandate

    ws = ws_ctx.workspace
    write_mandate(ws_ctx, MandateStatement(question="Measure", questions=["Which interval?"]))
    ws.restrict_access(("mandate.yaml",), blinded=False)
    obs = REGISTRY.call("mandate_show", ws_ctx, {})
    shown = CliRunner().invoke(app, ["approve", "--show", "--study", str(ws.root)])
    assert obs.ok and shown.exit_code == 1
    for text in (shown.output, obs.model_dump_json()):
        assert "Which interval?" not in text and "sealed" in text and "researcher" in text


@pytest.mark.parametrize("ceiling", [0.001, 1])
def test_project_inputs_in_approval_views(study, cli_env, ceiling):
    from pathlib import Path

    from tests.workflow.test_agent_native import command

    from myrmidon.orchestration.mandate import MandateStatement, write_mandate

    ctx, files, _ = study
    ws = ctx.workspace
    proposal = recorded.proposal(files, 500)
    proposal.pop("workflow")
    assert write_study(ctx, proposal).ok
    extra = Path(ws.origin) / "reference.dat"
    extra.write_text("reference coordinates")
    written = write_mandate(ctx, MandateStatement(
        question=recorded.QUESTION, system_files=[str(extra)], ceiling_core_h=ceiling))
    assert written.ok and written.estimate_core_h == 0.168
    status = command("status", "--study", str(ws.root))
    attention = command("attention")
    preview = command("approve", "--show", "--study", str(ws.root))
    assert status.exit_code == attention.exit_code == 0
    assert preview.exit_code == int(ceiling < written.estimate_core_h)
    for result in (status, attention, preview):
        text = " ".join(result.output.split())
        assert "sealed" not in text
        assert (recorded.QUESTION if result is preview else ws.root.name) in text
        if ceiling < written.estimate_core_h:
            assert "cannot be approved" in text
            assert "0.168 core-h is more than the ceiling of 0.001 core-h" in text
            assert "minimum ceiling for these bookings is 0.168 core-h" in text
        elif result is preview:
            assert "can be approved" in text
        else:
            assert f"myrmidon approve --study {ws.root}" in text


def test_sealed_input_keeps_independent_questions(ws_ctx, cli_env):
    from tests.workflow.test_agent_native import command

    from myrmidon.core.tool import REGISTRY
    from myrmidon.orchestration.conductor import Conductor, WorkflowResult
    from myrmidon.orchestration.continuation import CONTINUE, Inbox
    from myrmidon.orchestration.lab import study_board
    from myrmidon.orchestration.mandate import MandateStatement, write_mandate
    from myrmidon.orchestration.roles import Journal

    ws = ws_ctx.workspace
    (ws.root / "system").write_text("coordinates")
    write_mandate(ws_ctx, MandateStatement(question="Relax", system_files=["system"],
                                           questions=["Which temperature?"]))
    Inbox(ws.root).ask("analysis", "Which interval?", [], [CONTINUE])
    ws.restrict_access(("system",), blinded=False)
    log = Journal(ws.state_dir / "transcripts" / "lead.jsonl")
    log.emit("phase", phase="needs_researcher", blocker="Select a run")
    conductor = Conductor(ws_ctx, journal=log, bind=None)
    result = conductor._closed(WorkflowResult(status="needs_researcher", blocker="Select a run"))
    board = study_board(ws_ctx, ws.root.parent)
    assert board.question == "Relax"
    assert {"inbox", "mandate"} <= {item.kind for item in board.attention}
    assert "Which temperature?" in board.model_dump_json()
    assert "Which interval?" in board.model_dump_json()
    assert result.blocker == "Select a run"
    shown = command("approve", "--show", "--study", str(ws.root))
    obs = REGISTRY.call("mandate_show", ws_ctx, {})
    for text in (shown.output, obs.summary):
        assert "Which temperature?" in text
        assert "coordinates" not in text
