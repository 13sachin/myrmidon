"""`myrmidon studies`, `attention` and `status`: one read model at a terminal, offline by
default, the backend asked only by an explicit refresh of the study named."""

import json

import pytest
from tests.conftest import planted_run, planted_study
from tests.unit.orchestration.test_lab import _ask, _snapshot
from typer.testing import CliRunner

from myrmidon.cli import app
from myrmidon.execution.backend import JobState
from myrmidon.orchestration.lab import attention_items, study_cards


def _run(*args):
    result = CliRunner().invoke(app, list(args))
    return result.exit_code, result.output


def _exit(*args):
    """How the command ended: the exit it made, or the exception that escaped it."""
    result = CliRunner().invoke(app, list(args))
    return type(result.exception), result.exit_code


@pytest.fixture
def lab(cli_env, tmp_path, monkeypatch):
    """A project directory to run in, and its studies: one awaiting approval, one running
    with a question parked, one idle under _scratch, and another project's."""
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.chdir(project)
    studies = {name: planted_study(cli_env, name, origin=origin, stages=["production"],
                                   mandate=mandate)
               for name, origin, mandate in [("approval", project, "ready"),
                                             ("running", project, "approved"),
                                             ("_scratch/idle", project, "approved"),
                                             ("foreign", tmp_path / "other", "approved")]}
    planted_run(studies["running"], "production", job=JobState.RUNNING, collected=False)
    _ask(studies["running"])
    return cli_env, project, studies


def test_studies_attention_status_json_and_help(lab):
    root, project, studies = lab
    before = _snapshot(root)

    listed = json.loads(_run("studies", "--json")[1])
    queued = json.loads(_run("attention", "--json")[1])
    code, board = _run("status", "--json", "--study", str(studies["running"].root))
    everything = json.loads(_run("studies", "--json", "--all", "--no-scratch")[1])

    assert listed == [c.model_dump(mode="json")
                      for c in study_cards(root, origin=str(project))]
    assert queued == [i.model_dump(mode="json")
                      for i in attention_items(root, origin=str(project))]
    assert [c["path"] for c in everything] == ["approval", "running", "foreign"]
    board = json.loads(board)
    assert code == 0 and {k: board[k] for k in listed[0]} == next(
        c for c in listed if c["path"] == "running")
    assert [(i["kind"], i["study"]) for i in queued] == [
        ("approval", "approval"), ("inbox", "running")]
    assert _snapshot(root) == before
    assert all(_run(*args)[0] == 0 for args in (["studies"], ["attention"],
                                                 ["status", "--study", "running"]))
    assert _run("status", "--study", str(root / "absent"))[0] == 2
    shown = _run("--help")[1].split()
    assert {"studies", "attention", "status", "study"} <= set(shown)


def test_only_explicit_refresh_polls_selected_study(lab, monkeypatch):
    from myrmidon.execution.jobstore import open_jobstore

    root, _, studies = lab
    other = studies["_scratch/idle"]
    planted_run(other, "production", job=JobState.RUNNING, collected=False)
    asked = []

    def refresh(ctx, job_id, timeout=None):
        asked.append((ctx.workspace.root.name, job_id))
        record = open_jobstore(ctx.workspace).get(job_id)
        return record, record.state, None, False

    monkeypatch.setattr("myrmidon.execution.collect.refresh", refresh)
    for args in (["studies", "--all"], ["attention", "--all"],
                 ["status", "--study", "running"], ["status", "--json", "--study", "running"]):
        assert _run(*args)[0] == 0
    assert asked == []

    code, _ = _run("status", "--refresh", "--study", "running")
    running_job = open_jobstore(studies["running"]).list()[0].job_id
    assert (code, asked) == (0, [("running", running_job)])


def test_doctor_strays_and_open_error_point_to_studies(lab, ctx):
    from myrmidon.core.tool import REGISTRY

    root, _, _ = lab
    (root / "tmp_by_hand").mkdir()

    doctor = REGISTRY.call("doctor", ctx, {})
    opened = REGISTRY.call("study_open", ctx, {"path": str(root / "absent")})
    ((tool, params),) = opened.next_call[0].items()
    listed = REGISTRY.call(tool, ctx, params)
    strays = next(line for line in _run("doctor")[1].splitlines()
                  if line.lstrip().startswith("!") and "tmp_by_hand" in line)
    code, missing = _run("status", "--study", str(root / "absent"))
    (root / "approval" / "protocol.yaml").write_text("schema: 99\nstages: []\n")
    later = [_exit(*args, "--study", "approval") for args in (["status"], ["approve", "--show"])]

    assert doctor.workspace_strays == ["tmp_by_hand"]
    assert (opened.error.code, opened.next_call) == ("STUDY_NOT_OPENED", [{"study_list": {}}])
    assert [c["path"] for c in listed.console] == ["approval", "running", "_scratch/idle"]
    assert "myrmidon studies" in strays
    assert code == 2 and "myrmidon studies" in missing
    assert later == [(SystemExit, 1)] * 2
