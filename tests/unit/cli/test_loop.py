"""`myrmidon approve`: the researcher reads the mandate and signs the digest they read."""

import json
from datetime import UTC, datetime
from threading import Event

import pytest
from tests.conftest import sign, write_study
from tests.unit.server.agent.test_loop import FakeMessage, FakeResponse, FakeToolCall
from typer.testing import CliRunner

from myrmidon.cli import app
from myrmidon.client_registry import REGISTRY as CLIENTS
from myrmidon.core import mandate as mandates
from myrmidon.core.observation import JobState, Observation
from myrmidon.execution.backend import JobSpec
from myrmidon.execution.jobstore import CancelIntent, open_jobstore
from myrmidon.orchestration import pipeline
from myrmidon.server.agent.loop import AgentLoop, StopReason
from myrmidon.server.agent.transcript import restored_history
from myrmidon.server.agent.workflow import tokens_used


def _approve(*args):
    return CliRunner().invoke(app, ["approve", *args])


@pytest.fixture
def written(ws_ctx, cli_env, monkeypatch):
    """A mandate written in the study, and a terminal that is no agent's shell."""
    for desc in CLIENTS.values():  # the command refuses inside an agent's shell
        if desc.nested_env:
            monkeypatch.delenv(desc.nested_env, raising=False)
    (ws_ctx.workspace.stage("input") / "conf.gro").write_text("acetone in water\n")
    obs = write_study(ws_ctx, {
        "question": "Equilibrate the box", "ceiling_core_h": 10.0,
        "system_files": [{"path": "01_input/conf.gro", "kind": "structure"}]})
    return obs, ws_ctx.workspace


def test_the_mandate_is_shown_with_the_digest_a_signature_names(written):
    obs, ws = written
    view = json.loads(_approve("--show", "--json", "--study", str(ws.root)).output)
    assert (view["kind"], view["digest"], view["blocked"]) == ("mandate", obs.digest, "")


def test_a_signature_on_another_digest_records_no_approval(written):
    _, ws = written
    stale = _approve("--yes", "--study", str(ws.root), "--digest", "0" * 12)
    assert (stale.exit_code, mandates.approvals(ws)) == (1, [])


def test_a_mandate_file_that_does_not_parse_is_not_shown(written):
    _, ws = written
    file = ws.root / mandates.MANDATE_FILE
    file.write_text(file.read_text() + "added_by_hand: 1\n")  # a field the file does not define
    assert _approve("--show", "--study", str(ws.root)).exit_code == 1


def test_a_signature_on_the_digest_read_records_the_approval(written):
    obs, ws = written
    signed = _approve("--yes", "--study", str(ws.root), "--digest", obs.digest[:12], "--json")
    (approval,) = mandates.approvals(ws)
    assert (signed.exit_code, approval.digest, approval.event_id) == (
        0, obs.digest, json.loads(signed.output)["event"])


def test_a_reply_after_an_approved_watch_stop_has_no_effect(ws_ctx, monkeypatch, tmp_path):
    ws = ws_ctx.workspace
    (ws.stage("input") / "conf.gro").write_text("acetone in water\n")
    mandate = write_study(ws_ctx, {
        "question": "Equilibrate the box", "ceiling_core_h": 10.0,
        "watch": {"cancel_no_step_share": 0.5},
        "system_files": [{"path": "01_input/conf.gro", "kind": "structure"}],
    })
    assert mandate.ok
    sign(ws_ctx)
    store = open_jobstore(ws)
    job_id, _ = store.reserve(ws_ctx.backend.name, JobSpec(argv=["engine"], cwd=ws.root),
                              "stage:run", {"mandate": mandate.digest, "core_h_estimate": 1.0},
                              "run", 10,
                              {mandate.digest})
    store.attach(job_id, "handle")
    stopped = Event()

    def poll(ctx, request, *, active, continuous):
        assert (request.job_id, active, continuous) == (job_id, True, False)
        running, _ = store.observe(job_id, JobState.RUNNING, None, refresh_status="observed")
        _, claimed = store.claim_cancel(running, CancelIntent(
            request_key="watch", actor="watch", reason="No progress", observation_ref="sample",
            approved_term="cancel_no_step_share", requested_at=datetime.now(UTC)))
        assert claimed
        store.observe(job_id, JobState.CANCELLED, None)
        stopped.set()
        return Observation(ok=True, summary="", job_id=job_id, state=JobState.CANCELLED)

    def reply(**kwargs):
        assert stopped.wait(timeout=3)
        return FakeResponse(FakeMessage(tool_calls=[FakeToolCall("doctor", {})]))

    monkeypatch.setattr(pipeline, "job_status_of", poll)
    agent = AgentLoop("fake", ws_ctx, transcript_dir=tmp_path / "episodes",
                      completion_fn=reply)
    episode = agent.run("Read the study")

    assert (episode.stop_reason, episode.n_tool_calls) == (StopReason.JOB_STOPPED, 0)
    assert episode.completion_tokens > 0
    assert tokens_used(agent.transcript.path.parent) == (
        episode.prompt_tokens + episode.completion_tokens)
    assert all(message["role"] != "assistant"
               for message in restored_history(agent.transcript.events()))
