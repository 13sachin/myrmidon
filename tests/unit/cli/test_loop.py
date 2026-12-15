"""`myrmidon approve`: the researcher reads the mandate and signs the digest they read."""

import json
import re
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
from myrmidon.execution.backend import CancelResult, JobSpec
from myrmidon.execution.jobstore import CancelIntent, open_jobstore
from myrmidon.execution.local import LocalBackend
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


LIMITS = ["--core-h", "10", "--max-job-core-h", "2"]


@pytest.mark.parametrize("args,answer,agent,terminal,code", [
    (LIMITS, "y", False, True, 0),
    (LIMITS, "n", False, True, 1),
    (LIMITS, "y", True, True, 2),
    (LIMITS, "y", False, False, 2),
    (["--core-h", "10"], "y", False, True, 2),
    (["--max-job-core-h", "2"], "y", False, True, 2),
])
def test_only_a_person_can_approve_the_project_allowance(
        cli_env, tmp_path, monkeypatch, args, answer, agent, terminal, code):
    from myrmidon.core.workspace import Workspace

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("os.isatty", lambda fd: terminal)
    for client in CLIENTS.values():
        if client.nested_env:
            monkeypatch.setenv(client.nested_env, "agent" if agent else "")
    result = CliRunner().invoke(app, ["allowance", *args], input=answer + "\n")
    ws = Workspace.create(cli_env / "study", "study", origin=tmp_path)
    expected = mandates.Allowance(project=tmp_path, studies_root=cli_env,
                                  ceiling_core_h=10, max_job_core_h=2)
    assert (result.exit_code, [a.digest for a in mandates.allowances(ws)]) == (
        code, [expected.digest] if code == 0 else [])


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

    def poll(ctx, request, *, active):
        assert (request.job_id, active) == (job_id, True)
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


def test_watch_readback_shows_a_stored_stop_request_and_its_confirmation(
        ws_ctx, cli_env, monkeypatch):
    ws = ws_ctx.workspace
    store = open_jobstore(ws)
    job = store.add("local", "handle", JobSpec(argv=["engine"], cwd=ws.root), "stage:run",
                    {"mandate": "approved", "core_h_estimate": 2.0, "kind": "test"})
    watch = {"event_id": "stop-event", "job_id": job, "digest": "approved",
             "action": "cancel", "terms": ["cancel_no_step_share"],
             "summary": "No step completed at 50% of booked wall time.",
             "evidence": {"scheduler": {"elapsed_share": 0.5}}}
    running, _ = store.observe(job, JobState.RUNNING, None, refresh_status="observed")
    _, claimed = store.claim_cancel(running, CancelIntent(
        request_key="watch-stop", actor="watch", reason="No step completed.",
        observation_ref="stop-event", approved_term="cancel_no_step_share",
        requested_at=datetime(2026, 1, 1, tzinfo=UTC)), watch={
            "digest": "approved", "events": [{"event": watch, "delivered_at": None}]})
    assert claimed
    store.finish_cancel(job, "watch-stop", CancelResult(disposition="accepted",
                                                       message="Request accepted."))

    def unexpected_poll(*args, **kwargs):
        pytest.fail("the readback polled the scheduler")

    monkeypatch.setattr(LocalBackend, "poll", unexpected_poll)

    def read_feed():
        result = CliRunner().invoke(app, ["watch", str(ws.root), "--once"])
        assert result.exit_code == 0, result.exception
        line, = [line.partition("  watch     ")[2] for line in result.output.splitlines()
                 if "  watch     " in line]
        return json.loads(line)

    requested = read_feed()
    assert requested["cancellation"]["requested"] and not requested["cancellation"]["confirmed"]
    assert requested["cancellation"]["status"] == "pending"
    assert requested["charge"]["status"] == "estimated"

    store.observe(job, JobState.CANCELLED, None)
    store.set_meta(job, core_h_billed=0.5)
    confirmed = read_feed()
    assert confirmed["event_id"] == requested["event_id"]
    assert confirmed["evidence"] == requested["evidence"]
    assert confirmed["cancellation"]["confirmed"]
    assert confirmed["cancellation"]["status"] == "confirmed"
    assert (confirmed["charge"]["status"], confirmed["charge"]["core_h"]) == ("settled", 0.5)


QUEUE_SOURCE = '''
from myrmidon.execution.backend import BackendKind
from myrmidon.execution.slurm import SlurmBackend


class QueueBackend(SlurmBackend):
    name = "queue"


QUEUE = BackendKind("slurm", lambda config: QueueBackend(config.slurm))
'''


@pytest.mark.parametrize(("backend", "family", "project_backend", "repair"), [
    ("local", "local", "psij-local", None),
    ("slurm", "slurm", "psij-slurm", None),
    ("psij-local", "local", "local", None),
    ("psij-slurm", "slurm", "slurm", None),
    ("psij-slurm", "slurm", "local", "python -m pip install 'myrmidon[psij]'"),
    ("unknown", "unknown", "local", "Set backend to one of"),
    ("queue", "slurm", "local", None),
], ids=["local", "slurm", "psij-local", "psij-slurm", "missing-extra", "unknown", "installed"])
def test_the_selected_backend_survives_setup_override_and_readback(
        cli_env, ws_ctx, tmp_path, monkeypatch, tmp_distribution, backend, family,
        project_backend, repair):
    from myrmidon import config
    from myrmidon.config import MyrmidonConfig, PartitionCompute, backend_family
    from myrmidon.engines import discovery
    from myrmidon.engines.process import Completed
    from myrmidon.errors import ConfigError
    from myrmidon.execution import billing, envscript
    from myrmidon.server import bootstrap, mcp_server

    home = tmp_path / "home"
    home.mkdir()
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.chdir(project)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("MYRMIDON_CONFIG")
    monkeypatch.delenv("MYRMIDON_BACKEND", raising=False)
    monkeypatch.setenv("MYRMIDON_ENDPOINTS", str(home / "endpoints.toml"))
    monkeypatch.delenv("MYRMIDON_ENV_SCRIPT", raising=False)
    # Keep the empty command path from cli_env even when building a real context.
    monkeypatch.setattr(envscript, "ensure_own_bin_on_path", lambda: None)

    # a distribution registers a backend of its own, and a name the harness ships again
    tmp_distribution(
        {"myrmidon.backends": {"queue": "temporary_backend:QUEUE",
                               "local": "temporary_backend:QUEUE"}},
        {"temporary_backend.py": QUEUE_SOURCE})
    assert MyrmidonConfig.load().backend == "local"
    assert backend_family(backend) == family
    assert [backend_family(name) for name in ("simulated", "test")] == ["simulated", "test"]
    runner = CliRunner()
    help_text = runner.invoke(app, ["setup", "--help"]).output
    assert all(name in help_text for name in ("local", "slurm", "psij-local", "psij-slurm"))

    def setup():
        return runner.invoke(app, ["setup", "--backend", backend, "--yes", "--client", "pi",
                                   "--studies-root", str(cli_env)])

    machine = bootstrap.config_path()
    if repair:
        monkeypatch.setattr(config, "find_spec", lambda name: None)
        result = setup()
        assert result.exit_code == 2 and repair in result.output
        assert not machine.exists()
        monkeypatch.setenv("MYRMIDON_BACKEND", backend)
        with pytest.raises(ConfigError, match=re.escape(repair)):
            mcp_server.build_backend(MyrmidonConfig.load())
        # Config copies bypass field validation. The builder still refuses.
        with pytest.raises(ConfigError):
            mcp_server.build_backend(MyrmidonConfig().model_copy(update={"backend": backend}))
        return

    if config.find_spec("psij") is None:
        from myrmidon.execution import psij_backend

        class FakePsijBackend:
            def __init__(self, config):
                self.name = config.backend

        monkeypatch.setattr(config, "find_spec", lambda name: object())
        monkeypatch.setattr(psij_backend, "PsijBackend", FakePsijBackend)
    partition = PartitionCompute(cores_per_node=32, billed_per_node_h=48,
                                 max_walltime_min=20)
    monkeypatch.setattr(billing, "read_partitions", lambda: ({"batch": partition}, "batch"))
    monkeypatch.setattr(bootstrap, "default_account", lambda: "project")
    monkeypatch.setattr(bootstrap, "local_cores", lambda: 8)
    monkeypatch.setattr(discovery, "_which",
                        lambda name: "/engine" if name == "gmx" else None)
    monkeypatch.setattr(discovery.process, "run",
                        lambda ctx, engine, argv, **kw: Completed(argv, 0,
                                                                  "MPI library: thread_mpi\n"))

    configured = setup()
    assert configured.exit_code == 0, configured.exception
    saved = MyrmidonConfig.from_file(machine)
    assert saved.backend == backend
    assert mcp_server.build_backend(saved).name == backend
    if family == "slurm":
        assert (saved.slurm.partition, saved.slurm.account) == ("batch", "project")
        assert saved.compute.billing() == ("batch", partition)
    else:
        assert saved.slurm.partition is None and saved.compute.cores_per_node == 8
    assert bool(discovery.find_gromacs(saved).hint) == (family == "slurm")

    (project / ".myrmidon.toml").write_text(f'backend = "{project_backend}"\n')
    assert MyrmidonConfig.load().backend == project_backend
    monkeypatch.setenv("MYRMIDON_BACKEND", backend)

    ws = ws_ctx.workspace
    store = open_jobstore(ws)
    job = store.add(project_backend, "handle", JobSpec(argv=["engine"], cwd=ws.root),
                    "script_run", {"kind": "script"})
    store.observe(job, JobState.RUNNING, None, refresh_status="observed")
    status = runner.invoke(app, ["status", "--json", "--study", str(ws.root)])
    assert status.exit_code == 0, status.exception
    assert json.loads(status.output)["backend"] == backend
    feed = runner.invoke(app, ["watch", str(ws.root), "--once"])
    assert feed.exit_code == 0, feed.exception
    job_line, = [line.split() for line in feed.output.splitlines() if "  job       " in line]
    assert job_line[2:5] == [job, JobState.RUNNING.value, f"[{project_backend}]"]
