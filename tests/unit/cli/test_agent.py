"""Agent commands and their configuration."""

import pytest
from typer.testing import CliRunner

from myrmidon.cli import app
from myrmidon.config import ComputeDefaults, MyrmidonConfig
from myrmidon.errors import ConfigError


@pytest.fixture
def machine(tmp_path, monkeypatch):
    """A machine with a config, a project file above the working directory and a
    MYRMIDON_* variable — every source the usual layering reads."""
    home = tmp_path / "home"
    (home / ".config" / "myrmidon").mkdir(parents=True)
    (home / ".config" / "myrmidon" / "config.toml").write_text(
        'backend = "slurm"\ncpmd_bin = "machine_cpmd"\n[compute]\nblock_core_h = 5000.0\n')
    project = tmp_path / "project"
    (project / "sub").mkdir(parents=True)
    (project / ".myrmidon.toml").write_text('client = "qwen"\n')
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("MYRMIDON_CONFIG", raising=False)
    monkeypatch.setenv("MYRMIDON_GROMACS_BIN", "gmx_from_shell")
    monkeypatch.chdir(project / "sub")
    return tmp_path


def test_a_config_file_is_read_alone(machine):
    path = machine / "only.toml"
    path.write_text('cpmd_bin = "mine"\n')
    config = MyrmidonConfig.from_file(path)
    assert config.cpmd_bin == "mine"
    # nothing from the machine config, the project file or the shell
    assert config.backend == "local"
    assert config.client == "claude"
    assert config.gromacs_bin == "gmx"
    assert config.compute == ComputeDefaults()


def test_a_missing_config_file_is_an_error_not_the_defaults(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        MyrmidonConfig.from_file(tmp_path / "nope.toml")


@pytest.mark.parametrize("endpoint,prefs,model,expected", [
    pytest.param("none", {"endpoint": "site"}, "direct-model", "none",
                 id="provider-bypasses-remembered-endpoint"),
    pytest.param("", {"endpoint": "site"}, "", "site", id="omission-uses-remembered-endpoint"),
    pytest.param("none", {"endpoint": None}, "", "none", id="provider-reuses-legacy-model"),
    pytest.param("", {"endpoint": None}, "served-model", "site",
                 id="legacy-null-uses-sole-endpoint"),
    pytest.param("", {}, "served-model", "site", id="legacy-omission-uses-sole-endpoint"),
    pytest.param("site", {"endpoint": "none"}, "served-model", "site",
                 id="named-endpoint-overrides-remembered-provider"),
])
def test_agent_endpoint(tmp_path, monkeypatch, endpoint, prefs, model, expected):
    import json

    from myrmidon.cli._app import agent_endpoint
    from myrmidon.cli.agent import agent_model

    monkeypatch.setenv("MYRMIDON_CONFIG", str(tmp_path / "config.toml"))
    endpoints = tmp_path / "endpoints.toml"
    monkeypatch.setenv("MYRMIDON_ENDPOINTS", str(endpoints))
    monkeypatch.setenv("TEST_ENDPOINT_KEY", "test-key")
    endpoints.write_text(
        '[endpoints.site]\napi_base = "https://site.invalid/v1"\nkey_env = "TEST_ENDPOINT_KEY"\n')
    (tmp_path / "agent.json").write_text(json.dumps({**prefs, "model": "remembered-model"}))

    chosen = agent_endpoint(endpoint)
    assert chosen == expected
    assert agent_model(model, chosen) == (model or "remembered-model")
    assert agent_endpoint("") == expected
    assert agent_model("", agent_endpoint("")) == (model or "remembered-model")


def _scripted_run(monkeypatch, tmp_path, args, *replies, command=("run", "a question"),
                  settings=""):
    """`myrmidon run` (or ``command``) with a scripted model, a config file and a fresh
    HOME."""
    from tests.unit.server.agent.test_loop import FakeMessage, scripted

    from myrmidon.server.agent import pydantic_adapter

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.delenv("MYRMIDON_CONFIG", raising=False)
    monkeypatch.chdir(tmp_path)
    replies = replies or (FakeMessage(content="Nothing to measure."),)
    model = replies[0] if callable(replies[0]) else scripted(*replies)
    monkeypatch.setattr(pydantic_adapter, "PydanticCompletion", lambda **kw: model)
    path = tmp_path / "c.toml"
    # no acpype found: neither on PATH nor beside this interpreter, so nothing is run
    path.write_text(f'studies_root = "{tmp_path / "studies"}"\nacpype_bin = "acpype-absent"\n'
                    + settings)
    return CliRunner().invoke(app, [*command, "--model", "fake", "--config", str(path),
                                    *args])


def test_run_writes_its_transcript_into_the_study(monkeypatch, tmp_path):
    from myrmidon.core.workspace import Workspace

    ws = Workspace.create(tmp_path / "studies" / "s1", "s1")
    out = _scripted_run(monkeypatch, tmp_path, ["--study", str(ws.root)])
    assert out.exit_code == 0, out.output
    written = list((ws.root / ".myrmidon" / "transcripts").glob("*.jsonl"))
    assert len(written) == 1 and f"transcript: {written[0]}" in out.output
    assert not (tmp_path / "episodes").exists(), "never into the working directory"


def test_single_task_run_can_create_a_study_for_a_fresh_question(monkeypatch, tmp_path):
    from tests.unit.server.agent.test_loop import FakeMessage, FakeToolCall

    from myrmidon.core.workspace import Workspace

    question = "Which atoms hold the ion?"
    out = _scripted_run(monkeypatch, tmp_path, ["--endpoint", "none"],
                        FakeMessage(tool_calls=[FakeToolCall("skill_lookup", {
                            "skill": "classical-md"})]),
                        FakeMessage(tool_calls=[FakeToolCall("study_create", {
                            "name": "ion", "description": question})]),
                        FakeMessage(content="Study created."), command=("run", question))
    assert out.exit_code == 0, out.output
    ws = Workspace.open(tmp_path / "studies" / "ion")
    created, = [e for e in ws.ledger.events() if e.tool == "study_create"]
    assert (created.ok, ws.meta["description"]) == (True, question)


def test_run_exits_by_how_it_ended(monkeypatch, tmp_path):
    from tests.unit.server.agent.test_loop import FakeMessage, FakeToolCall

    def unreachable(**kw):
        raise ConnectionError("endpoint down")

    answer = FakeMessage(content="The temperature was 412.7 K.")
    assert _scripted_run(monkeypatch, tmp_path, [], answer).exit_code == 0, \
        "the answer is the model's, as it gave it"
    out = _scripted_run(monkeypatch, tmp_path, [], unreachable)
    assert out.exit_code == 3 and "endpoint down" in out.output
    looking = FakeMessage(tool_calls=[FakeToolCall("doctor", {})])
    out = _scripted_run(monkeypatch, tmp_path, ["--max-turns", "1"], looking, looking)
    assert out.exit_code == 1, "a run that stopped short of an answer"


def _unreachable(**kw):
    raise ConnectionError("endpoint down")


# (the review's closing reply, or an endpoint that fails; the decision printed; the exit code)
REVIEWS = [
    ('{"decision": "approve", "issues": []}', "approve", 0),
    ('{"decision": "revise", "issues": ["no matched start"]}', "revise", 1),
    ('{"decision": "needs_researcher", "issues": ["the spin state is unstated"]}',
     "needs_researcher", 4),
    (_unreachable, "revise", 3),
]


@pytest.mark.parametrize("reply,decision,code", REVIEWS)
def test_critic_prints_its_verdict_and_exits_by_it(monkeypatch, tmp_path, reply, decision,
                                                   code):
    import json
    from pathlib import Path

    from tests.unit.server.agent.test_loop import FakeMessage

    from myrmidon.core.workspace import Workspace

    ws = Workspace.create(tmp_path / "studies" / "s1", "s1")
    out = _scripted_run(
        monkeypatch, tmp_path, ["--study", str(ws.root), "--checkpoint", "post_analysis"],
        reply if callable(reply) else FakeMessage(content=reply), command=("critic",))
    verdict = json.loads(out.output)
    assert (out.exit_code, verdict["decision"], verdict["checkpoint"]) == (
        code, decision, "post_analysis")
    transcript = Path(verdict["transcript_path"])
    assert transcript.parent == ws.root / ".myrmidon" / "transcripts"
    assert transcript.stem == verdict["episode_id"]
    assert (verdict["stop_reason"] == "MODEL_ERROR") is (code == 3)


APPROVES = '{"decision": "approve", "issues": []}'
# the replies, by the call's number, of a run whose referee asks once for a revision: the
# lead's setup, the referee's request and the lead's revision; every other reply approves
REPLIES = {1: "Proposed.", 4: '{"decision": "revise", "issues": ["state the window"]}',
           5: "Revised."}
# (whether the study's mandate is approved; what else the command line says; the lead's and
# the critics' closing replies in the order asked, or an endpoint that fails; the status
# printed; whether the study states a guided design and how its report stands, as the
# workflow last read them; the exit code). A workflow ends for the approval, and goes on where
# it holds
WORKFLOWS = [
    (False, [], ["Proposed.", APPROVES], "needs_researcher", (True, ""), 4),
    (True, [], ["Proposed.", APPROVES, APPROVES], "completed", (True, "current"), 0),
    (True, ["--max-turns", "0"], [], "stopped", (False, ""), 1),
    (True, [], [_unreachable], "stopped", (False, ""), 3),
]
#: what each review states beside its decision, of a critic shown the figures
REVIEWED = {"visual_inspection": "inspected", "unread": "", "superseded": False,
            "prompt_tokens": 100, "completion_tokens": 50}


@pytest.mark.parametrize("approved,args,replies,status,read,code", WORKFLOWS)
def test_workflow_prints_how_it_ended_and_exits_by_it(monkeypatch, ws_ctx, tmp_path, approved,
                                                   args, replies, status, read, code):
    import json

    from tests.unit.server.agent.test_loop import FakeMessage
    from tests.unit.server.agent.test_workflow import _drafted

    _drafted(ws_ctx, monkeypatch, approved)
    held = [True] if approved else []
    out = _scripted_run(
        monkeypatch, tmp_path, ["--study", str(ws_ctx.workspace.root), *args],
        *[r if callable(r) else FakeMessage(content=r) for r in replies],
        command=("workflow", "a question"))
    printed = json.loads(out.stdout)
    assert (out.exit_code, printed["status"], printed["awaits_approval"],
            printed["workspace"]) == (code, status, not held, str(ws_ctx.workspace.root))
    assert (printed["guided"], printed["report_status"]) == read
    assert [({k: v[k] for k in REVIEWED}, v["decision"], len(v["digest"]))
            for v in printed["verdicts"]] == [(REVIEWED, "approve", 64)] * replies.count(APPROVES)


def test_workflow_creates_a_study_for_a_fresh_project(monkeypatch, tmp_path):
    import json
    from pathlib import Path

    from myrmidon.core.studies import active_workspace_path
    from myrmidon.core.workspace import Workspace

    question = "Which atoms hold the ion?"
    out = _scripted_run(monkeypatch, tmp_path, ["--max-turns", "0"],
                        command=("workflow", question))
    assert out.exit_code == 1, out.output
    printed = json.loads(out.stdout)
    ws = Workspace.open(Path(printed["workspace"]))
    assert f"study: {ws.root} (new)" in out.stderr
    assert ws.meta["description"] == question
    assert Path(ws.origin) == tmp_path
    assert active_workspace_path(tmp_path / "studies", tmp_path) == ws.root
    created, = [e for e in ws.ledger.events() if e.tool == "study_create"]
    assert (created.ok, created.params["description"]) == (True, question)


@pytest.mark.parametrize("active", [True, False])
def test_workflow_asks_which_study_when_the_project_holds_some(monkeypatch, tmp_path, active):
    from myrmidon.core.studies import iter_workspaces, mark_active
    from myrmidon.core.tool import ToolContext
    from myrmidon.core.workspace import Workspace

    root = tmp_path / "studies"
    held = [Workspace.create(root / name, name, f"What does {name} show?", origin=tmp_path).root
            for name in ("binding", "folding")]
    monkeypatch.chdir(tmp_path)
    if active:
        mark_active(ToolContext(config=MyrmidonConfig(studies_root=str(root))),
                    Workspace.open(held[0]))

    def unexpected(**kwargs):
        pytest.fail("no model is called before a study is chosen")

    out = _scripted_run(monkeypatch, tmp_path, [], unexpected, command=("workflow", "A question"))
    assert out.exit_code == 2, out.output
    for shown in ("binding", "What does folding show?", f"--study {root}/", "study create"):
        assert shown in out.output
    assert list(iter_workspaces(root)) == held
    assert not any(list(Workspace.open(path).ledger.events()) for path in held)

    named = _scripted_run(monkeypatch, tmp_path, ["--study", "folding", "--max-turns", "0"],
                          command=("workflow", "A question"))
    assert named.exit_code == 1, named.output
    assert f"study: {held[1]} (existing)" in named.stderr
    assert list(iter_workspaces(root)) == held


ROLE_TABLES = """
[roles.lead]
model = "unused"
endpoint = "alternate"
[roles.critic]
model = "referee"
endpoint = "alternate"
[roles.operator]
model = "recovery"
"""


@pytest.mark.parametrize("overrides,critic,operator", [
    pytest.param([], ("fake", "lead"), ("fake", "lead"), id="defaults"),
    pytest.param([ROLE_TABLES], ("referee", "alternate"), ("recovery", "lead"),
                 id="settings-of-each-role"),
    pytest.param([ROLE_TABLES, "--critic-model", "other", "--critic-endpoint", "none"],
                 ("other", None), ("recovery", "lead"), id="flags-over-settings"),
    pytest.param(["--critic-model", "referee", "--operator-endpoint", "alternate"],
                 ("referee", "lead"), ("fake", "alternate"),
                 id="critic-model-and-operator-endpoint"),
    pytest.param(["--critic-endpoint", "alternate", "--operator-model", "recovery"],
                 ("fake", "alternate"), ("recovery", "lead"),
                 id="critic-endpoint-and-operator-model"),
    pytest.param(["--critic-endpoint", "none"], ("fake", None), ("fake", "lead"),
                 id="critic-uses-provider"),
    pytest.param(["--operator-endpoint", "none"], ("fake", "lead"), ("fake", None),
                 id="operator-uses-provider"),
])
def test_workflow_role_overrides_and_telemetry(
        monkeypatch, ws_ctx, tmp_path, overrides, critic, operator):
    import json

    from tests.unit.server.agent.test_loop import FakeMessage, FakeResponse, FakeToolCall
    from tests.unit.server.agent.test_workflow import _drafted

    _drafted(ws_ctx, monkeypatch)
    endpoints = tmp_path / "endpoints.toml"
    endpoints.write_text(
        '[endpoints.lead]\napi_base = "https://lead.invalid/v1"\nkey_env = "TEST_LEAD_KEY"\n'
        '[endpoints.alternate]\napi_base = "https://alternate.invalid/v1"\n'
        'key_env = "TEST_ALTERNATE_KEY"\n')
    monkeypatch.setenv("MYRMIDON_ENDPOINTS", str(endpoints))
    monkeypatch.setenv("TEST_LEAD_KEY", "scripted-lead-key")
    monkeypatch.setenv("TEST_ALTERNATE_KEY", "scripted-alternate-key")
    seen = []

    def model(model, messages, tools, *, api_base=None, **kwargs):
        seen.append((model, api_base))
        if len(seen) == 2:
            return FakeResponse(FakeMessage(tool_calls=[FakeToolCall("doctor", {})]))
        return FakeResponse(FakeMessage(content=REPLIES.get(len(seen), APPROVES)))

    settings = "".join(o for o in overrides if o is ROLE_TABLES)
    args = ["--study", str(ws_ctx.workspace.root), "--endpoint", "lead",
            *(o for o in overrides if o is not ROLE_TABLES)]
    command = ("workflow", "Which atoms hold the ion?")
    out = _scripted_run(monkeypatch, tmp_path, args, model, command=command, settings=settings)
    assert out.exit_code == 0, out.output
    first = json.loads(out.stdout)
    assert first["status"] == "completed"
    routed_critic = (critic[0], f"https://{critic[1]}.invalid/v1" if critic[1] else None)
    lead = ("fake", "https://lead.invalid/v1")
    assert seen == [lead, *([routed_critic] * 3), lead, routed_critic]
    assert [v["checkpoint"] for v in first["verdicts"]] == [
        "pre_spend", "post_analysis", "post_analysis"]
    assert len(first["lead_episodes"]) == 2

    def role(model_endpoint, calls=0, episodes=0):
        # each episode's first call adds its prompt and answer, each later one its answer
        model, endpoint = model_endpoint
        return {"model": model, "endpoint": endpoint, "calls": calls, "episodes": episodes,
                "prompt_tokens": 100 * calls, "completion_tokens": 50 * calls,
                "cached_tokens": 40 * calls,
                "new_tokens": 100 * episodes + 50 * calls}

    # the lead's two sessions of the run, the setup's and the revision's, are both counted
    assert first["roles"] == {"lead": role(("fake", "lead"), 2, 2),
                              "critic": role(critic, 4, 3), "operator": role(operator)}
    counters = {"stages_completed": 2, "walltime_continuations": 0,
                "identical_reruns": 0, "fixes_used": 0}
    assert {key: first[key] for key in counters} == counters

    def unexpected(**kwargs):
        pytest.fail("a clean resume must use the recorded review without a model call")

    resumed = _scripted_run(monkeypatch, tmp_path, [*args, "--resume"], unexpected, command=command,
                            settings=settings)
    assert resumed.exit_code == 0, resumed.output
    restored = json.loads(resumed.stdout)
    assert restored["status"] == "completed"
    assert restored["report_status"] == "current"
    assert restored["lead_episodes"] == restored["verdicts"] == []
    assert restored["roles"] == {"lead": role(("fake", "lead")), "critic": role(critic),
                                 "operator": role(operator)}
    assert {key: restored[key] for key in counters} == counters
    assert "scripted-lead-key" not in out.output + resumed.output
    assert "scripted-alternate-key" not in out.output + resumed.output


@pytest.mark.parametrize("settings,args,named", [
    ('[roles.referee]\nmodel = "m"\n', [], ("referee", "lead", "critic", "operator")),
    ('[roles.critic]\nharness = "cursor"\n', [], ("cursor", "critic", "native", "pi")),
    ('[roles.critic]\nskills = ["alchemy"]\n', [],
     ("alchemy", "classical-md", "trajectory-analysis")),
    ("", ["--runner", "cursor"], ("cursor", "native", "pi")),
    ('[roles.critic]\nendpoint = "absent"\n', [], ("absent", "lab")),
    ('[roles.lead]\nmodle = "m"\n', [], ("roles.lead.modle",)),
    ('[roles.critic]\nharness = "codex"\nendpoint = "lab"\n', [],
     ("critic", "codex", "endpoint", "lab", "native", "pi")),
    ('[roles.critic]\nharness = "codex"\n', ["--critic-endpoint", "lab"],
     ("critic", "codex", "endpoint", "lab")),
    ('[roles.critic]\nendpoint = "lab"\n', ["--runner", "codex"],
     ("critic", "codex", "endpoint", "lab")),
    ('[roles.critic]\neffort = "high"\n', [], ("critic", "native", "effort", "high", "codex")),
    ('[roles.critic]\nharness = "codex"\neffort = ""\n', [], ("roles.critic.effort",)),
])
def test_unknown_role_settings_stop_before_a_study_or_a_model_call(
        monkeypatch, tmp_path, settings, args, named):
    monkeypatch.setenv("MYRMIDON_ENDPOINTS", str(tmp_path / "endpoints.toml"))
    monkeypatch.setenv("LAB_KEY", "scripted")
    (tmp_path / "endpoints.toml").write_text(
        '[endpoints.lab]\napi_base = "https://lab.invalid/v1"\nkey_env = "LAB_KEY"\n')

    def unexpected(**kwargs):
        pytest.fail("no model is called on settings that name nothing")

    out = _scripted_run(monkeypatch, tmp_path, args, unexpected, settings=settings,
                        command=("workflow", "A question"))
    assert out.exit_code == 2 and isinstance(out.exception, SystemExit), out.output
    assert [name for name in named if name not in out.output] == []
    assert not (tmp_path / "studies").exists()


def test_a_further_harness_is_one_entry(monkeypatch, ws_ctx, tmp_path):
    import json

    from tests.unit.server.agent.test_loop import FakeMessage
    from tests.unit.server.agent.test_workflow import _drafted

    from myrmidon.orchestration.roles import RoleResult
    from myrmidon.server.agent import workflow

    _drafted(ws_ctx, monkeypatch)
    asked = []

    class Other:
        in_process, episodes, takes = False, [], frozenset()

        def __init__(self, conducted, role):
            self.model = getattr(conducted, role).model

        def bind(self, request):
            return self, request

        def run(self, request, cancel):
            asked.append((request.role, self.model))
            return RoleResult("completed", "", APPROVES, dict(
                prompt_tokens=7, completion_tokens=3, model_calls=1), request.assignment_id)

    monkeypatch.setitem(workflow.HARNESSES, "other", Other)
    out = _scripted_run(monkeypatch, tmp_path, ["--study", str(ws_ctx.workspace.root)],
                        FakeMessage(content="Prepared."), command=("workflow", "a question"),
                        settings='[roles.critic]\nmodel = "referee"\nharness = "other"\n')
    printed = json.loads(out.stdout)
    assert (out.exit_code, printed["status"]) == (0, "completed"), out.output
    assert asked == [("critic", "referee")] * 2
    assert (printed["roles"]["critic"]["prompt_tokens"], printed["roles"]["lead"]["calls"],
            len(printed["lead_episodes"])) == (14, 1, 1)


def test_the_last_transcript_event_says_how_the_run_ended(monkeypatch, tmp_path):
    import json

    def unreachable(**kw):
        raise ConnectionError("endpoint down")

    _scripted_run(monkeypatch, tmp_path, [], unreachable)
    (path,) = (tmp_path / "studies" / ".sessions" / "runs").glob("*.jsonl")
    last = json.loads(path.read_text().splitlines()[-1])
    assert (last["kind"], last["stop_reason"]) == ("episode_end", "MODEL_ERROR")


def test_run_mock_simulates_every_booked_run_on_the_engines_this_machine_has(monkeypatch,
                                                                            tmp_path):
    """`--mock` leaves discovery and the environment alone: preparation is real, and only
    what a run books is simulated."""
    import os

    from myrmidon.core.workspace import Workspace
    from myrmidon.execution import simulated

    path = os.environ["PATH"]
    seen = []
    real = simulated.simulated_runs
    monkeypatch.setattr(simulated, "simulated_runs", lambda ctx: seen.append(real(ctx)) or seen[-1])
    ws = Workspace.create(tmp_path / "studies" / "s1", "s1")
    out = _scripted_run(monkeypatch, tmp_path, ["--study", str(ws.root), "--mock"])
    (ctx,) = seen
    assert (out.exit_code, ctx.backend.name, ctx.workspace.root, os.environ["PATH"]) == (
        0, "simulated", ws.root, path)


def test_final_turn_critic_exit(monkeypatch, tmp_path):
    from tests.unit.server.agent.test_loop import FakeMessage

    from myrmidon.core.workspace import Workspace

    ws = Workspace.create(tmp_path / "studies" / "s1", "s1")
    out = _scripted_run(monkeypatch, tmp_path, [
        "--study", str(ws.root), "--checkpoint", "post_analysis", "--max-turns", "1"],
        FakeMessage(content=APPROVES), command=("critic",))
    assert out.exit_code == 0, out.output


def test_workflow_selects_only_qualified_runners(monkeypatch, tmp_path):
    import json

    from tests.unit.server.agent.test_loop import FakeMessage

    out = _scripted_run(monkeypatch, tmp_path, ["--runner", "native", "--endpoint", "none"],
                        FakeMessage(content="Stopped."), command=("workflow", "A question"))
    assert json.loads(out.stdout)["roles"]["lead"]["model"] == "fake"
    other = CliRunner().invoke(app, ["workflow", "A question", "--runner", "cursor"])
    assert other.exit_code == 2


def test_pi_interactive_launch_keeps_model_session_and_prompt():
    from myrmidon.server.launch import launch_argv

    assert launch_argv("pi", client="pi", model="chosen", resume="saved", prompt="Hello") == [
        "pi", "--model", "chosen", "--session", "saved", "Hello"]
