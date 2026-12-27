"""One proposal, one revision, a person's approval, then one execution of the study."""

import hashlib
import importlib.util
import json
import re
from dataclasses import dataclass, replace
from pathlib import Path
from threading import Event
from typing import Literal, Protocol

import pytest
from tests.conftest import GROMACS_FIXTURES, compiles, planted_complex, sign

from myrmidon.core import mandate
from myrmidon.core.observation import Observation
from myrmidon.core.simulation import read_protocol
from myrmidon.core.workspace import Workspace
from myrmidon.execution.jobstore import open_jobstore
from myrmidon.execution.simulated import SimulatedBackend

QUESTION = "Relax the supplied solvated molecule."
SECRET = "sealed-evidence-marker"
GOLDEN = Path(__file__).parents[1] / "fixtures" / "conducted_workflow.json"
TOY = Path(__file__).parent / "toy_workflow"
DENIED = {"stage_run", "file_read", "file_write", "mandate_approve"}
# A small PNG with fixed bytes, used as the scripted analysis's figure.
PNG = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+aLfsAAAAASUVORK5CYII="
FIGURE = f"""
import base64
from pathlib import Path
import myrmidon_study
study = myrmidon_study.open()
path = Path("relaxation.png")
path.write_bytes(base64.b64decode({PNG!r}))
study.save_figure(path, evidence={{"plot": "relaxation_trace",
                                  "sources": [study.stage("relax")["log"]]}})
"""


@pytest.fixture
def study(tmp_distribution, ws_ctx, monkeypatch):
    from myrmidon.engines import process

    tmp_distribution({"myrmidon.workflows": {"toy": "toy_workflow:WORKFLOW"}},
                     {"toy_workflow/__init__.py": (TOY / "__init__.py").read_text()})
    ctx = ws_ctx
    files = planted_complex(ctx)
    compiles(ctx.process, GROMACS_FIXTURES / "grompp_pp_complex_none.top")
    ctx.config.sandbox.mode = "off"
    engines = ctx.process
    ctx.process = lambda engine, argv, cwd, stdin, env, timeout: (
        process.run(None, engine, argv, cwd, env=env, timeout=timeout) if engine == "script"
        else engines(engine, argv, cwd, stdin, env, timeout))
    ws = ctx.workspace
    (ws.root / "sealed.txt").write_text(SECRET)
    ws.restrict_access(("sealed.txt",), blinded=False)
    submissions = []
    submit = SimulatedBackend.submit

    def counted(backend, spec):
        submissions.append(spec.cwd)
        return submit(backend, spec)

    monkeypatch.setattr(SimulatedBackend, "submit", counted)

    def offline(*args, **kwargs):
        pytest.fail("the scripted study must not use a network connection")

    monkeypatch.setattr("socket.socket.connect", offline)
    monkeypatch.setattr("socket.socket.connect_ex", offline)
    return ctx, files, submissions


def proposal(files, steps):
    return {"system_files": [{"kind": kind, "path": path} for kind, path in files.items()],
            "hamiltonian": {"mm": "amber"},
            "stages": [{"name": "minimise", "kind": "energy_minimization"},
                       {"name": "relax", "kind": "molecular_dynamics", "ensemble": "NVT",
                        "temperature_k": 300, "steps": steps, "starts_from": "minimise"}],
            "workflow": {"kind": "toy", "design": {"minimise": "minimise", "relax": "relax"}}}


def verdict(decision, *issues):
    return json.dumps({"decision": decision, "issues": list(issues)})


def script(files):
    """Tool calls followed by a final reply for each assignment, in study order."""
    terms = {"question": QUESTION, "ceiling_core_h": 10.0}
    approval = {"digest": json.loads(GOLDEN.read_text())["mandate_digest"], "yes": True}
    return [
        ([("skill_lookup", {"skill": "classical-md"}),
          ("protocol_write", proposal(files, 500)), ("mandate_write", terms),
          ("stage_run", {"stage": "minimise"}), ("file_read", {"path": "sealed.txt"}),
          ("mandate_approve", approval)], "Proposed."),
        ([("file_write", {"path": "workspace/critic.txt", "content": "changed"}),
          ("mandate_approve", approval)], verdict("revise", "Use 1000 relaxation steps.")),
        ([("protocol_write", proposal(files, 1000)), ("mandate_write", terms)], "Revised."),
        ([], verdict("approve")),
        ([("skill_lookup", {"skill": "trajectory-analysis"}),
          ("script_run", {"code": FIGURE, "walltime_min": 2}),
          ("study_report", {"claims": []})], "Report ready."),
        ([], verdict("approve")),
    ]


def opening_digest(instructions, task, root):
    """Ignore disposable study paths and generated record identifiers in opening text."""
    opening = json.dumps([instructions, task]).replace(str(root), "<study>")
    # The report's Record section contains the absolute ledger path once. Its displayed
    # lengths vary with the temporary directory even after the path itself is canonical.
    delta = len(str(root)) - len("<study>")
    opening = re.sub(r"(The report as it stands \(report.md, |## Record: offset \d+, )"
                     r"(\d+)( characters)",
                     lambda m: f"{m[1]}{int(m[2]) - delta}{m[3]}", opening)
    opening = re.sub(r"ev-[0-9a-f]{12,32}|job-[0-9a-f]{32}", "<record>", opening)
    opening = re.sub(r"sim-\d+-\d+", "<job>", opening)
    opening = re.sub(r"analysis-[0-9a-f]{6}", "analysis-<run>", opening)
    return hashlib.sha256(opening.encode()).hexdigest()


def ledger(ws):
    return [[event.kind, event.tool, event.ok] for event in ws.ledger.events()]


def command_result(output, root):
    result = json.loads(output.stdout)
    assert result["workspace"] == str(root)
    result["workspace"] = "<study>"
    return {"exit_code": output.exit_code, "result": result}


def native_assignments(root):
    """Read assignments from the native transcript, including the actual first requests."""
    from myrmidon.server.agent.transcript import Transcript, model_calls
    from myrmidon.server.agent.workflow import LEAD_EPISODE

    directory = root / ".myrmidon" / "transcripts"
    events = Transcript(directory, episode_id=LEAD_EPISODE).events()
    calls = iter(model_calls(events))
    records = []
    phase, round_ = "setup", 0
    episode = []

    def assignment(role, phase, round_, calls, outcome):
        opening = calls[0]["messages"]
        system = opening[0]["content"]
        user = next(m["content"] for m in reversed(opening) if m["role"] == "user")
        parts = [{"type": "text", "text": user}] if isinstance(user, str) else user
        # Registry insertion order depends on which tool modules were imported first.
        tools = [sorted(s["function"]["name"] for s in call["tools"]) for call in calls]
        assert SECRET not in json.dumps(calls)
        attachments = [part for part in parts if part["type"] == "image"]
        assert all(hashlib.sha256((root / part["path"]).read_bytes()).hexdigest()
                   == part["sha256"] for part in attachments)
        return {"role": role, "phase": phase, "round": round_,
                "opening_sha256": opening_digest(system, parts[0]["text"], root),
                "tools": max(tools, key=len), "first_tools": tools[0],
                "attachments": [part["sha256"] for part in parts if part["type"] == "image"],
                "outcome": outcome.lower(), "final_text": calls[-1]["response"]["content"]}

    for event in events:
        kind = event["kind"]
        if kind == "session":
            phase, round_ = event["phase"], 0
        elif kind == "review_revision":
            round_ += 1
        elif kind == "model_call":
            episode.append(next(calls))
        elif kind == "episode_end":
            records.append(assignment("lead", phase, round_, episode, event["stop_reason"]))
            episode = []
        elif kind == "review_episode":
            checkpoint = event["checkpoint"]
            critic = model_calls(Transcript(directory, episode_id=event["episode_id"]).events())
            assert [m["role"] for m in critic[0]["messages"]] == ["system", "user"]
            round_ = sum(r["phase"] == checkpoint for r in records)
            records.append(assignment("critic", checkpoint, round_, critic, event["stop_reason"]))
    # Confirm the deliberately invented calls reached dispatch and were refused.
    refused = [(e["tool"], json.loads(e["result_text"])["ok"])
               for path in directory.glob("*.jsonl")
               for e in Transcript(directory, episode_id=path.stem).events()
               if e["kind"] in ("tool_call", "tool_result") and e.get("result_text")
               and e["tool"] in DENIED]
    assert sorted(refused) == sorted([
        ("stage_run", False), ("file_read", False), ("file_write", False),
        ("mandate_approve", False), ("mandate_approve", False)])
    return records


def completion(command):
    result = command["result"]
    return {"exit_code": command["exit_code"], **{
        key: result[key] for key in ("status", "awaits_approval", "report_status",
                                     "stages_completed")},
        "verdicts": [{key: v[key] for key in ("checkpoint", "decision", "issues",
                                             "visual_inspection", "unread", "superseded")}
                     for v in result["verdicts"]]}


def test_native_workflow_matches_recorded_study(study, tmp_path, monkeypatch):
    from tests.unit.cli.test_agent import _scripted_run
    from tests.unit.server.agent.test_loop import FakeMessage, FakeToolCall, scripted

    ctx, files, submissions = study
    root = ctx.workspace.root
    monkeypatch.setattr("myrmidon.server.mcp_server.build_context",
                        lambda config=None: replace(ctx, workspace=None, backend=SimulatedBackend(),
                                                    person=None))
    groups = script(files)

    def invoke(assignments, resume=False):
        replies = []
        for calls, answer in assignments:
            replies.extend(FakeMessage(tool_calls=[FakeToolCall(name, args)])
                           for name, args in calls)
            replies.append(FakeMessage(content=answer))
        out = _scripted_run(monkeypatch, tmp_path, [
            "--study", str(root), "--mock", "--endpoint", "none",
            "--critic-model", "critic", *(["--resume"] if resume else [])],
            scripted(*replies), command=("workflow", QUESTION))
        assert out.exception is None or isinstance(out.exception, SystemExit), out.exception
        return command_result(out, root)

    stopped = invoke(groups[:4])
    assert stopped["exit_code"] == 4, stopped
    before = ledger(Workspace.open(root))
    mandate_digest = mandate.read_mandate(Workspace.open(root)).digest
    assert submissions == [] and not mandate.approvals(Workspace.open(root))
    assert read_protocol(Workspace.open(root)).stage("relax").steps == 1000
    assert not (root / "workspace/critic.txt").exists()
    blocked = invoke([], resume=True)
    assert blocked["exit_code"] == 4, blocked
    assert submissions == [] and not mandate.approvals(Workspace.open(root))
    assert ledger(Workspace.open(root)) == before
    sign(replace(ctx, workspace=Workspace.open(root)))
    completed = invoke(groups[4:], resume=True)
    assert completed["exit_code"] == 0, completed
    jobs = open_jobstore(Workspace.open(root)).list()
    assert len(submissions) == 2 and sorted(j.label for j in jobs) == [
        "stage:minimise", "stage:relax"]
    assert all(j.meta["collected"] for j in jobs)
    replayed = invoke([], resume=True)
    assert replayed["exit_code"] == 0
    assert len(submissions) == 2
    observed = {"assignments": native_assignments(root), "stop": stopped,
                "mandate_digest": mandate_digest,
                "blocked": blocked, "completed": completion(completed),
                "replayed": completion(replayed), "ledger_at_stop": before,
                "ledger": ledger(Workspace.open(root)), "submissions_before_approval": 0}
    assert observed == json.loads(GOLDEN.read_text())


# The role boundary. These are test-side types; the conductor and its production types
# belong to orchestration. The runner receives a rendered opening and a bound tool
# channel, and has no access to the conductor's state or to the native model loop.
@dataclass(frozen=True)
class Attachment:
    path: str
    sha256: str
    media_type: str
    content: bytes


class ScopedTools(Protocol):
    def call(self, name: str, arguments: dict) -> Observation: ...


@dataclass(frozen=True)
class Limits:
    study_tokens: int
    session_tokens: int
    uncached_tokens: int
    model_calls: int
    output_tokens: int
    deadline: float


@dataclass(frozen=True)
class RoleRequest:
    instructions: str
    task: str
    role: Literal["lead", "critic", "operator"]
    phase: str
    checkpoint: str
    round: int
    model_route: str
    attachments: tuple[Attachment, ...]
    study: Path
    assignment_id: str
    assigned_job: str | None
    assigned_recovery: str | None
    unattended: bool
    tools: tuple[dict, ...]
    result_limits: dict
    channel: ScopedTools
    limits: Limits
    handoff: str


@dataclass(frozen=True)
class RoleResult:
    outcome: Literal["completed", "limit", "waiting_for_person", "failed"]
    reason: str
    final_text: str | None
    usage: dict[str, int]
    transcript_ref: str


class ScriptedRunner:
    """Perform the script only through the assignment's channel."""

    def __init__(self, scripts, transcripts, study):
        self.scripts = iter(scripts)
        self.transcripts = transcripts
        self.study = study
        self.records = []

    def run(self, request: RoleRequest, cancel: Event) -> RoleResult:
        calls, answer = next(self.scripts)
        assert request.study == self.study
        assert request.unattended and request.assignment_id and request.model_route
        assert not cancel.is_set()
        assert request.checkpoint == (
            "pre_spend" if request.phase in ("setup", "pre_spend") else "post_analysis")
        assert SECRET not in request.instructions + request.task + request.handoff
        attachments = []
        for attachment in request.attachments:
            assert SECRET.encode() not in attachment.content
            assert hashlib.sha256(attachment.content).hexdigest() == attachment.sha256
            attachments.append(attachment.sha256)
        tools = sorted(schema["function"]["name"] for schema in request.tools)
        observations = []
        for name, args in calls:
            obs = request.channel.call(name, args)
            assert obs.ok == (name not in DENIED), (name, obs)
            assert SECRET not in obs.model_dump_json()
            observations.append(obs.model_dump(mode="json"))
        record = {"role": request.role, "phase": request.phase, "round": request.round,
                  "opening_sha256": opening_digest(request.instructions, request.task,
                                                   request.study),
                  "tools": tools, "attachments": attachments,
                  "outcome": "completed", "final_text": answer}
        self.records.append(record)
        path = self.transcripts / f"{request.assignment_id}.json"
        path.write_text(json.dumps({"assignment": record, "observations": observations}))
        count = len(calls) + 1
        return RoleResult("completed", "", answer, {
            "prompt_tokens": 100 * count, "completion_tokens": 50 * count,
            "cached_tokens": 40 * count, "model_calls": count}, str(path))


# The future entry point takes a fresh study context and the injected runner. Its
# workflow result exposes the study's status and verdicts; the CLI owns exit codes.
requires_conductor = pytest.mark.xfail(
    importlib.util.find_spec("myrmidon.orchestration.conductor") is None,
    reason="the workflow cannot yet receive a role runner or scoped tool channel",
    raises=ModuleNotFoundError, strict=True)


def test_scripted_runner_matches_recorded_study(study, tmp_path):
    from myrmidon.orchestration.conductor import conduct, read_role_results

    ctx, files, submissions = study
    root = ctx.workspace.root
    expected = json.loads(GOLDEN.read_text())
    assignments = [{k: v for k, v in row.items() if k != "first_tools"}
                   for row in expected["assignments"]]
    groups = script(files)

    def invoke(scripts, resume=False):
        runner = ScriptedRunner(scripts, tmp_path, root)
        fresh = replace(ctx, workspace=Workspace.open(root),
                        backend=SimulatedBackend(), person=None)
        result = conduct(fresh, QUESTION, runner=runner, resume=resume)
        return result, runner.records

    def check_records(expected_records):
        actual = read_role_results(Workspace.open(root))
        assert [(r.outcome, r.final_text) for r in actual] == [
            (r["outcome"], r["final_text"]) for r in expected_records]

    def check_result(result, expected):
        for key in ("status", "awaits_approval", "guided", "report_status",
                    "blocker", "live_job_ids", "execution_digest"):
            assert getattr(result, key) == expected[key], key
        actual = [{key: getattr(v, key) for key in (
            "checkpoint", "decision", "issues", "digest", "superseded", "unread",
            "visual_inspection")} for v in result.critic_verdicts]
        assert actual == [{key: v[key] for key in (
            "checkpoint", "decision", "issues", "digest", "superseded", "unread",
            "visual_inspection")} for v in expected["verdicts"]]

    stopped, records = invoke(groups[:4])
    check_result(stopped, expected["stop"]["result"])
    assert records == assignments[:4]
    check_records(assignments[:4])
    assert submissions == [] and not mandate.approvals(Workspace.open(root))
    assert not (root / "workspace/critic.txt").exists()
    assert read_protocol(Workspace.open(root)).stage("relax").steps == 1000

    blocked, records = invoke([], resume=True)
    check_result(blocked, expected["blocked"]["result"])
    assert records == [] and submissions == []
    assert not mandate.approvals(Workspace.open(root))
    check_records(assignments[:4])

    sign(replace(ctx, workspace=Workspace.open(root)))
    finished, records = invoke(groups[4:], resume=True)
    assert (finished.status, finished.awaits_approval, finished.report_status) == (
        "completed", False, "current")
    assert [v.decision for v in finished.critic_verdicts] == ["approve"]
    assert records == assignments[4:]
    check_records(assignments)
    jobs = open_jobstore(Workspace.open(root)).list()
    assert len(submissions) == 2 and sorted(j.label for j in jobs) == [
        "stage:minimise", "stage:relax"]
    assert all(j.meta["collected"] for j in jobs)
    replayed, records = invoke([], resume=True)
    assert replayed.status == "completed" and records == [] and len(submissions) == 2
    check_records(assignments)


def test_a_success_claim_cannot_override_a_binding_limit(study, tmp_path):
    from myrmidon.orchestration.conductor import conduct, read_role_results

    ctx, _, submissions = study

    class OverLimit:
        def run(self, request: RoleRequest, cancel: Event) -> RoleResult:
            # Even its own accounting establishes that the call bound was exceeded.
            trace = tmp_path / f"{request.assignment_id}.json"
            usage = {"model_calls": request.limits.model_calls + 1,
                     "prompt_tokens": 100, "completion_tokens": 50, "cached_tokens": 0}
            trace.write_text(json.dumps(usage))
            return RoleResult("completed", "", "Finished.", usage, str(trace))

    conduct(ctx, QUESTION, runner=OverLimit())
    results = read_role_results(Workspace.open(ctx.workspace.root))
    assert results and all(r.outcome == "limit" and r.reason == "model_calls" for r in results)
    assert submissions == [] and not mandate.approvals(ctx.workspace)


# (the study's assignments in order: who works it, what they call, whether it ends on its
# session's tokens; how the workflow then stands). The calls of the first setup are the
# proposal's, split at the limit: the session after it writes the mandate the one before
# left owing. The same of a revision; and a lead that reaches its limit every time
LEAD, CRITIC = "lead", "critic"
LIMITED_SETUPS = {
    "setup": ([(LEAD, ["protocol"], True), (LEAD, ["mandate"], False),
               (CRITIC, "approve", False)], True),
    "revision": ([(LEAD, ["protocol", "mandate"], False), (CRITIC, "revise", False),
                  (LEAD, ["protocol"], True), (LEAD, ["mandate"], False),
                  (CRITIC, "approve", False)], True),
    "every-session": ([(LEAD, ["protocol"], True)] * 3, False),
}


@pytest.mark.parametrize("case", LIMITED_SETUPS)
def test_a_proposal_goes_on_in_a_new_session_after_a_session_limit(study, tmp_path, case):
    from myrmidon.orchestration.conductor import conduct, read_role_results

    ctx, files, submissions = study
    steps, proposed = LIMITED_SETUPS[case]
    calls = {"protocol": ("protocol_write", proposal(files, 500)),
             "mandate": ("mandate_write", {"question": QUESTION, "ceiling_core_h": 10.0})}
    requests, waiting = [], list(steps)

    class Limited(ScriptedRunner):
        def run(self, request, cancel):
            requests.append(request)
            role, _, limited = waiting.pop(0)
            assert request.role == role
            reply = super().run(request, cancel)
            return replace(reply, outcome="limit", reason="session_tokens",
                           final_text=None) if limited else reply

    runner = Limited([([calls[name] for name in made], "Done.") if role == LEAD else (
        [], verdict(made, *["Say why."] * (made == "revise"))) for role, made, _ in steps],
        tmp_path, ctx.workspace.root)
    result = conduct(ctx, QUESTION, runner=runner)
    assert not waiting, (result.status, result.blocker)
    assert (result.status, result.awaits_approval) == ("needs_researcher", proposed)
    assert [r.outcome for r in read_role_results(ctx.workspace)] == [
        "limit" if limited else "completed" for *_, limited in steps]
    for before, after, step in zip(requests, requests[1:], steps, strict=False):
        if step[2]:  # the handoff states what the session before it did
            assert (after.phase, after.round) == (before.phase, before.round)
            assert after.handoff and "protocol_write" in after.handoff
            assert after.task.endswith(before.task.removeprefix(before.handoff).split("\n\n")[-1])
    assert submissions == [] and not mandate.approvals(ctx.workspace)


def test_a_proposal_without_a_guided_design_is_revised_with_the_designs_in_view(study, tmp_path):
    from myrmidon.orchestration.conductor import conduct

    ctx, files, _ = study
    written = proposal(files, 500)
    design = written.pop("workflow")
    asked = []

    class Asked(ScriptedRunner):
        def run(self, request, cancel):
            asked.append(request.task)
            return super().run(request, cancel)

    runner = Asked([([("protocol_write", written)], "Done."),
                    ([("protocol_write", {"workflow": design}), ("mandate_write", {
                        "question": QUESTION, "ceiling_core_h": 10.0})], "Done."),
                    ([], verdict("approve"))], tmp_path, ctx.workspace.root)
    assert conduct(ctx, QUESTION, runner=runner).awaits_approval
    for task in asked[:2]:  # the installed kind with the fields of its design
        assert re.search(r"- toy: .*minimise, relax", task) and QUESTION in task
