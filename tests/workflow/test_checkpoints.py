"""Workflow checkpoints with fresh runners and a simulated job store."""

import json
import subprocess
import sys
from dataclasses import replace

import pytest
from tests.conftest import failing_first, prepare_and_run, sign
from tests.unit.orchestration.test_pipeline import CRASHED
from tests.workflow import test_conductor as recorded

from myrmidon.core import mandate
from myrmidon.core.workspace import Workspace
from myrmidon.execution.jobstore import open_jobstore
from myrmidon.orchestration import continuation, pipeline
from myrmidon.orchestration.conductor import conduct, read_role_results
from myrmidon.orchestration.continuation import OPERATOR_TURN_LIMIT
from myrmidon.orchestration.roles import OPERATOR_TOKEN_LIMIT, RoleResult

study = recorded.study
APPROVE = ([], recorded.verdict("approve"))


def test_conductor_import_without_agent():
    subprocess.run([sys.executable, "-c", """
import sys
sys.modules["myrmidon.server.agent"] = None
from myrmidon.orchestration.conductor import conduct
assert not any(name.startswith("myrmidon.server.agent.") for name in sys.modules)
"""], check=True)


def events(ws):
    return [json.loads(line) for line in
            (ws.state_dir / "transcripts/lead.jsonl").read_text().splitlines()]


class Script(recorded.ScriptedRunner):
    def __init__(self, ctx, scripts, tmp_path):
        super().__init__(scripts, tmp_path, ctx.workspace.root)
        self.requests = []

    def run(self, request, cancel):
        entry = events(Workspace.open(request.study))[-1]
        assert (entry["kind"], entry["assignment_id"]) == ("role_assignment", request.assignment_id)
        self.requests.append(request)
        reply = super().run(request, cancel)
        return RoleResult(**vars(reply))

    def resume(self, ctx):
        return conduct(replace(ctx, workspace=Workspace.open(self.study)), recorded.QUESTION,
                       runner=self, resume=True)


@pytest.fixture
def approved(study, tmp_path):
    ctx, files, submissions = study
    setup = recorded.script(files)[0]
    terms = next(args for name, args in setup[0] if name == "mandate_write")
    terms["model_fixes"] = 1
    runner = Script(ctx, [setup, APPROVE], tmp_path)
    assert conduct(ctx, recorded.QUESTION, runner=runner).awaits_approval
    sign(ctx)
    return ctx, files, submissions


def test_interrupted_revision_resumes_in_the_same_round(study, tmp_path):
    ctx, files, submissions = study
    script = recorded.script(files)

    class Interrupted(Script):
        def run(self, request, cancel):
            reply = super().run(request, cancel)
            if request.role == "lead" and request.round:
                return replace(reply, outcome="failed", reason="INTERRUPTED", final_text=None)
            return reply

    first = Interrupted(ctx, script[:3], tmp_path)
    assert conduct(ctx, recorded.QUESTION, runner=first).status == "stopped"
    assert read_role_results(ctx.workspace)[-1].outcome == "failed"
    later = Script(ctx, [([], "Revision complete."), APPROVE], tmp_path)
    assert later.resume(ctx).awaits_approval
    assert [(r.role, r.round) for r in later.requests] == [("lead", 1), ("critic", 1)]
    assert later.requests[0].handoff and not submissions
    assert sum(e.tool == "protocol_write" for e in ctx.workspace.ledger.events()) == 2


def test_wait_releases_the_lead_until_the_job_is_collected(approved, tmp_path, monkeypatch):
    ctx, _, submissions = approved
    _, job = prepare_and_run(ctx, "minimise", walltime_min=6)
    monkeypatch.setattr(pipeline, "poll_seconds_of", lambda ctx: 0)
    monkeypatch.setattr(pipeline, "advance", lambda *a, **k: pipeline.Advance(
        "needs_lead", stage="relax"))

    class Waiting(Script):
        def run(self, request, cancel):
            if self.requests:
                assert open_jobstore(ctx.workspace).get(job.job_id).meta["collected"]
            return super().run(request, cancel)

    runner = Waiting(ctx, [([("job_status", {"job_id": job.job_id, "wait_seconds": 0})],
                            "Waiting."), ([], "Requires a decision.")], tmp_path)
    assert runner.resume(ctx).status == "needs_researcher"
    assert [r.phase for r in runner.requests] == ["running", "running"]
    assert len(submissions) == 1 and not pipeline.live_jobs(ctx.workspace)
    assert len([e for e in events(ctx.workspace) if e["kind"] == "decision_uncounted"]) == 1


def test_operator_replaces_only_the_assigned_failure(approved, tmp_path):
    ctx, files, submissions = approved
    ctx.backend.outcomes = failing_first(1, CRASHED)

    class Recovery(Script):
        def run(self, request, cancel):
            if request.role == "operator":
                prior, = open_jobstore(ctx.workspace).list()
                assert request.assigned_recovery == prior.meta["event_id"]
                assert request.limits.model_calls == OPERATOR_TURN_LIMIT
                assert request.limits.session_tokens == OPERATOR_TOKEN_LIMIT
                action = request.channel.call("stage_run", {"stage": "minimise", "walltime_min": 6})
                assert action.ok, action
            return super().run(request, cancel)

    runner = Recovery(ctx, [([], "Retried."), *recorded.script(files)[4:]], tmp_path)
    result = runner.resume(ctx)
    assert result.status == "completed", result.blocker
    assert [r.role for r in runner.requests] == ["operator", "lead", "critic"]
    assert len(submissions) == 3
    ws = ctx.workspace
    state = continuation.State(ws.state_dir / continuation.RECOVERY_FILE,
                               mandate.read_mandate(ws).digest)
    assert state.operator_reservations[runner.requests[0].assigned_recovery]["turns"] == 1
    assert [j.meta["recovery_parent"] for j in open_jobstore(ctx.workspace).list()
            if "recovery_parent" in j.meta] == [runner.requests[0].assigned_recovery]


def test_allowance_preserves_the_account_and_remaining_work(approved, tmp_path):
    ctx, files, submissions = approved

    class Limited(Script):
        def run(self, request, cancel):
            reply = super().run(request, cancel)
            if len(self.requests) == 1:
                return replace(reply, outcome="limit", reason="model_calls")
            return reply

    runner = Limited(ctx, [([], "Measurements still due."), *recorded.script(files)[4:]], tmp_path)
    assert runner.resume(ctx).status == "completed"
    first, second, critic = runner.requests
    assert first.phase == second.phase == "analysis" and critic.role == "critic"
    assert runner.records[0]["final_text"] in second.handoff
    assert second.limits.study_tokens == first.limits.study_tokens - 150
    assert len(submissions) == 2


def test_changed_proposal_invalidates_the_old_approval(approved, tmp_path):
    ctx, _, submissions = approved
    old = mandate.read_mandate(ctx.workspace)
    mandate.write_mandate(ctx.workspace, old.model_copy(update={
        "revision": old.revision + 1, "ceiling_core_h": old.ceiling_core_h + 1,
        "reason": "Revised resources"}))
    runner = Script(ctx, [APPROVE], tmp_path)
    result = runner.resume(ctx)
    assert result.awaits_approval and not submissions
    assert [r.phase for r in runner.requests] == ["pre_spend"]
    assert events(ctx.workspace)[-1]["mandate_digest"] != old.digest


def stop_after_result(monkeypatch, runner, cut, run, event="role_result"):
    from myrmidon.orchestration.roles import Journal

    emit = Journal.emit

    def interrupt(self, kind, **payload):
        emit(self, kind, **payload)
        if kind == event and len(runner.requests) == cut:
            raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(Journal, "emit", interrupt)
        with pytest.raises(KeyboardInterrupt):
            run()


def test_settled_operator_is_not_reassigned(approved, tmp_path, monkeypatch):
    ctx, _, submissions = approved
    ctx.backend.outcomes = failing_first(1, CRASHED)
    first = Script(ctx, [([], "No replacement.")], tmp_path)
    stop_after_result(monkeypatch, first, 1, lambda: first.resume(ctx))
    assert [r.role for r in first.requests] == ["operator"]
    settled = read_role_results(ctx.workspace)[-1]
    assert settled.binding == first.requests[0].binding
    assert (settled.outcome, settled.final_text) == ("completed", "No replacement.")
    later = Script(ctx, [], tmp_path)
    assert later.resume(ctx).status == "needs_researcher"
    assert not later.requests and len(submissions) == 1
    assert read_role_results(ctx.workspace).count(settled) == 1
    ws = ctx.workspace
    state = continuation.State(ws.state_dir / continuation.RECOVERY_FILE,
                               mandate.read_mandate(ws).digest)
    assert state.operator_reservations[first.requests[0].assigned_recovery].get("turns", 0) == 1


@pytest.mark.parametrize("cut", [2, 3, 4], ids=["verdict", "revision", "approval"])
def test_restart_consumes_a_settled_result_once(study, tmp_path, monkeypatch, cut):
    ctx, files, submissions = study
    script = recorded.script(files)
    first = Script(ctx, script[:cut], tmp_path)
    stop_after_result(monkeypatch, first, cut,
                      lambda: conduct(ctx, recorded.QUESTION, runner=first))
    later = Script(ctx, script[cut:4], tmp_path)
    assert later.resume(ctx).awaits_approval
    assert [r.final_text for r in read_role_results(ctx.workspace)] == [
        answer for _, answer in script[:4]]
    assert not submissions


@pytest.mark.parametrize("outcome", ["completed", "failed", "limit", "waiting_for_person"])
def test_assignment_revoked_before_settlement(ws_ctx, outcome):
    from myrmidon.orchestration.conductor import Conductor, assignment
    from myrmidon.orchestration.roles import Journal

    class Runner:
        def run(self, request, cancel):
            self.channel = request.channel
            assert self.channel.call("study_open", {}).ok
            return RoleResult(outcome, "", None, dict(prompt_tokens=0, completion_tokens=0),
                              request.assignment_id, binding=request.binding)

    runner = Runner()
    journal = Journal(ws_ctx.workspace.state_dir / "lead.jsonl")
    conductor = Conductor(ws_ctx, journal=journal, bind=lambda request: (runner, request))
    request = assignment(ws_ctx, "lead", "setup", "", "", study_tokens=1000,
                         session_tokens=500, model_calls=1)
    assert conductor._assign(request).outcome == outcome
    denied = runner.channel.call("study_open", {})
    event = list(ws_ctx.workspace.ledger.events())[-1]
    assert (denied.error.code, denied.provenance_id) == ("ASSIGNMENT_REVOKED", event.event_id)
    assert (event.kind, event.ok) == ("gate_refused", False)


def test_cancel_revokes_access_during_run(ws_ctx):
    class Runner:
        def run(self, request, cancel):
            cancel.set()
            self.channel = request.channel
            self.denied = self.channel.call("study_open", {})
            raise KeyboardInterrupt

    runner = Runner()
    with pytest.raises(KeyboardInterrupt):
        conduct(ws_ctx, recorded.QUESTION, runner=runner)
    assert runner.denied.error.code == "ASSIGNMENT_REVOKED"
    assert runner.channel.call("study_open", {}).error.code == "ASSIGNMENT_REVOKED"


def test_settled_lead_cannot_speak_for_researcher(study, tmp_path):
    ctx, files, _ = study
    runner = Script(ctx, [recorded.script(files)[0], APPROVE], tmp_path)
    assert conduct(ctx, recorded.QUESTION, runner=runner).awaits_approval
    lead, _ = runner.requests
    choice = lead.channel.call("decision_record", {
        "category": "analysis", "subject": "window", "choice": "last half",
        "by": "researcher", "said": "Use the last half.", "basis": "Exclude equilibration."})
    assert not choice.ok


def test_settled_critic_cannot_read_sibling(study, tmp_path):
    ctx, files, _ = study
    sibling = Workspace.create(ctx.workspace.root.parent / "other", "Other study")
    (sibling.root / "note.txt").write_text("sibling marker")
    runner = Script(ctx, [recorded.script(files)[0], APPROVE], tmp_path)
    assert conduct(ctx, recorded.QUESTION, runner=runner).awaits_approval
    _, critic = runner.requests
    opened = critic.channel.call("study_open", {"path": str(sibling.root)})
    note = critic.channel.call("file_read", {"path": "note.txt"})
    assert (opened.ok, "sibling marker" in note.model_dump_json()) == (False, False)


@pytest.mark.parametrize("checkpoint,relabel", [
    ("pre_spend", False), ("post_analysis", False), ("post_analysis", True),
])
def test_replayed_approval(study, tmp_path, checkpoint, relabel):
    ctx, files, submissions = study
    setup = Script(ctx, [recorded.script(files)[0], APPROVE], tmp_path)
    assert conduct(ctx, recorded.QUESTION, runner=setup).awaits_approval
    old = read_role_results(ctx.workspace)[-1]
    if checkpoint == "pre_spend":
        prior = mandate.read_mandate(ctx.workspace)
        mandate.write_mandate(ctx.workspace, prior.model_copy(update={
            "revision": prior.revision + 1, "ceiling_core_h": prior.ceiling_core_h + 1,
            "reason": "Revised resources"}))
    sign(ctx)

    class Replay(Script):
        def run(self, request, cancel):
            if request.role == "critic":
                return replace(old, binding=request.binding) if relabel else old
            return super().run(request, cancel)

    runner = Replay(ctx, recorded.script(files)[4:], tmp_path)
    result = runner.resume(ctx)
    assert result.status == "stopped"
    assert read_role_results(ctx.workspace)[-1].outcome == "failed"
    assert all(v.visual_inspection == "unavailable" for v in result.critic_verdicts)
    assert len(submissions) == (0 if checkpoint == "pre_spend" else 2)


@pytest.mark.parametrize("outcome,status,cut", [
    ("waiting_for_person", "needs_researcher", False), ("limit", "needs_researcher", False),
    ("waiting_for_person", "needs_researcher", True),
    ("failed", "stopped", False), ("completed", "needs_researcher", False),
])
def test_operator_stop_after_replacement(approved, tmp_path, monkeypatch, outcome, status, cut):
    ctx, files, submissions = approved
    ctx.backend.outcomes = failing_first(1, CRASHED)

    class Recovery(Script):
        def run(self, request, cancel):
            reply = super().run(request, cancel)
            if request.role != "operator":
                return reply
            assert request.channel.call("stage_run", {
                "stage": "minimise", "walltime_min": 6}).ok
            usage = dict(reply.usage)
            if outcome == "completed":
                usage["prompt_tokens"] = request.limits.study_tokens
            return replace(reply, outcome=outcome, reason="model_calls", usage=usage)

    runner = Recovery(ctx, [([], "Retried."), *recorded.script(files)[4:]], tmp_path)
    if cut:
        stop_after_result(monkeypatch, runner, 1, lambda: runner.resume(ctx))
    assert runner.resume(ctx).status == status
    assert len(submissions) == 2
    assert [r.role for r in runner.requests] == ["operator"]
    assert read_role_results(ctx.workspace)[-1].outcome == (
        "limit" if outcome == "completed" else outcome)


def test_native_inherits_scripted_cost(approved):
    from tests.unit.server.agent.test_loop import scripted

    from myrmidon.server.agent.workflow import WorkflowRunner

    ctx, _, _ = approved
    ctx.config.session.max_tokens = 1200
    runner = WorkflowRunner("fake", ctx, transcript_dir=ctx.workspace.state_dir / "transcripts",
                            lead_completion_fn=scripted(), critic_completion_fn=scripted())
    result = runner.run(recorded.QUESTION, resume=True)
    assert not result.lead_episodes and result.status == "needs_researcher"


@pytest.mark.parametrize("legacy", [True, False])
def test_scripted_inherits_native_cost(study, tmp_path, legacy):
    from tests.unit.server.agent.test_loop import FakeMessage, scripted

    from myrmidon.core.tool import REGISTRY
    from myrmidon.server.agent.workflow import WorkflowRunner

    ctx, files, _ = study
    for name, args in recorded.script(files)[0][0][1:3]:
        assert REGISTRY.call(name, ctx, args).ok
    directory = ctx.workspace.state_dir / "transcripts"
    native = WorkflowRunner("fake", ctx, transcript_dir=directory,
                            lead_completion_fn=scripted(FakeMessage(content="Proposed.")),
                            critic_completion_fn=scripted(FakeMessage(content=APPROVE[1])))
    assert native.run(recorded.QUESTION).awaits_approval
    path = directory / "lead.jsonl"
    if legacy:
        path.write_text("".join(line for line in path.read_text().splitlines(keepends=True)
                                if json.loads(line)["kind"] not in {
                                    "role_assignment", "role_result"}))
    sign(ctx)
    runner = Script(ctx, recorded.script(files)[4:], tmp_path)
    assert runner.resume(ctx).status == "completed"
    assert runner.requests[0].limits.study_tokens == ctx.config.session.max_tokens - 300


def test_negative_usage_cannot_credit_study(study, tmp_path):
    ctx, files, _ = study

    class Negative(Script):
        def run(self, request, cancel):
            reply = super().run(request, cancel)
            if request.role == "lead":
                return replace(reply, usage={**reply.usage, "prompt_tokens": -1000})
            return reply

    runner = Negative(ctx, [recorded.script(files)[0], APPROVE], tmp_path)
    conduct(ctx, recorded.QUESTION, runner=runner)
    result = read_role_results(ctx.workspace)[0]
    assert result.outcome == "failed" and min(result.usage.values()) >= 0
    assert all(r.limits.study_tokens <= ctx.config.session.max_tokens for r in runner.requests)


def test_setup_effects_survive_runner_loss(study, tmp_path):
    ctx, files, submissions = study
    setup = recorded.script(files)[0]

    class Lost(Script):
        def run(self, request, cancel):
            super().run(request, cancel)
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        conduct(ctx, recorded.QUESTION, runner=Lost(ctx, [setup], tmp_path))

    class Restart(Script):
        def run(self, request, cancel):
            self.scripts = iter([setup if request.role == "lead" else APPROVE])
            return super().run(request, cancel)

    later = Restart(ctx, [], tmp_path)
    assert conduct(ctx, recorded.QUESTION, runner=later).awaits_approval
    assert [e.tool for e in ctx.workspace.ledger.events() if e.ok and e.tool in {
        "protocol_write", "mandate_write"}] == ["protocol_write", "mandate_write"]
    assert [r.role for r in later.requests] == ["critic"]
    assert later.requests[0].limits.study_tokens < ctx.config.session.max_tokens
    assert [r.outcome for r in read_role_results(ctx.workspace)] == ["failed", "completed"]
    assert not submissions


@pytest.mark.parametrize("cut", ["assignment", "reservation"])
def test_operator_cut_before_launch(approved, tmp_path, monkeypatch, cut):
    from myrmidon.orchestration.roles import Journal

    ctx, _, submissions = approved
    ctx.backend.outcomes = failing_first(1, CRASHED)
    emit = Journal.emit

    def interrupt(self, kind, **payload):
        emit(self, kind, **payload)
        if kind == "role_assignment" and payload["role"] == "operator":
            raise KeyboardInterrupt

    reserve = pipeline.reserve_operator

    def reserved(*args, **kwargs):
        assert reserve(*args, **kwargs)
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        if cut == "assignment":
            patch.setattr(Journal, "emit", interrupt)
        else:
            patch.setattr(pipeline, "reserve_operator", reserved)
        with pytest.raises(KeyboardInterrupt):
            Script(ctx, [], tmp_path).resume(ctx)
    later = Script(ctx, [([], "No replacement.")], tmp_path)
    assert later.resume(ctx).status == "needs_researcher"
    assert [r.role for r in later.requests] == ["operator"]
    assert len(submissions) == 1


@pytest.mark.parametrize("event", ["role_result", "allowance_wait", "allowance_cap"])
def test_third_limit_cut(approved, tmp_path, monkeypatch, event):
    ctx, files, _ = approved

    class Limited(Script):
        def run(self, request, cancel):
            return replace(super().run(request, cancel), outcome="limit", reason="model_calls")

    first = Limited(ctx, [([], "Measurements still due.")] * 3, tmp_path)
    stop_after_result(monkeypatch, first, 3, lambda: first.resume(ctx), event)
    later = Script(ctx, recorded.script(files)[4:], tmp_path)
    assert later.resume(ctx).status == "needs_researcher"
    assert not later.requests
    assert later.resume(ctx).status == "completed"
    assert "Measurements still due." in later.requests[0].handoff


@pytest.mark.parametrize("old_job", [False, True])
def test_unverified_job_stops(approved, tmp_path, monkeypatch, old_job):
    from myrmidon.core.observation import JobState
    from myrmidon.execution.backend import JobSpec

    ctx, _, submissions = approved
    job = None
    if old_job:
        store = open_jobstore(ctx.workspace)
        job = store.add("simulated", "prior", JobSpec(argv=["engine"], cwd=ctx.workspace.root),
                        "stage:prior", {"mandate": mandate.read_mandate(ctx.workspace).digest})
        store.observe(job, JobState.CANCELLED, None)
    monkeypatch.setattr(pipeline, "advance", lambda *a, **k: pipeline.Advance(
        "needs_lead", stage="minimise"))

    class Stopped(Script):
        def run(self, request, cancel):
            reply = super().run(request, cancel)
            if len(self.requests) <= 5:
                return replace(reply, reason="JOB_STOPPED", waiting_on=job)
            return reply

    runner = Stopped(ctx, [([], "Stopped.")] * 6, tmp_path)
    assert runner.resume(ctx).status == "stopped"
    assert len(runner.requests) <= 3 and not submissions
    assert not [e for e in events(ctx.workspace) if e["kind"] == "decision_uncounted"]


def test_review_cut_before_evidence_change(study, tmp_path, monkeypatch):
    ctx, files, submissions = study
    first = Script(ctx, [recorded.script(files)[0], APPROVE], tmp_path)
    stop_after_result(monkeypatch, first, 2, lambda: conduct(ctx, recorded.QUESTION, runner=first))
    old = mandate.read_mandate(ctx.workspace)
    mandate.write_mandate(ctx.workspace, old.model_copy(update={
        "revision": old.revision + 1, "ceiling_core_h": old.ceiling_core_h + 1,
        "reason": "Revised resources"}))
    later = Script(ctx, [([], "Unread."), APPROVE], tmp_path)
    result = later.resume(ctx)
    assert not result.awaits_approval and not submissions
    assert [r.round for r in later.requests] == [1]


def test_reply_cut_before_revision(approved, tmp_path, monkeypatch):
    from myrmidon.core.evidence import study_decisions
    from myrmidon.orchestration import conductor

    ctx, files, _ = approved
    issue = "Specify the window."
    reply = "Use the last half."
    first = Script(ctx, [recorded.script(files)[4],
                         ([], recorded.verdict("needs_researcher", issue))], tmp_path)
    assert first.resume(ctx).status == "needs_researcher"
    record = conductor.record_decision

    def interrupt(*args, **kwargs):
        record(*args, **kwargs)
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(conductor, "record_decision", interrupt)
        with pytest.raises(KeyboardInterrupt):
            conduct(ctx, recorded.QUESTION, runner=first, resume=True, reply=reply)
    later = Script(ctx, [APPROVE, APPROVE], tmp_path)
    assert later.resume(ctx).status == "completed"
    assert [(r.role, r.round) for r in later.requests] == [("lead", 1), ("critic", 1)]
    assert issue in later.requests[0].task and all(reply in r.task for r in later.requests)
    assert len([d for _, d in study_decisions(ctx.workspace.ledger.events())
                if d.by == "researcher" and d.said == reply]) == 1


@pytest.mark.parametrize("binding,outcome,reason", [
    (None, "waiting_for_person", "approval"),
    ({"assignment_id": "other"}, "failed", "assignment_mismatch"),
])
def test_conductor_stamps_the_issued_binding(ws_ctx, binding, outcome, reason):
    class Runner:
        def run(self, request, cancel):
            self.issued = request.binding
            return RoleResult("waiting_for_person", "approval", None,
                              dict(prompt_tokens=5, completion_tokens=1), request.assignment_id,
                              binding=binding)

    runner = Runner()
    conduct(ws_ctx, recorded.QUESTION, runner=runner)
    result, = read_role_results(ws_ctx.workspace)
    assert (result.outcome, result.reason, result.binding) == (outcome, reason, runner.issued)


def test_resume_rejects_a_foreign_review_binding(study, tmp_path, monkeypatch):
    ctx, files, submissions = study
    first = Script(ctx, [recorded.script(files)[0], APPROVE], tmp_path)
    stop_after_result(monkeypatch, first, 2, lambda: conduct(ctx, recorded.QUESTION, runner=first))
    history = events(ctx.workspace)
    history[-1]["result"]["binding"]["review_digest"] = "other"
    path = ctx.workspace.state_dir / "transcripts/lead.jsonl"
    path.write_text("".join(json.dumps(e) + "\n" for e in history))

    result = Script(ctx, [], tmp_path).resume(ctx)
    assert (result.status, result.blocker) == ("stopped", "assignment_mismatch")
    assert not result.critic_verdicts and not submissions


def test_interrupted_lead_keeps_only_the_unused_allowances(study, tmp_path):
    import time

    ctx, files, _ = study
    started = time.time()

    class Interrupted(Script):
        def run(self, request, cancel):
            reply = super().run(request, cancel)
            self.cancel = cancel
            return replace(reply, outcome="failed", reason="INTERRUPTED",
                           usage={**reply.usage, "new_tokens": 80}, final_text=None)

    first = Interrupted(ctx, [([], "Incomplete.")], tmp_path)
    assert conduct(ctx, recorded.QUESTION, runner=first, max_turns=10).status == "stopped"
    later = Script(ctx, [recorded.script(files)[0], APPROVE], tmp_path)
    assert later.resume(ctx).awaits_approval
    before, = first.requests
    after, review = later.requests
    assert after.limits.model_calls == 9
    assert after.limits.session_tokens == before.limits.session_tokens - 80
    assert after.billed_tokens == before.billed_tokens - 150
    assert after.limits.study_tokens == before.limits.study_tokens - 150
    assert after.limits.uncached_tokens == ctx.config.session.max_uncached_tokens - 110
    assert started < after.limits.deadline == before.limits.deadline
    assert review.limits.uncached_tokens == ctx.config.session.max_uncached_tokens
    assert review.billed_tokens == review.limits.study_tokens
    assert first.cancel.is_set()


@pytest.mark.parametrize("stop", ["preparing", "cancel", "deadline"])
def test_conductor_signals_the_running_assignment(ws_ctx, stop):
    import time

    from myrmidon.orchestration.conductor import Conductor, assignment
    from myrmidon.orchestration.roles import Journal

    class Wait:
        def run(self, request, cancel):
            assert stop != "preparing"
            if stop == "cancel":
                conductor.cancel()
            assert cancel.wait(3)
            return RoleResult("completed", "", "Late.", dict(prompt_tokens=0, completion_tokens=0),
                              request.assignment_id)

    conductor = Conductor(ws_ctx, journal=Journal(ws_ctx.workspace.state_dir / "lead.jsonl"),
                          bind=lambda r: (Wait(), r))
    work = assignment(ws_ctx, "lead", "setup", "", "", study_tokens=1000,
                      session_tokens=500, model_calls=1)

    def on_record(record):
        if record["kind"] == "role_assignment":
            conductor.cancel()

    if stop == "preparing":
        conductor.journal.listener = on_record
    if stop == "deadline":
        work = replace(work, limits=replace(work.limits, deadline=time.time() + 1))
    result = conductor._assign(work)
    assert (result.outcome, result.reason) == (
        ("limit", "deadline") if stop == "deadline" else ("failed", "INTERRUPTED"))
    assert result.final_text is None


def test_interrupted_native_call_charged_once_after_runner_change(study, tmp_path, monkeypatch):
    from tests.unit.server.agent.test_loop import FakeMessage, scripted

    from myrmidon.orchestration.roles import Journal
    from myrmidon.server.agent.workflow import WorkflowRunner

    ctx, files, _ = study
    native = WorkflowRunner("fake", ctx, transcript_dir=ctx.workspace.state_dir / "transcripts",
                            max_turns=10, lead_completion_fn=scripted(FakeMessage(content="Ready")))
    emit = Journal.emit

    def interrupt(self, kind, **payload):
        emit(self, kind, **payload)
        if kind == "usage":
            raise SystemExit

    with monkeypatch.context() as patch:
        patch.setattr(Journal, "emit", interrupt)
        with pytest.raises(SystemExit):
            native.run(recorded.QUESTION)
    later = Script(ctx, [recorded.script(files)[0], APPROVE], tmp_path)
    assert later.resume(ctx).awaits_approval
    after = later.requests[0]
    assert after.limits.model_calls == 9
    assert after.limits.session_tokens == ctx.config.session.max_episode_tokens - 150
    assert after.billed_tokens == ctx.config.session.max_episode_billed - 150
    assert after.limits.study_tokens == ctx.config.session.max_tokens - 150


def test_native_retry_cannot_spend_another_call(ws_ctx, tmp_path, monkeypatch):
    from myrmidon.server.agent.workflow import WorkflowRunner

    attempts = []

    def unavailable(**kwargs):
        attempts.append(1)
        raise TimeoutError

    monkeypatch.setattr("myrmidon.server.agent.loop.MODEL_RETRY_WAITS_S", (0,))
    runner = WorkflowRunner("fake", ws_ctx, transcript_dir=tmp_path, max_turns=1,
                            lead_completion_fn=unavailable)
    runner.run(recorded.QUESTION)
    # each session the workflow opened made the one call it allows
    sessions = [e["result"]["usage"]["model_calls"] for e in runner.journal.events()
                if e["kind"] == "role_result"]
    assert sessions == [1] * len(attempts)


def test_unsettled_relay_hold_survives_a_restart_and_runner_change(study, tmp_path):
    from myrmidon.orchestration.roles import Journal
    from myrmidon.server.relay import AssignmentMeter

    ctx, files, _ = study
    journal = Journal(ctx.workspace.state_dir / "transcripts/lead.jsonl")

    class Lost:
        def run(self, request, cancel):
            meter = AssignmentMeter(request, journal, cancel, lambda body: 100)
            meter.reserve({"model": request.model_route, "messages": meter.opening,
                           "max_tokens": 50})
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        conduct(ctx, recorded.QUESTION, runner=Lost(), max_turns=10)
    later = Script(ctx, [recorded.script(files)[0], APPROVE], tmp_path)
    assert later.resume(ctx).awaits_approval
    after = later.requests[0]
    assert after.limits.model_calls == 9
    assert after.limits.session_tokens == ctx.config.session.max_episode_tokens - 150
    assert after.limits.uncached_tokens == ctx.config.session.max_uncached_tokens - 150
    assert after.billed_tokens == ctx.config.session.max_episode_billed - 150
    assert after.limits.study_tokens == ctx.config.session.max_tokens - 150
