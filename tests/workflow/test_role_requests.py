"""Inspect each assignment before the native conversation makes a model call."""

import hashlib
import json
from dataclasses import replace

import pytest
from tests.conftest import sign
from tests.workflow import test_conductor as recorded

from myrmidon.core.tool import REGISTRY
from myrmidon.core.workspace import Workspace
from myrmidon.execution.simulated import SimulatedBackend
from myrmidon.server.agent.loop import AgentLoop, NativeRunner, StopReason
from myrmidon.server.agent.workflow import WorkflowRunner

recorded_study = recorded.study


def test_workflow_requests_match_the_recorded_assignments(recorded_study, monkeypatch, tmp_path):
    ctx, files, _ = recorded_study
    root = ctx.workspace.root
    expected = json.loads(recorded.GOLDEN.read_text())["assignments"]
    script = iter(recorded.script(files))
    requests = []

    def no_model(**kwargs):
        pytest.fail("the request must be available before inference")

    run = NativeRunner.run

    def capture(self, request, cancel):
        row = expected[len(requests)]
        requests.append(request)
        assert not cancel.is_set()
        assert request.study == root and request.unattended and request.assignment_id
        assert request.limits.study_tokens == ctx.config.session.max_tokens
        assert request.limits.session_tokens == ctx.config.session.max_episode_tokens
        assert request.limits.model_calls == {"lead": 40, "critic": 6}[row["role"]]
        assert request.model_route == {"lead": "fake", "critic": "critic"}[row["role"]]
        assert request.checkpoint == (
            "pre_spend" if row["phase"] in ("setup", "pre_spend") else "post_analysis")
        assert (request.role, request.phase, request.round) == (
            row["role"], row["phase"], row["round"])
        assert recorded.SECRET not in request.instructions + request.task + request.handoff
        assert recorded.opening_digest(request.instructions, request.task, root) == (
            row["opening_sha256"])
        assert [a.sha256 for a in request.attachments] == row["attachments"]
        assert all(hashlib.sha256(a.content).hexdigest() == a.sha256 for a in request.attachments)
        tools = sorted(s["function"]["name"] for s in request.tools)
        assert tools == row["tools"]
        assert sorted(s["function"]["name"] for s in request.first_tools) == row["first_tools"]
        result = run(self, request, cancel)
        assert (result.outcome, result.final_text) == (row["outcome"], row["final_text"])
        assert result.usage["model_calls"] == 0
        return result

    def finish(self, episode, *args):
        # Apply the recorded edits so the next opening sees the same evidence.
        assert requests and episode.task == requests[-1].task
        calls, answer = next(script)
        tools = {s["function"]["name"] for s in requests[-1].tools}
        for name, arguments in calls:
            if name in tools:
                assert REGISTRY.call(name, self.ctx, arguments).ok == (name not in recorded.DENIED)
        episode.stop_reason, episode.final_answer = StopReason.COMPLETED, answer

    monkeypatch.setattr(AgentLoop, "_work", finish)
    monkeypatch.setattr(NativeRunner, "run", capture)
    for resume in (False, True):
        fresh = replace(ctx, workspace=Workspace.open(root), backend=SimulatedBackend(),
                        person=None)
        if resume:
            sign(fresh)
        runner = WorkflowRunner("fake", fresh, transcript_dir=tmp_path, critic_model="critic",
                                lead_completion_fn=no_model, critic_completion_fn=no_model)
        result = runner.run(recorded.QUESTION, resume=resume)
        assert result.status == ("completed" if resume else "needs_researcher")
    assert len({r.assignment_id for r in requests}) == len(requests) == len(expected)
    assert requests[4].handoff and requests[4].task.startswith(requests[4].handoff)


@pytest.mark.parametrize("bound,cap", [
    ("model_calls", 6), ("deadline", 1.0), ("output_tokens", 49),
    ("uncached_tokens", 109), ("session_tokens", 149), ("study_tokens", 150),
])
def test_reconcile_limits(ws_ctx, bound, cap):
    from myrmidon.orchestration.conductor import assignment, reconcile
    from myrmidon.orchestration.roles import RoleResult

    request = assignment(ws_ctx, "critic", "pre_spend", "", "",
                         study_tokens=1000, session_tokens=500, model_calls=10)
    request = replace(request, limits=replace(request.limits, **{bound: cap}))
    usage = dict(prompt_tokens=100, completion_tokens=50, cached_tokens=40,
                 n_turns=1, model_calls=7)
    reply = RoleResult("completed", "", "Done.", usage, request.assignment_id)
    result = reconcile(request, reply)
    assert (result.outcome, result.reason) == ("limit", bound)
