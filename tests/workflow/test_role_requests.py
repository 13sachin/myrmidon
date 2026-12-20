"""Inspect each assignment before the native conversation makes a model call."""

import hashlib
import json
import re
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from threading import Event

import pytest
from tests.conftest import sign
from tests.workflow import test_conductor as recorded

from myrmidon.core.tool import REGISTRY
from myrmidon.core.workspace import Workspace
from myrmidon.execution.simulated import SimulatedBackend
from myrmidon.server.agent.loop import AgentLoop, NativeRunner, StopReason
from myrmidon.server.agent.workflow import WorkflowRunner

recorded_study = recorded.study


@pytest.mark.parametrize("role,phase,round_", [
    pytest.param(row["role"], row["phase"], row["round"],
                 id=f'{row["role"]}-{row["phase"]}-{row["round"]}')
    for row in json.loads(recorded.GOLDEN.read_text())["assignments"]
])
def test_assignment_catalogue_omits_unconditionally_refused_tools(ws_ctx, role, phase, round_):
    from myrmidon.orchestration.conductor import assignment
    from myrmidon.server.tool_session import _unconditional_refusals, tool_session

    work = assignment(ws_ctx, role, phase, "", "", round=round_,
                      study_tokens=1000, session_tokens=500, model_calls=3)
    with tool_session(ws_ctx, work, Event()) as request:
        names = {s["function"]["name"] for s in request.tools}
        assert not names & _unconditional_refusals(work)


def _measure_catalogue(ctx, request, cancel, tmp_path):
    """Run with -s to see tool declarations per call and one lookup reply."""
    from myrmidon.server.tool_session import tool_session
    from myrmidon.tools.profiles import tool_schemas

    def size(value):
        # Same JSON character count as the native tools event.
        chars = len(json.dumps(value))
        return f"{chars} chars (~{round(chars / 4)} tokens)"

    role, phase = request.role, request.phase
    names = [s["function"]["name"] for s in request.tools]
    assert names == sorted(names)
    profile = ctx.config.tool_profile if role == "lead" else role
    full = [s for s in tool_schemas(REGISTRY, ctx.engines, profile, blinded=ctx.blinded)
            if s["function"]["name"] in names]

    def first_sentences(tools):
        short = deepcopy(tools)
        for entry in short:
            fn = entry["function"]
            fn["description"] = re.split(
                r"(?<!e\.g\.)(?<!i\.e\.)(?<=[.!?])\s+", fn["description"], maxsplit=1)[0]
        return short

    # Reproduce the earlier catalogue for these recorded (non-watch) assignments only.
    previous = first_sentences(full)
    for entry in previous:
        fn = entry["function"]
        if fn["name"] == "catalog_lookup":
            kind = fn["parameters"]["properties"]["kind"]
            kind["enum"].append("schema")
            kind["description"] += (
                ". For a tool's full description and parameters, use kind=schema "
                "and query=the exact tool name.")
        elif fn["name"] not in {"skill_lookup", "file_read"}:
            fn["parameters"] = {"type": "object", "additionalProperties": True}
    assert len(json.dumps(request.tools)) < len(json.dumps(full))

    target = "protocol_write" if role == "lead" else "stage_inspect"
    lookup = ("catalog_lookup", {"kind": "schema", "query": target})
    runner = recorded.ScriptedRunner([([lookup], "Read.")], tmp_path, request.study)
    with tool_session(ctx, replace(request, tools=(), channel=None), cancel) as scripted:
        assert scripted.tools == request.tools
        result = runner.run(scripted, cancel)
    detail, = json.loads(Path(result.transcript_ref).read_text())["observations"]
    assert detail["tool_schema"] == next(s["function"] for s in full
                                         if s["function"]["name"] == target)
    print(f"\n{role} {phase} round {request.round}: {', '.join(names)}")
    if request.first_tools != request.tools:
        print(f"Opening skill_lookup unchanged: {size(request.first_tools)}")
    print(f"Original (full) {size(full)}, new {size(request.tools)}, previous {size(previous)}, "
          f"new with first sentences {size(first_sentences(request.tools))}. "
          f"Lookup {target}: {size(detail)}")
    original = {s["function"]["name"]: s["function"]["parameters"] for s in full}
    for entry in request.tools:
        fn = entry["function"]
        fields = original[fn["name"]]["properties"]
        deferred = [key for key, field in fn["parameters"]["properties"].items()
                    if field.get("description") != fields[key].get("description")]
        if deferred:
            print(f'  {fn["name"]}: {", ".join(deferred)}')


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
        _measure_catalogue(ctx, request, cancel, tmp_path)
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
