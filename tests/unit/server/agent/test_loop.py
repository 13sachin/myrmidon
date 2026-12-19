"""Agent loop mechanics with a scripted fake model — no network, no LLM."""

import json

import pytest

from myrmidon.server.agent.loop import AgentLoop, StopReason
from myrmidon.server.agent.workflow import _tokens_once


class FakeFunction:
    def __init__(self, name, arguments):
        self.name = name
        self.arguments = arguments


class FakeToolCall:
    def __init__(self, name, args, call_id="call_1"):
        self.id = call_id
        self.function = FakeFunction(name, json.dumps(args))


class FakeMessage:
    def __init__(self, content=None, tool_calls=None):
        self.content = content
        self.tool_calls = tool_calls

    def model_dump(self, **kw):
        out = {"role": "assistant", "content": self.content}
        if self.tool_calls:
            out["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    },
                }
                for tc in self.tool_calls
            ]
        return out


class FakeUsage:
    prompt_tokens = 100
    completion_tokens = 50
    cached_tokens = 40


class FakeChoice:
    def __init__(self, message):
        self.message = message


class FakeResponse:
    def __init__(self, message):
        self.choices = [FakeChoice(message)]
        self.usage = FakeUsage()


def scripted(*messages):
    """A completion_fn yielding the given messages in order."""
    queue = list(messages)

    def fn(model, messages, tools, **kw):
        return FakeResponse(queue.pop(0))

    return fn


def test_the_first_reply_without_tool_calls_is_the_answer(ctx, tmp_path):
    """The model's answer stands as it gave it: the harness records what the tools
    returned and never sends a reply back over the numbers it states."""
    answer = "The RMSD converged to 0.4527 nm."
    fn = scripted(FakeMessage(tool_calls=[FakeToolCall("doctor", {})]),
                  FakeMessage(content=answer),
                  FakeMessage(content="never asked for"))
    loop = AgentLoop("fake", ctx, transcript_dir=tmp_path / "eps", completion_fn=fn)
    episode = loop.run("Report results.")
    assert episode.stop_reason is StopReason.COMPLETED and episode.n_tool_calls == 1
    assert episode.final_answer == answer and episode.n_turns == 2
    assert [e["kind"] for e in _events(episode)][-3:] == ["turn", "assistant", "episode_end"]


def test_a_call_to_a_tool_the_profile_does_not_show_is_answered_as_unknown(ctx, tmp_path):
    fn = scripted(FakeMessage(tool_calls=[FakeToolCall("session_summary", {})]),
                  FakeMessage(content="done"))
    loop = AgentLoop("fake", ctx, transcript_dir=tmp_path / "eps", completion_fn=fn)
    episode = loop.run("What went through the harness?")
    calls = [e for e in _events(episode) if e["kind"] == "tool_call"]
    assert [c.get("error") for c in calls] == ["unknown-tool"]


@pytest.mark.parametrize("phase", ["setup", "running", "analysis", "report"])
def test_every_permitted_tool_reaches_the_registry_after_loading(ctx, tmp_path, phase):
    """Empty arguments exercise real dispatch and validation without a study or a job."""
    from myrmidon.engines.discovery import EngineInfo
    from myrmidon.server.agent.transcript import model_calls
    from myrmidon.tools.profiles import shown

    ctx.engines["viz"] = EngineInfo(name="viz", available=True)
    names = sorted(shown("lead_" + phase))
    load = FakeMessage(tool_calls=[FakeToolCall("load_tools", {"names": names})])
    batch = FakeMessage(tool_calls=[FakeToolCall(name, {}, name) for name in names])
    loop = AgentLoop("fake", ctx, transcript_dir=tmp_path,
                     completion_fn=scripted(load, batch, FakeMessage(content="Done.")))
    loop.phase = phase
    episode = loop.run("Read the study.")
    events = loop.transcript.events()
    offered = {s["function"]["name"]: s["function"]
               for s in model_calls(events)[1]["tools"]}
    assert offered.keys() == set(names) | {"load_tools"}
    for name in names:
        spec = loop.registry.get(name)
        assert offered[name] == {"name": name, "description": spec.description,
                                 "parameters": spec.params_model.model_json_schema()}
    results = [e for e in events if e["kind"] == "tool_result"]
    assert [e["tool"] for e in results] == names
    assert all(e["failure"] != "raised" for e in results)
    assert episode.n_tool_calls == len(names)


@pytest.mark.parametrize("names", [["file_write", "stage_run"], [], "file_write", [None]])
def test_loading_and_unloaded_calls_do_not_reach_the_study(ws_ctx, tmp_path, monkeypatch, names):
    """A refused batch loads nothing. Even a valid write in the same reply as a load
    has no schema yet. Only a later reply may use it."""
    from myrmidon.server.agent.transcript import model_calls

    ws = ws_ctx.workspace
    write = {"path": "workspace/note", "content": "text"}
    load = FakeToolCall("load_tools", {"names": ["file_write", "stage_prepare"]}, "load")
    fn = scripted(
        FakeMessage(tool_calls=[FakeToolCall("load_tools", {"names": names}, "bad")]),
        FakeMessage(tool_calls=[load, FakeToolCall("file_write", write, "early")]),
        FakeMessage(content="Done."),
        FakeMessage(content="Next."))
    loop = AgentLoop("fake", ws_ctx, transcript_dir=tmp_path / "eps", completion_fn=fn)
    loop.phase = "setup"

    def files():
        return {p.relative_to(ws.root): p.read_bytes() if p.is_file() else None
                for p in ws.root.rglob("*")}

    before = files()
    monkeypatch.setattr(ws_ctx.backend, "submit", lambda *a: pytest.fail("unexpected booking"))
    episode = loop.run("Read the available tools.")
    loop.ask("A new question.")
    calls = model_calls(loop.transcript.events())
    offered = [{s["function"]["name"] for s in c["tools"]} for c in calls]
    results = {m["tool_call_id"]: json.loads(m["content"]) for m in loop.messages
               if m["role"] == "tool"}
    assert [results[k]["ok"] for k in ("bad", "load", "early")] == [False, True, False]
    assert results["early"]["load"] == {
        "name": "load_tools", "arguments": {"names": ["file_write"]}}
    assert [names & {"file_write", "stage_prepare", "stage_run"} for names in offered] == [
        set(), set(), {"file_write", "stage_prepare"}, set()]
    assert files() == before and episode.n_tool_calls == 0


def test_resume_rebuilds_the_index_with_current_permissions(ws_ctx, tmp_path):
    from myrmidon.server.agent.transcript import model_calls

    load = FakeMessage(tool_calls=[
        FakeToolCall("load_tools", {"names": ["file_write", "stage_prepare"]})])
    loop = AgentLoop("fake", ws_ctx, transcript_dir=tmp_path,
                     completion_fn=scripted(load, FakeMessage(content="Done.")))
    loop.phase = "setup"
    loop.run("Prepare.")
    resumed = AgentLoop("fake", ws_ctx, transcript_dir=tmp_path,
                        completion_fn=scripted(load, FakeMessage(content="Done.")))
    resumed.phase = "analysis"
    resumed.start(transcript=loop.transcript, messages=loop.messages)
    resumed.ask("Analyse.")
    offers = [{s["function"]["name"] for s in c["tools"]}
              for c in model_calls(loop.transcript.events())]
    assert [names & {"file_write", "stage_prepare"} for names in offers] == [
        set(), {"file_write", "stage_prepare"}, set(), set()]
    assert not json.loads(resumed.messages[-2]["content"])["ok"]


@pytest.mark.parametrize("incident", ["stopped", "replaced-live", "replaced-stopped",
                                      "uncollected", "deadline-during-inference",
                                      "changed-input-after-collection", "watch-stopped",
                                      "watch-input-race", "watch-without-retry",
                                      "watch-without-model-fix", "watch-without-budget",
                                      "watch-turn-limit",
                                      "reservation-revoked", "manual-stop", "dependency-stop"])
def test_operator_dispatch_is_limited_to_its_assigned_recovery(
        ws_ctx, tmp_path, monkeypatch, incident):
    from tests.conftest import (
        GROMACS_FIXTURES,
        NVT_STAGE,
        approved_study,
        compiles,
        planted_complex,
        prepare_and_run,
        wait_for,
    )

    from myrmidon.core.mandate import holding
    from myrmidon.core.observation import JobState
    from myrmidon.core.tool import REGISTRY
    from myrmidon.core.workspace import PROTOCOL_FILE
    from myrmidon.execution.jobs import (
        JobRequest,
        Spend,
        StageRunRequest,
        cancel_job,
        request_cancel,
        submit_stage,
    )
    from myrmidon.execution.jobstore import open_jobstore
    from myrmidon.execution.simulated import Failed
    from myrmidon.orchestration import continuation, pipeline
    from myrmidon.server.agent.session import build_loop

    ws = ws_ctx.workspace
    watch_stop = incident.startswith("watch-")
    published = incident in {"watch-stopped", "watch-turn-limit"}
    files = planted_complex(ws_ctx)
    compiles(ws_ctx.process, GROMACS_FIXTURES / "grompp_pp_complex_none.top")
    approved_study(ws_ctx, files["structure"], files["topology"], [NVT_STAGE],
                   watch={"cancel_no_step_share": 0.25} if watch_stop else None,
                   reruns=int(incident != "watch-without-retry"),
                   model_fixes=int(incident != "watch-without-model-fix"))
    held = holding(ws)
    ws_ctx.backend.outcomes = lambda spec: Failed(GROMACS_FIXTURES / "mdrun_settle_crash.log")
    dispatches = []
    submit = ws_ctx.backend.submit

    def count_dispatch(spec):
        dispatches.append(spec)
        return submit(spec)

    monkeypatch.setattr(ws_ctx.backend, "submit", count_dispatch)
    _, original = prepare_and_run(ws_ctx, "nvt")
    store = open_jobstore(ws)
    if watch_stop:
        term = "cancel_no_step_share"
        event = {"event_id": "watch-stop", "digest": held.digest, "action": "cancel",
                 "terms": [term], "summary": "No step completed at the approved share.",
                 "evidence": {}, "incident": {"submission": original.provenance_id}}
        request_cancel(ws_ctx, original.job_id, request_key="watch-stop", actor="watch",
                       reason=event["summary"], approved_term=term,
                       watch_recheck=lambda record: {
                           "digest": held.digest,
                           "events": [{"event": event, "delivered_at": None}],
                       })
        assert wait_for(ws_ctx, original.job_id).state == JobState.CANCELLED
    elif incident == "manual-stop":
        cancel_job(ws_ctx, JobRequest(job_id=original.job_id))
        assert wait_for(ws_ctx, original.job_id).state == JobState.CANCELLED
    elif incident != "uncollected":
        if incident == "dependency-stop":
            store.observe(original.job_id, None, None, after=["upstream"])
            poll = ws_ctx.backend.poll

            def dependency_poll(*args, **kwargs):
                status = poll(*args, **kwargs)
                return status.model_copy(update={"detail": "DependencyNeverSatisfied"})

            monkeypatch.setattr(ws_ctx.backend, "poll", dependency_poll)
        assert wait_for(ws_ctx, original.job_id).state == JobState.FAILED
    if incident in {"manual-stop", "dependency-stop"}:
        assert pipeline.advance(ws_ctx, wait_seconds=0).status == "needs_researcher"

    protocol = ws.root / PROTOCOL_FILE
    approved_protocol = protocol.read_bytes()

    def state():
        return list(ws.ledger.events()), store.list(), len(dispatches)

    def lead_tools():
        offered = []

        def finish(model, messages, tools, **kwargs):
            if not offered:
                offered.extend(tools)
                return FakeResponse(FakeMessage(tool_calls=[FakeToolCall("load_tools", {
                    "names": ["protocol_write", "file_write", "job_cancel", "stage_run"]})]))
            offered[:] = tools
            return FakeResponse(FakeMessage(content="Done."))

        lead = build_loop(ws_ctx, "fake", opening=None, completion_fn=finish,
                          transcript_dir=tmp_path / "lead")
        lead.run("Review the study.")
        return offered

    if incident == "watch-without-budget":
        monkeypatch.setattr(pipeline, "approval_spend",
                            lambda *args: Spend(used=held.ceiling_core_h))
    reservation = pipeline.reserve_operator(
        ws_ctx, pipeline.Advance("needs_operator", "nvt"), held.digest)
    assert bool(reservation) is (incident not in {
        "uncollected", "manual-stop", "dependency-stop", "watch-without-model-fix",
        "watch-without-retry", "watch-without-budget",
    })
    assert not pipeline.reserve_operator(
        ws_ctx, pipeline.Advance("needs_operator", "nvt"), held.digest)
    if published or incident == "watch-input-race":
        # A restart before the first model call resumes the reserved wake at turn zero.
        work = pipeline.advance(ws_ctx, wait_seconds=0)
        assert (work.status, work.submission) == ("needs_operator", original.provenance_id)
        resumed = pipeline.reserve_operator(ws_ctx, work, held.digest)
        assert resumed["collection"] == reservation["collection"]
        assert resumed["recovery"] == reservation["recovery"]
        assert resumed["recovery"]["operator_turns_used"] == 0
        assert not resumed["recovery"]["prepared"]
    direct = REGISTRY.call("stage_prepare", ws_ctx, {"stage": "nvt", "recovery": True})
    assert not direct.ok and direct.error.code == "RECOVERY_PREPARATION_DENIED"

    lead_before = lead_tools()
    lead_names = {schema["function"]["name"] for schema in lead_before}
    assert {"protocol_write", "file_write", "job_cancel", "stage_run"} <= lead_names
    before = state()
    forbidden = [
        ("protocol_write", {"system_description": "forged revision"}),
        ("file_write", {"path": "forged.txt", "content": "forged"}),
        ("job_cancel", {"job_id": original.job_id}),
        ("stage_run", {"stage": "nvt", "through": "nvt"}),
        ("stage_run", {"stage": "nvt", "wait_seconds": 1}),
        ("stage_run", {"stage": "another"}),
        ("stage_run", {"stage": "nvt", "inputs": {"tpr": "replacement.tpr"}}),
        ("stage_run", {"stage": "nvt", "continue_run": True}),
        ("stage_run", {"stage": "nvt", "extend_ps": 1.0}),
        ("stage_run", {"stage": "nvt", "steps": 5000}),
        ("stage_run", {"stage": "nvt", "cores": 2}),
        ("stage_prepare", {"stage": "another", "recovery": True}),
        ("stage_prepare", {"stage": "nvt"}),
        ("stage_prepare", {"stage": "nvt", "recovery": False}),
        ("stage_prepare", {"stage": "nvt", "recovery": True, "overrides": {"dt": 0.02}}),
        ("stage_prepare", {"stage": "nvt", "recovery": True, "structure": "replacement.gro"}),
    ]
    denied_ids = [f"forged-{i}" for i in range(len(forbidden))]
    receipt = store.get(original.job_id).meta["input_hashes"]
    original_bytes = {path: ws.resolve(path).read_bytes() for path in receipt}
    turns = 0
    before_recovery = None
    assignments = []
    call = REGISTRY.call

    def capture(name, ctx, args):
        if name == "stage_prepare" and ctx.recovery:
            assignments.append(ctx.recovery)
            assert not ctx.recovery.check()
            if incident == "watch-input-race":
                ws.resolve(next(iter(receipt))).write_bytes(b"changed before preparation")
        return call(name, ctx, args)

    monkeypatch.setattr(REGISTRY, "call", capture)

    def operator_model(model, messages, tools, **kwargs):
        nonlocal before_recovery, turns
        offered = {schema["function"]["name"]: schema["function"] for schema in tools}
        assert {"stage_run", "stage_prepare", "decision_record",
                "stage_inspect", "file_read"} <= offered.keys()
        prepare = offered["stage_prepare"]["parameters"]
        assert set(prepare["properties"]) == set(prepare["required"]) == {"stage", "recovery"}
        assert prepare["properties"]["recovery"]["const"] is True
        assert prepare["additionalProperties"] is False
        assert {"protocol_write", "file_write", "job_cancel"}.isdisjoint(offered)
        args = offered["stage_run"]["parameters"]["properties"]
        assert args.keys() == {"stage", "walltime_min"}
        turns += 1
        if turns == 1:
            return FakeResponse(FakeMessage(tool_calls=[
                FakeToolCall(tool, args, call_id=call_id)
                for (tool, args), call_id in zip(forbidden, denied_ids, strict=True)]))
        if turns == 2:
            assert state() == before
            assert protocol.read_bytes() == approved_protocol
            if incident.startswith("replaced"):
                newer = submit_stage(ws_ctx, StageRunRequest(stage="nvt", walltime_min=15))
                assert newer.ok and newer.job_id != original.job_id
                if incident == "replaced-stopped":
                    assert wait_for(ws_ctx, newer.job_id).state == JobState.FAILED
            if incident == "deadline-during-inference":
                monkeypatch.setattr(continuation, "_past_deadline", lambda ws, held: True)
            if incident == "reservation-revoked":
                saved = continuation.State(ws.state_dir / continuation.RECOVERY_FILE, held.digest)
                saved.operator_reservations.clear()
                saved.save()
            if incident == "changed-input-after-collection":
                receipt = store.get(original.job_id).meta["input_hashes"]
                ws.resolve(next(iter(receipt))).write_bytes(b"changed after collection")
            before_recovery = state()
            prepare = FakeToolCall("stage_prepare", {"stage": "nvt", "recovery": True}, "prepare")
            if published:
                return FakeResponse(FakeMessage(tool_calls=[prepare]))
            args = {"stage": "nvt"} if watch_stop else {"stage": "nvt", "walltime_min": 7}
            return FakeResponse(FakeMessage(tool_calls=[
                prepare, FakeToolCall("stage_run", args, "recovery")]))
        if published:
            raise KeyboardInterrupt
        return FakeResponse(FakeMessage(content="Recovery request processed."))

    operator = build_loop(ws_ctx, "fake", tool_profile="operator", assigned_stage="nvt",
                          assigned_submission=original.provenance_id, mandate_digest=held.digest,
                          opening=None, completion_fn=operator_model,
                          transcript_dir=tmp_path / "operator")
    operator.start(messages=[{"role": "system", "content": "Recovery resumed."}])
    episode = operator.ask("Recover the assigned stage.")

    results = {m["tool_call_id"]: json.loads(m["content"])
               for m in operator.messages if m["role"] == "tool"}
    assert all(results[call_id]["ok"] is False for call_id in denied_ids)
    assert protocol.read_bytes() == approved_protocol
    assert not (ws.root / "forged.txt").exists()
    assert results["prepare"]["ok"] is published
    assert operator.ctx.recovery is ws_ctx.recovery is None
    assert operator.max_turns == 20
    if published or incident == "watch-input-race":
        (assignment,) = assignments
        assert (assignment.stage, assignment.submission, assignment.mandate_digest) == (
            "nvt", original.provenance_id, held.digest)
        assert assignment.check()
        assert not any(e["kind"] == "operator_action" for e in operator.transcript.events())
        assert len(store.list()) == len(dispatches) == 1
        if incident == "watch-input-race":
            assert results["prepare"]["error"]["code"] == "RECOVERY_PREPARATION_DENIED"
            assert not results["recovery"]["ok"]
            assert pipeline.advance(ws_ctx, wait_seconds=0).status == "needs_researcher"
            assert not pipeline.reserve_operator(ws_ctx, work, held.digest)
        else:
            assert episode.stop_reason == StopReason.INTERRUPTED
            work = pipeline.advance(ws_ctx, wait_seconds=0)
            assert (work.status, work.submission) == ("needs_operator", original.provenance_id)
            resumed = pipeline.reserve_operator(ws_ctx, work, held.digest)
            assert resumed["recovery"]["prepared"]
            assert resumed["recovery"]["operator_wakes_remaining"] == 0
            assert resumed["recovery"]["operator_turns_used"] == 3

            if incident == "watch-turn-limit":
                saved = continuation.State(ws.state_dir / continuation.RECOVERY_FILE, held.digest)
                saved.operator_reservations[original.provenance_id]["turns"] = (
                    continuation.OPERATOR_TURN_LIMIT)
                saved.save()
                assert not pipeline.reserve_operator(ws_ctx, work, held.digest)
                assert pipeline.advance(ws_ctx, wait_seconds=0).status == "needs_researcher"

            def resume_model(**kwargs):
                assert incident != "watch-turn-limit"
                if any(m["role"] == "tool" for m in kwargs["messages"]):
                    return FakeResponse(FakeMessage(content="Recovery request processed."))
                return FakeResponse(FakeMessage(tool_calls=[
                    FakeToolCall("stage_run", {"stage": "nvt", "walltime_min": 7}, "walltime"),
                    FakeToolCall("stage_run", {"stage": "nvt"}, "replacement"),
                    FakeToolCall("stage_run", {"stage": "nvt"}, "duplicate"),
                ]))

            next_operator = build_loop(
                ws_ctx, "fake", tool_profile="operator", assigned_stage="nvt",
                assigned_submission=original.provenance_id, mandate_digest=held.digest,
                completion_fn=resume_model,
                transcript_dir=tmp_path / "operator")
            next_operator.start()
            resumed_episode = next_operator.ask("Submit the verified revision.")
            if incident == "watch-turn-limit":
                assert resumed_episode.stop_reason == StopReason.MAX_TURNS
                assert resumed_episode.n_turns == 0
                assert len(store.list()) == len(dispatches) == 1
                return
            replies = {m["tool_call_id"]: json.loads(m["content"])
                       for m in next_operator.messages if m["role"] == "tool"}
            assert not replies["walltime"]["ok"] and not replies["duplicate"]["ok"]
            assert replies["replacement"]["ok"], replies["replacement"].get("error")
            assert resumed_episode.n_turns == 1
            job_id = replies["replacement"]["data"]["job_id"]
            assert store.get(job_id).meta["recovery_parent"] == original.provenance_id
            assert len(store.list()) == len(dispatches) == 2
            assert {path: ws.resolve(path).read_bytes() for path in receipt} == original_bytes
            assert not pipeline.reserve_operator(ws_ctx, work, held.digest)
            saved = continuation.State(ws.state_dir / continuation.RECOVERY_FILE, held.digest)
            assert saved.fixes == 1
            saved.reconcile_bookings(ws)
            saved.reconcile_bookings(ws)
            assert saved.reruns == {original.provenance_id: 1}
    elif incident == "stopped":
        assert turns == 2
        assert results["recovery"]["ok"] is True
        job_id = results["recovery"]["data"]["job_id"]
        later = list(ws.ledger.events())[len(before_recovery[0]):]
        (recovery,) = [event for event in later if event.tool == "stage_run"]
        assert recovery.kind == "call"
        assert recovery.params["stage"] == "nvt"
        assert recovery.params["walltime_min"] == 7
        assert not recovery.params.get("continue_run", False)
        assert store.get(job_id).label == "stage:nvt"
        assert len(store.list()) == len(dispatches) == 2
    else:
        assert results["recovery"]["ok"] is False
        assert state() == before_recovery
    assert lead_tools() == lead_before


LOOKS = FakeMessage(tool_calls=[FakeToolCall("doctor", {})])
SAYS = FakeMessage(content="One engine is available; the rest is unchecked.")
# (the turns, the tokens counted once and the billed tokens the episode allows; the reply
# to a turn that offers tools; the reply to one that offers none; how the episode ends; its
# answer; what each call is told is left, the last of them the one that offers no tool).
# The last call allowed, by the turns, by the tokens counted once (the fake model's first
# call adds 150, each later one its answer's 50) or by the billed tokens (150 a call: the
# last call is the one after which no second of that size fits), offers no tool, so a model
# that would call tools to the limit answers on it; a call made there anyway runs nothing.
# A call within a few of the last states once the calls and tokens left. A call that adds
# more than the tokens allow is followed by that last call
LEFT = {"calls": 2, "tokens": 9_850}
BILLED = {**LEFT, "billed": 350}
LIMITS = [
    (3, 10_000, None, LOOKS, SAYS, StopReason.MAX_TURNS, SAYS.content, [None, LEFT, None]),
    (3, 10_000, None, LOOKS, LOOKS, StopReason.MAX_TURNS, None, [None, LEFT, None]),
    (40, 250, None, LOOKS, SAYS, StopReason.TOKEN_BUDGET, SAYS.content, [None, None, None]),
    (40, 250, None, LOOKS, LOOKS, StopReason.TOKEN_BUDGET, None, [None, None, None]),
    (40, 100, None, LOOKS, SAYS, StopReason.TOKEN_BUDGET, SAYS.content, [None, None]),
    (40, 100, None, LOOKS, LOOKS, StopReason.TOKEN_BUDGET, None, [None, None]),
    (40, 10_000, 500, LOOKS, SAYS, StopReason.TOKEN_BUDGET, SAYS.content,
     [None, BILLED, None]),
    (40, 10_000, 500, LOOKS, LOOKS, StopReason.TOKEN_BUDGET, None, [None, BILLED, None]),
    (40, 10_000, 100, LOOKS, SAYS, StopReason.TOKEN_BUDGET, SAYS.content, [None, None]),
]


@pytest.mark.parametrize("turns,tokens,billed,working,closing,stop,answer,stated", LIMITS)
def test_the_last_turn_an_episode_allows_offers_no_tool_and_is_the_models_answer(
        ctx, tmp_path, turns, tokens, billed, working, closing, stop, answer, stated):
    from myrmidon.server.agent.transcript import model_calls

    offered = []

    def fn(model, messages, tools, **kw):
        offered.append(len(tools))
        return FakeResponse(working if tools else closing)

    loop = AgentLoop("fake", ctx, transcript_dir=tmp_path / "eps", completion_fn=fn,
                     max_turns=turns, token_budget=tokens, billed_budget=billed)
    episode = loop.run("Which engines are there?")
    worked = len(stated) - 1
    assert (episode.stop_reason, episode.final_answer, episode.n_tool_calls,
            [bool(n) for n in offered]) == (stop, answer, worked, [True] * worked + [False])
    last = model_calls(_events(episode))[-1]
    assert (last["tools"], last["messages"]) == ([], loop.messages[:len(last["messages"])])
    recorded = [e for e in _events(episode) if e["kind"] == "turn"]
    assert [e.get("closing", False) for e in recorded] == [False] * worked + [True]
    assert [e.get("allowance_stated") for e in recorded] == stated


# (what the study may still spend; what the episode's calls may be billed; the reasoning
# tokens among each completion's 500; how the episode ends, after how many calls, its
# tokens counted once and its prompts summed). Ten calls at a prompt of 50,000 tokens that
# grows 1,000 a call are the first prompt and each call's growth counted once, within the
# episode's allowance, and every prompt against the spend its caller allows and against
# what the episode may be billed: 220,000 billed tokens end it on its fourth call, the last
# after which no second call fits, and 1,500,000 leave the turns to end it. Reasoning is
# not sent back, so a prompt grows from the completion before it less its reasoning: 300
# more of each later prompt are new
COUNTS = [
    (None, None, 0, StopReason.MAX_TURNS, 10, 59_500, 545_000),
    (None, None, 300, StopReason.MAX_TURNS, 10, 62_200, 545_000),
    (20_000, None, 0, StopReason.TOKEN_CEILING, 1, 50_500, 50_000),
    (None, 220_000, 0, StopReason.TOKEN_BUDGET, 4, 53_500, 206_000),
    (None, 1_500_000, 0, StopReason.MAX_TURNS, 10, 59_500, 545_000),
]


@pytest.mark.parametrize("spend,billed,reasoning,stop,calls,once,summed", COUNTS)
def test_an_episode_allowance_counts_each_token_once_and_the_study_ceiling_every_token(
        ctx, tmp_path, spend, billed, reasoning, stop, calls, once, summed):
    asked = []

    def fn(model, messages, tools, **kw):
        response = FakeResponse(LOOKS if tools else SAYS)
        response.usage = FakeUsage()
        response.usage.prompt_tokens = 50_000 + 1_000 * len(asked)
        response.usage.completion_tokens = 500
        response.usage.reasoning_tokens = reasoning
        response.usage.cached_tokens = 30_000
        asked.append(len(tools))
        return response

    loop = AgentLoop("fake", ctx, transcript_dir=tmp_path / "eps", completion_fn=fn,
                     max_turns=10, token_budget=70_000, spend_limit=spend,
                     billed_budget=billed)
    episode = loop.run("Which engines are there?")
    assert (episode.stop_reason, episode.n_turns, episode.new_tokens,
            episode.prompt_tokens) == (stop, calls, once, summed)
    assert episode.cached_tokens == 30_000 * calls
    assert (episode.final_answer == SAYS.content) is (stop is not StopReason.TOKEN_CEILING)
    # a later episode of the same work reads the once-counted tokens from the transcript
    assert _tokens_once(loop.transcript) == once


def _events(episode):
    from pathlib import Path

    from myrmidon.server.agent.transcript import Transcript

    return Transcript(
        Path(episode.transcript_path).parent, episode_id=episode.episode_id
    ).events()


class HTTPError(Exception):
    """An endpoint's refusal as a provider raises it: its HTTP status and the body sent."""

    def __init__(self, status_code, body=None):
        super().__init__(f"HTTP {status_code}")
        self.status_code, self.body = status_code, body


# (what the endpoint raises before it answers; how the question ends; requests made; the
# status the episode keeps). A timeout, a rate limit or a server error is asked again; a
# refusal the request earned is not; the retries are bounded
RETRIES = [
    ([TimeoutError("no reply from the model within 180.0 s")], StopReason.COMPLETED, 2, None),
    ([HTTPError(503), ConnectionError("reset")], StopReason.COMPLETED, 3, None),
    ([HTTPError(400, {"error": "credit balance is too low"})], StopReason.MODEL_ERROR, 1, 400),
    ([TimeoutError("t")] * 3, StopReason.MODEL_ERROR, 3, None),
    ([HTTPError(429), HTTPError(502), HTTPError(504, "upstream timed out")], StopReason.MODEL_ERROR,
     3, 504),
]


@pytest.mark.parametrize("failures,stop,requests,status", RETRIES)
def test_a_transient_model_failure_is_retried_and_recorded(ctx, tmp_path, failures, stop,
                                                           requests, status, monkeypatch):
    """Each wait before a request is asked again is drawn from the upper half of its
    step; an episode the endpoint stops keeps the status it answered with, what it said,
    and how many times it was asked again."""
    from myrmidon.server.agent import loop as loops

    slept = []
    monkeypatch.setattr(loops, "MODEL_RETRY_WAITS_S", (10.0, 30.0))
    monkeypatch.setattr(loops.time, "sleep", slept.append)
    queue = [*failures, FakeMessage(content="One engine is available.")]
    made = []

    def fn(model, messages, tools, **kw):
        made.append(len(messages))
        item = queue.pop(0)
        if isinstance(item, BaseException):
            raise item
        return FakeResponse(item)

    loop = AgentLoop("fake", ctx, transcript_dir=tmp_path / "eps", completion_fn=fn)
    episode = loop.run("Which engines are there?")
    assert episode.stop_reason is stop and len(made) == requests
    calls = [e for e in _events(episode) if e["kind"] == "model_call"]
    assert ["error" in c for c in calls] == [True] * min(requests, len(failures)) \
        + [False] * (requests - len(failures))
    assert all(c["append"] == [] for c in calls[1:]), "a retry re-sends, it adds nothing"
    assert all(low <= s <= high for s, (low, high) in zip(slept, [(5, 10), (15, 30)],
                                                            strict=False))
    said = getattr(failures[-1], "body", None)
    assert (episode.error_status, episode.error_body, episode.model_retries, len(slept)) == (
        status, said if isinstance(said, str) or said is None else json.dumps(said),
        requests - 1, requests - 1)


BRIEFS = [
    # a result abbreviated into the study: its event and the file that holds it whole
    ({"ok": True, "summary": "Read run.log", "provenance_id": "ev-1",
      "detail": {"path": "observations/observation-1.json"}, "data": "x" * 900},
     {"ok": True, "summary": "Read run.log", "provenance_id": "ev-1"},
     "observations/observation-1.json"),
    # a refusal: the second line of its summary and the repair survive
    ({"ok": False, "summary": "stage nvt is not prepared\nprepare it first",
      "error": {"code": "STAGE_UNPREPARED", "message": "m", "hint": "stage_prepare nvt"}},
     {"ok": False, "summary": "stage nvt is not prepared\nprepare it first",
      "error": {"code": "STAGE_UNPREPARED", "hint": "stage_prepare nvt"}}, None),
    # a result an earlier version cut mid-JSON
    ('{"ok": true, "summary": "Wrote nvt.mdp", "data": "xx',
     {"ok": None, "summary": '{"ok": true, "summary": "Wrote nvt.mdp", "data": "xx'}, None),
    # a recorded result no file holds: the ledger event of its call
    ({"ok": True, "summary": "Recorded the choice", "provenance_id": "ev-2"},
     {"ok": True, "summary": "Recorded the choice", "provenance_id": "ev-2"}, "ev-2"),
]


@pytest.mark.parametrize("read", [True, False], ids=["a_read", "a_change"])
def test_a_brief_names_the_same_call_only_for_a_read_no_file_or_event_holds(read):
    """A result neither a file nor a ledger event holds is read again by the same call
    where its tool only reads; the brief of one that changes the study names no route."""
    from myrmidon.server.agent.loop import brief

    result = json.dumps({"ok": True, "summary": "Two studies"})
    plain, stated = (json.loads(brief(result, read=r))["stubbed"] for r in (False, read))
    assert (stated != plain) is read

# (the reply of the session a result answered; the call the history is sent at; whether the
# result is then in brief). The boundary moves once in six calls: the results of the
# session's first five replies are whole to its eleventh call and brief from its twelfth,
# those of the next six from its eighteenth
STEPS = [(1, 11, False), (1, 12, True), (5, 12, True), (6, 12, False), (6, 17, False),
         (6, 18, True), (11, 18, True), (12, 18, False)]


@pytest.mark.parametrize("made,call,stubbed_now", STEPS)
@pytest.mark.parametrize("result,kept,reference", BRIEFS)
def test_an_old_tool_result_is_sent_in_brief(made, call, stubbed_now, result, kept,
                                             reference):
    """The history keeps every result whole; what is sent replaces one from before the
    current step by its outcome, summary, error repair, ledger event and what reads it
    again: the file that holds it whole, or the ledger event of its call."""
    from myrmidon.server.agent.loop import brief, stubbed

    whole = result if isinstance(result, str) else json.dumps(result)
    messages = [{"role": "user", "content": "q"},
                {"role": "tool", "tool_call_id": "t1", "content": whole}]
    sent, n = stubbed(messages, {1: (made, brief(whole))}, call)
    assert (n == 1) is stubbed_now and messages[1]["content"] == whole
    if stubbed_now:
        shown = json.loads(sent[1]["content"])
        assert {k: shown[k] for k in kept} == kept
        assert (reference is not None and reference in shown["stubbed"]) == (
            reference is not None)
    assert sent[0] == messages[0] and sent[1]["tool_call_id"] == "t1"


def paging(path, pages, max_chars=100_000):
    """A completion_fn that reads ``path`` page by page from where each result's window says
    the next page starts, keeps each page as it was sent (``pages``), then answers."""
    def fn(model, messages, tools, **kw):
        last = messages[-1] if messages[-1].get("role") == "tool" else None
        view = json.loads(last["content"]) if last else {}
        window = view["data"]["read_window"] if last else {"next_offset": 0, "complete": False}
        if last:
            pages.append((view, view["summary"][len(view["summary"])
                                                 - window["returned_chars"]:]))
        if window["complete"]:
            return FakeResponse(FakeMessage(content="read"))
        return FakeResponse(FakeMessage(tool_calls=[FakeToolCall(
            "file_read", {"path": path, "max_chars": max_chars,
                          "offset": window["next_offset"]},
            call_id=f"read_{window['next_offset']}")]))
    return fn


def test_shortened_results_keep_a_working_evidence_reference(ws_ctx, tmp_path):
    """A result over the budget reaches the model as valid JSON within it, naming the study
    file that holds it whole; once old, and after a resume, its brief still names that file,
    its age counted on the session's own replies; and a session reading that file page by
    page is sent the result the model would have been shown."""
    from myrmidon.server.agent.loop import RESULT_BUDGET, brief
    from myrmidon.server.agent.transcript import Transcript

    held = ws_ctx.workspace.root / "workspace" / "frames"
    held.mkdir(parents=True)
    for i in range(900):
        (held / f"frame_{i:04d}.gro").write_text("")
    fn = scripted(FakeMessage(tool_calls=[FakeToolCall(
                      "file_read", {"path": "workspace/frames"})]),
                  FakeMessage(content="read"))
    loop = AgentLoop("fake", ws_ctx, transcript_dir=tmp_path / "eps", completion_fn=fn)
    episode = loop.run("List the frames.")
    delivered = loop.messages[-2]["content"]
    view = json.loads(delivered)
    assert len(delivered) <= RESULT_BUDGET.limit and view["provenance_id"]
    path = view["detail"]["path"]
    resumed = AgentLoop("fake", ws_ctx, transcript_dir=tmp_path / "eps", completion_fn=fn)
    resumed.start(transcript=Transcript(tmp_path / "eps", episode_id=episode.episode_id),
                  messages=loop.messages)
    # the resumed session ages the result from the reply of its history that it answered
    assert [made for made, _ in resumed._briefs.values()] == [1]
    for stub in (brief(delivered), *(b for _, b in resumed._briefs.values())):
        assert path in json.loads(stub)["stubbed"]
    pages = []
    AgentLoop("fake", ws_ctx, transcript_dir=tmp_path / "eps",
              completion_fn=paging(path, pages)).run("Read the whole result.")
    read = json.loads("".join(text for _, text in pages))
    event = [e for e in _events(episode) if e["kind"] == "tool_result"][0]
    assert len(pages) > 1 and not any("delivery_notice" in sent for sent, _ in pages)
    assert read["summary"] == event["obs"]["summary"]
    assert read["provenance_id"] == view["provenance_id"]


def test_a_file_page_reaches_the_model_whole_and_its_window_states_what_was_sent(
        ws_ctx, tmp_path):
    """A session asking for more of a file than one result holds is sent one page: no page
    is abbreviated, each window states the characters sent, and the pages joined are the
    file, in as many calls as the file has pages."""
    from myrmidon.execution.files import PAGE_CHARS
    from myrmidon.server.agent.loop import RESULT_BUDGET

    text = "".join(f'| stage {i} | "nvt" | {300.0 + i:.2f} K |\n' for i in range(1600))
    (ws_ctx.workspace.root / "report.md").write_text(text)
    pages = []
    loop = AgentLoop("fake", ws_ctx, transcript_dir=tmp_path / "eps", max_turns=40,
                     completion_fn=paging("report.md", pages, max_chars=30_000))
    episode = loop.run("Read the report.")
    results = [e for e in _events(episode) if e["kind"] == "tool_result"]
    assert len(pages) == -(-len(text) // PAGE_CHARS) == len(results)
    assert "".join(page for _, page in pages) == text
    assert [sent["data"]["read_window"]["returned_chars"] for sent, _ in pages] == [
        len(page) for _, page in pages]
    assert not any(e["abbreviated"] for e in results)
    assert max(len(e["result_text"]) for e in results) <= RESULT_BUDGET.limit


def test_every_skill_part_reaches_the_model_whole(ctx):
    """A skill or topic is read in parts, and each part with what comes with it fits the
    loop's budget for one result, so no part is abbreviated mid-text."""
    from myrmidon.core.observation import model_view
    from myrmidon.core.tool import REGISTRY
    from myrmidon.knowledge.docs import study_skills, topics
    from myrmidon.server.agent.loop import RESULT_BUDGET

    named = [{"skill": p.parent.name} for p in study_skills()] + [{"topic": t} for t in topics()]
    sizes = []
    for args in named:
        offset = 0
        while offset is not None:
            obs = REGISTRY.call("skill_lookup", ctx, {**args, "offset": offset})
            sizes.append(RESULT_BUDGET.size(model_view(obs)))
            offset = obs.next_offset
    assert max(sizes) <= RESULT_BUDGET.limit

def test_a_knowledge_read_repeated_in_a_session_is_answered_by_reference(ctx, tmp_path):
    """A skill part stays whole in what is sent however old it grows, while any other
    result of its age is sent in brief; the same read made again in the session is
    answered with the model call that holds it and its hash, and whole once more where
    the call asks for it again."""
    from myrmidon.server.agent.loop import STUB_AFTER_CALLS

    read = {"topic": "study-review", "max_chars": 2000}
    sent = []
    answer = scripted(
        FakeMessage(tool_calls=[FakeToolCall("skill_lookup", read, "first")]),
        FakeMessage(tool_calls=[FakeToolCall("doctor", {}, "old")]),
        *[FakeMessage(tool_calls=[FakeToolCall("doctor", {}, f"d{n}")])
          for n in range(2 * STUB_AFTER_CALLS)],
        FakeMessage(tool_calls=[FakeToolCall("skill_lookup", read, "second"),
                                FakeToolCall("skill_lookup", {**read, "again": True}, "third")]),
        FakeMessage(content="read"))

    def fn(model, messages, tools, **kwargs):
        sent.append({m["tool_call_id"]: json.loads(m["content"]) for m in messages
                     if m.get("role") == "tool"})
        return answer(model, messages, tools, **kwargs)

    AgentLoop("fake", ctx, transcript_dir=tmp_path / "eps", completion_fn=fn,
              max_turns=2 * STUB_AFTER_CALLS + 5).run("Read the review guidance.")
    whole, last = sent[1]["first"], sent[-1]
    assert len(whole["data"]["content"]) == 2000
    assert (last["first"], "stubbed" in last["old"], last["third"]["data"]["content"]) == (
        whole, True, whole["data"]["content"])
    assert (last["second"]["data"]["held_at_model_call"], last["second"]["data"]["sha256"],
            "content" in last["second"]["data"]) == (1, whole["data"]["sha256"], False)


@pytest.mark.parametrize("answer, reason, notes", [
    ('{"action":"wait","reason":"SCF converging","observations":["a"]}', "SCF converging", None),
    ('Waiting.\n```json\n{"reason": "slow start", "observations": ["x"], "extra": 1}\n```',
     "slow start", ["x"]),
    ("The first step is still in its SCF; keep waiting.",
     "The first step is still in its SCF; keep waiting.", None),
    ('{"reason": ""} and some prose', '{"reason": ""} and some prose', None),
    ("", "The lead's reply was empty.", None),
])
def test_a_reply_to_a_watch_event_is_recorded_in_any_form(answer, reason, notes):
    from myrmidon.server.agent.loop import watch_reply

    decision = watch_reply(answer, ["a", "b"])
    assert decision == {"action": "wait", "reason": reason, "observations": ["a", "b"],
                        **({"notes": notes} if notes else {})}


@pytest.mark.parametrize("profile,phase,base_chars", [
    ("study", "setup", 110279),
    ("study", "running", 99695),
    ("study", "analysis", 47040),
    ("study", "report", 47040),
    ("study", None, None),
    ("qmmm", None, None),
    ("all", None, None),
])
def test_native_tool_index_is_small_complete_and_loads_only_permitted_tools(
        ctx, tmp_path, profile, phase, base_chars):
    """Measure the actual model payload, including the index, against the former lead
    payloads with the same synthetic engines. Approximate tokens use four characters.
    A batch load exposes exact schemas next turn and cannot expose a forbidden tool."""
    from myrmidon.engines.discovery import EngineInfo
    from myrmidon.server.agent.loop import tool_schemas
    from myrmidon.tools.profiles import shown

    ctx.engines["viz"] = EngineInfo(name="viz", path="renderer", version="1", available=True)
    schemas = tool_schemas(AgentLoop("fake", ctx).registry, ctx.engines, profile)
    permitted = {s["function"]["name"]: s for s in schemas
                 if phase is None or s["function"]["name"] in shown("lead_" + phase)}
    sent, loaded = [], []
    forbidden = next((s.name for s in AgentLoop("fake", ctx).registry.specs()
                      if s.name not in permitted), "unregistered_tool")

    def completion(model, messages, tools, **kwargs):
        sent.append((json.loads(json.dumps(tools)), json.loads(json.dumps(messages))))
        offered = {s["function"]["name"] for s in tools}
        if len(sent) == 1:
            loaded.extend(sorted(permitted.keys() - offered)[:2] or sorted(permitted)[:2])
            return FakeResponse(FakeMessage(tool_calls=[FakeToolCall(
                "load_tools", {"names": loaded}, "load")]))
        if len(sent) == 2:
            return FakeResponse(FakeMessage(tool_calls=[FakeToolCall(
                "load_tools", {"names": [forbidden]}, "forbidden")]))
        return FakeResponse(FakeMessage(content="Done."))

    loop = AgentLoop("fake", ctx, tool_profile=profile, transcript_dir=tmp_path / "eps",
                     completion_fn=completion)
    loop.phase = phase
    episode = loop.run("Review the study.")
    first = {s["function"]["name"]: s for s in sent[0][0]}
    loader = first["load_tools"]["function"]
    assert {"skill_lookup", "study_status", "file_read"} <= first.keys()
    assert set(first) - {"load_tools"} < permitted.keys()
    index = dict(line.split(" — ", 1) for line in loader["description"].splitlines()
                 if " — " in line)
    assert set(index) == permitted.keys() - first.keys()
    for name, purpose in index.items():
        description = " ".join(permitted[name]["function"]["description"].split())
        assert purpose.strip() and description.startswith(purpose.rstrip("."))
    chars = len(json.dumps(sent[0][0], sort_keys=True))
    previous = base_chars or len(json.dumps(list(permitted.values()), sort_keys=True))
    limit = previous // 2 if phase in (None, "setup") else previous - 1
    assert chars <= limit, (phase or profile, chars, previous)
    assert (chars + 3) // 4 <= (limit + 3) // 4
    assert episode.stop_reason is StopReason.COMPLETED and len(sent) == 3
    for tools, _ in sent[1:]:
        offered = {s["function"]["name"]: s for s in tools}
        assert all(offered[name] == permitted[name] for name in loaded)
        assert forbidden not in offered
    refused = next(m for m in sent[-1][1] if m.get("tool_call_id") == "forbidden")
    assert json.loads(refused["content"])["ok"] is False
