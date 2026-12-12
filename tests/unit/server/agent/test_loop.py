"""Agent loop mechanics with a scripted fake model — no network, no LLM."""

import json

import pytest

from myrmidon.server.agent.loop import AgentLoop, StopReason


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


@pytest.mark.parametrize("incident", ["stopped", "replaced-live", "replaced-stopped",
                                      "uncollected", "deadline-during-inference",
                                      "changed-input-after-collection"])
def test_operator_dispatch_is_limited_to_its_assigned_recovery(
        ws_ctx, nvt_system, tmp_path, monkeypatch, incident):
    from tests.conftest import GROMACS_FIXTURES, prepare_and_run, wait_for

    from myrmidon.core.observation import JobState
    from myrmidon.core.workspace import PROTOCOL_FILE
    from myrmidon.execution.jobs import StageRunRequest, submit_stage
    from myrmidon.execution.jobstore import open_jobstore
    from myrmidon.execution.simulated import Failed
    from myrmidon.server.agent.session import build_loop

    ws = ws_ctx.workspace
    ws_ctx.backend.outcomes = lambda spec: Failed(GROMACS_FIXTURES / "mdrun_settle_crash.log")
    dispatches = []
    submit = ws_ctx.backend.submit

    def count_dispatch(spec):
        dispatches.append(spec)
        return submit(spec)

    monkeypatch.setattr(ws_ctx.backend, "submit", count_dispatch)
    _, original = prepare_and_run(ws_ctx, "nvt")
    if incident != "uncollected":
        assert wait_for(ws_ctx, original.job_id).state == JobState.FAILED

    protocol = ws.root / PROTOCOL_FILE
    approved_protocol = protocol.read_bytes()
    store = open_jobstore(ws)

    def state():
        return list(ws.ledger.events()), store.list(), len(dispatches)

    def lead_tools():
        offered = []

        def finish(model, messages, tools, **kwargs):
            offered.extend(tools)
            return FakeResponse(FakeMessage(content="Done."))

        lead = build_loop(ws_ctx, "fake", opening=None, completion_fn=finish,
                          transcript_dir=tmp_path / "lead")
        lead.run("Review the study.")
        return offered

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
    ]
    denied_ids = [f"forged-{i}" for i in range(len(forbidden))]
    turns = 0
    before_recovery = None

    def operator_model(model, messages, tools, **kwargs):
        nonlocal before_recovery, turns
        offered = {schema["function"]["name"]: schema["function"] for schema in tools}
        assert {"stage_run", "decision_record", "stage_inspect", "file_read"} <= offered.keys()
        assert {"protocol_write", "file_write", "job_cancel"}.isdisjoint(offered)
        args = offered["stage_run"]["parameters"]["properties"]
        assert {"stage", "walltime_min"} <= args.keys()
        assert args.keys() <= {"stage", "walltime_min", "continue_run"}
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
                from myrmidon.orchestration import continuation
                monkeypatch.setattr(continuation, "_past_deadline", lambda ws, held: True)
            if incident == "changed-input-after-collection":
                receipt = store.get(original.job_id).meta["input_hashes"]
                ws.resolve(next(iter(receipt))).write_bytes(b"changed after collection")
            before_recovery = state()
            return FakeResponse(FakeMessage(tool_calls=[
                FakeToolCall("stage_run", {"stage": "nvt", "walltime_min": 7}, "recovery")]))
        return FakeResponse(FakeMessage(content="Recovery request processed."))

    operator = build_loop(ws_ctx, "fake", tool_profile="operator", assigned_stage="nvt",
                          allow_continuation=False, opening=None, completion_fn=operator_model,
                          transcript_dir=tmp_path / "operator")
    operator.start(messages=[{"role": "system", "content": "Recovery resumed."}])
    operator.ask("Recover the assigned stage.")

    results = {m["tool_call_id"]: json.loads(m["content"])
               for m in operator.messages if m["role"] == "tool"}
    assert all(results[call_id]["ok"] is False for call_id in denied_ids)
    assert protocol.read_bytes() == approved_protocol
    assert not (ws.root / "forged.txt").exists()
    if incident == "stopped":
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
# (the reply to a turn that offers tools; the reply to one that offers none; how the
# episode ends; its answer). The last turn allowed offers no tool, so a model that would
# call tools to the limit answers on it; a call made there anyway runs nothing
LIMITS = [
    (LOOKS, SAYS, StopReason.MAX_TURNS, SAYS.content),
    (LOOKS, LOOKS, StopReason.MAX_TURNS, None),
]


@pytest.mark.parametrize("working,closing,stop,answer", LIMITS)
def test_the_last_turn_an_episode_allows_offers_no_tool_and_is_the_models_answer(
        ctx, tmp_path, working, closing, stop, answer):
    from myrmidon.server.agent.transcript import model_calls

    offered = []

    def fn(model, messages, tools, **kw):
        offered.append(len(tools))
        return FakeResponse(working if tools else closing)

    loop = AgentLoop("fake", ctx, transcript_dir=tmp_path / "eps", completion_fn=fn,
                     max_turns=3)
    episode = loop.run("Which engines are there?")
    assert (episode.stop_reason, episode.final_answer, episode.n_tool_calls,
            [bool(n) for n in offered]) == (stop, answer, 2, [True, True, False])
    last = model_calls(_events(episode))[-1]
    assert (last["tools"], last["messages"]) == ([], loop.messages[:len(last["messages"])])
    assert [e.get("closing", False) for e in _events(episode) if e["kind"] == "turn"] \
        == [False, False, True]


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
]


@pytest.mark.parametrize("call,stubbed_now", [(19, False), (20, True)])
@pytest.mark.parametrize("result,kept,path", BRIEFS)
def test_an_old_tool_result_is_sent_in_brief(call, stubbed_now, result, kept, path):
    """The history keeps every result whole; what is sent replaces one from before the
    current ten-call step by its outcome, summary, error repair, ledger event and the file
    that reads it whole."""
    from myrmidon.server.agent.loop import brief, stubbed

    whole = result if isinstance(result, str) else json.dumps(result)
    messages = [{"role": "user", "content": "q"},
                {"role": "tool", "tool_call_id": "t1", "content": whole}]
    sent, n = stubbed(messages, {1: (1, brief(whole))}, call)
    assert (n == 1) is stubbed_now and messages[1]["content"] == whole
    if stubbed_now:
        shown = json.loads(sent[1]["content"])
        assert {k: shown[k] for k in kept} == kept
        assert (path is not None and path in shown["stubbed"]) == (path is not None)
    assert sent[0] == messages[0] and sent[1]["tool_call_id"] == "t1"


def test_shortened_results_keep_a_working_evidence_reference(ws_ctx, tmp_path):
    """A result over the budget reaches the model as valid JSON within it, naming the study
    file that holds it whole; once old, and after a resume, its brief still names that file,
    and reading it returns the result the model would have been shown."""
    from myrmidon.core.tool import REGISTRY
    from myrmidon.server.agent.loop import RESULT_BUDGET, brief
    from myrmidon.server.agent.transcript import Transcript

    lines = "".join(f"step {i} energy {-1000.0 - i:.3f}\n" for i in range(3000))
    assert REGISTRY.call("file_write", ws_ctx, {"path": "workspace/energies.txt",
                                                "content": lines}).ok
    fn = scripted(FakeMessage(tool_calls=[FakeToolCall(
                      "file_read", {"path": "workspace/energies.txt", "max_chars": 100_000})]),
                  FakeMessage(content="read"))
    loop = AgentLoop("fake", ws_ctx, transcript_dir=tmp_path / "eps", completion_fn=fn)
    episode = loop.run("Read the energies.")
    delivered = loop.messages[-2]["content"]
    view = json.loads(delivered)
    assert len(delivered) <= RESULT_BUDGET.limit and view["provenance_id"]
    path = view["detail"]["path"]
    resumed = AgentLoop("fake", ws_ctx, transcript_dir=tmp_path / "eps", completion_fn=fn)
    resumed.start(transcript=Transcript(tmp_path / "eps", episode_id=episode.episode_id),
                  messages=loop.messages)
    for stub in (brief(delivered), *(b for _, b in resumed._briefs.values())):
        assert path in json.loads(stub)["stubbed"]
    read = REGISTRY.call("file_read", ws_ctx, {"path": path, "max_chars": 100_000})
    event = [e for e in _events(episode) if e["kind"] == "tool_result"][0]
    assert json.loads(read.summary)["summary"] == event["obs"]["summary"]
    assert json.loads(read.summary)["provenance_id"] == view["provenance_id"]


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