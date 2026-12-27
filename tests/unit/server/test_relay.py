"""The relay forwards a session's model requests to the configured endpoints with the key the
client never holds, holds the session to its token ceilings, and stops one whose active study
stalls or repeats a refusal. The endpoint is a fake one answering through the relay's
transport: no model is called."""

from __future__ import annotations

import contextlib
import hashlib
import json
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import pytest

from myrmidon.core.observation import JobState, ToolError
from myrmidon.core.provenance import LEDGER_FILENAME, ProvenanceEvent, ProvenanceLedger
from myrmidon.core.studies import ACTIVE_POINTER
from myrmidon.core.workspace import STATE_DIRNAME
from myrmidon.execution.backend import JobSpec
from myrmidon.execution.jobstore import JOBSTORE_FILENAME, JobStore
from myrmidon.server.relay import (
    OBSERVATION_REFUSED,
    RELAY_HOST_NOT_CONFIGURED,
    RELAY_TOKEN_REQUIRED,
    REPEATED_REFUSAL_CIRCUIT_OPEN,
    STALL_CIRCUIT_OPEN,
    TOKEN_CEILING_REACHED,
    UNCACHED_TOKEN_CEILING_REACHED,
    UPSTREAM_TIMEOUT,
    Ceiling,
    Relay,
    unwrap_tool_arguments,
)

TOKEN, PERSON, KEY = "session-token", "person-secret", "the-endpoint-key"
ASK = {"model": "m", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 150}


class Endpoint:
    """A fake OpenAI-compatible endpoint: it keeps each request it is sent and answers with
    the usage it is told, optionally waiting until ``together`` requests are in flight."""

    def __init__(self, used: int = 50, together: int = 1):
        self.seen: list[httpx.Request] = []
        self.used = used
        self.barrier = threading.Barrier(together, timeout=10)

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.seen.append(request)
        self.barrier.wait()
        return httpx.Response(200, json={"choices": [], "usage": {"total_tokens": self.used}})


@pytest.fixture
def relay():
    def start(endpoint, limit: int = 10_000, base: str = "https://models.example/v1",
              uncached_limit: int = 0, **settings) -> tuple[Relay, str]:
        made = Relay(bases={"lab": base}, keys={"lab": KEY}, token=TOKEN, person=PERSON,
                     ceiling=Ceiling(limit, uncached_limit or limit),
                     transport=endpoint and httpx.MockTransport(endpoint), **settings)
        server = made.serve()
        threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
        started.append(server)
        return made, f"http://127.0.0.1:{server.server_address[1]}"

    started: list = []
    yield start
    for server in started:
        server.shutdown()


def _ask(base: str, path: str = "/lab/chat/completions", token: str = TOKEN,
         body: dict = ASK) -> httpx.Response:
    return httpx.post(base + path, json=body, headers={"Authorization": f"Bearer {token}"},
                      timeout=20)


def _code(answer: httpx.Response) -> str:
    return answer.json()["error"]["code"]


def test_a_request_is_forwarded_with_the_key_the_client_never_held(relay):
    endpoint = Endpoint()
    _, base = relay(endpoint)
    assert _ask(base).status_code == 200
    (sent,) = endpoint.seen
    assert (str(sent.url), sent.headers["authorization"]) == (
        "https://models.example/v1/chat/completions", f"Bearer {KEY}")


def test_a_request_without_the_session_token_is_refused(relay):
    endpoint = Endpoint()
    _, base = relay(endpoint)
    answer = _ask(base, token="guessed")
    assert (answer.status_code, _code(answer), endpoint.seen) == (401, RELAY_TOKEN_REQUIRED, [])


def test_a_host_outside_the_endpoints_is_refused(relay):
    endpoint = Endpoint()
    _, base = relay(endpoint)
    answer = _ask(base, path="/elsewhere/chat/completions")
    assert (answer.status_code, _code(answer), endpoint.seen) == (
        403, RELAY_HOST_NOT_CONFIGURED, [])


def test_requests_stop_at_the_ceiling_and_resume_when_it_is_raised(relay):
    _, base = relay(Endpoint(used=230), limit=250)
    first, stopped = _ask(base), _ask(base)
    raised = httpx.post(base + "/_ceiling", json={"max_tokens": 10_000},
                        headers={"X-Myrmidon-Person": PERSON}, timeout=20)
    again = _ask(base)
    assert ([first.status_code, stopped.status_code, raised.status_code, again.status_code],
            _code(stopped)) == ([200, 429, 200, 200], TOKEN_CEILING_REACHED)


def test_the_ceiling_is_not_raised_with_the_session_token(relay):
    made, base = relay(Endpoint(), limit=250)
    answer = httpx.post(base + "/_ceiling", json={"max_tokens": 10_000},
                        headers={"X-Myrmidon-Person": TOKEN}, timeout=20)
    assert (answer.status_code, made.ceiling.limit) == (403, 250)


def test_concurrent_requests_cannot_pass_the_ceiling_together(relay):
    endpoint = Endpoint(used=0, together=2)
    made, base = relay(endpoint, limit=300)
    with ThreadPoolExecutor(2) as pool:
        answers = list(pool.map(lambda _: _ask(base), range(2)))
    asked = len(httpx.Request("POST", base, json=ASK).content) // 3 + 1  # its input, held
    held = sum(asked + json.loads(r.content)["max_tokens"] for r in endpoint.seen)
    assert ([a.status_code for a in answers], held <= made.ceiling.limit) == ([200, 200], True)


def test_a_request_the_endpoint_refuses_costs_its_input_alone(relay):
    made, base = relay(lambda request: httpx.Response(429, json={"error": "busy"}))
    _ask(base)
    asked = len(httpx.Request("POST", base, json=ASK).content) // 3 + 1
    assert (made.ceiling.used, made.ceiling.held) == (asked, 0)


def _settled(ceiling: Ceiling, within: float = 10.0) -> int:
    """What the ceiling still holds once the relay's handler has finished, or after ``within``."""
    deadline = time.monotonic() + within
    while ceiling.held and time.monotonic() < deadline:
        time.sleep(0.05)
    return ceiling.held


def test_upstream_header_timeout_returns_504_and_releases_held_tokens(relay):
    stalled = socket.create_server(("127.0.0.1", 0))  # accepts, never answers
    try:
        made, base = relay(None, base=f"http://127.0.0.1:{stalled.getsockname()[1]}",
                           upstream_timeout={"connect": 2.0, "read": 0.5, "write": 2.0,
                                             "pool": 2.0})
        answer = _ask(base)
        assert (answer.status_code, _code(answer), _settled(made.ceiling)) == (
            504, UPSTREAM_TIMEOUT, 0)
    finally:
        stalled.close()


def test_client_disconnect_mid_stream_releases_held_tokens(relay):
    pulled: list[int] = []

    def events():  # an answer that would stream for 8 s
        for n in range(400):
            pulled.append(n)
            yield b'data: {"choices": []}\n\n'
            time.sleep(0.02)

    made, base = relay(lambda request: httpx.Response(200, content=events()))
    with httpx.stream("POST", base + "/lab/chat/completions", json={**ASK, "stream": True},
                      headers={"Authorization": f"Bearer {TOKEN}"}, timeout=20) as answer:
        next(answer.iter_bytes())
    held = _settled(made.ceiling)
    read = len(pulled)
    time.sleep(0.2)
    assert (held, len(pulled) == read < 400) == (0, True)  # the upstream is read no further


def _observe(base: str, study: str, kind: str = "delivery-pi", text: str = '{"messages": []}'):
    return httpx.post(base + "/_myrmidon/observation", json={"study": study, "kind": kind,
                      "text": text}, headers={"Authorization": f"Bearer {TOKEN}"}, timeout=20)


def test_relay_persists_confined_pi_observation_inside_studies_root(relay, tmp_path):
    (tmp_path / "studies" / "s1").mkdir(parents=True)
    _, base = relay(Endpoint(), studies_root=tmp_path / "studies")
    text = '{"request_messages": [{"role": "user"}]}'
    written = [_observe(base, "s1", text=text).json(),
               _observe(base, str(tmp_path / "studies" / "s1"), "retained-pi", text).json()]
    observations = tmp_path / "studies" / "s1" / "observations"
    paths = [Path(w["path"]) for w in written]
    kinds = sorted(p.name[:11] for p in observations.iterdir())  # no temporary file is left
    assert ([p.parent for p in paths], [p.read_text() for p in paths],
            {w["sha256"] for w in written}, kinds) == (
        [observations] * 2, [text] * 2, {hashlib.sha256(text.encode()).hexdigest()},
        ["delivery-pi", "retained-pi"])


# (the study the client names, the kind, the status): nothing is written anywhere
OUTSIDE = [("../elsewhere", "delivery-pi", 403), ("{outside}", "delivery-pi", 403),
           ("", "delivery-pi", 403), ("linked", "delivery-pi", 403),
           ("s1", "anything-else", 400)]


@pytest.mark.parametrize("study,kind,status", OUTSIDE)
def test_relay_refuses_observation_outside_studies_root(relay, tmp_path, study, kind, status):
    root, outside = tmp_path / "studies", tmp_path / "elsewhere"
    (root / "s1").mkdir(parents=True)
    outside.mkdir()
    (root / "linked").symlink_to(outside)
    _, base = relay(Endpoint(), studies_root=root)
    answer = _observe(base, study.format(outside=outside), kind)
    assert (answer.status_code, _code(answer), list(outside.iterdir()),
            (root / "s1" / "observations").exists()) == (status, OBSERVATION_REFUSED, [], False)


# (the endpoint's dialect and base URL, the path and the header a client sends its token in):
# where the request goes and the one header that carries the endpoint's key
DIALECTS = [
    ("openai-completions", "https://models.example/v1", "/lab/chat/completions", "x-api-key",
     "https://models.example/v1/chat/completions", {"authorization": f"Bearer {KEY}"}),
    ("anthropic-messages", "https://api.anthropic.com/v1", "/lab/v1/messages", "x-api-key",
     "https://api.anthropic.com/v1/messages", {"x-api-key": KEY}),
    ("anthropic-messages", "https://api.anthropic.com", "/lab/v1/messages", "Authorization",
     "https://api.anthropic.com/v1/messages", {"x-api-key": KEY}),
]


@pytest.mark.parametrize("api,upstream,path,header,url,credential", DIALECTS)
def test_a_request_carries_the_key_as_its_endpoints_dialect_does(
        relay, api, upstream, path, header, url, credential):
    """The session token is taken in either header and forwarded in neither; an Anthropic
    path is not given ``/v1`` twice, and its stream is not asked for OpenAI's usage chunk."""
    endpoint = Endpoint()
    _, base = relay(endpoint, base=upstream, apis={"lab": api})
    answer = httpx.post(base + path, json={**ASK, "stream": True},
                        headers={header: TOKEN, "anthropic-version": "v"}, timeout=20)
    (sent,) = endpoint.seen
    carried = {k: v for k, v in sent.headers.items() if k in ("authorization", "x-api-key")}
    assert (answer.status_code, str(sent.url), carried, sent.headers["anthropic-version"],
            "stream_options" in json.loads(sent.content)) == (
        200, url, credential, "v", api == "openai-completions")


def _events(*events: dict) -> bytes:
    return b"".join(b"data: " + json.dumps(e).encode() + b"\n\n" for e in events)


OPENAI_USAGE = {"prompt_tokens": 1000, "completion_tokens": 200, "total_tokens": 1200,
                "prompt_tokens_details": {"cached_tokens": 800}}
#: what a request of ASK holds: its input's estimate and the output it asks for
HELD = len(httpx.Request("POST", "http://relay", json=ASK).content) // 3 + 1 + ASK["max_tokens"]
# (the dialect, the answer's content type and body, whether the endpoint's stream is cut after
# it): the (tokens, uncached tokens) it cost. OpenAI counts cached input within prompt_tokens;
# Anthropic counts it beside input_tokens, and its message_delta restates the output
# message_start counted first, so a stream cut before it has stated no output: it costs what
# was held.
ANSWERS = [
    ("openai-completions", "application/json", json.dumps({"usage": OPENAI_USAGE}).encode(),
     False, (1200, 400)),
    ("openai-completions", "text/event-stream",
     _events({"choices": [{}], "usage": None}, {"choices": [], "usage": OPENAI_USAGE}),
     False, (1200, 400)),
    ("anthropic-messages", "application/json", json.dumps({"type": "message", "usage": {
        "input_tokens": 40, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 900,
        "output_tokens": 60}}).encode(), False, (1000, 100)),
    ("anthropic-messages", "text/event-stream",
     _events({"type": "message_start", "message": {"usage": {
         "input_tokens": 50, "cache_creation_input_tokens": 150,
         "cache_read_input_tokens": 4000, "output_tokens": 1}}},
         {"type": "message_delta", "delta": {}, "usage": {"output_tokens": 100}}),
     False, (4300, 300)),
    ("anthropic-messages", "text/event-stream",
     _events({"type": "message_start", "message": {"usage": {
         "input_tokens": 50, "cache_read_input_tokens": 4000, "output_tokens": 1}}},
         {"type": "message_delta", "delta": {}, "usage": {
             "input_tokens": 50, "cache_read_input_tokens": 4000, "output_tokens": 100}}),
     False, (4150, 150)),
    ("anthropic-messages", "text/event-stream",
     _events({"type": "message_start", "message": {"usage": {
         "input_tokens": 50, "cache_read_input_tokens": 4000, "output_tokens": 1}}}),
     True, (HELD, HELD)),
]


@pytest.mark.parametrize("api,content_type,body,cut,spent", ANSWERS)
def test_an_answer_is_counted_once_with_its_cached_input_apart(
        relay, tmp_path, api, content_type, body, cut, spent):
    """The count is on disk by the time the client has its whole answer."""
    def answer():
        yield body
        if cut:
            raise httpx.ReadError("the endpoint's stream is cut")

    made, base = relay(lambda request: httpx.Response(
        200, headers={"content-type": content_type}, content=answer()),
        limit=100_000, uncached_limit=50_000, apis={"lab": api}, usage=tmp_path / "usage.json")
    with httpx.stream("POST", base + "/lab/chat/completions", json=ASK,
                      headers={"Authorization": f"Bearer {TOKEN}"}, timeout=20) as answered, \
            contextlib.suppress(httpx.HTTPError):
        answered.read()
    assert json.loads((tmp_path / "usage.json").read_text()) == {
        "tokens": spent[0], "uncached_tokens": spent[1], "cached_tokens": spent[0] - spent[1],
        "limit": 100_000, "uncached_limit": 50_000}


# (a tool call's arguments, the arguments its tool types as a string alone): what reaches the
# client. A string holding a JSON object or list is read as it, at any depth; anything else
# stays as sent
ARGUMENTS = [
    ('{"stages": "[{\\"name\\": \\"em\\"}]"}', (), '{"stages": [{"name": "em"}]}'),
    ('{"basis": " {\\"says\\": \\"s\\", \\"references\\": \\"[]\\"} "}', (),
     '{"basis": {"says": "s", "references": []}}'),
    ('{"stages": ["{\\"name\\": \\"em\\"}", "nvt"]}', (), '{"stages": [{"name": "em"}, "nvt"]}'),
    ('{"content": "{\\"a\\": 1}"}', ("content",), '{"content": "{\\"a\\": 1}"}'),
    ('{"q": "{not json", "n": "42", "s": "plain"}', (),
     '{"q": "{not json", "n": "42", "s": "plain"}'),
    ('{"q":"plain"}', (), '{"q":"plain"}'),
    ("{not json", (), "{not json"),
]


@pytest.mark.parametrize("given,text,read", ARGUMENTS)
def test_a_tool_calls_nested_json_text_is_read_as_the_object_it_holds(given, text, read):
    assert unwrap_tool_arguments(given, frozenset(text)) == read


TOOLS = [{"type": "function", "function": {"name": "file_write", "parameters": {"properties": {
    "content": {"type": "string"}, "stages": {"type": "array"}}}}}]
SENT = '{"stages": "[{\\"name\\": \\"em\\"}]", "content": "{\\"a\\": 1}"}'
CALLED = {"stages": [{"name": "em"}], "content": '{"a": 1}'}
USAGE = {"total_tokens": 700}


def _delta(n: int, **delta) -> dict:
    return {"id": "c", "model": "m", "choices": [{"index": n, "delta": delta,
                                                  "finish_reason": None}]}


def _call(arguments: str, **head) -> dict:
    return {"index": 0, **head, "function": {"arguments": arguments, **(
        {"name": "file_write"} if head else {})}}


STREAM = _events(_delta(0, role="assistant", content="Hi")).split(b"\n\n", 1)[0] + b"\n\n"
# (the answer's content type and its parts, None where the endpoint waits for the client to
# have read the content so far): each call's arguments and the content the client reads; the
# usage is counted either way
TOOL_ANSWERS = [
    ("application/json", [json.dumps({"choices": [{"index": 0, "message": {
        "role": "assistant", "content": "Hi", "tool_calls": [{"id": "t", "type": "function",
        "function": {"name": "file_write", "arguments": SENT}}]}}], "usage": USAGE}).encode()],
     [CALLED], "Hi"),
    ("text/event-stream", [
        STREAM, None,
        _events(_delta(0, tool_calls=[_call(SENT[:17], id="t", type="function")]))[:-30],
        _events(_delta(0, tool_calls=[_call(SENT[:17], id="t", type="function")]))[-30:],
        _events(_delta(0, tool_calls=[_call(SENT[17:])]),
                {"id": "c", "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]},
                {"id": "c", "choices": [], "usage": USAGE}) + b"data: [DONE]\n\n"],
     [CALLED], "Hi"),
    ("text/event-stream", [STREAM, None, _events(
        _delta(0, tool_calls=[_call(SENT, id="t", type="function")]),
        {"id": "c", "choices": [], "usage": USAGE}) + b"data: [DONE]\n\n"],
     [CALLED], "Hi"),
]


def _read(content_type: str, body: bytes) -> tuple[list[dict], str]:
    """What a client reads of an answer: each tool call's arguments, and the content."""
    if content_type == "application/json":
        (message,) = [c["message"] for c in json.loads(body)["choices"]]
        return ([json.loads(t["function"]["arguments"]) for t in message["tool_calls"]],
                message["content"])
    calls: dict[int, str] = {}
    content = ""
    for line in body.decode().split("\n"):
        if not line.startswith("data: {"):
            continue
        for choice in json.loads(line[6:])["choices"]:
            content += choice["delta"].get("content") or ""
            for call in choice["delta"].get("tool_calls") or []:
                calls[call["index"]] = calls.get(call["index"], "") + call["function"][
                    "arguments"]
    return [json.loads(a) for _, a in sorted(calls.items())], content


@pytest.mark.parametrize("content_type,parts,called,content", TOOL_ANSWERS)
def test_a_relayed_tool_calls_arguments_arrive_unwrapped_and_its_content_unheld(
        relay, content_type, parts, called, content):
    seen, waited = threading.Event(), []

    def answer():
        for part in parts:
            if part is None:
                waited.append(seen.wait(5))
            else:
                yield part

    made, base = relay(lambda request: httpx.Response(
        200, headers={"content-type": content_type}, content=answer()))
    received = b""
    with httpx.stream("POST", base + "/lab/chat/completions", json={**ASK, "tools": TOOLS},
                      headers={"Authorization": f"Bearer {TOKEN}"}, timeout=20) as answered:
        for chunk in answered.iter_bytes():
            received += chunk
            if b'"Hi"' in received:
                seen.set()
    assert (_read(content_type, received), all(waited), made.ceiling.used) == (
        (called, content), True, USAGE["total_tokens"])


CACHED = {"type": "message", "usage": {"input_tokens": 100, "cache_read_input_tokens": 5000,
                                       "output_tokens": 200}}
# (the uncached ceiling, what the person then sends /_ceiling): each answer costs 300 uncached
# tokens of 5300; three requests, the raise, and one more
UNCACHED = [
    (600, {"max_uncached_tokens": 900}, [200, 200, 429, 200]),
    (600, {"max_tokens": 1_000_000}, [200, 200, 429, 429]),
    (601, {}, [200, 200, 200, 429]),
]


@pytest.mark.parametrize("uncached_limit,raised,statuses", UNCACHED)
def test_requests_stop_at_the_uncached_ceiling_whatever_the_cache_answered(
        relay, uncached_limit, raised, statuses):
    made, base = relay(lambda request: httpx.Response(200, json=CACHED), limit=100_000,
                       uncached_limit=uncached_limit, apis={"lab": "anthropic-messages"})
    answers = [_ask(base) for _ in range(3)]
    httpx.post(base + "/_ceiling", json=raised, headers={"X-Myrmidon-Person": PERSON},
               timeout=20)
    answers.append(_ask(base))
    assert ([a.status_code for a in answers],
            {_code(a) for a in answers if a.status_code == 429}) == (
        statuses, {UNCACHED_TOKEN_CEILING_REACHED})


@pytest.fixture
def study(tmp_path):
    """The active study under a studies root, with one event that advanced it: the root,
    and what appends events to its ledger."""
    root = tmp_path / "studies"
    (root / "s1" / STATE_DIRNAME).mkdir(parents=True)
    (root / ACTIVE_POINTER).write_text(json.dumps({"workspace": str(root / "s1")}))
    ledger = ProvenanceLedger(root / "s1" / LEDGER_FILENAME)
    ledger.append(ProvenanceEvent(tool="study_create"))

    def record(*events: tuple[str, str, str]) -> None:
        for tool, kind, code in events:
            ledger.append(ProvenanceEvent(
                tool=tool, kind=kind, ok=not code,
                error=ToolError(code=code, message="refused") if code else None))

    return root, record


def _error(answer: httpx.Response) -> str | None:
    return (answer.json().get("error") or {}).get("code")


# (the event the ledger gains, as (tool, kind, the code it was refused with), after two
# requests of the two a study may take without advancing): what the third request meets
STALLS = [
    (("study_open", "call", ""), 429),
    (("file_read", "observe", ""), 429),
    (("job_status", "observe", ""), 429),  # a job seen to start running: nothing collected
    (("stage_run", "observe", ""), 429),  # a booking previewed: nothing submitted
    (("session_start", "session_start", ""), 429),
    (("protocol_write", "call", "INVALID_PARAMS"), 429),
    (("job_status", "call", ""), 200),  # the call that collected a run
    (("protocol_write", "call", ""), 200),
]


@pytest.mark.parametrize("event,status", STALLS)
def test_a_study_that_does_not_advance_stops_the_session_at_its_stall_limit(
        relay, study, event, status):
    root, record = study
    _, base = relay(Endpoint(), studies_root=root, max_stall_turns=2)

    def listing() -> int:  # no model turn: neither counted nor stopped
        return httpx.request("GET", base + "/lab/models", timeout=20,
                             headers={"Authorization": f"Bearer {TOKEN}"}).status_code

    within = [_ask(base).status_code, listing(), _ask(base).status_code]
    record(event)
    third = _ask(base)
    assert (within, third.status_code, _error(third) or STALL_CIRCUIT_OPEN, listing()) == (
        [200, 200, 200], status, STALL_CIRCUIT_OPEN, 200)


def test_the_stall_waits_on_a_live_job_and_restarts_when_the_person_resumes(relay, study):
    root, _ = study
    _, base = relay(Endpoint(), studies_root=root, max_stall_turns=2)
    statuses = [_ask(base).status_code]
    store = JobStore(root / "s1" / STATE_DIRNAME / JOBSTORE_FILENAME)
    job = store.add("local", "42", JobSpec(argv=["engine"], cwd=root / "s1"))
    statuses += [_ask(base).status_code for _ in range(2)]  # queued: not counted
    store.update(job, JobState.RUNNING)
    statuses += [_ask(base).status_code for _ in range(2)]  # running: not counted
    store.update(job, JobState.COMPLETED, 0)
    statuses.append(_ask(base).status_code)  # the second counted request
    stopped = _ask(base)
    resumed = httpx.post(base + "/_ceiling", json={}, headers={"X-Myrmidon-Person": PERSON},
                         timeout=20)
    assert (statuses, stopped.status_code, _error(stopped), resumed.status_code,
            _ask(base).status_code) == ([200] * 6, 429, STALL_CIRCUIT_OPEN, 200, 200)


REFUSED = ("protocol_write", "gate_refused", "INVALID_PARAMS")
# (the events after the one that advanced the study, with three refusals of one code allowed):
# what a request meets, and what one meets after the person resumed and one more refusal
REFUSALS = [
    ([REFUSED] * 3, 429, 200),
    ([REFUSED] * 2, 200, 200),
    ([REFUSED] * 2 + [("stage_run", "gate_refused", "NO_MANDATE")] * 2, 200, 200),
    ([REFUSED] * 3 + [("study_open", "call", "")], 429, 200),  # a look advances nothing
    ([REFUSED] * 3 + [("protocol_write", "call", "")], 200, 200),
    # a step's refusal that the call which ran it repeats is one refusal
    ([("inputset_apply", "gate_refused", "INVALID_PARAMS"),
      ("stage_prepare", "call", "INVALID_PARAMS")] * 2, 200, 200),
    ([("inputset_apply", "gate_refused", "INVALID_PARAMS"),
      ("stage_prepare", "call", "INVALID_PARAMS")] * 3, 429, 200),
]


@pytest.mark.parametrize("events,status,after", REFUSALS)
def test_a_refusal_repeated_since_the_study_advanced_stops_the_session(
        relay, study, events, status, after):
    root, record = study
    record(*events)
    _, base = relay(Endpoint(), studies_root=root, max_repeated_refusals=3)
    met = _ask(base)
    httpx.post(base + "/_ceiling", json={}, headers={"X-Myrmidon-Person": PERSON}, timeout=20)
    record(REFUSED)
    assert (met.status_code, _error(met) or REPEATED_REFUSAL_CIRCUIT_OPEN,
            _ask(base).status_code) == (status, REPEATED_REFUSAL_CIRCUIT_OPEN, after)


# (the refusals each turn's calls write, three turns refused with one code allowed): what
# the request after each turn meets
TURNS = [
    ([[REFUSED] * 3], [200]),  # calls made in parallel within one turn
    ([[REFUSED] * 2, [REFUSED, REFUSED], [REFUSED]], [200, 200, 429]),
    ([[REFUSED], [("stage_run", "gate_refused", "NO_MANDATE")], [REFUSED]], [200, 200, 200]),
    # one code from other tools in successive turns: each turn's own refusal
    ([[REFUSED], [("stage_prepare", "call", "INVALID_PARAMS")], [REFUSED]], [200, 200, 429]),
]


@pytest.mark.parametrize("turns,statuses", TURNS)
def test_a_refusal_counts_once_in_each_turn(relay, study, turns, statuses):
    root, record = study
    _, base = relay(Endpoint(), studies_root=root, max_repeated_refusals=3)
    _ask(base)
    met = []
    for calls in turns:
        record(*calls)
        met.append(_ask(base).status_code)
    assert met == statuses


# (the active-study pointer, a file of the study and the bytes it gains): what cannot be read
# stops nothing, with one request allowed a study that does not advance
UNREADABLE = [
    ("", LEDGER_FILENAME, b""),
    ("{not json", LEDGER_FILENAME, b""),
    ('{"workspace": "{root}/gone"}', LEDGER_FILENAME, b""),
    ('{"workspace": "{root}/s1"}', LEDGER_FILENAME, b"not an event\n"),
    ('{"workspace": "{root}/s1"}', f"{STATE_DIRNAME}/{JOBSTORE_FILENAME}", b"not a database"),
]


@pytest.mark.parametrize("pointer,name,gained", UNREADABLE)
def test_a_study_that_cannot_be_read_stops_no_request(relay, study, pointer, name, gained):
    root, _ = study
    (root / ACTIVE_POINTER).write_text(pointer.replace("{root}", str(root)))
    with (root / "s1" / name).open("ab") as file:
        file.write(gained)
    _, base = relay(Endpoint(), studies_root=root, max_stall_turns=1)
    assert [_ask(base).status_code for _ in range(3)] == [200, 200, 200]


@pytest.mark.parametrize(("client", "path", "url", "account", "usage", "spent"), [
    ("claude", "v1/messages?beta=true", "https://api.anthropic.com/v1/messages?beta=true",
     None, {"type": "message_delta", "usage": {"output_tokens": 7,
            "cache_read_input_tokens": 5}}, (12, 7)),
    ("codex", "responses", "https://chatgpt.com/backend-api/codex/responses", "subscriber",
     {"type": "response.completed", "response": {"usage": {"total_tokens": 17,
      "input_tokens_details": {"cached_tokens": 6}}}}, (17, 11)),
])
def test_subscription_forwards_only_inference_with_relay_credentials(
        relay, cli_env, tmp_path, monkeypatch, client, path, url, account, usage, spent):
    (tmp_path / "secrets.env").write_text(f"export CLAUDE_CODE_OAUTH_TOKEN={KEY}\n")
    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    (tmp_path / "auth.json").write_text(json.dumps({"tokens": {
        "access_token": KEY, "account_id": "subscriber", "refresh_token": "private"}}))
    seen = []

    def provider(request):
        seen.append(request)
        return httpx.Response(200, content=f"data: {json.dumps(usage)}\n\n".encode(),
                              headers={"content-type": "text/event-stream"})

    made, base = relay(provider, limit=100_000)
    made.use_subscription(client)
    target = f"/{client}/{path}"
    assert _ask(base, target, token="wrong").status_code == 401
    assert _ask(base, f"/{client}/account").status_code == 403
    assert _ask(base, "/lab/responses").status_code == 403
    assert httpx.post(base + target, content=b"opaque",
                      headers={"Authorization": f"Bearer {TOKEN}"}).status_code == 400
    body = json.dumps({"stream": True, **({"input": []} if account else ASK)}).encode()
    result = httpx.post(base + target, content=body, headers={
        "Authorization": f"Bearer {TOKEN}", "x-api-key": "other",
        "chatgpt-account-id": "other", "anthropic-beta": "client"})
    assert result.status_code == 200
    (request,) = seen
    assert (str(request.url), request.content) == (url, body)
    assert (request.headers["authorization"], request.headers.get("x-api-key"),
            request.headers.get("chatgpt-account-id"), request.headers["anthropic-beta"]) == (
                f"Bearer {KEY}", None, account, "client")
    assert (made.ceiling.used, made.ceiling.uncached_used) == spent
    made.ceiling.limit = made.ceiling.used
    assert _code(_ask(base, target)) == TOKEN_CEILING_REACHED


@pytest.mark.parametrize(("client", "content"), [
    ("claude", ""), ("codex", ""), ("codex", "{"), ("codex", '{"tokens":null}'),
])
def test_missing_subscription_stops_before_serving(
        relay, cli_env, tmp_path, monkeypatch, client, content):
    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    (tmp_path / "auth.json").write_text(content)
    made, _ = relay(Endpoint())
    with pytest.raises(ValueError):
        made.use_subscription(client)


def test_claude_counts_input_without_generation_parameters(relay, cli_env, tmp_path):
    (tmp_path / "secrets.env").write_text(f"CLAUDE_CODE_OAUTH_TOKEN={KEY}\n")
    endpoint = Endpoint()
    made, base = relay(endpoint)
    made.use_subscription("claude")
    body = {"messages": []}
    assert _ask(base, "/claude/v1/messages/count_tokens", body=body).status_code == 200
    assert json.loads(endpoint.seen[0].content) == body


@pytest.mark.parametrize("client,path", [("claude", "v1/messages"), ("codex", "responses")])
@pytest.mark.parametrize("status,kind,prefix", [
    (401, "application/json", b""),
    (200, "text/event-stream", b"data: "),
    (503, "application/octet-stream", b"\xff"),
])
def test_subscription_redacts_provider_echoes(
        relay, cli_env, tmp_path, monkeypatch, caplog, capsys, client, path, status, kind, prefix):
    (tmp_path / "secrets.env").write_text(f"CLAUDE_CODE_OAUTH_TOKEN={KEY}\n")
    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    (tmp_path / "auth.json").write_text(json.dumps({"tokens": {"access_token": KEY}}))
    usage = tmp_path / "usage.json"
    caplog.set_level("INFO", logger="httpx")

    def provider(request):
        bearer = request.headers["authorization"]
        payload = prefix + json.dumps({"error": bearer, "detail": KEY + KEY}).encode() + b"\n\n"
        return httpx.Response(status, content=(bytes([b]) for b in payload),
                              headers={"content-type": kind, "x-detail": bearer, KEY: "value"},
                              extensions={"reason_phrase": bearer.encode()})

    made, base = relay(provider, limit=100_000, usage=usage)
    made.use_subscription(client)
    answer = _ask(base, f"/{client}/{path}")
    assert (answer.status_code, answer.headers["content-type"]) == (status, kind)
    assert answer.content.startswith(prefix + b'{"error": "Bearer ')
    assert KEY.encode() not in answer.content
    assert KEY not in str(answer.headers)
    assert KEY not in caplog.text + capsys.readouterr().err + usage.read_text()


def test_relay_reports_incomplete_cleanup(cli_env, tmp_path, monkeypatch, capsys):
    import errno
    import io
    import os
    import sys

    from myrmidon.server.relay import main

    (tmp_path / "secrets.env").write_text(f"CLAUDE_CODE_OAUTH_TOKEN={KEY}\n")
    state = tmp_path / "client"
    state.mkdir()
    (state / "history").write_text("session")
    (tmp_path / "tmp").mkdir()
    settings = {"token": TOKEN, "parent": -1, "subscription": "claude",
                "max_tokens": 1000, "max_uncached_tokens": 1000,
                "max_stall_turns": 10, "max_repeated_refusals": 5,
                "usage": str(tmp_path / "usage.json")}
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(settings)))
    unlink = os.unlink

    def disk_error(path, **kwargs):
        if Path(path).name == "history":
            raise OSError(errno.EIO, "I/O error", path)
        unlink(path, **kwargs)

    monkeypatch.setattr(os, "unlink", disk_error)
    status = main()
    assert (status, str(state) in capsys.readouterr().err, (tmp_path / "tmp").exists()) == (
        1, True, False)


def _assignment(ws_ctx, **changes):
    from dataclasses import replace

    from myrmidon.orchestration.conductor import assignment
    from myrmidon.orchestration.roles import Journal
    from myrmidon.server.relay import AssignmentMeter

    work = assignment(ws_ctx, "lead", "setup", "Instructions", "Task", study_tokens=1000,
                      session_tokens=500, model_calls=2,
                      billed_tokens=changes.pop("billed_tokens", 700))
    work = replace(work, limits=replace(work.limits, **changes))
    journal = Journal(ws_ctx.workspace.state_dir / "transcripts/lead.jsonl")
    return AssignmentMeter(work, journal, threading.Event(), input_bound=lambda body: 100)


def _request(meter):
    return {"model": "lead", "messages": meter.opening, "tools": [], "max_tokens": 50}


@pytest.mark.parametrize("bound,cap", [
    ("model_calls", 0), ("study_tokens", 149), ("session_tokens", 149), ("billed_tokens", 149),
    ("uncached_tokens", 149), ("output_tokens", 49), ("deadline", 1.0)])
def test_assignment_refusal_precedes_forwarding(relay, ws_ctx, bound, cap):
    endpoint = Endpoint()
    meter = _assignment(ws_ctx, **{bound: cap})
    _, url = relay(endpoint, meter=meter)
    response = _ask(url, body=_request(meter))
    assert (response.status_code, _code(response), endpoint.seen) == (429, bound, [])
    assert meter.limit == bound and meter.cancel.wait(1)


@pytest.mark.parametrize("changed", [
    {"model": "other"}, {"tools": [{"type": "function", "function": {"name": "shell"}}]},
    {"messages": []}, {"max_tokens": -1}, {"n": 2}, {"max_tokens": True},
    {"max_completion_tokens": 50}, {"tools": None}, {"stream": "yes"}, {"stream": {"url": "x"}},
    {"stream_options": {"include_usage": {"url": "x"}}}, {"stream_options": {"url": "x"}},
    {"tool_choice": "auto"}, {"web_search_options": {}}])
def test_unassigned_inference_is_refused(relay, ws_ctx, changed):
    endpoint = Endpoint()
    meter = _assignment(ws_ctx)
    _, url = relay(endpoint, meter=meter)
    assert _ask(url, body={**_request(meter), **changed}).status_code == 403
    assert _ask(url, path="/lab/responses", body=_request(meter)).status_code == 403
    assert not endpoint.seen


FETCHED = "https://example.org/figure.png"
FETCH = {"type": "image_url", "image_url": {"url": FETCHED}}


def _called(**changes):
    """An assistant message of one tool call, with ``changes`` to the call."""
    return {"role": "assistant", "tool_calls": [{
        "id": "c", "type": "function", "function": {"name": "file_read", "arguments": "{}"},
        **changes}]}


def _reasoned(**detail):
    return {"role": "assistant", "content": "x", "reasoning_details": [detail]}


@pytest.mark.parametrize("message", [
    {"role": "user", "content": [FETCH]},
    {"role": "user", "content": [{"type": "text", "text": "x"}, FETCH]},
    {"role": "user", "content": [{"type": "text", "text": FETCH}]},
    {"role": "user", "content": [{"type": "text", "text": "x", "image_url": FETCHED}]},
    {"role": "user", "content": [{"type": "file", "file": {"file_url": FETCHED}}]},
    {"role": "user", "content": ["x"]},
    {"role": "user", "content": FETCH},
    {"role": "user", "content": None},
    {"role": "user"},
    {"role": "user", "content": "x"},
    {"role": "user", "content": "x", "name": FETCH},
    {"role": "system", "content": "Other instructions"},
    {"role": "developer", "content": "Other instructions"},
    {"role": FETCH, "content": "x"},
    {"content": "x"},
    "x",
    {"role": "tool", "tool_call_id": "c", "content": [FETCH]},
    {"role": "tool", "tool_call_id": FETCH, "content": "x"},
    {"role": "tool", "content": "x"},
    {"role": "assistant", "content": [FETCH]},
    {"role": "assistant", "content": "x", "audio": {"id": "a"}},
    {"role": "assistant", "content": "x", "reasoning_content": FETCH},
    {"role": "assistant", "content": "x", "tool_calls": FETCH},
    _called(id=FETCH),
    _called(type="custom"),
    _called(url=FETCHED),
    _called(function={"name": "file_read", "arguments": FETCH}),
    _called(function={"name": "file_read"}),
    _called(function={"name": "file_read", "arguments": "{}", "url": FETCHED}),
    _reasoned(type="reasoning.other", text="x"),
    _reasoned(type="reasoning.text", text=FETCH),
    _reasoned(type="reasoning.text", text="x", url=FETCHED),
    _reasoned(type="reasoning.encrypted", data="x", index=True),
], ids=["image", "image_after_text", "text_object", "part_key", "part_type", "bare_part",
        "content_object", "content_null", "no_content", "later_user", "user_key", "system",
        "developer",
        "role_object", "no_role", "bare_message", "tool_image", "tool_id_object", "no_tool_id",
        "assistant_image", "assistant_key", "reasoning_object", "calls_object",
        "call_id_object", "call_type", "call_key", "arguments_object", "no_arguments",
        "function_key", "detail_type", "detail_object", "detail_key", "detail_index"])
def test_message_the_relay_cannot_rebuild_is_refused(relay, ws_ctx, message):
    endpoint = Endpoint()
    meter = _assignment(ws_ctx)
    _, url = relay(endpoint, meter=meter)
    request = _request(meter)
    response = _ask(url, body={**request, "messages": [*request["messages"], message]})
    assert (response.status_code, _code(response), endpoint.seen) == (
        403, "ASSIGNMENT_SCOPE", [])
    assert not meter.usage["model_calls"]


def test_only_the_chat_request_the_relay_builds_is_forwarded(ws_ctx):
    """Every object forwarded is one the relay made, whatever the client's request holds, and
    the only image is the assignment's own."""
    from dataclasses import replace

    from myrmidon.orchestration.roles import Attachment
    from myrmidon.server.relay import AssignmentMeter

    tool = {"type": "function", "function": {
        "name": "file_read", "description": "Read.", "parameters": {"type": "object"}}}
    given = _assignment(ws_ctx)
    meter = AssignmentMeter(
        replace(given.request, round=1, tools=(tool,),
                attachments=(Attachment("a.png", "0", "image/png", b"image"),)),
        given.journal, threading.Event(), input_bound=lambda body: 100)
    later = [
        {"role": "assistant", "content": None, "reasoning_content": "Think.",
         "tool_calls": _called()["tool_calls"]},
        {"role": "tool", "content": "x", "tool_call_id": "c", "name": "file_read"},
        {"role": "assistant", "content": [{"type": "text", "text": "y"}], "reasoning_details": [
            {"type": "reasoning.text", "text": "t", "signature": None, "index": 0},
            {"type": "reasoning.summary", "summary": "s", "id": None},
            {"type": "reasoning.encrypted", "data": "d", "id": "r", "format": "f"}]}]
    # as the client sends it: nothing shared with the assignment
    body = json.loads(json.dumps({
        "model": "lead", "messages": [*meter.opening, *later], "tools": [tool],
        "max_tokens": 50, "stream": True, "stream_options": {"include_usage": False}}))
    before = json.loads(json.dumps(body))

    def objects(value):
        if isinstance(value, dict | list):
            yield value
            for inner in value.values() if isinstance(value, dict) else value:
                yield from objects(inner)

    call, sent = meter.reserve(body)
    assert call == 1
    assert not {id(o) for o in objects(sent)} & {id(o) for o in objects(body)}
    assert "://" not in json.dumps(sent)
    assert body == before  # the client's request is read, not changed
    assert sent == {**before, "stream_options": {"include_usage": True}}
    images = [o["image_url"]["url"] for o in objects(sent) if "image_url" in o]
    assert images == ["data:image/png;base64,aW1hZ2U="]


def test_last_reservation_survives_interruption_and_revocation(relay, ws_ctx):
    from myrmidon.orchestration.conductor import tokens_used

    entered, release = threading.Event(), threading.Event()

    def pending(request):
        entered.set()
        assert release.wait(5)
        return httpx.Response(200, json={"usage": {"prompt_tokens": 1, "completion_tokens": 1}})

    meter = _assignment(ws_ctx, model_calls=1)
    _, url = relay(pending, meter=meter)
    with ThreadPoolExecutor(1) as pool:
        first = pool.submit(_ask, url, body=_request(meter))
        try:
            assert entered.wait(5)
            assert tokens_used(meter.journal.path.parent) == 150
            assert _code(_ask(url, body=_request(meter))) == "model_calls"
            meter.close()
            assert _ask(url, body=_request(meter)).status_code == 401
        finally:
            release.set()
        first.result()
    assert tokens_used(meter.journal.path.parent) == 150
    assert meter.usage["model_calls"] == 1


def test_retry_and_cut_stream_keep_uncertain_reservation(relay, ws_ctx):
    from myrmidon.orchestration.conductor import tokens_used

    def chunks():
        yield b'data: {"choices":[],"usage":{"prompt_tokens":1,"completion_tokens":1}}\n\n'
        raise httpx.ReadError("interrupted")

    seen = []

    def provider(request):
        seen.append(json.loads(request.content))
        if len(seen) == 1:
            return httpx.Response(503, json={"error": "busy"})
        return httpx.Response(200, headers={"content-type": "text/event-stream"},
                              content=chunks())

    meter = _assignment(ws_ctx)
    _, url = relay(provider, meter=meter)
    assert _ask(url, body=_request(meter)).status_code == 503
    with pytest.raises(httpx.RemoteProtocolError):
        _ask(url, body={**_request(meter), "stream": True})
    assert len(seen) == meter.usage["model_calls"] == 2
    assert tokens_used(meter.journal.path.parent) == 300
    assert seen[-1]["stream_options"]["include_usage"]


def test_provider_usage_replaces_holds_once_and_charges_retries(relay, ws_ctx):
    from myrmidon.orchestration.conductor import tokens_used

    prompts = iter([70, 100])

    def answer(request):
        return httpx.Response(200, json={
            "choices": [{"message": {"content": "Done."}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": next(prompts), "completion_tokens": 20,
                      "prompt_tokens_details": {"cached_tokens": 60},
                      "completion_tokens_details": {"reasoning_tokens": 15}}})

    meter = _assignment(ws_ctx, uncached_tokens=180)
    _, url = relay(answer, meter=meter)
    for _ in range(2):
        assert _ask(url, body=_request(meter)).status_code == 200
    assert meter.usage == dict(model_calls=2, prompt_tokens=170, completion_tokens=40,
                               cached_tokens=120, new_tokens=135)
    assert meter.final_text == "Done."
    assert tokens_used(meter.journal.path.parent) == 210
    assert [e["call"] for e in meter.journal.events()] == [1, 1, 2, 2]


def test_assigned_opening_can_select_the_skill_but_cannot_repeat_the_handoff(relay, ws_ctx):
    from dataclasses import replace

    endpoint = Endpoint()
    meter = _assignment(ws_ctx)
    skill = {"type": "function", "function": {"name": "skill_lookup"}}
    meter.request = replace(meter.request, tools=(skill, {"function": {"name": "doctor"}}))
    _, url = relay(endpoint, meter=meter)
    opening = {**_request(meter), "tools": [skill]}
    assert _ask(url, body=opening).status_code == 200
    assert _ask(url, body={**opening, "messages": meter.opening * 2}).status_code == 403


@pytest.mark.parametrize("usage,stream,charge", [
    ({"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 150}, None, 150),
    ({"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 150}, None, 150),
    ({"prompt_tokens": 1, "completion_tokens": 0}, None, 150),
    ({"prompt_tokens": 1}, None, 150),
    ({"prompt_tokens": 151, "completion_tokens": 1, "total_tokens": 152}, None, 152),
    ({"prompt_tokens": 1, "completion_tokens": 1}, "", 150),
    ({"prompt_tokens": 1, "completion_tokens": 1}, "stop", 150),
    ({"prompt_tokens": 1, "completion_tokens": 1}, "done", 2),
], ids=["zero", "inconsistent", "zero-output", "missing", "overrun", "eof", "no-done", "done"])
def test_release_requires_complete_reply(relay, ws_ctx, usage, stream, charge):
    from myrmidon.orchestration.conductor import tokens_used

    seen = []

    def provider(request):
        seen.append(request)
        choice = {"message": {"content": "Done."}, "finish_reason": "stop"}
        if stream is None:
            return httpx.Response(200, json={"choices": [choice], "usage": usage})
        events = [json.dumps({"choices": [{"delta": {"content": "Done."},
                                          "finish_reason": "stop" if stream else None}]}),
                  json.dumps({"choices": [], "usage": usage})]
        if stream == "done":
            events.append("[DONE]")
        return httpx.Response(200, headers={"content-type": "text/event-stream"},
                              content="".join(f"data: {e}\n\n" for e in events))

    meter = _assignment(ws_ctx, study_tokens=150)
    _, url = relay(provider, meter=meter)
    body = {**_request(meter), "stream": stream is not None}
    assert _ask(url, body=body).status_code == 200
    assert _ask(url, body=body).status_code == 429
    assert (len(seen), tokens_used(meter.journal.path.parent)) == (1, charge)
