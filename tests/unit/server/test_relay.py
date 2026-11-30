"""The relay forwards a session's model requests to the configured endpoints with the key the
client never holds, and holds the session to its token ceiling. The endpoint is a fake one
answering through the relay's transport: no model is called."""

from __future__ import annotations

import hashlib
import json
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import pytest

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
              uncached_limit: int | None = None, **settings) -> tuple[Relay, str]:
        made = Relay(bases={"lab": base}, keys={"lab": KEY}, token=TOKEN, person=PERSON,
                     ceiling=Ceiling(limit, uncached_limit=uncached_limit),
                     transport=endpoint and httpx.MockTransport(endpoint), **settings)
        server = made.serve()
        threading.Thread(target=server.serve_forever, daemon=True).start()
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


ANTHROPIC_CASES = [
    ("https://api.anthropic.com/v1", "/lab/v1/messages?beta=true",
     {"x-api-key": TOKEN}, "https://api.anthropic.com/v1/messages?beta=true"),
    ("https://api.anthropic.com", "/lab/v1/messages",
     {"Authorization": f"Bearer {TOKEN}", "x-api-key": TOKEN},
     "https://api.anthropic.com/v1/messages"),
]


@pytest.mark.parametrize("upstream_base,path,client_headers,expected_url", ANTHROPIC_CASES)
def test_anthropic_messages_forwarding_strips_client_auth_and_stream_options(
        relay, upstream_base, path, client_headers, expected_url):
    endpoint = Endpoint()
    _, base = relay(endpoint, base=upstream_base, apis={"lab": "anthropic-messages"})
    body = {"model": "claude-sonnet-4-5", "messages": [{"role": "user", "content": "hi"}],
            "stream": True}
    answer = httpx.post(base + path, json=body, headers=client_headers, timeout=20)
    assert answer.status_code == 200
    (sent,) = endpoint.seen
    forwarded = json.loads(sent.content)
    assert (str(sent.url), sent.headers.get("x-api-key"),
            "authorization" in sent.headers, "stream_options" in forwarded,
            isinstance(forwarded.get("max_tokens"), int) and forwarded["max_tokens"] > 0) == (
        expected_url, KEY, False, False, True)


USAGE_RESPONSES = [
    (
        "openai-completions",
        {"content-type": "application/json"},
        json.dumps({"choices": [], "usage": {
            "prompt_tokens": 1000, "completion_tokens": 200, "total_tokens": 1200,
            "prompt_tokens_details": {"cached_tokens": 800}}}).encode(),
        (1200, 400, 800),
    ),
    (
        "anthropic-messages",
        {"content-type": "text/event-stream"},
        (
            b"event: message_start\n"
            b'data: {"type":"message_start","message":{"usage":{"input_tokens":50,'
            b'"cache_creation_input_tokens":150,"cache_read_input_tokens":4000,'
            b'"output_tokens":1}}}\n\n'
            b"event: message_delta\n"
            b'data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},'
            b'"usage":{"output_tokens":100}}\n\n'
        ),
        (4300, 300, 4000),
    ),
    (
        "anthropic-messages",
        {"content-type": "application/json"},
        json.dumps({"type": "message", "usage": {
            "input_tokens": 40, "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 900, "output_tokens": 60}}, indent=2).encode(),
        (1000, 100, 900),
    ),
]


@pytest.mark.parametrize("api,headers,payload,expected", USAGE_RESPONSES)
def test_relay_parses_cached_and_uncached_usage_across_dialects(
        relay, tmp_path, api, headers, payload, expected):
    usage_file = tmp_path / "usage.json"
    made, base = relay(lambda _req: httpx.Response(200, headers=headers, content=payload),
                       limit=100_000, uncached_limit=10_000, apis={"lab": api}, usage=usage_file)
    assert _ask(base, path="/lab/v1/messages").status_code == 200
    assert _settled(made.ceiling) == 0
    deadline = time.monotonic() + 5.0
    while not usage_file.is_file() and time.monotonic() < deadline:
        time.sleep(0.02)
    recorded = json.loads(usage_file.read_text())
    assert ((made.ceiling.used, made.ceiling.uncached_used, made.ceiling.cached_used),
            (recorded["tokens"], recorded["uncached_tokens"], recorded["cached_tokens"],
             recorded["limit"], recorded["uncached_limit"])) == (
        expected, (*expected, 100_000, 10_000))


def test_uncached_token_ceiling_permits_cached_reads_and_stops_uncached_spend(relay):
    seen: list[dict] = []

    def anthropic(req: httpx.Request) -> httpx.Response:
        seen.append(json.loads(req.content))
        return httpx.Response(200, json={"type": "message", "usage": {
            "input_tokens": 100, "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 5000, "output_tokens": 200}})

    made, base = relay(anthropic, limit=100_000, uncached_limit=500,
                       apis={"lab": "anthropic-messages"})
    cached_body = {"model": "claude-sonnet-4-5",
                   "messages": [{"role": "user", "content": "x" * 2400}], "max_tokens": 400}
    first = _ask(base, path="/lab/v1/messages", body=cached_body)
    second = _ask(base, path="/lab/v1/messages", body=cached_body)
    stopped = _ask(base, path="/lab/v1/messages", body=cached_body)
    raised = httpx.post(base + "/_ceiling", json={"max_uncached_tokens": 1_200},
                        headers={"X-Myrmidon-Person": PERSON}, timeout=20)
    resumed = _ask(base, path="/lab/v1/messages", body=cached_body)
    assert ([first.status_code, second.status_code, stopped.status_code,
             raised.status_code, resumed.status_code],
            _code(stopped), seen[1]["max_tokens"],
            made.ceiling.limit, made.ceiling.uncached_limit) == (
        [200, 200, 429, 200, 200], UNCACHED_TOKEN_CEILING_REACHED, 200, 100_000, 1_200)


def _active_study(tmp_path: Path, events: list[dict]) -> tuple[Path, Path]:
    root = tmp_path / "studies"
    study = root / "s1"
    (study / ".myrmidon").mkdir(parents=True)
    (root / ".active").write_text(json.dumps({"workspace": str(study)}) + "\n")
    ledger = study / "myrmidon.ledger.jsonl"
    ledger.write_text("".join(json.dumps(ev) + "\n" for ev in events))
    return root, study


STALL_EVENTS = [
    ({"tool": "study_open", "ok": True, "kind": "call"}, False),
    ({"tool": "file_read", "ok": True, "kind": "call"}, False),
    ({"tool": "stage_inspect", "ok": True, "kind": "call"}, False),
    ({"tool": "job_status", "ok": True, "kind": "observe"}, False),
    ({"tool": "protocol_write", "ok": True, "kind": "call"}, True),
    ({"tool": "job_status", "ok": True, "kind": "call"}, True),
]


@pytest.mark.parametrize("between_event,advances", STALL_EVENTS)
def test_stall_circuit_breaker_distinguishes_read_only_and_advancing_events(
        relay, tmp_path, between_event, advances):
    root, study = _active_study(tmp_path, [{"tool": "study_create", "ok": True, "kind": "call"}])
    _, base = relay(Endpoint(), studies_root=root, max_stall_turns=2)
    assert [_ask(base).status_code, _ask(base).status_code] == [200, 200]
    with (study / "myrmidon.ledger.jsonl").open("a") as fh:
        fh.write(json.dumps(between_event) + "\n")
    third = _ask(base)
    assert (third.status_code, None if advances else _code(third)) == (
        (200, None) if advances else (429, STALL_CIRCUIT_OPEN))


def test_active_job_suspends_stall_breaker_and_ceiling_resets_it(relay, tmp_path):
    import sqlite3

    root, study = _active_study(tmp_path, [{"tool": "stage_run", "ok": True, "kind": "call"}])
    db = study / ".myrmidon" / "jobs.sqlite"
    with sqlite3.connect(db) as conn:
        conn.execute("CREATE TABLE jobs (job_id TEXT PRIMARY KEY, state TEXT NOT NULL)")
        conn.execute("INSERT INTO jobs VALUES ('job-1', 'RUNNING')")
    _, base = relay(Endpoint(), studies_root=root, max_stall_turns=2)
    while_running = [_ask(base).status_code for _ in range(4)]
    with sqlite3.connect(db) as conn:
        conn.execute("UPDATE jobs SET state = 'COMPLETED'")
    after_done = [_ask(base).status_code for _ in range(2)]
    tripped = _ask(base)
    reset = httpx.post(base + "/_ceiling", json={},
                       headers={"X-Myrmidon-Person": PERSON}, timeout=20)
    resumed = _ask(base)
    assert (while_running, after_done, tripped.status_code, _code(tripped),
            reset.status_code, resumed.status_code) == (
        [200, 200, 200, 200], [200, 200], 429, STALL_CIRCUIT_OPEN, 200, 200)


REFUSAL_SEQUENCES = [
    ([{"tool": "protocol_write", "ok": False, "error": {"code": "INVALID_PARAMS"}}] * 3,
     429, REPEATED_REFUSAL_CIRCUIT_OPEN),
    ([{"tool": "protocol_write", "ok": False, "error": {"code": "INVALID_PARAMS"}}] * 2
     + [{"tool": "stage_run", "ok": False, "error": {"code": "NO_MANDATE"}}] * 2,
     200, None),
    ([{"tool": "protocol_write", "ok": False, "error": {"code": "INVALID_PARAMS"}}] * 3
     + [{"tool": "protocol_write", "ok": True, "kind": "call"}],
     200, None),
]


@pytest.mark.parametrize("tail,expected_status,expected_code", REFUSAL_SEQUENCES)
def test_repeated_refusal_circuit_breaker_and_person_reset(
        relay, tmp_path, tail, expected_status, expected_code):
    root, _ = _active_study(
        tmp_path, [{"tool": "study_create", "ok": True, "kind": "call"}, *tail]
    )
    _, base = relay(Endpoint(), studies_root=root, max_repeated_refusals=3)
    answer = _ask(base)
    assert (answer.status_code, _code(answer) if expected_code else None) == (
        expected_status, expected_code)
    if expected_code is not None:
        assert "INVALID_PARAMS" in answer.json()["error"]["message"]
        reset = httpx.post(base + "/_ceiling", json={},
                           headers={"X-Myrmidon-Person": PERSON}, timeout=20)
        assert (reset.status_code, _ask(base).status_code) == (200, 200)

