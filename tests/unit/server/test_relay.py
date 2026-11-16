"""The relay forwards a session's model requests to the configured endpoints with the key the
client never holds, and holds the session to its token ceiling. The endpoint is a fake one
answering through the relay's transport: no model is called."""

from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor

import httpx
import pytest

from myrmidon.server.relay import (
    RELAY_HOST_NOT_CONFIGURED,
    RELAY_TOKEN_REQUIRED,
    TOKEN_CEILING_REACHED,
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
    def start(endpoint, limit: int = 10_000) -> tuple[Relay, str]:
        made = Relay(bases={"lab": "https://models.example/v1"}, keys={"lab": KEY},
                     token=TOKEN, person=PERSON, ceiling=Ceiling(limit),
                     transport=httpx.MockTransport(endpoint))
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
