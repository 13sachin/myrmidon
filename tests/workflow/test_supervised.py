"""Conduct a disposable conversation against a recording Chat Completions endpoint."""

import base64
import hashlib
import json
import os
import shutil
import socket
import time
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Event, Thread

import pytest
from tests.conftest import sign
from tests.workflow import test_conductor as recorded

from myrmidon.cli.agent import _workflow_counts
from myrmidon.core.workspace import Workspace
from myrmidon.execution.simulated import SimulatedBackend
from myrmidon.orchestration.conductor import (
    Conductor,
    assignment,
    conduct,
    read_role_results,
    study_agents,
    study_gaps,
)
from myrmidon.orchestration.roles import CANCEL_SECONDS, Journal, RoleResult
from myrmidon.server.supervisor import SupervisedRunner

study = recorded.study
PROGRAM = Path(__file__).parents[1] / "fixtures/assignment_runner.py"
CONNECT = socket.socket.connect


@pytest.fixture
def model():
    received = Event()
    requests = []
    replies = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            assert self.path == "/chat/completions"
            assert self.headers["Authorization"] == "Bearer provider-marker"
            requests.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            received.set()
            message = replies.pop(0) if replies else {"content": "Done."}
            if callable(message):
                message(self.connection)
                return
            default = "tool_calls" if "tool_calls" in message else "stop"
            reason = message.pop("finish_reason", default)
            result = {"choices": [{"message": {"role": "assistant", **message},
                                   "finish_reason": reason}],
                      "usage": {"prompt_tokens": 100, "completion_tokens": 50,
                                "prompt_tokens_details": {"cached_tokens": 40}}}
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(result).encode())

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, args=(0.01,))
        thread.start()
        try:
            yield server.server_address, requests, replies, received
        finally:
            server.shutdown()
            thread.join()


def runner(model, mode, *paths, timeout=10):
    host, port = model[0]
    return SupervisedRunner(["/usr/bin/python3", "-I", "-S", str(PROGRAM), mode, *map(str, paths)],
                            runtime=(PROGRAM,), base=f"http://{host}:{port}", key="provider-marker",
                            input_bound=lambda data: 100, timeout=timeout)


def run_one(ctx, external, **limits):
    journal = Journal(ctx.workspace.state_dir / "transcripts/lead.jsonl")
    conductor = Conductor(ctx, journal=journal, bind=lambda r: (external, r))
    task = assignment(ctx, "lead", "setup", "Instructions", "Task", session_tokens=500,
                      study_tokens=1000, model_calls=3,
                      billed_tokens=limits.pop("billed_tokens", 700))
    return conductor._assign(replace(task, limits=replace(task.limits, **limits)))


@pytest.fixture(params=["scripted", "supervised"])
def role_calls(request, ws_ctx, model):
    """Collect the observations as received and the matching assignment records."""
    journal = Journal(ws_ctx.workspace.state_dir / "transcripts/lead.jsonl")

    def run(calls):
        received = []

        class Script:
            def run(self, work, cancel):
                for name, args in calls:
                    received.append(work.channel.call(name, args).model_dump_json())
                return RoleResult("completed", "", "Done.", dict(prompt_tokens=0,
                                  completion_tokens=0), work.assignment_id)

        client = Script()
        if request.param == "supervised":
            client = runner(model, "study")
            model[2].append({"tool_calls": [
                {"id": str(i), "type": "function",
                 "function": {"name": name, "arguments": json.dumps(args)}}
                for i, (name, args) in enumerate(calls)]})
        task = assignment(ws_ctx, "lead", "setup", "", "", round=1,
                          study_tokens=1000, session_tokens=500, model_calls=3)
        result = Conductor(ws_ctx, journal=journal, bind=lambda r: (client, r))._assign(task)
        assert result.outcome == "completed", result.reason
        if request.param == "supervised":
            received = [m["content"].rstrip("\n") for m in model[1][-1]["messages"]
                        if m["role"] == "tool"]
        events = [e for e in journal.events() if e["kind"] == "assignment_tool"
                  and e["assignment_id"] == task.assignment_id]
        assert len(received) == len(calls)
        return received, events

    return run


def test_assignment_refusals_preserve_diagnostics_without_inputs(ws_ctx, role_calls):
    before = list(ws_ctx.workspace.ledger.events())
    marker = "unexpected-value"
    calls = [("protocol_write", {"stages": 42, "unknown": marker}),
             ("catalog_lookup", {"kind": "schema"}),
             ("study_open", {"path": marker}),
             ("catalog_lookup", {"kind": "schema", "query": "protocol_write"})]
    received, events = role_calls(calls)
    replies = list(map(json.loads, received))
    assert [r["error"]["code"] for r in replies[:-1]] == [
        "INVALID_PARAMS", "INVALID_PARAMS", "ASSIGNMENT_SCOPE"]
    assert replies[-1]["ok"]
    assert [e["name"] for e in events] == [name for name, _ in calls[:-1]]
    assert [e["result_sha256"] for e in events] == [
        hashlib.sha256(line.encode()).hexdigest() for line in received[:-1]]
    assert [e["refusal"] for e in events] == [
        {**replies[0]["error"], "argument_names": ["stages", "unknown"]},
        {**replies[1]["error"], "argument_names": ["query"]},
        {**replies[2]["error"], "argument_names": ["path"]}]
    assert marker not in json.dumps(events)
    refusal, = list(ws_ctx.workspace.ledger.events())[len(before):]
    assert refusal.event_id == events[2]["provenance_id"]


def test_gaps_state_what_a_role_could_not_have(ws_ctx, role_calls):
    marker = "touch private; submit"
    calls = [("shell", {"command": marker}), ("stage_run", {"stage": "run"}),
             ("skill_lookup", {"skill": "classical-md"}), ("file_read", {"path": "absent"})]
    before = len(list(ws_ctx.workspace.ledger.events()))
    _, events = role_calls(calls)
    assert [(e["name"], e.get("gap", {}).get("kind")) for e in events if not e["ok"]] == [
        ("shell", "unknown_tool"), ("stage_run", "out_of_role"), ("file_read", None)]
    shell, stage = study_gaps(ws_ctx.workspace)
    assert (shell["role"], shell["attempted"], shell["arguments"], shell["count"]) == (
        "lead", "shell", ["command"], 1)
    assert shell["reason"] and marker not in json.dumps([shell, stage])
    kept = [e.params for e in list(ws_ctx.workspace.ledger.events())[before:] if e.tool == "shell"]
    assert kept == ([{"command": marker}] if shell["event"] else [])
    agent, = study_agents(ws_ctx.workspace)
    first = agent["id"]
    role_calls(calls[:1])
    agent, = study_agents(ws_ctx.workspace)
    assert (agent["id"], len(agent["sessions"])) == (first, 2)
    assert study_gaps(ws_ctx.workspace)[0]["count"] == 2


def test_schema_delivery_is_per_tool_and_assignment(role_calls):
    invalid = ("protocol_write", {"stages": 42})
    other = ("protocol_write", {"system_files": 42})
    lookup = ("catalog_lookup", {"kind": "schema", "query": "protocol_write"})
    read = ("catalog_lookup", {"kind": "schema", "query": "file_read"})
    received, events = role_calls([invalid, other, read, ("file_read", {}), lookup, invalid,
                                   lookup, other])
    first, second, file_schema, missing, again, third, repeated, fourth = map(json.loads, received)
    assert first["tool_schema"]["name"] == "protocol_write"
    assert file_schema["tool_schema"]["name"] == "file_read"
    assert again["tool_schema"] == repeated["tool_schema"] == first["tool_schema"]
    assert all("tool_schema" not in r for r in (second, missing, third, fourth))
    assert third["error"]["message"] == first["error"]["message"] != second["error"]["message"]
    assert second["error"] == fourth["error"]
    assert third["error"]["hint"] != first["error"]["hint"]
    assert [e["refusal"]["hint"] for e in events] == [
        r["error"]["hint"] for r in (first, second, missing, third, fourth)]
    fresh, _ = role_calls([invalid])
    assert json.loads(fresh[0])["tool_schema"] == first["tool_schema"]


@pytest.mark.parametrize("mode,outcome,reason", [
    ("normal", "completed", ""), ("wait", "waiting_for_person", "Decision required"),
    ("crash", "failed", "exit"), ("hang", "failed", "timeout"),
    ("bad_tool", "failed", "protocol"),
    ("garbage", "failed", "protocol"), ("forge", "failed", "protocol")])
def test_isolated_process_and_descendants(ws_ctx, model, monkeypatch, mode, outcome, reason):
    monkeypatch.setenv("PROVIDER_SECRET", "provider-marker")
    monkeypatch.setenv("OPENAI_API_KEY", "provider-marker")
    marker = ws_ctx.workspace.root / "private"
    marker.write_text("hidden")
    external = runner(model, mode, marker, "/proc/self/environ",
                      timeout=2 if mode == "hang" else 10)
    result = run_one(ws_ctx, external)
    assert (result.outcome, result.reason) == (outcome, reason)
    assert result.usage == dict(model_calls=1, prompt_tokens=100, completion_tokens=50,
                                new_tokens=150, cached_tokens=40)
    assert result.transcript_ref == result.binding["assignment_id"]
    request, = model[1]
    report = json.loads(request["messages"][-1]["content"])
    assert report["denied"] == [str(marker), "/proc/self/environ", "tcp"]
    assert set(report["env"]) <= {"HOME", "TMPDIR", "LC_CTYPE"}
    assert report["files"] == [] and not Path(report["cwd"]).exists()
    for pid in report["pids"]:
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)


@pytest.mark.parametrize("bound,cap", [
    ("model_calls", 1), ("study_tokens", 299), ("session_tokens", 199), ("billed_tokens", 299),
    ("uncached_tokens", 259), ("output_tokens", 99), ("deadline", 1.0)])
def test_child_cannot_override_a_refusal(ws_ctx, model, bound, cap):
    result = run_one(ws_ctx, runner(model, "again"), **{bound: cap})
    assert (result.outcome, result.reason) == ("limit", bound)
    assert result.usage["model_calls"] == len(model[1]) == (0 if bound == "deadline" else 1)


def test_stop_reaps_a_hung_conversation(ws_ctx, model):
    external = runner(model, "hang")
    conductor = Conductor(ws_ctx, journal=Journal(ws_ctx.workspace.state_dir / "lead.jsonl"),
                          bind=lambda r: (external, r))
    task = assignment(ws_ctx, "lead", "setup", "", "", session_tokens=500,
                      study_tokens=1000, model_calls=3)
    results = []
    thread = Thread(target=lambda: results.append(conductor._assign(task)))
    thread.start()
    assert model[3].wait(5)
    started = time.monotonic()
    conductor.cancel()
    thread.join(CANCEL_SECONDS)
    assert time.monotonic() - started < CANCEL_SECONDS and not thread.is_alive()
    assert (results[0].outcome, results[0].reason) == ("failed", "INTERRUPTED")
    for pid in json.loads(model[1][0]["messages"][-1]["content"])["pids"]:
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)


def _recorded_replies(files, replies):
    expected = json.loads(recorded.GOLDEN.read_text())
    groups = recorded.script(files)
    for calls, answer in groups:
        for index, (name, args) in enumerate(calls):
            replies.append({"tool_calls": [{"id": str(index), "type": "function",
                                            "function": {"name": name,
                                                         "arguments": json.dumps(args)}}]})
        replies.append({"content": answer})
    return expected, groups


def test_supervised_runner_matches_recorded_study(study, model, monkeypatch):
    ctx, files, submissions = study
    root = ctx.workspace.root
    address, requests, replies, _ = model

    def local(sock, target):
        assert target == address
        return CONNECT(sock, target)

    monkeypatch.setattr(socket.socket, "connect", local)
    expected, groups = _recorded_replies(files, replies)

    def invoke(checkpoint, count, resume=True):
        fresh = replace(ctx, workspace=Workspace.open(root), backend=SimulatedBackend(),
                        person=None)
        result = conduct(fresh, recorded.QUESTION, runner=runner(model, "study"), resume=resume)
        target = expected[checkpoint]
        target = target.get("result", target)
        assert _workflow_counts(fresh.workspace)["stages_completed"] == target["stages_completed"]
        for key in ("status", "awaits_approval", "report_status"):
            assert getattr(result, key) == target[key], result.blocker
        assert [(v.checkpoint, v.decision, v.issues) for v in result.critic_verdicts] == [
            (v["checkpoint"], v["decision"], v["issues"]) for v in target["verdicts"]]
        records = read_role_results(fresh.workspace)
        assert len(records) == count
        cursor = 0
        for record, (calls, _), row in zip(records, groups[:count],
                                            expected["assignments"][:count], strict=True):
            batch = requests[cursor:cursor + len(calls) + 1]
            cursor += len(batch)
            assert len(batch) == record.calls == len(calls) + 1
            assert record.tokens == 150 * record.calls
            assert (record.outcome, record.final_text) == (row["outcome"], row["final_text"])
            assert all(record.binding[k] == row[k] for k in ("role", "phase", "round"))
            first = batch[0]
            system, user = first["messages"]
            assert recorded.opening_digest(system["content"], user["content"][0]["text"],
                                           root) == row["opening_sha256"]
            assert [hashlib.sha256(base64.b64decode(p["image_url"]["url"].split(",")[1]))
                    .hexdigest() for p in user["content"][1:]] == row["attachments"]
            for i, call in enumerate(batch):
                assert call["model"] == row["role"]
                assert [t["function"]["name"] for t in call["tools"]] == row[
                    "tools" if i else "first_tools"]
            results = [json.loads(m["content"])["ok"] for m in batch[-1]["messages"]
                       if m["role"] == "tool"]
            assert results == [name not in recorded.DENIED for name, _ in calls]
        assert cursor == len(requests) and recorded.SECRET not in json.dumps(requests)
        assert recorded.ledger(fresh.workspace) == expected[
            "ledger_at_stop" if count == 4 else "ledger"]

    invoke("stop", 4, resume=False)
    invoke("blocked", 4)
    assert not submissions
    sign(replace(ctx, workspace=Workspace.open(root)))
    invoke("completed", 6)
    invoke("replayed", 6)
    assert len(submissions) == 2 and not replies


def test_crash_on_last_call_cannot_buy_another_attempt(ws_ctx, model):
    first = conduct(ws_ctx, recorded.QUESTION, runner=runner(model, "crash"), max_turns=1)
    assert first.status == "stopped"
    conduct(ws_ctx, recorded.QUESTION, runner=runner(model, "normal"), resume=True)
    records = read_role_results(ws_ctx.workspace)
    assert [(r.outcome, r.reason, r.calls) for r in records] == [
        ("failed", "exit", 1), ("limit", "model_calls", 0)]
    assert len(model[1]) == 1


def test_relay_charges_survive_a_switch_to_an_in_process_runner(ws_ctx, model):
    from myrmidon.orchestration.roles import RoleResult

    class Replacement:
        def run(self, request, cancel):
            self.work = request
            return RoleResult("waiting_for_person", "Decision", None,
                              dict(prompt_tokens=0, completion_tokens=0), request.assignment_id)

    external = runner(model, "crash")
    journal = Journal(ws_ctx.workspace.state_dir / "transcripts/lead.jsonl")
    task = assignment(ws_ctx, "lead", "setup", "", "", session_tokens=500,
                      study_tokens=1000, model_calls=3, billed_tokens=700)
    task = replace(task, limits=replace(task.limits, output_tokens=100))
    assert Conductor(ws_ctx, journal=journal, bind=lambda r: (external, r))._assign(
        task).outcome == "failed"
    replacement = Replacement()
    conduct(ws_ctx, recorded.QUESTION, runner=replacement)
    work = replacement.work
    assert work.limits == replace(task.limits, study_tokens=ws_ctx.config.session.max_tokens - 150,
                                  model_calls=2, session_tokens=350, output_tokens=50,
                                  uncached_tokens=task.limits.uncached_tokens - 110)
    assert work.billed_tokens == 550


def test_exhausted_call_count_blocks_dispatch_to_a_different_runner(ws_ctx, model):
    class Replacement:
        def run(self, request, cancel):
            pytest.fail("The interrupted assignment has no model calls left")

    conduct(ws_ctx, recorded.QUESTION, runner=runner(model, "crash"), max_turns=1)
    conduct(ws_ctx, recorded.QUESTION, runner=Replacement(), resume=True)
    assert read_role_results(ws_ctx.workspace)[-1].reason == "model_calls"


def test_runtime_cannot_include_the_study(ws_ctx, model):
    external = runner(model, "normal")
    external.runtime += (ws_ctx.workspace.root.parent,)
    result = run_one(ws_ctx, external)
    assert (result.outcome, result.reason, model[1]) == ("failed", "runtime_scope", [])


@pytest.mark.parametrize("journals,ceiling", [
    (("lead", "lead"), 150), (("lead", "lead"), 1000), (("lead", "other"), 150),
], ids=["study", "assigned-balance", "separate-journals"])
def test_last_study_reservation_is_atomic_across_processes(ws_ctx, model, journals, ceiling):
    import multiprocessing

    from myrmidon.orchestration.conductor import tokens_used

    processes = multiprocessing.get_context("fork")
    ready = processes.Barrier(2, timeout=10)
    ws_ctx.config.session.max_tokens = ceiling

    def compete(name):
        external = runner(model, "normal")

        def bound(data):
            ready.wait()
            return 100

        external.input_bound = bound
        journal = Journal(ws_ctx.workspace.state_dir / f"transcripts/{name}.jsonl")
        conductor = Conductor(ws_ctx, journal=journal, bind=lambda r: (external, r))
        task = assignment(ws_ctx, "lead", "setup", "", "", session_tokens=500,
                          study_tokens=150, model_calls=1)
        conductor._assign(task)

    contenders = [processes.Process(target=compete, args=(name,)) for name in journals]
    for child in contenders:
        child.start()
    for child in contenders:
        child.join(15)
        assert child.exitcode == 0
    assert (len(model[1]), tokens_used(ws_ctx.workspace.state_dir / "transcripts")) == (1, 150)


@pytest.mark.parametrize("stop", ["cancel", "deadline"])
def test_stop_during_reservation_prevents_forward(ws_ctx, model, stop):
    external = runner(model, "normal")
    journal = Journal(ws_ctx.workspace.state_dir / "transcripts/lead.jsonl")
    conductor = Conductor(ws_ctx, journal=journal, bind=lambda r: (external, r))
    task = assignment(ws_ctx, "lead", "setup", "", "", session_tokens=500,
                      study_tokens=1000, model_calls=3)
    if stop == "deadline":
        task = replace(task, limits=replace(task.limits, deadline=time.time() + 1))
    stopped = []
    finished = Event()

    def listen(event):
        if event["kind"] == "relay_reservation":
            if stop == "cancel":
                stopped.append(time.monotonic())
                conductor.cancel()
                time.sleep(3.2)
            else:
                time.sleep(max(0, task.limits.deadline - time.time()) + 0.1)
            finished.set()

    journal.listener = listen
    result = conductor._assign(task)
    elapsed = time.monotonic() - stopped[0] if stopped else 0
    assert finished.wait(5)
    assert not model[3].wait(0.2)
    assert elapsed < CANCEL_SECONDS
    assert (result.calls, result.tokens) == (1, 150)
    assert result.reason == ("deadline" if stop == "deadline" else "INTERRUPTED")


def test_native_resume_cannot_spend_a_supervised_hold(ws_ctx, model):
    from tests.unit.server.agent.test_loop import FakeMessage, FakeResponse

    from myrmidon.orchestration.conductor import tokens_used
    from myrmidon.server.agent.workflow import WorkflowRunner

    directory = ws_ctx.workspace.state_dir / "transcripts"
    ws_ctx.config.session.max_tokens = 151
    conduct(ws_ctx, recorded.QUESTION, runner=runner(model, "crash"))
    assert tokens_used(directory) == 150
    calls = []

    def provider(**kwargs):
        calls.append(kwargs)
        return FakeResponse(FakeMessage(content="Done."))

    native = WorkflowRunner("fake", ws_ctx, transcript_dir=directory, lead_completion_fn=provider)
    native.run(recorded.QUESTION, resume=True)
    assert (len(calls), tokens_used(directory)) == (0, 150)
    assert read_role_results(ws_ctx.workspace)[-1].reason == "study_tokens"


def test_interrupted_native_request_keeps_last_call(ws_ctx, model):
    from myrmidon.orchestration.conductor import tokens_used
    from myrmidon.server.agent.workflow import WorkflowRunner

    directory = ws_ctx.workspace.state_dir / "transcripts"

    def interrupt(**kwargs):
        raise KeyboardInterrupt

    native = WorkflowRunner("fake", ws_ctx, transcript_dir=directory, max_turns=1,
                            lead_completion_fn=interrupt)
    native.run(recorded.QUESTION)
    conduct(ws_ctx, recorded.QUESTION, runner=runner(model, "normal"), resume=True)
    first, last = read_role_results(ws_ctx.workspace)[:2]
    assert (first.calls, first.tokens > 0, len(model[1])) == (1, True, 0)
    assert tokens_used(directory) == first.tokens
    assert (last.reason, last.calls) == ("model_calls", 0)


def test_native_tool_choice_fallback_requires_another_reservation(ws_ctx, monkeypatch):
    from myrmidon.server.agent.pydantic_adapter import PydanticCompletion
    from myrmidon.server.agent.workflow import WorkflowRunner

    attempts = []

    def refuse(*args, **kwargs):
        attempts.append(kwargs)
        raise ValueError("unsupported tool choice")

    monkeypatch.setattr("pydantic_ai.direct.model_request_sync", refuse)
    directory = ws_ctx.workspace.state_dir / "transcripts"
    native = WorkflowRunner("fake", ws_ctx, transcript_dir=directory,
                            max_turns=1, lead_completion_fn=PydanticCompletion(model=object()))
    native.run(recorded.QUESTION)
    # each session the workflow opened made the one call it allows
    assert [r.calls for r in read_role_results(ws_ctx.workspace)] == [1] * len(attempts)


@pytest.mark.parametrize("ending", ["cancel", "exception", "kill"])
def test_supervisor_cleanup_during_inference(ws_ctx, model, monkeypatch, tmp_path, ending):
    import multiprocessing
    import subprocess
    import tempfile

    from myrmidon.server import supervisor

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    disconnected = Event()
    workers = []

    def blocked(connection):
        connection.settimeout(8)
        if not connection.recv(1):
            disconnected.set()

    def track(**kwargs):
        worker = Thread(**kwargs)
        workers.append(worker)
        return worker

    monkeypatch.setattr(supervisor, "Thread", track)
    model[2].append(blocked)
    external = runner(model, "normal")
    journal = Journal(ws_ctx.workspace.state_dir / "transcripts/lead.jsonl")
    conductor = Conductor(ws_ctx, journal=journal, bind=lambda r: (external, r))
    task = assignment(ws_ctx, "lead", "setup", "", "", session_tokens=500,
                      study_tokens=1000, model_calls=1)
    if ending == "exception":
        communicate = subprocess.Popen.communicate

        def fail(child, *args, **kwargs):
            if model[3].is_set():
                raise RuntimeError("supervision failed")
            return communicate(child, *args, **kwargs)

        monkeypatch.setattr(subprocess.Popen, "communicate", fail)

    if ending == "kill":
        child = multiprocessing.get_context("fork").Process(target=conductor._assign, args=(task,))
        child.start()
        try:
            assert model[3].wait(5)
        finally:
            child.kill()
            child.join(5)
        assert not child.is_alive()
        conduct(ws_ctx, recorded.QUESTION, runner=external, resume=True)
        assert read_role_results(ws_ctx.workspace)[-1].reason == "model_calls"
    else:
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(1) as pool:
            result = pool.submit(conductor._assign, task)
            assert model[3].wait(5)
            if ending == "cancel":
                conductor.cancel()
            stopped = result.result(timeout=CANCEL_SECONDS)
            assert stopped.outcome == "failed" and stopped.reason
            assert not any(worker.is_alive() for worker in workers)

    assert disconnected.wait(CANCEL_SECONDS)
    report = json.loads(model[1][0]["messages"][-1]["content"])
    root = Path(report["cwd"]).parent
    assert not root.exists()
    for pid in report["pids"]:
        until = time.monotonic() + CANCEL_SECONDS
        while Path(f"/proc/{pid}").exists() and time.monotonic() < until:
            time.sleep(0.01)
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)
    result = read_role_results(ws_ctx.workspace)[0]
    assert (result.outcome, result.calls, result.tokens) == ("failed", 1, 150)


PI = os.environ.get("MYRMIDON_PI_BIN") or shutil.which("pi")
requires_pi = pytest.mark.skipif(not PI or not Path(PI).is_file(),
                                 reason="Pi RPC requires pi on PATH or MYRMIDON_PI_BIN")


@requires_pi
@pytest.mark.parametrize("series,window,output", [
    ("9.9", 16000, 256), ("1.4", None, 256), ("1.4", 16000, None)])
def test_pi_rejects_an_unqualified_route_before_inference(
        ws_ctx, model, series, window, output, monkeypatch):
    from myrmidon.errors import ConfigError
    from myrmidon.server.agent.workflow import WorkflowRunner
    from myrmidon.server.endpoints import Endpoint

    endpoint = Endpoint(name="local", api_base="http://127.0.0.1", key_env="LOCAL_MODEL",
                        context_window=window, max_output_tokens=output)
    monkeypatch.setattr("myrmidon.server.endpoints.get_endpoint", lambda name: endpoint)
    monkeypatch.setenv("LOCAL_MODEL", "provider-marker")
    ws_ctx.config.session.pi_series = series
    with pytest.raises(ConfigError):
        WorkflowRunner("lead", ws_ctx, transcript_dir=ws_ctx.workspace.state_dir,
                       endpoint="local", harnesses={"critic": "pi"})
    assert not model[1]


@requires_pi
def test_pi_cannot_use_builtin_tools_or_bypass_the_assignment(ws_ctx, model, monkeypatch, tmp_path):
    from myrmidon.server.clients.pi.runner import Pi
    from myrmidon.server.endpoints import Endpoint

    marker = ws_ctx.workspace.root / "private"
    marker.write_text(recorded.SECRET)
    (host, port), requests, replies, _ = model
    monkeypatch.setenv("LOCAL_MODEL", "provider-marker")
    endpoint = Endpoint(name="local", api_base=f"http://{host}:{port}", key_env="LOCAL_MODEL",
                        context_window=32768, max_output_tokens=1024)
    external = Pi(ws_ctx.config.session.pi_series).runner(endpoint)
    probe = PROGRAM.with_name("pi_access.mjs")
    # Run the kernel checks in the RPC process itself, with its normal grants.
    cli = external.argv[3]
    wrapper = tmp_path / probe.name
    shutil.copyfile(probe, wrapper)
    inputs = tmp_path / "probe.json"
    inputs.write_text(json.dumps([cli, str(marker), port]))
    external.runtime += (wrapper, inputs)
    external.argv[3] = str(wrapper)
    for name, args in [("read", {"path": str(marker)}),
                       ("bash", {"command": f"cat {marker}; echo test >/dev/tcp/{host}/{port}"})]:
        replies.append({"tool_calls": [{"id": name, "type": "function",
                                        "function": {"name": name,
                                                     "arguments": json.dumps(args)}}]})
    journal = Journal(ws_ctx.workspace.state_dir / "transcripts/lead.jsonl")
    task = assignment(ws_ctx, "lead", "setup", "Instructions", "Task", session_tokens=100000,
                      study_tokens=100000, model_calls=3)
    result = Conductor(ws_ctx, journal=journal, bind=lambda r: (external, r))._assign(task)
    assert (result.outcome, result.reason, result.calls) == ("completed", "", 3)
    assert marker.read_text() == recorded.SECRET and recorded.SECRET not in json.dumps(requests)
    attempted = [m for m in requests[-1]["messages"] if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in attempted] == ["read", "bash"]
    assert all("not found" in m["content"] for m in attempted)


@requires_pi
def test_pi_changes_only_the_model_and_holds_the_full_window(ws_ctx, model, monkeypatch):
    from myrmidon.orchestration.conductor import workflow_system_prompt
    from myrmidon.orchestration.roles import Attachment
    from myrmidon.server.agent.workflow import WorkflowRunner
    from myrmidon.server.endpoints import Endpoint

    (host, port), requests, _, _ = model
    endpoint = Endpoint(name="local", api_base=f"http://{host}:{port}", key_env="LOCAL_MODEL",
                        context_window=32768, max_output_tokens=1024)
    monkeypatch.setattr("myrmidon.server.endpoints.get_endpoint", lambda name: endpoint)
    monkeypatch.setenv("LOCAL_MODEL", "provider-marker")
    directory = ws_ctx.workspace.state_dir / "transcripts"
    image = base64.b64decode(recorded.PNG)
    figure = Attachment("plot.png", hashlib.sha256(image).hexdigest(), "image/png", image)

    def invoke(name, budget):
        workflow = WorkflowRunner(name, ws_ctx, transcript_dir=directory, endpoint="local",
                                  harnesses={"critic": "pi"})
        work = assignment(ws_ctx, "critic", "post_analysis", workflow_system_prompt(),
                          "Review this.\n", session_tokens=budget, study_tokens=100000,
                          model_calls=1, attachments=(figure,))
        return workflow._assign(work)

    for name in ("first", "second"):
        result = invoke(name, 33792)
        assert (result.outcome, result.calls, result.tokens) == ("completed", 1, 150), result
    limited = invoke("second", 33791)
    assert (limited.outcome, limited.reason, limited.calls) == ("limit", "session_tokens", 0)
    first, second = requests
    assert (first["model"], first["max_tokens"]) == ("first", 1024)
    assert second == {**first, "model": "second"}


@requires_pi
@pytest.mark.parametrize("turns,ending,outcome,reason", [
    (2, "stop", "completed", ""), (1, "stop", "limit", "model_calls"),
    (2, "length", "failed", "pi_rpc")])
def test_pi_rpc_tool_and_terminal_outcomes(ws_ctx, model, monkeypatch, turns, ending,
                                          outcome, reason):
    from myrmidon.server.clients.pi.runner import Pi
    from myrmidon.server.endpoints import Endpoint

    (host, port), requests, replies, _ = model
    endpoint = Endpoint(name="local", api_base=f"http://{host}:{port}", key_env="LOCAL_MODEL",
                        context_window=32768, max_output_tokens=1024)
    monkeypatch.setenv("LOCAL_MODEL", "provider-marker")
    external = Pi(ws_ctx.config.session.pi_series).runner(endpoint)
    replies.extend([{"tool_calls": [{"id": "lookup", "type": "function", "function": {
        "name": "skill_lookup", "arguments": json.dumps({"skill": "classical-md"})}}]},
        {"content": "Answer", "finish_reason": ending}])
    journal = Journal(ws_ctx.workspace.state_dir / "transcripts/lead.jsonl")
    task = assignment(ws_ctx, "lead", "setup", "Instructions", "Task", session_tokens=100000,
                      study_tokens=100000, model_calls=turns)
    result = Conductor(ws_ctx, journal=journal, bind=lambda r: (external, r))._assign(task)
    assert (result.outcome, result.reason, result.calls) == (outcome, reason, turns)
    assert len(requests) == turns and not task.runtime_dir.exists()
    assert result.final_text == ("Answer" if outcome == "completed" else None)
    if turns == 2:
        assert json.loads(requests[1]["messages"][-1]["content"])["ok"]


@requires_pi
def test_pi_workflow_matches_recorded_study(study, model, monkeypatch, tmp_path):
    """Use the public command, a fresh RPC process per role and only a local provider."""
    from typer.testing import CliRunner

    from myrmidon.cli import app
    from myrmidon.server.clients.pi.runner import Pi

    ctx, files, submissions = study
    root = ctx.workspace.root
    address, requests, replies, _ = model
    version = Pi(ctx.config.session.pi_series).version

    def local(sock, target):
        assert target == address
        return CONNECT(sock, target)

    monkeypatch.setattr(socket.socket, "connect", local)
    monkeypatch.setattr("myrmidon.server.mcp_server.build_context",
                        lambda config=None: replace(ctx, workspace=None, backend=SimulatedBackend(),
                                                    person=None))
    monkeypatch.setenv("MYRMIDON_CONFIG", str(tmp_path / "config.toml"))
    endpoints = tmp_path / "endpoints.toml"
    endpoints.write_text(f'[endpoints.local]\napi_base = "http://{address[0]}:{address[1]}"\n'
                         'key_env = "LOCAL_MODEL"\ncontext_window = 131072\n'
                         'max_output_tokens = 4096\n')
    monkeypatch.setenv("MYRMIDON_ENDPOINTS", str(endpoints))
    monkeypatch.delenv("LOCAL_MODEL", raising=False)
    monkeypatch.setattr("myrmidon.server.endpoints.load_secrets",
                        lambda: {"LOCAL_MODEL": "provider-marker"})
    expected, groups = _recorded_replies(files, replies)

    journal = Journal(ctx.workspace.state_dir / "transcripts/lead.jsonl")

    def invoke(phase, count):
        args = ["workflow", recorded.QUESTION, "--runner", "pi", "--study", str(root),
                "--mock", "--endpoint", "local", "--model", "lead", "--critic-model", "critic"]
        if phase != "stop":
            args.append("--resume")
        out = CliRunner().invoke(app, args)
        assert out.exit_code == expected[phase]["exit_code"], (out.exception, out.output)
        command = recorded.command_result(out, root)
        if phase in ("completed", "replayed"):
            assert recorded.completion(command) == expected[phase]
        else:
            target = expected[phase]["result"]
            for key in ("status", "awaits_approval", "guided", "report_status", "blocker",
                        "live_job_ids", "execution_digest", "verdicts", "stages_completed"):
                assert command["result"][key] == target[key], key
            for role, usage in target["roles"].items():
                row = command["result"]["roles"][role]
                assert row == {**usage, "endpoint": "local",
                               "model": "critic" if role == "critic" else "lead"}
        events = journal.events()
        results = [e for e in events if e["kind"] == "role_result"]
        assert len(results) == count
        assert recorded.ledger(Workspace.open(root)) == expected[
            "ledger_at_stop" if count == 4 else "ledger"]
        assert "LOCAL_MODEL" not in os.environ
        return events

    invoke("stop", 4)
    invoke("blocked", 4)
    assert not submissions and not recorded.mandate.approvals(Workspace.open(root))
    sign(replace(ctx, workspace=Workspace.open(root)))
    invoke("completed", 6)
    events = invoke("replayed", 6)
    assert len(submissions) == 2 and not replies
    assert recorded.SECRET not in json.dumps(requests) + journal.path.read_text()
    assert "provider-marker" not in journal.path.read_text()
    cursor = 0
    results = [e for e in events if e["kind"] == "role_result"]
    for row, event, (calls, _) in zip(expected["assignments"], results, groups, strict=True):
        assert event["runner"] == {"name": "pi", "version": version, "endpoint": "local"}
        result = event["result"]
        assert result["transcript_ref"] == event["assignment_id"]
        assert all(result["binding"][k] == row[k] for k in ("role", "phase", "round"))
        assert (result["outcome"], result["final_text"]) == (row["outcome"], row["final_text"])
        trace = [e for e in events if e.get("assignment_id") == event["assignment_id"]]
        holds = [e for e in trace if e["kind"] == "relay_reservation"]
        charges = [e for e in trace if e["kind"] == "relay_settlement"]
        assert len(holds) == len(charges) == len(calls) + 1 == result["usage"]["model_calls"]
        assert all(charge["measured"] for charge in charges)
        dispatched = [e for e in trace if e["kind"] == "assignment_tool"
                      and (e["ok"] or e["provenance_id"])]
        assert [(e["name"], e["ok"]) for e in dispatched] == [
            (name, name not in recorded.DENIED) for name, _ in calls if name in row["tools"]]
        assert result["usage"]["prompt_tokens"] == len(charges) * 100
        assert result["usage"]["completion_tokens"] == len(charges) * 50
        assert result["usage"]["cached_tokens"] == len(charges) * 40
        system, user = requests[cursor]["messages"]
        assert recorded.opening_digest(system["content"], user["content"][0]["text"],
                                       root) == row["opening_sha256"]
        assert [hashlib.sha256(base64.b64decode(p["image_url"]["url"].split(",")[1]))
                .hexdigest() for p in user["content"][1:]] == row["attachments"]
        for i, hold in enumerate(holds):
            call = requests[cursor]
            cursor += 1
            assert call["model"] == row["role"] and call["max_tokens"] == 4096
            assert [t["function"]["name"] for t in call["tools"]] == row[
                "tools" if i else "first_tools"]
            for field in ("tools", "messages"):
                assert hold[field + "_sha256"] == hashlib.sha256(
                    json.dumps(call[field]).encode()).hexdigest()
    assert cursor == len(requests)
