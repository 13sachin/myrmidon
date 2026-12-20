"""Run one assignment over private, already connected tool and inference sockets."""

import hashlib
import json
import os
import secrets
import socket
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from contextlib import ExitStack, suppress
from pathlib import Path
from threading import Event, Thread

from myrmidon.execution.sandbox import Allowlist, wrapped
from myrmidon.orchestration.roles import CANCEL_SECONDS, RoleRequest, RoleResult
from myrmidon.server.relay import AssignmentMeter, Ceiling, Relay, _remove_state

POLL_SECONDS = 0.05


def _tools(connection: socket.socket, meter: AssignmentMeter) -> None:
    request = meter.request
    opening = {"model": request.model_route, "messages": meter.opening,
               "tools": request.tools, "first_tools": meter.first_tools,
               "result_limits": request.result_limits}
    with connection.makefile("rb") as incoming:
        connection.sendall(json.dumps(opening).encode() + b"\n")
        for line in incoming:
            if meter.closed or meter.cancel.is_set():
                break
            call = json.loads(line)
            result = request.channel.call(call["name"], call["arguments"])
            data = result.model_dump_json().encode()
            if request.runner_info:
                meter.journal.emit("assignment_tool", assignment_id=request.assignment_id,
                                   name=call["name"], ok=result.ok,
                                   provenance_id=result.provenance_id,
                                   result_sha256=hashlib.sha256(data).hexdigest())
            connection.sendall(data + b"\n")


def _serve(connection: socket.socket, serve: Callable, invalid: Event, cancel: Event) -> None:
    with connection, suppress(ConnectionError):
        try:
            serve(connection)
        except (ValueError, TypeError, KeyError):
            invalid.set()
            cancel.set()


class SupervisedRunner:
    """The host supplies a trusted command, runtime files and a route with an input bound."""

    def __init__(self, argv: Sequence[str], *, runtime: tuple[Path, ...], base: str, key: str,
                 input_bound: Callable[[dict], int], timeout: float):
        self.argv = list(argv)
        self.runtime = runtime
        self.base, self.key = base, key
        self.input_bound = input_bound
        self.timeout = timeout

    def run(self, request: RoleRequest, cancel: Event) -> RoleResult:
        meter = AssignmentMeter(request, request.journal, cancel, self.input_bound)
        token = secrets.token_urlsafe()
        relay = Relay({"assigned": self.base}, {"assigned": self.key}, token, "",
                      Ceiling(0, 0), meter=meter)
        invalid = Event()
        workers = []
        until = None

        def stop():
            nonlocal until
            if until is None:
                until = time.monotonic() + CANCEL_SECONDS - POLL_SECONDS
                relay.token = ""
                meter.close()
            return max(0, until - time.monotonic())

        try:
            with ExitStack() as stack:
                peers = []
                for serve in (lambda sock: _tools(sock, meter),
                              lambda sock: relay.handler()(sock, ("localhost", 0), None)):
                    host, peer = socket.socketpair()
                    stack.enter_context(host)
                    peers.append(stack.enter_context(peer).fileno())
                    worker = Thread(target=_serve, args=(host, serve, invalid, cancel), daemon=True)
                    worker.start()
                    workers.append(worker)
                status, output = self._launch(request, cancel, peers, token, stop)
        except OSError:
            status, output = "launch", b""
        except Exception as exc:
            status, output = f"supervisor: {type(exc).__name__}", b""
        finally:
            stop()
            for worker in reversed(workers):
                worker.join(stop())
        if invalid.is_set():
            status = "protocol"
        elif cancel.is_set():
            status = "INTERRUPTED"
        result = RoleResult("failed", status, None, dict(meter.usage), request.assignment_id)
        if meter.limit:
            return RoleResult("limit", meter.limit, None, result.usage, request.assignment_id)
        if request.limits.deadline is not None and time.time() >= request.limits.deadline:
            return RoleResult("limit", "deadline", None, result.usage, request.assignment_id)
        if status:
            return result
        try:
            reply = json.loads(output)
            outcome, reason, text = reply["outcome"], reply["reason"], reply["final_text"]
            if (outcome not in ("completed", "waiting_for_person", "failed", "limit")
                    or not isinstance(reason, str) or outcome != "completed" and not reason
                    or outcome == "completed" and not isinstance(text, str)
                    or text is not None and text != meter.final_text):
                raise ValueError
        except (ValueError, KeyError, TypeError):
            return RoleResult("failed", "protocol", None, result.usage, request.assignment_id)
        return RoleResult(outcome, reason, text, result.usage, request.assignment_id)

    def _launch(self, request, cancel, peers, token, stop):
        with ExitStack() as stack:
            root = request.runtime_dir
            root.mkdir(mode=0o700)
            stack.callback(_remove_state, root)
            cwd = root / "work"
            cwd.mkdir()
            read = (Path(self.argv[0]), Path("/usr/bin/env"), Path("/lib"), Path("/lib64"),
                    Path("/etc/ld.so.cache"), *self.runtime)
            if any(request.study.is_relative_to(path.resolve())
                   or path.resolve().is_relative_to(request.study) for path in read):
                return "runtime_scope", b""
            policy = root / "policy"
            policy.write_text(Allowlist(read=read, write=(cwd,)).to_json())
            command = wrapped(self.argv, str(policy), {"HOME": str(cwd), "TMPDIR": str(cwd)})
            control, signal = os.pipe()
            reaper = Path(__file__).with_name("_reaper.py")
            try:
                child = subprocess.Popen(
                    [sys.executable, "-I", "-S", str(reaper), str(control), *command],
                    start_new_session=True, env={}, cwd=cwd, pass_fds=(control, *peers),
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
            except BaseException:
                os.close(signal)
                raise
            finally:
                os.close(control)
            stack.callback(child.stdout.close)
            stack.callback(child.stdin.close)
            try:
                payload = json.dumps({"tools": peers[0], "relay": peers[1],
                                      "token": token}).encode()
                until = time.monotonic() + self.timeout
                while not cancel.is_set():
                    if time.monotonic() >= until:
                        return "timeout", b""
                    try:
                        output, _ = child.communicate(payload, timeout=POLL_SECONDS)
                        return "exit" if child.returncode else "", output
                    except subprocess.TimeoutExpired:
                        payload = None
                return "INTERRUPTED", b""
            finally:
                os.close(signal)
                child.wait(timeout=stop())
