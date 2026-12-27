"""Run one assignment over private, already connected tool and inference sockets."""

import json
import os
import secrets
import socket
import subprocess
import sys
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import ExitStack, contextmanager, suppress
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
            if not call.get("offered", True):  # turned away by the client: no reply is read
                request.channel.unavailable(call["name"], call["arguments"])
                continue
            result = request.channel.call(call["name"], call["arguments"])
            connection.sendall(result.model_dump_json().encode() + b"\n")


def _serve(connection: socket.socket, serve: Callable, invalid: Event, cancel: Event) -> None:
    with connection, suppress(ConnectionError):
        try:
            serve(connection)
        except (ValueError, TypeError, KeyError):
            invalid.set()
            cancel.set()


def revocation(relay: Relay, meter: AssignmentMeter) -> Callable[[], float]:
    """A stop that ends the assignment's inference when first called, and gives the seconds
    left to end its process."""
    until = None

    def stop() -> float:
        nonlocal until
        if until is None:
            until = time.monotonic() + CANCEL_SECONDS - POLL_SECONDS
            relay.token = ""
            meter.close()
        return max(0, until - time.monotonic())

    return stop


def stopped(request: RoleRequest, meter: AssignmentMeter, status: str,
            error: str | None = None) -> RoleResult | None:
    """The result of an assignment which ended before its answer, for the first cause that
    applies: a cap, the deadline, then ``status``. None when nothing stopped it."""
    outcome, reason = "limit", meter.limit
    if not reason and request.limits.deadline is not None and (
            time.time() >= request.limits.deadline):
        reason = "deadline"
    if not reason:
        outcome, reason = "failed", status
    if not reason:
        return None
    return RoleResult(outcome, reason, None, dict(meter.usage), request.assignment_id,
                      error=error if outcome == "failed" else None)


class RuntimeScope(Exception):
    """The client's own files and the study lie one inside the other."""


@contextmanager
def confined(request: RoleRequest, argv: Sequence[str], runtime: Sequence[Path],
             stop: Callable[[], float], *, files: dict[str, str] | None = None,
             env: dict[str, str] | None = None, tcp: tuple[int, ...] = (),
             fds: Sequence[int] = ()) -> Iterator[subprocess.Popen]:
    """Run ``argv`` in a new directory holding ``files``, the only one it may write. It reads
    ``runtime`` and the system's libraries, and makes TCP connections to the ``tcp`` ports
    alone. Landlock rules name a port, not a host: the process may reach that port on any
    host the machine can reach, so what listens on it locally is not all it can talk to.
    ``env`` can hold a token: it is never on a command line, which other users can read. The
    whole process tree and the directory are gone on exit."""
    with ExitStack() as stack:
        root = request.runtime_dir
        root.mkdir(mode=0o700)
        stack.callback(_remove_state, root)
        cwd = root / "work"
        cwd.mkdir()
        for name, text in (files or {}).items():
            (cwd / name).write_text(text)
        read = (Path(argv[0]), Path("/usr/bin/env"), Path("/lib"), Path("/lib64"),
                Path("/etc/ld.so.cache"), *runtime)
        if any(request.study.is_relative_to(path.resolve())
               or path.resolve().is_relative_to(request.study) for path in read):
            raise RuntimeScope
        policy = root / "policy"
        policy.write_text(Allowlist(read=read, write=(cwd,), tcp=tcp).to_json())
        command = wrapped(list(argv), str(policy), {"HOME": str(cwd), "TMPDIR": str(cwd)})
        control, signal = os.pipe()
        reaper = Path(__file__).with_name("_reaper.py")
        try:
            child = subprocess.Popen(
                [sys.executable, "-I", "-S", str(reaper), str(control), *command],
                start_new_session=True, env=env or {}, cwd=cwd, pass_fds=(control, *fds),
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        except BaseException:
            os.close(signal)
            raise
        finally:
            os.close(control)
        stack.callback(child.stdout.close)
        stack.callback(child.stdin.close)
        try:
            yield child
        finally:
            os.close(signal)
            child.wait(timeout=stop())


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
        stop = revocation(relay, meter)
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
        except RuntimeScope:
            status, output = "runtime_scope", b""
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
        if result := stopped(request, meter, status):
            return result
        usage = dict(meter.usage)
        try:
            reply = json.loads(output)
            outcome, reason, text = reply["outcome"], reply["reason"], reply["final_text"]
            if (outcome not in ("completed", "waiting_for_person", "failed", "limit")
                    or not isinstance(reason, str) or outcome != "completed" and not reason
                    or outcome == "completed" and not isinstance(text, str)
                    or text is not None and text != meter.final_text):
                raise ValueError
        except (ValueError, KeyError, TypeError):
            return RoleResult("failed", "protocol", None, usage, request.assignment_id)
        return RoleResult(outcome, reason, text, usage, request.assignment_id)

    def _launch(self, request, cancel, peers, token, stop):
        with confined(request, self.argv, self.runtime, stop, fds=peers) as child:
            payload = json.dumps({"tools": peers[0], "relay": peers[1], "token": token}).encode()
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
