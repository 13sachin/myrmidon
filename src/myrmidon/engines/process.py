"""The one port every quick engine call goes through.

An engine call is either quick (prepare, compile, inspect: ``pdb2gmx``, ``grompp``,
``make_ndx``, ``dump``, ``obabel``, ``acpype``, ``prepqm``, ...) or booked (a run that takes
compute, submitted through an ``ExecutionBackend``). A quick call runs here, synchronously,
and answers with what the engine printed and its exit status.

Where the answer comes from is the context's: with ``ctx.process`` unset the engine runs as a
subprocess; set, the call is handed to it, with the same arguments, and its answer is taken
as the engine's. A unit test sets it to a function that answers the call: it records what it
was given and returns real engine output kept in tests/fixtures/.
"""

from __future__ import annotations

import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

#: raised when a call runs past its timeout
TimeoutExpired = subprocess.TimeoutExpired
Input = str | Callable[[str], str | None] | None


@dataclass(frozen=True)
class Completed:
    """What a quick engine call answered: the command as run, its exit status, its output."""

    args: list[str]
    returncode: int
    stdout: str = ""
    stderr: str = ""


class Port(Protocol):
    """Answers a quick engine call in place of running it."""

    def __call__(self, engine: str, argv: list[str], cwd: Path, stdin: Input,
                 env: dict[str, str] | None, timeout: float) -> Completed: ...


def run(ctx, engine: str, argv: list, cwd: Path | None = None, stdin: Input = None,
        env: dict[str, str] | None = None, timeout: float = 600,
        cpus: frozenset[int] | None = None) -> Completed:
    """Run ``argv`` (its first word the engine's binary) in ``cwd`` (the current directory
    when None) and wait for it, held to the processors ``cpus`` when given, every process
    it starts too.

    ``engine`` names what the binary is: an engine (``gromacs``, ``mimicpy``, ``acpype``,
    ``obabel``), ``git``, or the researcher's ``script``. Raises ``subprocess.TimeoutExpired``
    past ``timeout`` and ``OSError`` when the binary cannot be started, as running it
    directly would."""
    argv = [str(a) for a in argv]
    port = getattr(ctx, "process", None)
    if port is not None:
        return port(engine, argv, Path(cwd or Path.cwd()), stdin, env, timeout)
    if callable(stdin):
        return _interactive(argv, cwd, stdin, env, timeout)
    # a byte that is not UTF-8 (an engine's log, a script's output) is read as a stand-in
    # character, never a failure of the call. The call runs as a process group of its own,
    # so a timeout ends whatever it started too (acpype's sqm, a script's children)
    import os

    held = (lambda: os.sched_setaffinity(0, cpus)) if cpus else None
    with subprocess.Popen(argv, cwd=cwd, env=env, start_new_session=True,  # noqa: S603
                          stdin=subprocess.PIPE if stdin is not None else subprocess.DEVNULL,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          encoding="utf-8", errors="replace",
                          preexec_fn=held) as proc:  # noqa: PLW1509
        try:
            out, err = proc.communicate(stdin, timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            # No data lost: Cleanup then rethrow; exception and output remain observable.
            _end_group(proc)
            out, err = proc.communicate()
            raise subprocess.TimeoutExpired(argv, timeout, output=out, stderr=err) from exc
        except BaseException:  # an interrupt leaves nothing it started running
            # No data lost: Cleanup then rethrow; exception and output remain observable.
            _end_group(proc)
            raise
    return Completed(argv, proc.returncode, out, err)


def _interactive(argv: list[str], cwd: Path | None, answer: Callable[[str], str | None],
                 env: dict[str, str] | None, timeout: float) -> Completed:
    """One process with output-driven input; combined output preserves prompt order.

    A terminal output descriptor makes C stdio flush menu lines before waiting for
    input. Input stays a pipe, so replies are not echoed back into the prompt reader.
    """
    import codecs
    import errno
    import os
    import pty
    import selectors
    import time

    master, slave = pty.openpty()
    output = []
    deadline = time.monotonic() + timeout
    decoder = codecs.getincrementaldecoder("utf-8")("replace")
    try:
        with subprocess.Popen(argv, cwd=cwd, env=env, start_new_session=True,  # noqa: S603
                              stdin=subprocess.PIPE, stdout=slave, stderr=slave) as proc:
            os.close(slave)
            slave = -1
            try:
                with selectors.DefaultSelector() as selector:
                    selector.register(master, selectors.EVENT_READ)
                    while True:
                        remaining = deadline - time.monotonic()
                        if remaining <= 0 or not selector.select(remaining):
                            raise TimeoutExpired(argv, timeout, output="".join(output), stderr="")
                        try:
                            raw = os.read(master, 65536)
                        except OSError as exc:
                            # No data lost: only terminal EOF is normalized; other errors propagate.
                            if exc.errno != errno.EIO:  # PTY closes with EIO on Linux.
                                raise
                            raw = b""
                        chunk = decoder.decode(raw, final=not raw).replace("\r", "")
                        if chunk:
                            output.append(chunk)
                            reply = answer(chunk)
                            if reply:
                                proc.stdin.write(reply.encode("utf-8"))
                                proc.stdin.flush()
                        if not raw:
                            break
                proc.wait(timeout=max(0, deadline - time.monotonic()))
            except BaseException:
                # No data lost: cleanup preserves the original exception and timeout output.
                _end_group(proc)
                proc.wait()
                raise
        return Completed(argv, proc.returncode, "".join(output), "")
    finally:
        os.close(master)
        if slave >= 0:
            os.close(slave)


def _end_group(proc: subprocess.Popen) -> None:
    """Kill the process group a call started, and every process in it."""
    import os
    import signal

    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        # No data lost: Cleanup fallback kills the process; no parsed data.
        proc.kill()
