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
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

#: raised when a call runs past its timeout
TimeoutExpired = subprocess.TimeoutExpired


@dataclass(frozen=True)
class Completed:
    """What a quick engine call answered: the command as run, its exit status, its output."""

    args: list[str]
    returncode: int
    stdout: str = ""
    stderr: str = ""


class Port(Protocol):
    """Answers a quick engine call in place of running it."""

    def __call__(self, engine: str, argv: list[str], cwd: Path, stdin: str | None,
                 env: dict[str, str] | None, timeout: float) -> Completed: ...


def run(ctx, engine: str, argv: list, cwd: Path | None = None, stdin: str | None = None,
        env: dict[str, str] | None = None, timeout: float = 600) -> Completed:
    """Run ``argv`` (its first word the engine's binary) in ``cwd`` (the current directory
    when None) and wait for it.

    ``engine`` names what the binary is: an engine (``gromacs``, ``mimicpy``, ``acpype``,
    ``obabel``), ``git``, or the researcher's ``script``. Raises ``subprocess.TimeoutExpired``
    past ``timeout`` and ``OSError`` when the binary cannot be started, as running it
    directly would."""
    argv = [str(a) for a in argv]
    port = getattr(ctx, "process", None)
    if port is not None:
        return port(engine, argv, Path(cwd or Path.cwd()), stdin, env, timeout)
    # a byte that is not UTF-8 (an engine's log, a script's output) is read as a stand-in
    # character, never a failure of the call
    proc = subprocess.run(argv, cwd=cwd, input=stdin, env=env,  # noqa: S603
                          capture_output=True, encoding="utf-8", errors="replace",
                          timeout=timeout)
    return Completed(argv, proc.returncode, proc.stdout, proc.stderr)
