"""Local backend: detached subprocesses that survive harness restarts.

The job is wrapped in ``sh -c '...; echo $? > .exit'`` launched in its own
session (setsid). State is derived from files, not from a parent process:

- ``<run>/.pid``   — process-group leader pid, written at submit
- ``<run>/.exit``  — exit code sentinel, written when the command finishes

so the MCP server can restart and still poll correctly.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import uuid
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path

from myrmidon.core.provenance import shquote
from myrmidon.execution import receipt
from myrmidon.execution.backend import (
    BackendKind,
    CancelResult,
    ChainDep,
    ExecutionBackend,
    JobSpec,
    JobState,
    JobStatus,
    confined,
    scan_lines,
)

#: exit code written when an afterok dependency finished unsuccessfully — the
#: dependent job is skipped, and poll() reports it FAILED with this code.
DEP_FAILED_EXIT = 78


class LocalBackend(ExecutionBackend):
    name = "local"

    #: the processors every process of a job is held to; None, any this machine has
    _cpus: frozenset[int] | None = None

    def __init__(self, mpirun: str = "mpirun"):
        self.mpirun = mpirun

    def _limit(self, spec: JobSpec, run_dir: Path) -> str:
        """A line that ends the job at a limit of its own, before its run; "" for none."""
        return ""

    def _stopped(self, run_dir: Path) -> str:
        """What the exit record says of a job a signal ended (a shell command's output)."""
        return "echo cancelled"

    def _run_dir(self, spec: JobSpec, handle: str) -> Path:
        return Path(spec.cwd) / f".run-{handle}"

    def _decorate(self, argv: list[str], mpi_ranks: int | None) -> str:
        if mpi_ranks:
            argv = [self.mpirun, "-np", str(mpi_ranks), *argv]
        return " ".join(shquote(a) for a in argv)

    def dep_for(self, spec: JobSpec, handle: str) -> ChainDep:
        return ChainDep(handle=handle, exit_sentinel=self._run_dir(spec, handle) / ".exit")

    def submit_with_deps(
        self, spec: JobSpec, deps: list[ChainDep], mode: str = "ok"
    ) -> str:
        """Chain locally by waiting on predecessor exit sentinels.

        The wait/guard preamble runs inside the detached job itself, so the
        harness never blocks. In ``ok`` mode a failed predecessor makes this
        job skip with exit code ``DEP_FAILED_EXIT`` (mirroring SLURM afterok
        holding the dependent job).
        """
        sentinels = [d.exit_sentinel for d in deps]
        if any(s is None for s in sentinels):
            raise ValueError("local chain deps need exit sentinels (use dep_for)")
        waits = [
            f"until [ -f {shquote(str(s))} ]; do sleep 1; done" for s in sentinels
        ]
        guards = []
        if mode == "ok":
            guards = [
                f'[ "$(cat {shquote(str(s))})" = "0" ] || '
                f"{{ echo {DEP_FAILED_EXIT} > __EXIT__; exit {DEP_FAILED_EXIT}; }}"
                for s in sentinels
            ]
        preamble = "; ".join(waits + guards)
        return self.submit(spec, preamble=preamble)

    def submit(self, spec: JobSpec, preamble: str | None = None) -> str:
        handle = uuid.uuid4().hex[:8]
        run_dir = self._run_dir(spec, handle)
        run_dir.mkdir(parents=True, exist_ok=True)
        cwd = Path(spec.cwd)
        exit_file = shquote(str(run_dir / ".exit"))
        cmd = self._decorate(confined(spec), spec.mpi_ranks)
        before, after = receipt.wrap(spec.receipt, spec.receipt_inputs, handle)
        # the guard (which must write the real sentinel of THIS submission) waits on the
        # dependencies; the receipt hashes the inputs once they are done, as the run reads them
        lead = "; ".join(part for part in (
            preamble.replace("__EXIT__", exit_file) if preamble else "", before) if part)
        # The outer sh backgrounds the job, records its pid, and exits; we reap
        # the outer immediately, and the job reparents to init — the harness
        # never accumulates zombie children, and the job survives our restart.
        if spec.coupled:
            # MiMiC-style: all programs start concurrently; the job fails if
            # any of them fails (first nonzero exit code wins).
            run = [f"{cmd} > {shquote(spec.stdout)} 2> {shquote(spec.stderr)} & p0=$!"]
            for i, cc in enumerate(spec.coupled, start=1):
                ccmd = self._decorate(cc.argv, cc.mpi_ranks)
                run.append(
                    f"{ccmd} > {shquote(cc.stdout)} 2> {shquote(cc.stderr)} & p{i}=$!"
                )
            n = len(spec.coupled)
            run.append("code=0")
            for i in range(n + 1):
                run.append(f"wait $p{i}; c=$?; [ $c -ne 0 ] && [ $code -eq 0 ] && code=$c")
            run.append("rc=$code")
        else:
            run = [f"{cmd} > {shquote(spec.stdout)} 2> {shquote(spec.stderr)}", "rc=$?"]
        # The wrapper reports termination from its own signal handler. Any normal
        # exit sentinel already written wins over a late signal.
        on_term = f"wait; [ -s {exit_file} ] || {self._stopped(run_dir)} > {exit_file}; exit 143"
        start_file = shquote(str(run_dir / ".started"))
        limit = self._limit(spec, run_dir)
        parts = [f"trap {shquote(on_term)} TERM", *([lead] if lead else []), f": > {start_file}",
                 *scan_lines(spec, run),
                 *(['kill -KILL "$watchdog" 2>/dev/null; wait "$watchdog"'] if limit else []),
                 *([after] if after else []), f"echo $rc > {exit_file}"]
        if limit:
            parts.insert(1, limit)
        inner = "(" + "\n".join(parts) + "\n)"
        wrapper = f"{inner} & echo $! > {shquote(str(run_dir / '.pid'))}"
        env = {**os.environ, **spec.launch_env}
        cpus = self._cpus
        proc = subprocess.Popen(  # noqa: S603
            ["sh", "-c", wrapper],
            cwd=cwd,
            env=env,
            start_new_session=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            preexec_fn=(lambda: os.sched_setaffinity(0, cpus)) if cpus else None,  # noqa: PLW1509
        )
        (run_dir / ".pgid").write_text(str(proc.pid))
        proc.wait()  # outer sh exits as soon as the job is backgrounded
        return handle

    def poll(self, handle: str, spec: JobSpec, *, timeout: float = 60) -> JobStatus:
        run_dir = self._run_dir(spec, handle)
        status = self._poll(run_dir)
        now = datetime.now(UTC)
        status.source = self.name
        status.observed_at = now.isoformat()
        status.native_state = status.state.value
        if status.state is not JobState.RUNNING:
            status.unavailable_reason = "not_running"
            return status
        limit = spec.resources.walltime_min * 60
        status.requested_limit_s = status.effective_limit_s = limit
        try:
            status.execution_s = now.timestamp() - (run_dir / ".started").stat().st_mtime
        except FileNotFoundError:
            status.unavailable_reason = "missing_execution_start"
        else:
            if status.execution_s < 0:
                status.unavailable_reason = "invalid_execution_time"
            elif limit <= 0:
                status.unavailable_reason = "invalid_effective_limit"
        return status

    def _poll(self, run_dir: Path) -> JobStatus:
        exit_file = run_dir / ".exit"
        if status := _exit_status(exit_file):
            return status
        pid_file = run_dir / ".pid"
        if not pid_file.exists():
            return JobStatus(state=JobState.UNKNOWN, detail="no pid file — never submitted?")
        try:
            pid = int(pid_file.read_text().strip())
        except ValueError:
            pid = 0
        if pid <= 1:
            return JobStatus(state=JobState.UNKNOWN, detail="unreadable pid file")
        if _alive(pid):
            return JobStatus(state=JobState.RUNNING)
        # The wrapper may have written the exit record since the first read.
        return _exit_status(exit_file) or JobStatus(
            state=JobState.FAILED,
            detail="process gone without exit sentinel (killed or machine rebooted)",
        )

    def elapsed_s(self, handle: str, spec: JobSpec) -> float | None:
        """From the pid file to the exit sentinel, by their modification times."""
        run_dir = self._run_dir(spec, handle)
        pid_file, exit_file = run_dir / ".pid", run_dir / ".exit"
        if not (pid_file.exists() and exit_file.exists()):
            return None
        return max(0.0, exit_file.stat().st_mtime - pid_file.stat().st_mtime)

    def cancel(self, handle: str, spec: JobSpec) -> CancelResult:
        run_dir = self._run_dir(spec, handle)
        if (run_dir / ".exit").exists():
            return CancelResult(disposition="unknown", message="The local job has an exit record.")
        try:
            pgid = int((run_dir / ".pgid").read_text().strip())
            pid = int((run_dir / ".pid").read_text().strip())
            if min(pid, pgid) <= 1 or os.getpgid(pid) != pgid:
                raise ValueError("process group does not match the job")
            os.killpg(pgid, signal.SIGTERM)
        except PermissionError as exc:
            return CancelResult(disposition="refused",
                                message="Permission to signal the job was denied.",
                                native_code=exc.errno, native_error=exc.strerror)
        except (OSError, ValueError) as exc:
            return CancelResult(disposition="unknown",
                                message="Could not confirm the local signal.",
                                native_code=getattr(exc, "errno", None),
                                native_error=getattr(exc, "strerror", None) or type(exc).__name__)
        return CancelResult(disposition="accepted", message="Sent a termination signal to the job.")


LOCAL = BackendKind("local", lambda config: LocalBackend(mpirun=config.mpirun_bin))


class SessionBackend(LocalBackend):
    """A stage's run in the session (``execution/backend.py::place``): a local job held to
    the session's processors and ended at its walltime, which the envelope bounds. Its end
    by that limit is recorded as a timeout, as a scheduler's is."""

    name = "session"

    def __init__(self, mpirun: str = "mpirun", cpus: frozenset[int] | None = None):
        super().__init__(mpirun)
        self._cpus = cpus

    def limit_s(self, spec: JobSpec) -> float:
        """The seconds the run may take: its walltime."""
        return spec.resources.walltime_min * 60

    def _limit(self, spec: JobSpec, run_dir: Path) -> str:
        # the job's own group is signalled; the wrapper's trap writes the exit record once
        # every program has ended, reading the mark that the limit stopped it
        # Sleep in the watchdog itself, so terminating it leaves no child sleep running.
        timer = ("import os, signal, sys, time; from pathlib import Path\n"
                 "time.sleep(float(sys.argv[1]))\n"
                 "Path(sys.argv[2]).touch()\n"
                 "os.killpg(0, signal.SIGTERM)")
        return (f"{shquote(sys.executable)} -c {shquote(timer)} {self.limit_s(spec):g} "
                f"{shquote(str(run_dir / '.timeout'))} & watchdog=$!")

    def _stopped(self, run_dir: Path) -> str:
        mark = shquote(str(run_dir / ".timeout"))
        return f"if [ -e {mark} ]; then echo timeout; else echo cancelled; fi"

    def kill(self, handle: str, spec: JobSpec) -> None:
        """End a run that is still going after its stop: every process of its group killed,
        and the run recorded as timed out."""
        run_dir = self._run_dir(spec, handle)
        with suppress(OSError, ValueError):  # a group already gone has nothing to kill
            os.killpg(int((run_dir / ".pgid").read_text().strip()), signal.SIGKILL)
        exit_file = run_dir / ".exit"
        if not exit_file.exists() or not exit_file.read_text().strip():
            exit_file.write_text("timeout\n")


def _exit_status(exit_file: Path) -> JobStatus | None:
    try:
        value = exit_file.read_text().strip()
        if value == "cancelled":
            return JobStatus(state=JobState.CANCELLED, exit_signal=signal.SIGTERM)
        if value == "timeout":
            return JobStatus(state=JobState.TIMEOUT, exit_signal=signal.SIGTERM)
        code = int(value)
    except FileNotFoundError:
        return None
    except ValueError:
        return JobStatus(state=JobState.UNKNOWN, detail="unreadable exit sentinel")
    return JobStatus(state=JobState.COMPLETED if code == 0 else JobState.FAILED, exit_code=code)


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True
