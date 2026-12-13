"""A backend that books no compute: each job's outcome is stated, and the engine that owns the
job writes the files a run with that outcome leaves.

A simulated job is seen running once, on the poll after its submission: it starts, and the
node receipt hashes its inputs as a job script's first line does. On the next poll it lands:
the engine's run writer (``EngineAdapter.simulate``) writes into the job's directory what its
collectors read, marked synthetic, the receipt records how it ended, and the job reports the
outcome's state from then on. The state lives beside the job (``.<handle>.simulated.json`` in
its directory), so a later session polls the same job as it would a scheduler's.

    submit  ──► recorded, nothing runs
    poll    ──► RUNNING once ──► the outcome lands ──► COMPLETED / FAILED / TIMEOUT
    elapsed ──► the seconds the outcome states it ran: 0 unless told, its walltime when timed out
"""

from __future__ import annotations

import fcntl
import itertools
import json
import os
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from myrmidon.core.observation import JobState
from myrmidon.execution import receipt
from myrmidon.execution.backend import CancelResult, ChainDep, ExecutionBackend, JobSpec, JobStatus


def _now() -> datetime:
    return datetime.now(UTC)


@dataclass(frozen=True)
class Completed:
    """The run went to its end; with ``log``, on the words of a real engine log of a run that
    ended so (a wavefunction stopped at its iteration cap, which exits as a success), after
    ``elapsed_s`` seconds."""

    log: Path | None = None
    elapsed_s: float = 0.0


@dataclass(frozen=True)
class Failed:
    """The run stopped on an error after ``elapsed_s`` seconds: ``log`` is a real engine log
    of such a stop, which the run leaves as its own."""

    log: Path
    elapsed_s: float = 0.0


@dataclass(frozen=True)
class TimedOut:
    """The scheduler stopped the run at its walltime, ``fraction`` of the way through."""

    fraction: float = 0.5


Outcome = Completed | Failed | TimedOut

#: a run writer: (the job, its outcome) -> the run's exit code, or None for a job that is not
#: its engine's
Writer = Callable[[JobSpec, Outcome], int | None]


def simulated_runs(ctx):
    """``ctx`` with every booked run simulated (``--mock``): its engines as this machine
    found them, so preparation is real, and nothing booked."""
    from dataclasses import replace

    return replace(ctx, backend=SimulatedBackend())


def _writers() -> list[Writer]:
    from myrmidon.engines.registry import adapters

    return [a.simulate for a in adapters() if a.simulate is not None]


class SimulatedBackend(ExecutionBackend):
    """Jobs whose outcome ``outcomes`` states (every one completes unless told otherwise),
    their files written by the engine that owns each.

    By default a job lands on the poll after it starts. Set ``run_for_s`` to keep it
    running for that many seconds of ``clock`` time, independently of terminal accounting.
    """

    name = "simulated"
    _counter = itertools.count(1)

    def __init__(self, outcomes: Callable[[JobSpec], Outcome] = lambda spec: Completed(),
                 writers: list[Writer] | None = None, *, cancel_delay_polls: int | None = 0,
                 refuse_cancel: bool = False, clock: Callable[[], datetime] = _now,
                 run_for_s: float = 0.0):
        # None lets the scheduled outcome land after the request is accepted.
        self.cancel_delay_polls = cancel_delay_polls
        self.refuse_cancel = refuse_cancel
        self.outcomes = outcomes
        self._own_writers = writers
        self.clock = clock
        self.run_for_s = run_for_s

    def _state_file(self, handle: str, spec: JobSpec) -> Path:
        return Path(spec.cwd) / f".{handle}.simulated.json"

    @contextmanager
    def _locked(self, handle: str, spec: JobSpec):
        try:
            file = self._state_file(handle, spec).open()
        except FileNotFoundError:
            yield
            return
        with file:
            fcntl.flock(file, fcntl.LOCK_EX)
            yield

    def _read(self, handle: str, spec: JobSpec) -> dict:
        try:
            return json.loads(self._state_file(handle, spec).read_text())
        except (OSError, ValueError):
            return {}

    def _write(self, handle: str, spec: JobSpec, state: dict) -> None:
        self._state_file(handle, spec).write_text(json.dumps(state))

    def submit(self, spec: JobSpec) -> str:
        Path(spec.cwd).mkdir(parents=True, exist_ok=True)
        handle = f"sim-{os.getpid()}-{next(self._counter)}"
        self._write(handle, spec, {"state": JobState.QUEUED.value,
                                   "spec": spec.model_dump(mode="json")})
        return handle

    def dep_for(self, spec: JobSpec, handle: str) -> ChainDep:
        return ChainDep(handle=handle, exit_sentinel=self._state_file(handle, spec))

    def submit_with_deps(self, spec: JobSpec, deps: list[ChainDep], mode: str = "ok") -> str:
        """Queued until each of ``deps`` has landed, as a scheduler holds it; with ``ok``,
        cancelled when one of them did not complete."""
        handle = self.submit(spec)
        state = self._read(handle, spec)
        state.update(after=[str(d.exit_sentinel) for d in deps], mode=mode)
        self._write(handle, spec, state)
        return handle

    def _waiting(self, state: dict) -> JobState | None:
        """QUEUED while a job this one waits on has not landed (each moved on as a scheduler
        would), CANCELLED when an ``ok`` dependency did not complete, None when it may
        start."""
        ended = []
        for path in state.get("after", []):
            try:
                with Path(path).open() as file:
                    fcntl.flock(file, fcntl.LOCK_SH)
                    before = json.load(file)
            except (OSError, ValueError):  # a dependency nothing holds never completes
                ended.append(JobState.UNKNOWN)
                continue
            held = JobSpec.model_validate(before["spec"])
            landed = self.poll(Path(path).name.split(".")[1], held).state
            if not landed.terminal:
                return JobState.QUEUED
            ended.append(landed)
        if state.get("mode", "ok") == "ok" and any(s is not JobState.COMPLETED for s in ended):
            return JobState.CANCELLED
        return None

    def poll(self, handle: str, spec: JobSpec, *, timeout: float = 60) -> JobStatus:
        with self._locked(handle, spec):
            now = self.clock()
            status = self._poll(handle, spec, now)
            status.source = self.name
            status.observed_at = now.isoformat()
            status.native_state = status.state.value
            if status.state is not JobState.RUNNING:
                status.unavailable_reason = "not_running"
            return status

    def _poll(self, handle: str, spec: JobSpec, now: datetime) -> JobStatus:
        state = self._read(handle, spec)
        if not state:  # a job this backend never booked: no scheduler here holds it
            return JobStatus(state=JobState.UNKNOWN, detail="no simulated job by this handle")
        current = JobState(state["state"])
        started_at = state.get("started_at")
        elapsed = (now - datetime.fromisoformat(started_at)).total_seconds() if started_at else None
        limit = spec.resources.walltime_min * 60
        running = JobStatus(state=JobState.RUNNING, execution_s=elapsed,
                            effective_limit_s=limit, requested_limit_s=limit)
        if elapsed is None:
            running.unavailable_reason = "missing_execution_start"
        elif elapsed < 0:
            running.unavailable_reason = "invalid_execution_time"
        elif limit <= 0:
            running.unavailable_reason = "invalid_effective_limit"
        if not current.terminal and (delay := state.get("cancel_polls")) is not None:
            if delay <= 0:
                current = JobState.CANCELLED
                state = {**state, "state": current.value}
            else:
                current = JobState.RUNNING
                state = {**state, "state": current.value, "cancel_polls": delay - 1}
            self._write(handle, spec, state)
            return running if current is JobState.RUNNING else JobStatus(state=current)
        if current is JobState.QUEUED:
            held = self._waiting(state)
            if held is not None:
                if held is JobState.CANCELLED:
                    self._write(handle, spec, {**state, "state": held.value})
                return JobStatus(state=held)
            # it starts: the node hashes what it reads
            receipt.started(spec.receipt, spec.receipt_inputs, Path(spec.cwd),
                            now.strftime("%Y-%m-%dT%H:%M:%SZ"))
            self._write(handle, spec, {**state, "state": JobState.RUNNING.value,
                                       "started_at": now.isoformat()})
            return running.model_copy(update={
                "execution_s": 0.0, "unavailable_reason": None if limit > 0 else
                "invalid_effective_limit",
            })
        if current is JobState.RUNNING:
            if elapsed is not None and self.run_for_s > 0 and elapsed < self.run_for_s:
                return running
            outcome = self.outcomes(spec)
            code = self._land(spec, outcome)
            receipt.finished(spec.receipt, spec.receipt_inputs, handle,
                             self.clock().strftime("%Y-%m-%dT%H:%M:%SZ"), code)
            landed = (JobState.TIMEOUT if isinstance(outcome, TimedOut)
                      else JobState.COMPLETED if code == 0 else JobState.FAILED)
            elapsed = (spec.resources.walltime_min * 60.0 if isinstance(outcome, TimedOut)
                        else outcome.elapsed_s)
            state = {**state, "state": landed.value, "exit_code": code, "elapsed_s": elapsed}
            self._write(handle, spec, state)
        return JobStatus(state=JobState(state["state"]), exit_code=state.get("exit_code"),
                         detail=state.get("detail"))

    def _land(self, spec: JobSpec, outcome: Outcome) -> int:
        for write in self._own_writers if self._own_writers is not None else _writers():
            code = write(spec, outcome)
            if code is not None:
                return code
        raise ValueError(f"no engine here simulates the job {' '.join(spec.argv[:3])}")

    def cancel(self, handle: str, spec: JobSpec) -> CancelResult:
        with self._locked(handle, spec):
            state = self._read(handle, spec)
            if not state or JobState(state["state"]).terminal:
                return CancelResult(disposition="unknown", message="No live simulated job found.")
            if self.refuse_cancel:
                return CancelResult(disposition="refused",
                                    message="Simulated cancellation was refused.")
            self._write(handle, spec, {**state, "cancel_polls": self.cancel_delay_polls})
        return CancelResult(disposition="accepted", message="Simulated cancellation was requested.")

    def elapsed_s(self, handle: str, spec: JobSpec) -> float | None:
        """What the job's outcome states it ran, once it has landed."""
        with self._locked(handle, spec):
            return self._read(handle, spec).get("elapsed_s")
