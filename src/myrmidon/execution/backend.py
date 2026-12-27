"""Execution backend contract, and where a call runs: in the session, or as a job.

Jobs are long-running; the agent loop must never block on one. ``submit``
returns a handle immediately; ``poll`` is cheap and side-effect free.

The machine config's ``[session]`` envelope says what the session — a login node, a
workstation's foreground — may carry: so many cores for so many minutes. A call whose
resources fit runs synchronously in the session and books nothing; one that does not, asks
for a GPU, or waits on tracked jobs is submitted and priced like any job. One stated policy
(``place``), read the same way by the gate, the run and a protocol's price.
"""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from math import isfinite
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from myrmidon.config import GPUProfile, MyrmidonConfig, SessionEnvelope
from myrmidon.core.observation import JobState
from myrmidon.errors import MyrmidonError


class SubmissionRejected(MyrmidonError):
    """The backend confirmed that it did not accept the job."""


class Resources(BaseModel):
    ntasks: int = 1
    cpus_per_task: int = 1
    gpus: int = 0
    gpu: GPUProfile | None = Field(default=None, exclude_if=lambda p: p is None)
    walltime_min: int = 60
    partition: str | None = None
    account: str | None = None


class CoupledCmd(BaseModel):
    """A second executable launched alongside the main argv (MiMiC: the MM
    partner program). Backends decorate with mpirun/srun per mpi_ranks."""

    argv: list[str]
    mpi_ranks: int | None = None
    stdout: str = "coupled.out"
    stderr: str = "coupled.err"


class JobSpec(BaseModel):
    attempt_id: str | None = None
    argv: list[str]
    cwd: Path
    env: dict[str, str] = Field(default_factory=dict)
    stdout: str = "job.out"
    stderr: str = "job.err"
    resources: Resources = Field(default_factory=Resources)
    mpi_ranks: int | None = None  # main argv runs under mpirun/srun with this many ranks
    coupled: list[CoupledCmd] | None = None  # MiMiC two-program launch
    #: run once in ``cwd`` before the program(s), on the batch host: a step that writes what
    #: they read; the job ends there when it fails
    prelude: list[str] | None = None
    #: directories under ``cwd``, one per point of a scan: the program(s) run in each in turn,
    #: launched as a single run's are, and the job fails when any point's run fails
    points: list[str] = Field(default_factory=list)
    #: files each point must hold for its run to start; a point without them is a failure, and
    #: never a launch that waits on a partner that cannot start
    point_reads: list[str] = Field(default_factory=list)
    #: the allowlist file a model-written command runs confined to (execution/sandbox.py):
    #: set for a script and nothing else, and only then is the command wrapped
    sandbox: str | None = None
    # the node receipt (execution/receipt.py): where it is written, and the files it hashes
    receipt: str | None = None
    receipt_inputs: list[str] = Field(default_factory=list)
    #: directory that holds per-study executor state for PSI/J submission recovery
    executor_work_dir: Path | None = None

    @property
    def launch_env(self) -> dict[str, str]:
        """Only an unconfined command passes its environment to the launcher."""
        return {} if self.sandbox else self.env


def confined(spec: JobSpec) -> list[str]:
    """The job's command as a backend writes it: a model-written one wrapped in the sandbox
    (``JobSpec.sandbox``), told of its job step only when it is several tasks of one; an
    engine's as it is."""
    if spec.sandbox is None:
        return spec.argv
    from myrmidon.execution.sandbox import wrapped

    return wrapped(spec.argv, spec.sandbox, spec.env,
                   alone=(spec.mpi_ranks or spec.resources.ntasks) == 1)


def scan_lines(spec: JobSpec, run: list[str]) -> list[str]:
    """A job's run commands as a backend writes them: the prelude first when there is one,
    then the run, in each point's directory when the job is a scan's. ``rc`` is the prelude's
    code when it fails (no point runs), else the first failing point's, every point run all
    the same."""
    from myrmidon.core.provenance import shquote

    if not spec.prelude and not spec.points:
        return run
    lines: list[str] = []
    if spec.prelude:
        lines += [" ".join(shquote(a) for a in spec.prelude), "rc=$?"]
    else:
        lines.append("rc=0")
    if not spec.points:
        return [*lines, 'if [ "$rc" -eq 0 ]; then', *run, "fi"]
    lines += ['if [ "$rc" -eq 0 ]; then', "base=$(pwd)", "failed=0"]
    present = " && ".join(f"[ -f {shquote(f)} ]" for f in spec.point_reads) or "true"
    for point in spec.points:
        lines += [f'cd "$base"/{shquote(point)}', f"if {present}; then", *run,
                  "else rc=1; fi",
                  'if [ "$rc" -ne 0 ] && [ "$failed" -eq 0 ]; then failed=$rc; fi']
    return [*lines, 'cd "$base"', "rc=$failed", "fi"]


class JobStatus(BaseModel):
    state: JobState
    exit_code: int | None = None
    exit_signal: int | None = None
    detail: str | None = None
    scheduler_exit_code: int | None = None
    scheduler_exit_source: str | None = None
    program_exit_code: int | None = None
    program_exit_source: str | None = None

    execution_s: float | None = None
    requested_limit_s: float | None = None
    effective_limit_s: float | None = None
    requested_cpus: int | None = None
    allocated_cpus: int | None = None
    source: str | None = None
    observed_at: str | None = None
    native_state: str | None = None
    unavailable_reason: str | None = None

    def elapsed_share(
        self, *, now: datetime, max_age_s: float,
    ) -> tuple[float | None, str | None]:
        """Return elapsed / booked seconds at ``now``, or the reason it is unavailable.

        Use the current attempt's successful refresh, no older than ``max_age_s``. A running
        job keeps executing after the poll, so the poll's execution time is carried forward
        to ``now``. Times are UTC ISO 8601 strings and ``now`` is timezone-aware.
        """
        if self.unavailable_reason:
            return None, self.unavailable_reason
        if self.state is not JobState.RUNNING:
            return None, "not_running"
        if self.observed_at is None:
            return None, "missing_observation_time"
        try:
            age = (now - datetime.fromisoformat(self.observed_at)).total_seconds()
        except (TypeError, ValueError):
            return None, "invalid_observation_time"
        if not isfinite(max_age_s) or not 0 <= age <= max_age_s:
            return None, "stale_observation"
        elapsed, effective, requested = (
            self.execution_s, self.effective_limit_s, self.requested_limit_s,
        )
        if elapsed is None or not isfinite(elapsed) or elapsed < 0:
            return None, "invalid_execution_time"
        if effective is None or not isfinite(effective) or effective <= 0:
            return None, "invalid_effective_limit"
        if effective != requested:
            return None, "conflicting_booking"
        share = (elapsed + age) / effective
        return (share, None) if isfinite(share) else (None, "invalid_elapsed_share")


class CancelResult(BaseModel):
    """What the backend knows about sending the request. Poll for the job outcome."""

    disposition: Literal["accepted", "refused", "unknown"]
    message: str
    native_code: int | None = None
    native_error: str | None = None


class ChainDep(BaseModel):
    """A dependency edge for chained submission: the predecessor's handle plus
    whatever the backend needs to observe its completion (SLURM: the handle is
    enough; local: the run-dir exit sentinel of the predecessor)."""

    handle: str
    exit_sentinel: Path | None = None


class ExecutionBackend(ABC):
    name: str

    @abstractmethod
    def submit(self, spec: JobSpec) -> str:
        """Start the job and return a backend handle immediately."""

    def reconcile(self, attempt_id: str, reserved_at: str) -> str | None:
        """The unique accepted handle for this reservation, if the backend knows it."""
        return None

    @abstractmethod
    def poll(self, handle: str, spec: JobSpec, *, timeout: float = 60) -> JobStatus:
        """Cheap state check; external processes must finish within timeout seconds."""

    @abstractmethod
    def cancel(self, handle: str, spec: JobSpec) -> CancelResult:
        """Request cancellation of a live job and report the request disposition."""

    def elapsed_s(self, handle: str, spec: JobSpec) -> float | None:
        """The seconds an ended job ran, as the backend accounts it (SLURM's accounting; local:
        from its start to its exit). None while the backend does not know. What that time
        is billed is `execution/jobs.py::billed_core_h`'s."""
        return None

    # -- chained submission (optional capability) --------------------------
    def dep_for(self, spec: JobSpec, handle: str) -> ChainDep:
        """Describe a submitted job as a dependency for a later submission."""
        return ChainDep(handle=handle)

    def submit_with_deps(
        self, spec: JobSpec, deps: list[ChainDep], mode: str = "ok"
    ) -> str:
        """Submit ``spec`` to start only after ``deps`` finish.

        ``mode`` is ``"ok"`` (predecessors must succeed; the job is skipped or
        held otherwise) or ``"any"`` (start once they are merely finished —
        the convention for early-exit continuation segments).
        Backends without dependency support raise.
        """
        raise NotImplementedError(f"backend {self.name!r} cannot chain jobs")


@dataclass(frozen=True)
class BackendKind:
    """A backend as it is registered under a name a configuration may state
    (``config.py::BUILT_IN_BACKENDS``, or an entry point of the group ``myrmidon.backends``)."""

    #: the resource family whose pricing, routing and machine-fit rules hold for its jobs:
    #: ``local`` (the cores of this machine) or ``slurm`` (a batch allocation)
    family: str
    #: the backend a session of this configuration submits through
    build: Callable[[MyrmidonConfig], ExecutionBackend]
    #: the optional dependency group of Myrmidon the backend imports, where it needs one
    extra: str | None = None


@dataclass(frozen=True)
class Placement:
    where: Literal["session", "job"]
    reason: str

    @property
    def in_session(self) -> bool:
        return self.where == "session"


def place(resources: Resources, envelope: SessionEnvelope, *, after: bool = False) -> Placement:
    """Session or job, and why, for a call asking for ``resources``."""
    cores = max(1, resources.ntasks) * max(1, resources.cpus_per_task)
    want = f"{cores} core(s) × {resources.walltime_min} min"
    have = f"{envelope.max_cores} core(s) × {envelope.max_minutes} min"
    if after:
        return Placement("job", "waits on tracked jobs, which only the scheduler orders")
    if resources.gpus:
        return Placement("job", "asks for a GPU, which the session has none of")
    if cores > envelope.max_cores or resources.walltime_min > envelope.max_minutes:
        return Placement("job", f"{want} exceeds the session envelope of {have}")
    return Placement("session", f"{want} fits the session envelope of {have}")


def session_cpus(envelope: SessionEnvelope) -> frozenset[int]:
    """The processors a run in the session is held to: the first ``max_cores`` of those
    this process may use."""
    return frozenset(sorted(os.sched_getaffinity(0))[:envelope.max_cores])
