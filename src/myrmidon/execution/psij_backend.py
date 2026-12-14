"""Optional PSI/J execution with native Slurm observations and durable local evidence."""

from __future__ import annotations

import errno
import json
import os
import re
import signal
import stat
import subprocess
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING, NamedTuple

from myrmidon.core.provenance import shquote
from myrmidon.errors import MyrmidonError
from myrmidon.execution import receipt
from myrmidon.execution.backend import (
    BackendKind,
    CancelResult,
    ChainDep,
    ExecutionBackend,
    JobSpec,
    JobState,
    JobStatus,
    SubmissionRejected,
    scan_lines,
)
from myrmidon.execution.slurm import SlurmBackend

if TYPE_CHECKING:
    import psij

    from myrmidon.config import MyrmidonConfig

_WAIT_AND_SUBMIT = "Wait for verified completion, then submit the next job separately."
_MISSING_EXTRA = "Install Myrmidon with the PSI/J extra using pip install 'myrmidon[psij]'."
_SAFE_PATH = re.compile(r"[a-zA-Z0-9_./+@%=,:-]+")
_ATTEMPT = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_-]*")
_ENV_NAME = re.compile(r"[a-zA-Z_][a-zA-Z0-9_]*")
_SHELL_STARTUP = {"BASH_ENV", "ENV", "SHELLOPTS", "BASHOPTS"}
_LOCAL_RECOVERY = ("Wait for the local launch evidence, then refresh this attempt on its "
                   "original host. If it stays missing, ask the researcher to reconcile the "
                   "attempt before submitting again.")


class _LocalAttempt(NamedTuple):
    handle: str
    wrapper_pid: int
    started_at: float
    boot_id: str
    process_start: str


class _LocalLaunchFailure(NamedTuple):
    handle: str
    exit_code: int | None
    ended_at: float


class PsijBackend(ExecutionBackend):
    def __init__(self, config: MyrmidonConfig):
        if config.backend not in {"psij-local", "psij-slurm"}:
            raise SubmissionRejected(f"Unsupported PSI/J backend {config.backend!r}.")
        try:
            import psij
        except ImportError as exc:
            raise SubmissionRejected(_MISSING_EXTRA) from exc
        self.name = config.backend
        self._config = config
        self._psij = psij
        self._slurm = SlurmBackend(config.slurm) if self.name == "psij-slurm" else None
        self._lock = Lock()
        self._executors: dict[Path, psij.JobExecutor] = {}
        self._jobs: dict[tuple[Path, str, str], psij.Job] = {}

    def _executor(self, work_dir: Path) -> psij.JobExecutor:
        with self._lock:
            if work_dir in self._executors:
                return self._executors[work_dir]
            if self._slurm:
                from myrmidon.execution.psij_slurm import create_executor

                executor = create_executor(work_dir)
            else:
                executor = self._psij.JobExecutor.get_instance(
                    "local", config=self._psij.JobExecutorConfig(work_directory=work_dir))
            self._executors[work_dir] = executor
            return executor

    def _validate(self, spec: JobSpec, *, after: bool = False) -> Path:
        if after:
            raise SubmissionRejected(f"{self.name} does not accept job dependencies. "
                                     f"{_WAIT_AND_SUBMIT}")
        if spec.points or spec.point_reads:
            raise SubmissionRejected(f"{self.name} does not accept scan jobs. "
                                     "Use the native backend or submit each point separately.")
        if spec.sandbox and (
            spec.coupled or spec.prelude or spec.mpi_ranks is not None
            or spec.resources.ntasks != 1
        ):
            raise SubmissionRejected("A confined job requires one task without MPI or a prelude.")
        if not spec.argv or (spec.prelude is not None and not spec.prelude):
            raise SubmissionRejected("Supply an executable for the job and any prelude.")
        if spec.attempt_id is not None and not _ATTEMPT.fullmatch(spec.attempt_id):
            raise SubmissionRejected("Use a valid job attempt identifier.")
        res = spec.resources
        if min(res.ntasks, res.cpus_per_task, res.walltime_min) < 1 or res.gpus < 0:
            raise SubmissionRejected("Set positive tasks, CPUs per task and walltime, "
                                     "and a nonnegative GPU count.")
        if self._slurm is None and (res.gpus or res.partition or res.account):
            raise SubmissionRejected("Use a Slurm backend for a GPU, partition or account request.")
        programs = [(spec.argv, spec.mpi_ranks, spec.stdout, spec.stderr)]
        programs += [(p.argv, p.mpi_ranks, p.stdout, p.stderr) for p in spec.coupled or []]
        if any(not argv or (ranks is not None and ranks < 1) for argv, ranks, _, _ in programs):
            raise SubmissionRejected("Supply an executable and a positive rank count per program.")
        ranks = sum(ranks or 1 for _, ranks, _, _ in programs)
        if ranks > res.ntasks or (spec.coupled and ranks != res.ntasks):
            raise SubmissionRejected("Match the program ranks to the requested task allocation.")
        if not self._slurm and not spec.cwd.is_dir():
            raise SubmissionRejected("Choose an existing working directory for the local job.")
        logs = []
        for _, _, out, err in programs:
            for name in (out, err):
                if not name or "\0" in name or name.endswith("/"):
                    raise SubmissionRejected("Use a file path for each stdout and stderr log.")
                target = spec.cwd / name
                try:
                    resolved = target.resolve()
                    if not self._slurm:
                        _check_local_log(target, resolved)
                except (OSError, RuntimeError) as exc:
                    raise SubmissionRejected(f"Cannot use log path {target}: {exc}") from exc
                logs.append(resolved)
        if len(set(logs)) != len(logs):
            raise SubmissionRejected("Use a distinct stdout and stderr path for each program.")
        if any(not _ENV_NAME.fullmatch(key) or "\0" in val for key, val in spec.env.items()):
            raise SubmissionRejected("Use shell environment names and values without NUL bytes.")
        if startup := _SHELL_STARTUP.intersection(spec.env):
            names = ", ".join(sorted(startup))
            raise SubmissionRejected(f"Remove shell startup overrides from the job environment: "
                                     f"{names}.")
        if spec.executor_work_dir is None:
            raise SubmissionRejected(f"Provide a persistent study work directory for {self.name}.")
        path = spec.executor_work_dir.resolve()
        if not _SAFE_PATH.fullmatch(str(path)):
            raise SubmissionRejected("Use a PSI/J executor directory without spaces or shell "
                                     "metacharacters, or use the native backend.")
        return path

    def validate_submission(self, spec: JobSpec, *, after: bool = False) -> None:
        work_dir = self._validate(spec, after=after)
        if self._slurm:
            self._job_spec(spec, work_dir / "validation")
        self._executor(work_dir)

    def _job_spec(self, spec: JobSpec, attempt_dir: Path) -> psij.JobSpec:
        # PSI/J's single launcher expands its redirect paths without shell quoting.
        # The wrapper redirects complex paths itself and owns each coupled program's log.
        redirects = spec.coupled or not all(_SAFE_PATH.fullmatch(path)
                                           for path in (spec.stdout, spec.stderr))
        job_spec = self._psij.JobSpec(
            name=spec.attempt_id, directory=spec.cwd.resolve(), launcher="single",
            executable="/bin/bash", arguments=[str(attempt_dir / "launch.sh")],
            stdout_path=attempt_dir / "launcher.out" if redirects else spec.stdout,
            stderr_path=attempt_dir / "launcher.err" if redirects else spec.stderr,
            environment={} if spec.sandbox else spec.env,
        )
        if self._slurm:
            from myrmidon.execution.psij_slurm import configure_slurm

            configure_slurm(job_spec, spec, self._config)
        else:
            res = spec.resources
            if spec.sandbox:
                # Only trusted utility lookup and HOME are needed before confinement.
                path = os.environ.get("PATH", os.defpath).split(os.pathsep)
                job_spec.inherit_environment = False
                job_spec.environment = {
                    "HOME": str(Path.home()),
                    "PATH": os.pathsep.join(p for p in path if Path(p).is_absolute()) or os.defpath,
                }
            job_spec.resources = self._psij.ResourceSpecV1(
                node_count=1, process_count=res.ntasks, cpu_cores_per_process=res.cpus_per_task)
            job_spec.attributes = self._psij.JobAttributes(
                duration=timedelta(minutes=res.walltime_min))
        return job_spec

    def _wrapper(self, spec: JobSpec, attempt_dir: Path) -> str:
        lines = ["#!/bin/bash"]
        if self._slurm:
            if self._config.env_script:
                env_script = str(self._config.env_script.expanduser())
                lines.append(f". {shquote(env_script)} || exit $?")
            if not spec.sandbox:
                lines.extend(f"export {name}={shquote(value)}" for name, value in spec.env.items())
            lines.append("export SRUN_CPUS_PER_TASK=${SLURM_CPUS_PER_TASK:-1}")
            job_id = "${SLURM_JOB_ID:-}"
        else:
            lines.extend(_local_start(attempt_dir))
            job_id = "${PPID}"

        before, after = receipt.wrap(spec.receipt, spec.receipt_inputs, job_id)
        if before:
            lines.append(before)
        if spec.coupled and self._slurm and self._config.slurm.coupled_launch == "multi-prog":
            run = self._slurm._render_multi_prog(
                spec, prefix=f".multiprog-{spec.attempt_id}", kill_on_bad_exit=True)
            run.append("rc=$?")
        elif spec.coupled:
            commands = [(spec.argv, spec.mpi_ranks, spec.stdout, spec.stderr)]
            commands.extend((p.argv, p.mpi_ranks, p.stdout, p.stderr) for p in spec.coupled)
            if self._slurm:
                lines.extend(_child_control(cancelled=False))
            run = _concurrent([
                f"{self._command(argv, (ranks or 1) if self._slurm else ranks)} "
                f"> {shquote(out)} 2> {shquote(err)}"
                for argv, ranks, out, err in commands
            ], attempt_dir)
        else:
            ranks = spec.mpi_ranks or (spec.resources.ntasks if self._slurm else None)
            argv = spec.argv
            if spec.sandbox:
                # Run the known bootstrap directly without Python startup hooks or cwd imports.
                # Apply the request's environment only after the bootstrap confines the process.
                # env treats any leading argument containing '=' as an assignment, even after --.
                if "=" in argv[0]:
                    argv = ["/bin/bash", "-c", 'exec -- "$@"', "job-payload", *argv]
                payload = ["/usr/bin/env", "--", *(f"{k}={v}" for k, v in spec.env.items()), *argv]
                argv = [sys.executable, "-I", "-S", str(Path(__file__).with_name("sandbox.py")),
                        "--policy", spec.sandbox, "--", *payload]
            command = self._command(argv, ranks)
            if not all(_SAFE_PATH.fullmatch(path) for path in (spec.stdout, spec.stderr)):
                command += f" > {shquote(spec.stdout)} 2> {shquote(spec.stderr)}"
            # Local cancellation signals the wrapper, which owns and reaps the command group.
            run = [command, "rc=$?"] if self._slurm else _one_child(command)
        if spec.prelude and not self._slurm:
            prelude = " ".join(shquote(arg) for arg in spec.prelude)
            lines += [*_one_child(prelude), 'if [ "$rc" -eq 0 ]; then', *run, "fi"]
        else:
            lines.extend(scan_lines(spec, run))
        if after:
            lines.append(after)
        if not self._slurm:
            lines.append('write_exit "$rc" || exit 1')
        return "\n".join([*lines, 'exit "$rc"', ""])

    def _command(self, argv: list[str], ranks: int | None) -> str:
        if self._slurm:
            argv = ["srun", f"--ntasks={ranks}", "--exact", *argv]
        elif ranks:
            argv = [self._config.mpirun_bin, "-np", str(ranks), *argv]
        return " ".join(shquote(arg) for arg in argv)

    def submit(self, spec: JobSpec) -> str:
        work_dir = self._validate(spec)
        if not spec.attempt_id:
            raise SubmissionRejected("Reserve an attempt before submitting a PSI/J job.")
        attempt_dir = work_dir / spec.attempt_id
        job_spec = self._job_spec(spec, attempt_dir)
        executor = self._executor(work_dir)
        try:
            attempt_dir.mkdir(parents=True, mode=0o700)
            (attempt_dir / "launch.sh").write_text(self._wrapper(spec, attempt_dir))
        except FileExistsError as exc:
            # Evidence may belong to a submission whose response was lost.
            repair = (_LOCAL_RECOVERY if not self._slurm else
                      "Reconcile the reservation before submitting again.")
            raise MyrmidonError(
                f"This attempt already has a PSI/J launch record. {repair}"
            ) from exc
        except OSError as exc:
            raise SubmissionRejected(f"Cannot write the PSI/J launch record: {exc}") from exc
        job = self._psij.Job(job_spec)
        if not self._slurm:
            def record_failure(job: psij.Job, status: psij.JobStatus) -> None:
                handle = job.native_id
                if (status.state is self._psij.JobState.FAILED and _native_id(handle)
                        and not (attempt_dir / "start").exists()):
                    path = attempt_dir / "launcher-failure.tmp"
                    path.write_text(json.dumps({"handle": handle, "exit_code": status.exit_code}))
                    path.replace(attempt_dir / "launcher-failure")

            job.set_job_status_callback(record_failure)
        try:
            executor.submit(job)
        except (self._psij.InvalidJobException, FileNotFoundError) as exc:
            raise SubmissionRejected(str(exc)) from exc
        except self._psij.SubmitException as exc:
            if self._slurm and self._slurm.confirms_rejection(exc.message):
                raise SubmissionRejected(exc.message) from exc
            if not self._slurm and isinstance(exc.exception, (FileNotFoundError, PermissionError)):
                raise SubmissionRejected(str(exc.exception)) from exc
            raise MyrmidonError(f"PSI/J could not confirm submission: {exc.message}") from exc
        handle = job.native_id
        if not _native_id(handle):
            raise MyrmidonError("PSI/J returned no valid native ID. Reconcile this reservation.")
        assert handle is not None
        with self._lock:
            self._jobs[(work_dir, spec.attempt_id, handle)] = job
        return handle

    def submit_with_deps(self, spec: JobSpec, deps: list[ChainDep], mode: str = "ok") -> str:
        raise SubmissionRejected(f"{self.name} does not accept job dependencies. "
                                 f"{_WAIT_AND_SUBMIT}")

    def reconcile(
        self, attempt_id: str, reserved_at: str, *, timeout: float | None = None,
    ) -> str | None:
        if self._slurm:
            options = {} if timeout is None else {"timeout": timeout}
            return self._slurm.reconcile(attempt_id, reserved_at, **options)
        return None

    def reconcile_spec(
        self, spec: JobSpec, reserved_at: str, *, timeout: float | None = None,
    ) -> str | None:
        if spec.attempt_id is None:
            return None
        if self._slurm:
            return self.reconcile(spec.attempt_id, reserved_at, timeout=timeout)
        directory = _attempt_dir(spec)
        if directory is None:
            return None
        reserved = datetime.fromisoformat(reserved_at).timestamp()
        if mark := _read_local_mark(directory):
            return mark.handle if mark.started_at >= reserved else None
        failure = _read_local_launch_failure(directory)
        return failure.handle if failure and failure.ended_at >= reserved else None

    def _attach(self, directory: Path, handle: str) -> None:
        key = (directory.parent, directory.name, handle)
        with self._lock:
            if key in self._jobs:
                return
        executor = self._executor(directory.parent)
        with self._lock:
            if key not in self._jobs:
                # The attach call establishes monitoring but does not refresh synchronously.
                from psutil import Error as ProcessError

                job = self._psij.Job()
                try:
                    executor.attach(job, handle)
                except (self._psij.InvalidJobException, self._psij.SubmitException,
                        OSError, ProcessError):
                    return
                self._jobs[key] = job

    def poll(self, handle: str, spec: JobSpec, *, timeout: float = 60) -> JobStatus:
        directory = _attempt_dir(spec)
        if directory is None or not _native_id(handle):
            return JobStatus(state=JobState.UNKNOWN, unavailable_reason="missing_attempt_identity")
        if timeout <= 0:
            return JobStatus(state=JobState.UNKNOWN, unavailable_reason="refresh_timeout")
        if not self._slurm:
            return self._poll_local(directory, handle, spec)

        deadline = time.monotonic() + timeout
        native = self._slurm.poll(handle, spec, timeout=timeout)
        if not native.state.terminal:
            if native.state is not JobState.UNKNOWN and time.monotonic() < deadline:
                self._attach(directory, handle)
            return native
        return self._verified_slurm_status(native, directory, handle, spec)

    def _verified_slurm_status(
        self, native: JobStatus, directory: Path, handle: str, spec: JobSpec,
    ) -> JobStatus:
        executor = self._executor(directory.parent)
        return _guard_slurm(native, executor.work_directory / f"{handle}.ec",
                            directory / "launch.sh", handle, spec)

    def _poll_local(self, directory: Path, handle: str, spec: JobSpec) -> JobStatus:
        now = datetime.now(UTC)
        status = JobStatus(state=JobState.UNKNOWN, source=self.name, observed_at=now.isoformat(),
                           unavailable_reason="missing_local_attempt_evidence")
        mark = _read_local_mark(directory)
        if mark is None:
            failure = _read_local_launch_failure(directory)
            if failure and failure.handle == handle:
                return status.model_copy(update={
                    "state": JobState.FAILED, "execution_s": 0.0, "exit_code": failure.exit_code,
                    "scheduler_exit_code": failure.exit_code,
                    "scheduler_exit_source": "psij_local_launcher",
                    "detail": "The PSI/J launcher exited before the job wrapper started.",
                    "unavailable_reason": "not_running",
                })
            # Missing or temporarily unreadable evidence cannot move a running job to queued.
            status.detail = _LOCAL_RECOVERY
            return status
        if mark.handle != handle:
            status.unavailable_reason = "allocation_identity_mismatch"
            return status
        exit_path = directory / "exit"
        exit_record = _read_exit(exit_path)
        if exit_record is not None:
            value, ended = exit_record
            status.execution_s = max(0.0, ended - mark.started_at)
            status.unavailable_reason = "not_running"
            if value == "cancelled":
                status.state = JobState.CANCELLED
            else:
                code = int(value)
                status.state = JobState.FAILED if code else JobState.COMPLETED
                status.exit_code = code
                status.program_exit_code = code
                status.program_exit_source = "psij_local_wrapper"
            return status
        if _live_wrapper(mark):
            self._attach(directory, handle)
            status.state = JobState.RUNNING
            status.requested_limit_s = status.effective_limit_s = spec.resources.walltime_min * 60
            status.execution_s = max(0.0, now.timestamp() - mark.started_at)
            status.unavailable_reason = None
        else:
            status.unavailable_reason = "missing_program_exit"
        return status

    def cancel(self, handle: str, spec: JobSpec) -> CancelResult:
        directory = _attempt_dir(spec)
        if directory and _native_id(handle):
            if self._slurm:
                try:
                    native = self._slurm.poll(handle, spec)
                except (MyrmidonError, OSError, subprocess.SubprocessError):
                    native = None
                if native and native.state in {JobState.QUEUED, JobState.RUNNING}:
                    return self._slurm.cancel(handle, spec)
            else:
                mark = _read_local_mark(directory)
                if mark and mark.handle == handle and not (directory / "exit").exists():
                    return _cancel_local(mark)
        return CancelResult(disposition="unknown", message="No matching live allocation was found.")

    def accounting(self, handle: str, spec: JobSpec) -> JobStatus | None:
        if self._slurm:
            directory = _attempt_dir(spec)
            if directory is None or not _native_id(handle):
                return None
            native = self._slurm.accounting(handle, spec)
            if native is None:
                return None
            status = self._verified_slurm_status(native, directory, handle, spec)
        else:
            status = self.poll(handle, spec)
        return status if status.state.terminal else None

    def elapsed_s(self, handle: str, spec: JobSpec) -> float | None:
        status = self.accounting(handle, spec)
        return status.execution_s if status else None


def _build(config: MyrmidonConfig) -> PsijBackend:
    return PsijBackend(config)


PSIJ_LOCAL = BackendKind("local", _build, extra="psij")
PSIJ_SLURM = BackendKind("slurm", _build, extra="psij")


def _check_local_log(target: Path, resolved: Path) -> None:
    if not target.parent.is_dir():
        raise SubmissionRejected(f"Create the log directory {target.parent} before submitting.")
    try:
        mode = target.stat().st_mode
    except FileNotFoundError as exc:
        if not resolved.parent.is_dir() or not os.access(resolved.parent, os.W_OK | os.X_OK):
            raise SubmissionRejected(
                f"Use an existing, writable log directory for {target}."
            ) from exc
    else:
        supported = stat.S_ISREG(mode) or (resolved == Path(os.devnull) and stat.S_ISCHR(mode))
        if not supported or not os.access(target, os.W_OK):
            raise SubmissionRejected(
                f"Use a writable regular file or {os.devnull} for log {target}."
            )


def _native_id(handle: str | None) -> bool:
    return bool(handle and len(handle) < 20 and handle.isascii()
                and handle.isdecimal() and int(handle) > 0)


def _attempt_dir(spec: JobSpec) -> Path | None:
    if spec.executor_work_dir and spec.attempt_id and _ATTEMPT.fullmatch(spec.attempt_id):
        return spec.executor_work_dir.resolve() / spec.attempt_id
    return None


def _read_exit(path: Path) -> tuple[str, float] | None:
    try:
        with path.open() as stream:
            value = stream.read().strip()
            ended = os.fstat(stream.fileno()).st_mtime
    except (OSError, UnicodeError):
        return None
    if value == "cancelled" or re.fullmatch(r"[0-9]{1,3}", value) and int(value) <= 255:
        return value, ended
    return None


def _guard_slurm(
    native: JobStatus, exit_path: Path, wrapper: Path, handle: str, spec: JobSpec,
) -> JobStatus:
    # Batch files are named by allocation ID. A copy left by an earlier owner
    # of a reused ID must predate this attempt's wrapper.
    try:
        submitted = wrapper.stat().st_mtime
    except OSError:
        submitted = None
    application = _read_exit(exit_path)
    code, source = None, None
    if (submitted is not None and application and application[1] >= submitted
            and application[0] != "cancelled"):
        code, source = int(application[0]), "psij_exit_file"
    # The receipt is additional evidence of what the application itself returned.
    # An inconsistent receipt and sidecar can never authorize success.
    if spec.receipt and spec.receipt_inputs:
        try:
            path = Path(spec.receipt) / receipt.EXECUTION
            with (spec.cwd / path).open() as stream:
                record = json.load(stream)
                written = os.fstat(stream.fileno()).st_mtime
            if (submitted is not None and written >= submitted and isinstance(record, dict)
                    and record.get("job") == handle and type(record.get("exit_code")) is int):
                if code is not None and record["exit_code"] != code:
                    return native.model_copy(update={
                        "state": JobState.FAILED if native.state is JobState.COMPLETED
                        else native.state,
                        "program_exit_code": code, "program_exit_source": source,
                        "unavailable_reason": "conflicting_program_exit",
                        "detail": f"PSI/J exit {code} differs from receipt exit "
                                  f"{record['exit_code']}.",
                    })
                if code is None:
                    code, source = record["exit_code"], "execution_receipt"
        except (OSError, ValueError):
            pass
    fields = {"program_exit_code": code, "program_exit_source": source}
    if native.state is JobState.COMPLETED:
        if (code not in (0, None) or native.scheduler_exit_code not in (0, None)
                or native.exit_signal):
            fields.update(state=JobState.FAILED, unavailable_reason="conflicting_program_exit",
                          detail=f"Slurm reports completion with batch exit "
                                 f"{native.scheduler_exit_code}, signal {native.exit_signal}, "
                                 f"and application exit {code}.")
        elif code is None or native.scheduler_exit_code is None:
            fields.update(state=JobState.UNKNOWN, unavailable_reason=(
                "missing_program_exit" if code is None else "missing_scheduler_exit"),
                detail="Waiting for both the Slurm batch exit and the application exit record.")
    return native.model_copy(update=fields)


def _local_start(directory: Path) -> list[str]:
    path = shquote(str(directory))
    return [
        f"attempt_dir={path}",
        'write_exit() { printf "%s\n" "$1" > "$attempt_dir/exit.tmp" && '
        'mv -f "$attempt_dir/exit.tmp" "$attempt_dir/exit"; }',
        *_child_control(cancelled=True),
        # Record the launcher's PID plus the wrapper's boot/start identity before running anything.
        # The wrapper is a child of the PSI/J single launcher.
        'read -r boot < /proc/sys/kernel/random/boot_id || exit 1',
        'read -r proc < "/proc/$BASHPID/stat" || exit 1',
        'read -ra fields <<< "${proc##*) }"',
        'printf "%s %s %s %s\n" "$PPID" "$BASHPID" "$boot" "${fields[19]}" '
        '> "$attempt_dir/start.tmp" && mv -f "$attempt_dir/start.tmp" "$attempt_dir/start" '
        '|| exit 1',
    ]


def _child_control(*, cancelled: bool) -> list[str]:
    on_signal = "stop_children"
    if cancelled:
        on_signal += '; [ -s "$attempt_dir/exit" ] || write_exit cancelled'
    return [
        "set -m",
        "pids=()",
        'stop_children() {',
        '  trap "" TERM HUP INT',
        '  for pid in "${pids[@]}"; do kill -TERM -- "-$pid" 2>/dev/null || :; done',
        '  for pid in "${pids[@]}"; do',
        '    for ((tries=0; tries<20; tries++)); do',
        '      kill -0 -- "-$pid" 2>/dev/null || break',
        '      sleep 0.05',
        '    done',
        '    if ((tries == 20)); then kill -KILL -- "-$pid" 2>/dev/null || :; fi',
        '  done',
        '  wait',
        '}',
        f"trap {shquote(f'{on_signal}; exit 143')} TERM HUP INT",
    ]


def _one_child(command: str) -> list[str]:
    return [f"{command} & pids[0]=$!", 'wait "${pids[0]}"', 'rc=$?', "pids=()"]


def _concurrent(commands: list[str], directory: Path) -> list[str]:
    # Each child owns its process group. A completion channel avoids waiting
    # on the wrong child when one fails before a peer that is still blocked.
    fifo = shquote(str(directory / "completion.pipe"))
    return [
        f"mkfifo {fifo} && exec 9<> {fifo} && rm -f {fifo} || exit 1",
        *(
            # Keep the application in this subshell's group and reap it after group TERM.
            f'( set +m; trap \'wait "$child"; exit 143\' TERM HUP INT; '
            f'{cmd} 9>&- & child=$!; wait "$child"; code=$?; '
            f'printf "%s %s\n" {index} "$code" >&9; exit "$code" ) & pids[{index}]=$!'
            for index, cmd in enumerate(commands)
        ),
        "rc=0",
        f"for ((done_count=0; done_count<{len(commands)}; done_count++)); do",
        '  read -r index code <&9 || { rc=1; stop_children; break; }',
        '  if [ "$code" -ne 0 ]; then rc=$code; stop_children; break; fi',
        '  wait "${pids[index]}"; unset \'pids[index]\'',
        "done",
        "exec 9>&-",
        "pids=()",
    ]


def _read_local_launch_failure(directory: Path) -> _LocalLaunchFailure | None:
    try:
        with (directory / "launcher-failure").open() as stream:
            record = json.load(stream)
            ended = os.fstat(stream.fileno()).st_mtime
    except (OSError, ValueError):
        return None
    if isinstance(record, dict):
        handle, code = record.get("handle"), record.get("exit_code")
        if isinstance(handle, str) and _native_id(handle) and (code is None or type(code) is int):
            return _LocalLaunchFailure(handle, code, ended)
    return None


def _read_local_mark(directory: Path) -> _LocalAttempt | None:
    try:
        with (directory / "start").open() as stream:
            native, pid, boot, start = stream.read().split()
            began = os.fstat(stream.fileno()).st_mtime
    except (OSError, ValueError):
        return None
    if _native_id(native) and _native_id(pid):
        return _LocalAttempt(native, int(pid), began, boot, start)
    return None


def _live_wrapper(mark: _LocalAttempt) -> bool:
    try:
        if Path("/proc/sys/kernel/random/boot_id").read_text().strip() != mark.boot_id:
            return False
        stat = Path(f"/proc/{mark.wrapper_pid}/stat").read_text()
        fields = stat.rpartition(") ")[2].split()
        return (fields[0] != "Z" and fields[1] == mark.handle
                and fields[19] == mark.process_start)
    except (OSError, IndexError):
        return False


def _signal_local(mark: _LocalAttempt) -> bool:
    # Pin the PID before checking its identity so reuse cannot redirect the signal.
    if hasattr(os, "pidfd_open") and hasattr(signal, "pidfd_send_signal"):
        try:
            fd = os.pidfd_open(mark.wrapper_pid)
        except OSError as exc:
            if exc.errno not in (errno.ENOSYS, errno.EINVAL):
                raise
        else:
            try:
                if not _live_wrapper(mark):
                    return False
                signal.pidfd_send_signal(fd, signal.SIGTERM)
                return True
            finally:
                os.close(fd)

    # Some Python builds omit pidfds. Use psutil's creation-time check in addition
    # to the wrapper fingerprint when sending a signal on these builds.
    from psutil import Process

    process = Process(mark.wrapper_pid)
    if not _live_wrapper(mark):
        return False
    process.send_signal(signal.SIGTERM)
    return True


def _cancel_local(mark: _LocalAttempt) -> CancelResult:
    from psutil import AccessDenied
    from psutil import Error as ProcessError

    try:
        if not _signal_local(mark):
            return CancelResult(disposition="unknown", message="The local attempt has ended.")
    except (PermissionError, AccessDenied) as exc:
        return CancelResult(disposition="refused", message="Permission to signal the job denied.",
                            native_code=getattr(exc, "errno", None))
    except (OSError, ProcessError) as exc:
        return CancelResult(disposition="unknown", message="Could not confirm the local signal.",
                            native_error=type(exc).__name__)
    return CancelResult(disposition="accepted", message="Sent a termination signal to the job.")
