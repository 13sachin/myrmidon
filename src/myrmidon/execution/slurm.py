"""SLURM backend: rendered sbatch scripts, squeue polling with sacct fallback.

State machine per poll:
1. ``squeue -j <id>`` — if the job is listed, map its SLURM state.
2. Otherwise ``sacct -j <id>`` — terminal state + exit code.
3. Neither knows the job → UNKNOWN (accounting lag or purged history).
"""

from __future__ import annotations

import os
import re
import subprocess
import time
import uuid
from collections.abc import Iterable, Iterator
from datetime import UTC, datetime
from pathlib import Path

from myrmidon.config import SlurmDefaults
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
    confined,
    scan_lines,
)

_SQUEUE_STATE = {
    "PENDING": JobState.QUEUED,
    "CONFIGURING": JobState.QUEUED,
    "RUNNING": JobState.RUNNING,
    "COMPLETING": JobState.RUNNING,
    "SUSPENDED": JobState.RUNNING,
    "COMPLETED": JobState.COMPLETED,
    "FAILED": JobState.FAILED,
    "TIMEOUT": JobState.TIMEOUT,
    "OUT_OF_MEMORY": JobState.FAILED,
    "NODE_FAIL": JobState.FAILED,
    "CANCELLED": JobState.CANCELLED,
}
_ACCOUNTING_ID = "JobIDRaw,JobID%64,JobName%64"
_ACCOUNTING_FIELDS = f"{_ACCOUNTING_ID},State%64,ExitCode,ElapsedRaw,AllocCPUS"


def sbatch_environment() -> dict[str, str]:
    """Keep the caller's environment except for sbatch options that supersede the script."""
    return {key: value for key, value in os.environ.items()
            if not key.startswith("SBATCH_") and key not in {"SLURM_CLUSTERS", "SLURM_HINT"}}


def _walltime(minutes: int) -> str:
    return f"{minutes // 60:d}:{minutes % 60:02d}:00"


class SlurmBackend(ExecutionBackend):
    name = "slurm"

    def __init__(
        self,
        defaults: SlurmDefaults | None = None,
        sbatch: str = "sbatch",
        squeue: str = "squeue",
        sacct: str = "sacct",
        scancel: str = "scancel",
        use_srun: bool = True,
        env_script: str | None = None,
    ):
        self.defaults = defaults or SlurmDefaults()
        # sourced at the top of every batch script (config.env_script)
        self.env_script = str(Path(env_script).expanduser()) if env_script else None
        self.sbatch = sbatch
        self.squeue = squeue
        self.sacct = sacct
        self.scancel = scancel
        self.use_srun = use_srun

    def validate_submission(self, spec: JobSpec, *, after: bool = False) -> None:
        """A stage's allocation must be the one priced at the gate."""
        res = spec.resources
        if min(res.ntasks, res.cpus_per_task, res.walltime_min) < 1 or res.gpus < 0:
            raise SubmissionRejected("Use positive tasks, CPUs and duration, and nonnegative GPUs.")
        # Slurm also accepts legacy and foreign scheduler directives. Only the
        # generated header may set options, including arrays and node exclusivity.
        for extra in self.defaults.extra_sbatch_lines:
            if any(line.lstrip().startswith(("#SBATCH", "#SLURM", "#PBS", "#BSUB"))
                   for line in extra.splitlines()):
                raise SubmissionRejected("Use extra_sbatch_lines for shell setup only. "
                                         "Set the allocation in the job resources.")
        partition = res.partition or self.defaults.partition
        account = res.account or self.defaults.account
        if any(value and not re.fullmatch(r"[a-zA-Z0-9_.@+-]+", value)
               for value in (partition, account)):
            raise SubmissionRejected("Use a single Slurm identifier for partition and account.")
        allocation = re.compile(
            r"(?<!\S)(?:--(?:gres|gpus(?:-per-\w+)?|nodes|ntasks|cpus-per-task|time|"
            r"partition|account)(?==|\s|$)|-[GNnctpA])")
        profile = spec.resources.gpu
        if profile and any(allocation.match(arg) for arg in profile.srun_args):
            raise SubmissionRejected("GPU step binding cannot override the priced allocation.")

    # -- script rendering -------------------------------------------------
    def render_script(self, spec: JobSpec, job_name: str) -> str:
        self.validate_submission(spec)
        res = spec.resources
        partition = res.partition or self.defaults.partition
        account = res.account or self.defaults.account
        # Coupled programs redirect their own stdout/stderr inside the script, so
        # the batch-level streams must not share those files (SLURM would
        # truncate/interleave the QM log).
        batch_out = "slurm-batch.out" if spec.coupled else spec.stdout
        batch_err = "slurm-batch.err" if spec.coupled else spec.stderr
        if any(re.search(r"""[\s#'"\\\x00]""", value)
               for value in (job_name, batch_out, batch_err)):
            raise SubmissionRejected("Use single, unquoted Slurm job names and log paths.")
        lines = [
            "#!/bin/sh",
            f"#SBATCH --job-name={job_name}",
            f"#SBATCH --ntasks={res.ntasks}",
            f"#SBATCH --cpus-per-task={res.cpus_per_task}",
            f"#SBATCH --time={_walltime(res.walltime_min)}",
            f"#SBATCH --output={batch_out}",
            f"#SBATCH --error={batch_err}",
        ]
        if res.gpus:
            if res.gpu:
                # A stage occupies one node. GRES counts are per node, --gpus is total.
                lines.append("#SBATCH --nodes=1")
            kind = f"{res.gpu.gpu_type}:" if res.gpu and res.gpu.gpu_type else ""
            option = "gres=gpu:" if res.gpu and res.gpu.allocation == "gres" else "gpus="
            lines.append(f"#SBATCH --{option}{kind}{res.gpus}")
        if partition:
            lines.append(f"#SBATCH --partition={partition}")
        if account:
            lines.append(f"#SBATCH --account={account}")
        if self.env_script and not any(
            self.env_script in ln for ln in self.defaults.extra_sbatch_lines
        ):
            from myrmidon.execution.envscript import source_line

            lines.append(source_line(self.env_script))
        lines.extend(self.defaults.extra_sbatch_lines)
        for key, value in spec.launch_env.items():
            lines.append(f"export {key}={shquote(value)}")
        before, after = receipt.wrap(spec.receipt, spec.receipt_inputs,
                                     "${SLURM_JOB_ID:-}")
        if before:
            lines.append(before)
        if self.use_srun:
            # srun steps do not inherit --cpus-per-task from the allocation (Slurm 22.05+):
            # without this a threaded program's step is held to one core
            lines.append("export SRUN_CPUS_PER_TASK=${SLURM_CPUS_PER_TASK:-1}")

        def decorate(argv: list[str], mpi_ranks: int | None) -> str:
            if res.gpu:
                return " ".join(shquote(a) for a in [
                    res.gpu.launcher, f"--ntasks={res.ntasks}",
                    f"--cpus-per-task={res.cpus_per_task}", *res.gpu.srun_args, *argv])
            joined = " ".join(shquote(a) for a in argv)
            if self.use_srun:
                if mpi_ranks:
                    return f"srun --ntasks={mpi_ranks} --exact {joined}"
                return f"srun {joined}"
            return joined

        start = len(lines)
        if spec.coupled and self.defaults.coupled_launch == "multi-prog":
            lines.extend(self._render_multi_prog(spec))
            lines.append("rc=$?")
        elif spec.coupled:
            # MiMiC-style concurrent programs inside one allocation: each gets
            # its own srun step; the job fails if any program fails.
            lines.append(
                f"{decorate(spec.argv, spec.mpi_ranks)} > {shquote(spec.stdout)} "
                f"2> {shquote(spec.stderr)} & p0=$!"
            )
            for i, cc in enumerate(spec.coupled, start=1):
                lines.append(
                    f"{decorate(cc.argv, cc.mpi_ranks)} > {shquote(cc.stdout)} "
                    f"2> {shquote(cc.stderr)} & p{i}=$!"
                )
            lines.append("code=0")
            for i in range(len(spec.coupled) + 1):
                lines.append(
                    f"wait $p{i}; c=$?; "
                    "if [ $c -ne 0 ] && [ $code -eq 0 ]; then code=$c; fi"
                )
            lines.append("rc=$code")
        else:
            lines.append(decorate(confined(spec), spec.mpi_ranks))
            lines.append("rc=$?")
        run = lines[start:]
        del lines[start:]
        lines += scan_lines(spec, run)
        if after:
            lines.append(after)
        lines += ["exit $rc", ""]
        return "\n".join(lines)

    def _render_multi_prog(
        self, spec: JobSpec, *, prefix: str = "multiprog", kill_on_bad_exit: bool = False,
    ) -> list[str]:
        """One ``srun --multi-prog`` step: contiguous rank ranges per program.

        Each program runs through a small wrapper so that only its first rank
        writes the program's stdout (CPMD/GROMACS print from rank 0); stderr of
        every rank is appended to the program's stderr file.
        """
        programs = [(spec.argv, spec.mpi_ranks or 1, spec.stdout, spec.stderr)]
        programs += [(cc.argv, cc.mpi_ranks or 1, cc.stdout, cc.stderr) for cc in spec.coupled]
        lines: list[str] = []
        conf: list[str] = []
        first = 0
        for i, (argv, ranks, stdout, stderr) in enumerate(programs):
            last = first + ranks - 1
            joined = " ".join(shquote(a) for a in argv)
            wrapper = f"{prefix}-{i}.sh"
            lines += [
                f"cat > {wrapper} <<'MYRMIDON_PROG'",
                "#!/bin/sh",
                f'if [ "$SLURM_PROCID" = "{first}" ]; then',
                f"  exec {joined} > {shquote(stdout)} 2>> {shquote(stderr)}",
                "fi",
                f"exec {joined} > /dev/null 2>> {shquote(stderr)}",
                "MYRMIDON_PROG",
                f"chmod +x {wrapper}",
                f": > {shquote(stderr)}",
            ]
            conf.append(f"{first}-{last} ./{wrapper}")
            first = last + 1
        lines += [f"cat > {prefix}.conf <<'MYRMIDON_CONF'", *conf, "MYRMIDON_CONF"]
        extra = " ".join(shquote(a) for a in self.defaults.srun_args)
        options = [f"--ntasks={first}", extra]
        if kill_on_bad_exit:
            options.append("--kill-on-bad-exit=1")
        options += ["--multi-prog", f"{prefix}.conf"]
        lines.append(" ".join(["srun", *filter(None, options)]))
        return lines

    # -- backend interface -------------------------------------------------
    def submit_with_deps(
        self, spec: JobSpec, deps: list[ChainDep], mode: str = "ok"
    ) -> str:
        kind = "afterok" if mode == "ok" else "afterany"
        dependency = f"{kind}:" + ":".join(d.handle for d in deps)
        return self.submit(spec, dependency=dependency)

    def retry_wait_for(self, message: str, attempt: int) -> int | None:
        """Seconds to wait before retrying a refused submission, or None to give up.

        A per-user submit limit (a development partition allowing a handful of submitted
        jobs) is a fact about the site, so the patterns and the waits come from the
        machine config and every submission gets the same treatment — a campaign must not
        carry its own regex.
        """
        backoff = self.defaults.submit_retry_backoff_s
        if attempt >= len(backoff):
            return None
        if not any(re.search(p, message, re.I) for p in self.defaults.submit_retry_on):
            return None
        return backoff[attempt]

    def submit(self, spec: JobSpec, dependency: str | None = None) -> str:
        run_dir = Path(spec.cwd) / f".slurm-{uuid.uuid4().hex[:8]}"
        run_dir.mkdir(parents=True, exist_ok=True)
        script = run_dir / "job.sbatch"
        name = spec.attempt_id or f"myrmidon-{run_dir.name}"
        script.write_text(self.render_script(spec, job_name=name))
        argv = [self.sbatch, str(script)]
        if dependency:
            argv.insert(1, f"--dependency={dependency}")
        attempt = 0
        while True:
            try:
                proc = subprocess.run(  # noqa: S603
                    argv, cwd=spec.cwd, env=sbatch_environment(),
                    capture_output=True, text=True, timeout=60)
            except FileNotFoundError as exc:
                raise SubmissionRejected(str(exc)) from exc
            if proc.returncode == 0:
                break
            refusal = proc.stderr.strip() or proc.stdout.strip()
            wait_s = self.retry_wait_for(refusal, attempt)
            if wait_s is None:
                reason = f"sbatch failed (exit {proc.returncode}): {refusal[:500]}"
                if self.confirms_rejection(refusal):
                    raise SubmissionRejected(reason)
                raise MyrmidonError(reason)
            with (run_dir / "submit.log").open("a") as fh:
                fh.write(
                    f"attempt {attempt + 1} refused: {refusal[:300]}\n"
                    f"  matches the site's submit-limit patterns; retrying in {wait_s} s\n"
                )
            time.sleep(wait_s)
            attempt += 1
        job_id = submitted_job_id(proc.stdout)
        if job_id is None:
            raise MyrmidonError(f"could not parse sbatch output: {proc.stdout[:200]!r}")
        return job_id

    def confirms_rejection(self, message: str) -> bool:
        return self.retry_wait_for(message, 0) is not None or bool(re.search(
            r"invalid (account|partition|time|constraint)|requested node configuration "
            r"is not available|job violates accounting", message, re.I
        ))

    def reconcile(self, attempt_id: str, reserved_at: str, *,
                  timeout: float | None = None) -> str | None:
        if timeout is not None and timeout <= 0:
            return None
        start = (datetime.fromisoformat(reserved_at).astimezone()
                 .replace(tzinfo=None, microsecond=0))
        try:
            proc = subprocess.run(  # noqa: S603
                [self.sacct, "-S", start.isoformat(), "-X", "-n", "-P", "--duplicates",
                 "--name", attempt_id, "-o", f"{_ACCOUNTING_ID},Submit"],
                capture_output=True, text=True, timeout=60 if timeout is None else timeout)
        except (OSError, subprocess.SubprocessError):
            return None
        if proc.returncode:
            return None
        matches = []
        for job_id, name, *fields in _accounting_rows(proc.stdout):
            if name != attempt_id:
                continue
            try:
                submitted = datetime.strptime(fields[0] if fields else "", "%Y-%m-%dT%H:%M:%S")
            except ValueError:
                return None
            if submitted >= start:
                matches.append(job_id)
        return matches[0] if len(matches) == 1 else None

    def poll(self, handle: str, spec: JobSpec, *, timeout: float = 60) -> JobStatus:
        if not handle.isascii() or not handle.isdecimal():
            return JobStatus(state=JobState.UNKNOWN, unavailable_reason="invalid_allocation_handle")
        deadline = time.monotonic() + timeout
        observed_at = datetime.now(UTC).isoformat()

        def remaining():
            seconds = deadline - time.monotonic()
            if seconds <= 0:
                raise TimeoutError('scheduler refresh deadline expired')
            return seconds

        squeue = subprocess.run(  # noqa: S603
            [self.squeue, "-j", handle, "-h", "-o", "%i|%j|%T|%M|%l|%C"],
            capture_output=True,
            text=True,
            timeout=remaining(),
        )
        # Slurm can report a vanished allocation as an invalid ID instead of an empty queue.
        if squeue.returncode and "invalid job id specified" not in squeue.stderr.casefold():
            raise MyrmidonError(
                f"scheduler refresh failed: squeue exit {squeue.returncode}: "
                f"{squeue.stderr.strip() or squeue.stdout.strip()}")
        queued = None if squeue.returncode else squeue_status(squeue.stdout, handle, spec)
        if queued is not None and queued.unavailable_reason != "allocation_identity_mismatch":
            return queued.model_copy(update={"observed_at": observed_at})

        sacct = self._query_accounting(handle, timeout=remaining())
        if sacct.returncode != 0:
            raise MyrmidonError(
                f'scheduler refresh failed: sacct exit {sacct.returncode}: '
                f'{sacct.stderr.strip() or sacct.stdout.strip()}; '
                f'squeue exit {squeue.returncode}: {squeue.stderr.strip()}')
        accounted = sacct_status(sacct.stdout, handle, spec)
        # A reused handle can still have an older live state in accounting.
        if accounted is not None and (queued is None or accounted.state.terminal):
            return accounted.model_copy(update={"observed_at": observed_at})
        if queued is not None:
            return queued
        return JobStatus(
            state=JobState.UNKNOWN,
            detail="job unknown to both squeue and sacct (accounting lag?)",
            unavailable_reason="missing_allocation",
        )

    def cancel(self, handle: str, spec: JobSpec) -> CancelResult:
        if not handle.isascii() or not handle.isdecimal():
            return CancelResult(disposition="unknown", message="Invalid Slurm job handle.")
        try:
            proc = subprocess.run(  # noqa: S603
                [self.scancel, handle], capture_output=True, text=True, timeout=60
            )
        except subprocess.TimeoutExpired as exc:
            detail = exc.stderr or ""
            if isinstance(detail, bytes):
                detail = detail.decode(errors="replace")
            return CancelResult(disposition="unknown", message="Slurm cancellation timed out.",
                                native_error=detail.strip()[-1000:] or type(exc).__name__)
        except OSError as exc:
            return CancelResult(disposition="refused", message="Could not run scancel.",
                                native_code=exc.errno, native_error=exc.strerror)

        detail = proc.stderr.strip()
        native = {"native_code": proc.returncode, "native_error": detail[-1000:] or None}
        if proc.returncode == 0:
            return CancelResult(disposition="accepted", message="Slurm accepted the request.",
                                **native)
        if proc.returncode < 0 or any(part in detail.casefold() for part in (
            "invalid job id", "already completed", "timed out", "unable to contact",
            "communication connection",
        )):
            return CancelResult(disposition="unknown",
                                message="Slurm could not confirm the request.", **native)
        return CancelResult(disposition="refused", message="Slurm refused the request.", **native)

    def _query_accounting(self, handle: str, *, timeout: float) -> subprocess.CompletedProcess[str]:
        return subprocess.run(  # noqa: S603
            [self.sacct, "-j", handle, "-n", "-X", "-P", "--duplicates", "-o", _ACCOUNTING_FIELDS],
            capture_output=True, text=True, timeout=timeout,
        )

    def accounting(self, handle: str, spec: JobSpec) -> JobStatus | None:
        """Return the exact terminal allocation's accounting, when available."""
        if not handle.isascii() or not handle.isdecimal():
            return None
        observed_at = datetime.now(UTC).isoformat()
        try:
            proc = self._query_accounting(handle, timeout=60)
            status = None if proc.returncode else sacct_status(proc.stdout, handle, spec)
        except (MyrmidonError, OSError, subprocess.SubprocessError):
            return None
        if status is None or not status.state.terminal:
            return None
        return status.model_copy(update={"observed_at": observed_at})

    def elapsed_s(self, handle: str, spec: JobSpec) -> float | None:
        """The exact terminal allocation's ElapsedRaw, when available."""
        status = self.accounting(handle, spec)
        return status.execution_s if status is not None else None


SLURM = BackendKind("slurm", lambda config: SlurmBackend(
    config.slurm, env_script=str(config.env_script) if config.env_script else None))


def submitted_job_id(stdout: str) -> str | None:
    """The job id sbatch says it submitted; None when it says none."""
    m = re.search(r"Submitted batch job (\d+)", stdout)
    return m.group(1) if m else None


def _scheduler_rows(stdout: str) -> Iterator[list[str]]:
    for line in stdout.splitlines():
        yield [field.strip() for field in line.split("|")]


def _accounting_rows(stdout: str) -> Iterator[list[str]]:
    for raw_id, *fields in _scheduler_rows(stdout):
        # JobID can expose an array task or heterogeneous component hidden by JobIDRaw.
        if fields and raw_id == fields[0] and raw_id.isascii() and raw_id.isdecimal():
            yield [raw_id, *fields[1:]]


def _allocation_fields(
    rows: Iterable[list[str]], handle: str, attempt_id: str | None,
) -> list[str] | None:
    matches = [fields for job_id, *fields in rows if job_id == handle
               and (attempt_id is None or not fields or fields[0] in ("", attempt_id))]
    if len(matches) > 1:
        raise MyrmidonError(f"scheduler refresh returned multiple rows for allocation {handle}")
    if not matches or not matches[0] or (attempt_id and matches[0][0] != attempt_id):
        return None
    return matches[0][1:]


def _duration_s(value: str) -> int | None:
    """Parse Slurm minutes:seconds, hours:minutes:seconds or days-hours:minutes:seconds."""
    match = re.fullmatch(r"(?:(\d+)-)?(?:(\d+):)?(\d+):(\d{2})", value)
    if match is None:
        return None
    day_text, hour_text, _, _ = match.groups()
    day, hour, minute, second = (int(part or 0) for part in match.groups())
    if (second >= 60 or (hour_text is not None and minute >= 60)
            or (day_text is not None and (hour_text is None or hour >= 24))):
        return None
    return ((day * 24 + hour) * 60 + minute) * 60 + second


def squeue_status(stdout: str, handle: str, spec: JobSpec) -> JobStatus | None:
    """Read the exact allocation's state and native durations from squeue."""
    rows = list(_scheduler_rows(stdout))
    fields = _allocation_fields(rows, handle, spec.attempt_id)
    if fields is None:
        if any(job_id == handle for job_id, *_ in rows):
            return JobStatus(state=JobState.UNKNOWN, source="squeue",
                             unavailable_reason="allocation_identity_mismatch")
        return None
    raw, elapsed, limit, cpus = (fields + [""] * 4)[:4]
    state = _SQUEUE_STATE.get(raw, JobState.UNKNOWN)
    effective = _duration_s(limit)
    execution = _duration_s(elapsed)
    requested = spec.resources.walltime_min * 60
    if state is JobState.UNKNOWN:
        reason = "unknown_scheduler_state"
    elif raw != "RUNNING":
        reason = "not_running"
    elif execution is None:
        reason = "invalid_execution_time"
    elif effective is None or effective <= 0:
        reason = "invalid_effective_limit"
    elif effective != requested:
        reason = "conflicting_booking"
    else:
        reason = None
    requested_cpus = spec.resources.ntasks * spec.resources.cpus_per_task
    allocated_cpus = int(cpus) if raw == "RUNNING" and cpus.isascii() and cpus.isdecimal() else None
    return JobStatus(state=state, detail=f"squeue: {'|'.join(fields)}",
                     native_state=raw or None, source="squeue", execution_s=execution,
                     effective_limit_s=effective, requested_limit_s=requested,
                     requested_cpus=requested_cpus, allocated_cpus=allocated_cpus,
                     unavailable_reason=reason)


def sacct_status(stdout: str, handle: str, spec: JobSpec) -> JobStatus | None:
    """Read state, exit and usage from the exact allocation's accounting row."""
    fields = _allocation_fields(_accounting_rows(stdout), handle, spec.attempt_id)
    if not fields or not fields[0]:
        return None
    native, exit_pair, elapsed, cpus = (fields + [""] * 4)[:4]
    raw = native.split()[0].rstrip("+")  # e.g. "CANCELLED by 123"
    state = _SQUEUE_STATE.get(raw, JobState.UNKNOWN)
    match = re.fullmatch(r"([0-9]+):([0-9]+)", exit_pair) if state.terminal else None
    code = int(match.group(1)) if match else None
    signal = int(match.group(2)) if match else None
    return JobStatus(
        state=state, exit_code=code, exit_signal=signal,
        scheduler_exit_code=code, scheduler_exit_source="sacct.ExitCode" if match else None,
        execution_s=int(elapsed) if elapsed.isascii() and elapsed.isdecimal() else None,
        allocated_cpus=int(cpus) if cpus.isascii() and cpus.isdecimal() else None,
        requested_cpus=spec.resources.ntasks * spec.resources.cpus_per_task,
        detail=f"sacct: {'|'.join(fields)}", source="sacct", native_state=native,
        unavailable_reason=("unknown_scheduler_state" if state is JobState.UNKNOWN
                            else "no_live_accounting_clock"),
    )
