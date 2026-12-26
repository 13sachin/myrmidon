"""Conformance of the execution backends with synthetic allocation and process evidence."""

import os
import shutil
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from myrmidon.config import ComputeDefaults, MyrmidonConfig, SlurmDefaults
from myrmidon.core.tool import StandingBooking
from myrmidon.execution import local, psij_backend
from myrmidon.execution.backend import CoupledCmd, JobSpec, JobState, Resources, SubmissionRejected
from myrmidon.execution.jobs import (
    JobRequest,
    JobStatusRequest,
    cancel_job,
    collection_recorded,
    job_status_of,
    refresh,
    spent_under_mandates,
    submit_job,
)
from myrmidon.execution.jobstore import open_jobstore
from myrmidon.execution.psij_slurm import configure_slurm
from myrmidon.execution.simulated import Completed, SimulatedBackend
from myrmidon.execution.slurm import SlurmBackend
from myrmidon.orchestration.pipeline import live_jobs

_HANDLE = "731"
_ELAPSED = 36

# Shell builtins suffice for the scheduler responses. No submitted script is executed.
_SCHEDULER = """#!/bin/sh
set -eu
cd "$TEST_SCHEDULER_STATE"
case "${0##*/}" in
    sbatch) printf '%s\n' "$1" >> submissions; printf 'Submitted batch job 731\n'; exit ;;
    squeue) [ "$1" = -j ] && [ "$2" = 731 ]; file=queue ;;
    sacct)
        case "$1" in
            -S) [ "$7" = --name ]; file=reconcile ;;
            -j) [ "$2" = 731 ]; file=accounting ;;
            *) exit 98 ;;
        esac ;;
    scancel)
        [ "$1" = 731 ]
        printf '%s\n' "$1" >> cancellations
        if [ -e deny ]; then printf 'Permission denied\n' >&2; exit 1; fi
        exit ;;
    *) exit 98 ;;
esac
if [ -e "$file" ]; then
    while IFS= read -r line; do printf '%s\n' "$line"; done < "$file"
fi
"""


@pytest.fixture
def command_state(tmp_path, monkeypatch):
    commands = tmp_path / "bin"
    home = tmp_path / "home"
    commands.mkdir()
    home.mkdir()
    monkeypatch.setenv("PATH", str(commands))
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("TEST_SCHEDULER_STATE", str(tmp_path))
    monkeypatch.delenv("BASH_ENV", raising=False)
    monkeypatch.delenv("ENV", raising=False)
    for name in ("sbatch", "squeue", "sacct", "scancel", "scontrol"):
        command = commands / name
        command.write_text(_SCHEDULER)
        command.chmod(0o700)
        assert shutil.which(name) == str(command)
    assert all(shutil.which(name) is None for name in ("srun", "mpirun", "mpiexec"))
    return tmp_path


class Allocation:
    """Supply scheduler rows or the files and signals an owned local process produces."""

    def __init__(self, name, ctx, root, monkeypatch):
        self.name = name
        self.ctx = ctx
        self.root = root
        self.batch = name in ("slurm", "psij-slurm")
        self.psij = name.startswith("psij-")
        self.recovers = self.batch or self.psij
        self.now = datetime.now(UTC)
        self.denied = True
        self.alive = True
        self.attached = []
        self.signals = []
        if name == "local":
            monkeypatch.setattr(local, "_alive", lambda pid: pid == int(_HANDLE))
            monkeypatch.setattr(local, "os", SimpleNamespace(
                environ=os.environ, getpgid=lambda pid: pid, killpg=self.signal,
            ))
            monkeypatch.setattr(local, "subprocess", SimpleNamespace(
                Popen=self.spawn, DEVNULL=-1,
            ))
        if name == "psij-local":
            monkeypatch.setattr(psij_backend, "_live_wrapper", lambda mark: self.alive)
            monkeypatch.setattr(psij_backend, "_signal_local", self.signal)

    def signal(self, target, *_):
        self.signals.append(target)
        if self.denied:
            raise PermissionError
        return True

    def spawn(self, argv, **_):
        assert argv[:2] == ["sh", "-c"]
        # The real backend makes the run directory and writes the outer process group.
        run_dir, = self.ctx.workspace.workspace_dir.glob(".run-*")
        (run_dir / ".pid").write_text(_HANDLE)
        return SimpleNamespace(pid=int(_HANDLE), wait=lambda: 0)

    def executor(self, work_dir):
        work_dir.mkdir(parents=True, exist_ok=True)

        def attach(job, handle):
            assert handle == _HANDLE
            self.attached.append(handle)
            job._native_id = handle

        def submit(job):
            assert job.spec.launcher == "single"
            assert job.spec.name.startswith("job-")
            assert job.spec.directory == self.ctx.workspace.workspace_dir
            job._native_id = _HANDLE

        return SimpleNamespace(work_directory=work_dir, attach=attach, submit=submit)

    def backend(self, monkeypatch):
        if self.psij:
            self.ctx.config.backend = self.name
            backend = psij_backend.PsijBackend(self.ctx.config)
            monkeypatch.setattr(backend, "_executor", self.executor)
            return backend
        if self.batch:
            return SlurmBackend()
        if self.name == "local":
            return local.LocalBackend()
        return SimulatedBackend(
            outcomes=lambda _: Completed(elapsed_s=_ELAPSED), writers=[lambda *_: 0],
            clock=lambda: self.now, run_for_s=_ELAPSED, cancel_delay_polls=None,
            refuse_cancel=self.denied,
        )

    def bind(self, record, handle):
        self.record = record
        self.handle = handle
        if self.batch:
            submitted = datetime.fromisoformat(record.submitted_at).astimezone()
            submitted = submitted.replace(tzinfo=None)
            (self.root / "reconcile").write_text(
                f"{handle}|{handle}|other-attempt|{submitted.isoformat()}\n"
                f"{handle}|{handle}|{record.job_id}|{submitted.isoformat()}\n"
            )
            (self.root / "deny").touch()
        elif self.psij:
            self.directory = record.spec.executor_work_dir / record.job_id
            self.evidence = self.directory / "start"
            self.evidence.write_text(f"{handle} {_HANDLE} boot start\n")
        elif self.name == "local":
            self.directory = self.ctx.backend._run_dir(record.spec, handle)
            self.evidence = self.directory / ".pid"
            (self.directory / ".started").touch()
        else:
            self.evidence = self.ctx.backend._state_file(handle, record.spec)

    def queue(self, state, elapsed):
        (self.root / "queue").write_text(
            f"{self.handle}|{self.record.job_id}|{state}|{elapsed}|1:00:00|2\n")

    def accounting(self, elapsed=""):
        (self.root / "accounting").write_text(
            f"{self.handle}|{self.handle}|{self.record.job_id}|COMPLETED|0:0|{elapsed}|2\n")

    def unread(self):
        if self.batch:
            (self.root / "queue").unlink()
        else:
            self.before_unread = self.evidence.read_bytes()
            self.evidence.write_text("unreadable marker" if self.name != "simulated" else "{}")
            self.alive = False

    def running(self):
        if self.batch:
            self.queue("RUNNING", "0:05")
        else:
            self.evidence.write_bytes(self.before_unread)
            self.alive = True

    def allow_stop(self):
        self.denied = False
        if self.batch:
            (self.root / "deny").unlink()
        if self.name == "simulated":
            self.ctx.backend.refuse_cancel = False

    def finish(self):
        if self.batch:
            (self.root / "queue").unlink(missing_ok=True)
            self.accounting()
        elif self.name == "simulated":
            self.now += timedelta(seconds=_ELAPSED)
        else:
            target = self.directory / ("exit" if self.psij else ".exit")
            target.write_text("7\n" if self.name == "psij-local" else "0\n")
            started = self.evidence.stat().st_mtime
            os.utime(target, (started + _ELAPSED, started + _ELAPSED))


@pytest.mark.parametrize("name", ["local", "slurm", "simulated", "psij-local", "psij-slurm"])
def test_backend_results_preserve_attempt_identity_and_accounting_under_reordered_polls(
    name, ws_ctx, command_state, monkeypatch,
):
    if name.startswith("psij-"):
        pytest.importorskip("psij")
    ws = ws_ctx.workspace
    allocation = Allocation(name, ws_ctx, command_state, monkeypatch)
    first = ws_ctx.backend = allocation.backend(monkeypatch)
    spec = JobSpec(argv=["program"], cwd=ws.workspace_dir,
                   coupled=[CoupledCmd(argv=["partner"])], resources=Resources(ntasks=2))
    if allocation.psij:
        with pytest.raises(SubmissionRejected, match="dependencies.*Wait for verified completion"):
            submit_job(ws_ctx, spec, kind="script", label="script:probe", after=["predecessor"])
        assert open_jobstore(ws).list() == []
    accepted = []
    submit = first.submit

    def lose_reply(spec):
        accepted.append(submit(spec))
        raise OSError("submission reply lost")

    def book():
        meta = {"outputs": ["result.txt"]} if name == "psij-local" else None
        return submit_job(ws_ctx, spec, kind="script", label="script:probe", meta=meta)

    monkeypatch.setattr(first, "submit", lose_reply)
    with pytest.raises(StandingBooking) as lost:
        book()
    job_id = lost.value.observation.job_id
    assert lost.value.observation.state == JobState.UNKNOWN
    store = open_jobstore(ws)
    reserved, = store.list()
    handle, = accepted
    assert (reserved.job_id, reserved.backend, reserved.spec.attempt_id, reserved.handle) == (
        job_id, name, job_id, "")
    allocation.bind(reserved, handle)
    if allocation.batch:
        allocation.queue("PENDING", "5:00")
        queued = first.poll(handle, reserved.spec)
        assert queued.state is JobState.QUEUED
        assert queued.elapsed_share(now=datetime.now(UTC), max_age_s=60)[0] is None
        allocation.queue("RUNNING", "0:05")

    ws_ctx.backend = allocation.backend(monkeypatch)
    monkeypatch.setattr(ws_ctx.backend, "submit", lambda _: pytest.fail("duplicate dispatch"))
    if not allocation.recovers:
        with pytest.raises(StandingBooking) as unresolved:
            book()
        assert unresolved.value.observation.job_id == job_id
        assert store.get(job_id).handle == ""
        # Supply the known handle so the remaining sequence can exercise a fresh client.
        store.attach(job_id, handle, expected_revision=reserved.revision)

    active, state, _, _ = refresh(ws_ctx, job_id, timeout=5)
    replayed = book()
    assert replayed.job_id == active.job_id == job_id
    assert active.handle == handle and state is JobState.RUNNING
    assert active.spec == reserved.spec
    assert accepted == [handle] and len(store.list()) == 1
    if name == "slurm":
        assert len((command_state / "submissions").read_text().splitlines()) == 1
    if allocation.psij:
        assert allocation.attached == [handle]

    allocation.unread()
    unread, state, _, changed = refresh(ws_ctx, job_id)
    unread_outcome = (state, changed, unread.meta["refresh_status"])
    allocation.running()

    # Attribute the test booking to one ledger digest to read the actual spend projection.
    digest = "contract-booking"
    store.set_meta(job_id, mandate=digest)
    compute = ws_ctx.config.compute
    booked = reserved.meta["core_h_estimate"]
    assert spent_under_mandates(ws, {digest}, ws_ctx.backend, compute).in_flight == booked
    stop = JobRequest(job_id=job_id)
    denied = cancel_job(ws_ctx, stop)
    assert denied.error.code == "JOB_CANCEL_REFUSED"
    allocation.allow_stop()
    pending = cancel_job(ws_ctx, stop)
    assert pending.cancellation_status == "pending"
    assert spent_under_mandates(ws, {digest}, ws_ctx.backend, compute).in_flight == booked
    assert live_jobs(ws) == (job_id,)
    assert book().job_id == job_id
    assert len(store.list()) == 1

    stale_record = store.get(job_id)
    stale = ws_ctx.backend.poll(handle, stale_record.spec)
    assert stale.state is JobState.RUNNING
    allocation.finish()
    expected = JobState.COMPLETED
    request = JobStatusRequest(job_id=job_id)
    scheduler_exit_fields = {
        "scheduler_exit_code", "scheduler_exit_source", "program_exit_mismatch",
    }
    if name == "psij-slurm":
        # A fresh adapter sees successful batch accounting before the partner's exit arrives.
        ws_ctx.backend = allocation.backend(monkeypatch)
        missing = ws_ctx.backend.poll(handle, reserved.spec)
        assert (missing.state, missing.unavailable_reason) == (
            JobState.UNKNOWN, "missing_program_exit")
        job_status_of(ws_ctx, request)
        assert live_jobs(ws) == (job_id,)
        assert not collection_recorded(ws, store.get(job_id))
        (reserved.spec.executor_work_dir / f"{handle}.ec").write_text("7\n")
        expected = JobState.FAILED
    if name == "psij-local":
        diagnosis = "RuntimeError: probe failed"
        output = reserved.spec.cwd / "result.txt"
        output.write_text("result\n")
        (reserved.spec.cwd / reserved.spec.stderr).write_text(f"{diagnosis}\n")
        expected = JobState.FAILED
        refreshed, state, code, changed = refresh(ws_ctx, job_id, timeout=5)
        assert (state, code, changed) == (expected, 7, True)
        assert refreshed.meta["program_exit_code"] == 7
        assert scheduler_exit_fields.isdisjoint(refreshed.meta)

    final = job_status_of(ws_ctx, request)
    assert (final.state, final.ok) == (expected, expected is JobState.COMPLETED)
    finished = store.get(job_id)
    assert collection_recorded(ws, finished)
    if name == "psij-slurm":
        assert (final.scheduler["scheduler_exit_code"], final.scheduler["program_exit_code"]) == (
            0, 7)
        assert final.scheduler["scheduler_exit_source"] == "sacct.ExitCode"
        assert final.scheduler["program_exit_mismatch"] is True
    if name == "local":
        assert final.scheduler["scheduler_exit_code"] == 0
        assert final.scheduler["scheduler_exit_source"] == "local"
    if name == "psij-local":
        assert finished.exit_code == final.exit_code == final.scheduler["program_exit_code"] == 7
        assert all(final.scheduler.get(field) is None for field in scheduler_exit_fields)
        assert final.error.code == "SCRIPT_FAILED"
        assert final.log_tail == final.diagnosis == diagnosis
        assert final.outputs_missing == []
        assert [artifact.path for artifact in final.artifacts] == [
            output.relative_to(ws.root).as_posix(),
        ]
    assert cancel_job(ws_ctx, stop).cancellation_status != "confirmed"
    assert len(store.cancellations(job_id)) == 2
    if allocation.batch:
        assert (command_state / "cancellations").read_text().splitlines() == [handle, handle]
    elif name != "simulated":
        assert len(allocation.signals) == 2
    merged, changed = store.observe(
        job_id, stale.state, stale.exit_code, expected_revision=stale_record.revision)
    assert not changed and merged.state is expected and merged.finished_at == finished.finished_at
    assert job_status_of(ws_ctx, request).record is False
    assert store.get(job_id).meta["collection_event"] == finished.meta["collection_event"]

    if allocation.batch:
        assert spent_under_mandates(ws, {digest}, ws_ctx.backend, compute).used == booked
        assert store.get(job_id).meta.get("core_h_billed") is None
        allocation.accounting(_ELAPSED)
    rate = reserved.meta["booking"]["core_h_per_hour"]
    spend = spent_under_mandates(ws, {digest}, ws_ctx.backend, compute)
    assert (spend.in_flight, spend.used) == (0, round(rate * _ELAPSED / 3600, 3))
    settled = store.get(job_id)
    assert spent_under_mandates(ws, {digest}, ws_ctx.backend, compute) == spend
    assert store.get(job_id) == settled
    assert settled.handle == handle and settled.meta["core_h_billed"] == spend.used
    if name == "psij-local":
        assert settled.meta["accounting"]["program_exit_code"] == 7
        assert scheduler_exit_fields.isdisjoint(settled.meta)
        assert scheduler_exit_fields.isdisjoint(settled.meta["accounting"])

    # a scheduler that answers without knowing the job is an observation that counts toward
    # ending it; a record the backend cannot read is a failed refresh
    assert unread_outcome == ((JobState.UNKNOWN, True, "observed") if allocation.batch
                              else (JobState.RUNNING, False, "failed"))


@pytest.mark.parametrize("source", ["request", "slurm", "compute"])
def test_psij_slurm_spec_rejects_partition_lists(source, command_state):
    psij = pytest.importorskip("psij")
    partitions = "cheap,exclusive"
    config = MyrmidonConfig(
        backend="psij-slurm",
        slurm=SlurmDefaults(partition=partitions if source == "slurm" else None),
        compute=ComputeDefaults(default_partition=partitions if source == "compute" else None),
    )
    spec = JobSpec(argv=["program"], cwd=command_state,
                   resources=Resources(partition=partitions if source == "request" else None))
    with pytest.raises(SubmissionRejected):
        configure_slurm(psij.JobSpec(), spec, config)
