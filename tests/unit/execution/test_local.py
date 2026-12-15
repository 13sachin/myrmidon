"""LocalBackend runs a job's command on this machine, detached, and reports how it ended:
the one backend test that runs a process."""

import errno
import signal
import time

import pytest

from myrmidon.core.observation import JobState
from myrmidon.execution.backend import JobSpec
from myrmidon.execution.local import LocalBackend


def test_a_local_job_runs_its_command_and_reports_its_exit_code(tmp_path):
    spec = JobSpec(argv=["sh", "-c", "echo ran > out.txt; exit 3"], cwd=tmp_path)
    backend = LocalBackend()
    handle = backend.submit(spec)
    for _ in range(200):
        status = backend.poll(handle, spec)
        if status.state.terminal:
            break
        time.sleep(0.05)
    assert (status.state.value, status.exit_code, (tmp_path / "out.txt").read_text()) == (
        "FAILED", 3, "ran\n")


@pytest.mark.parametrize("reply,disposition,code", [
    (None, "accepted", None),
    (PermissionError(errno.EPERM, "Permission denied"), "refused", errno.EPERM),
    (ProcessLookupError(errno.ESRCH, "No such process"), "unknown", errno.ESRCH),
])
def test_local_cancel_reports_the_signal_result(tmp_path, monkeypatch, reply, disposition, code):
    from myrmidon.execution import local

    run = tmp_path / ".run-attempt"
    run.mkdir()
    (run / ".pgid").write_text("42")
    (run / ".pid").write_text("43")
    monkeypatch.setattr(local.os, "getpgid", lambda pid: {43: 42}[pid])
    monkeypatch.setattr(local, "_alive", lambda pid: pid == 43)

    def signal_group(pgid, sig):
        assert (pgid, sig) == (42, signal.SIGTERM)
        if reply:
            raise reply

    monkeypatch.setattr(local.os, "killpg", signal_group)
    backend = LocalBackend()
    spec = JobSpec(argv=["engine"], cwd=tmp_path)
    result = backend.cancel("attempt", spec)
    assert (result.disposition, result.native_code) == (disposition, code)
    assert backend.poll("attempt", spec).state is JobState.RUNNING
    (run / ".exit").write_text("cancelled")
    assert backend.poll("attempt", spec).state is JobState.CANCELLED


def test_local_poll_reads_the_exit_record_after_the_process_disappears(tmp_path, monkeypatch):
    from myrmidon.execution import local

    run = tmp_path / ".run-attempt"
    run.mkdir()
    (run / ".pid").write_text("43")

    def finished(pid):
        assert pid == 43
        (run / ".exit").write_text("0")
        return False

    monkeypatch.setattr(local, "_alive", finished)
    status = LocalBackend().poll("attempt", JobSpec(argv=["engine"], cwd=tmp_path))
    assert (status.state, status.exit_code) == (JobState.COMPLETED, 0)


@pytest.mark.parametrize("command,state,code", [
    ("exit 3", "FAILED", 3),
    ("sleep 30", "TIMEOUT", None),
])
def test_a_run_in_the_session_keeps_to_its_processors_and_ends_at_its_limit(
        tmp_path, monkeypatch, command, state, code):
    """Every process of the run is held to the session's processors, and a run still going
    at its limit is stopped and recorded as timed out."""
    import os
    import sys

    from myrmidon.execution.local import SessionBackend

    monkeypatch.setattr(SessionBackend, "limit_s", lambda self, spec: 1)
    one = frozenset({min(os.sched_getaffinity(0))})
    counts = f"{sys.executable} -c 'import os; print(len(os.sched_getaffinity(0)))' > cpus.txt"
    spec = JobSpec(argv=["sh", "-c", f"{counts}; {command}"], cwd=tmp_path)
    backend = SessionBackend(cpus=one)
    handle = backend.submit(spec)
    for _ in range(200):
        status = backend.poll(handle, spec)
        if status.state.terminal:
            break
        time.sleep(0.05)
    assert (status.state.value, status.exit_code, (tmp_path / "cpus.txt").read_text()) == (
        state, code, "1\n")
