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
    # an engine writes its last state when stopped: the run has ended once it has
    ("trap 'sleep 1; echo final > last.txt; exit 143' TERM; sleep 30 & wait", "TIMEOUT", None),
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
    assert "trap" not in command or (tmp_path / "last.txt").read_text() == "final\n"


def test_a_run_in_the_session_that_ignores_its_stop_is_killed(tmp_path, monkeypatch):
    """A run that goes on past the stop at its limit is killed, and is recorded as timed
    out with nothing of it left running."""
    import os

    from myrmidon.execution.local import SessionBackend, _alive

    monkeypatch.setattr(SessionBackend, "limit_s", lambda self, spec: 1)
    spec = JobSpec(argv=["sh", "-c", "trap '' TERM; echo $$ > pid.txt; sleep 30"], cwd=tmp_path)
    backend = SessionBackend()
    handle = backend.submit(spec)
    time.sleep(2)
    assert not backend.poll(handle, spec).state.terminal
    backend.kill(handle, spec)
    pid = int((tmp_path / "pid.txt").read_text())
    for _ in range(100):
        if not _alive(pid):
            break
        time.sleep(0.05)
    assert (backend.poll(handle, spec).state.value, _alive(pid), os.path.exists(tmp_path)) == (
        "TIMEOUT", False, True)


def test_a_finished_session_run_leaves_no_live_processes(tmp_path):
    import os
    import subprocess
    from contextlib import suppress

    from myrmidon.execution.local import SessionBackend

    backend = SessionBackend()
    spec = JobSpec(argv=["true"], cwd=tmp_path)
    handle = backend.submit(spec)
    pgid = int((tmp_path / f".run-{handle}" / ".pgid").read_text())
    try:
        for _ in range(100):
            if backend.poll(handle, spec).state is JobState.COMPLETED:
                break
            time.sleep(0.02)
        assert backend.poll(handle, spec).state is JobState.COMPLETED
        for _ in range(100):
            result = subprocess.run(["ps", "-s", str(pgid), "-o", "stat="],
                                    capture_output=True, text=True)
            live = [state for state in result.stdout.split() if not state.startswith("Z")]
            if not live:
                break
            time.sleep(0.02)
        assert not live
    finally:
        with suppress(ProcessLookupError):
            os.killpg(pgid, signal.SIGKILL)
