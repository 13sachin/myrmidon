"""LocalBackend runs a job's command on this machine, detached, and reports how it ended:
the one backend test that runs a process."""

import time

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
