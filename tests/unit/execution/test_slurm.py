"""What SlurmBackend reads of the scheduler's answers, on output recorded from a real Slurm
(tests/fixtures/slurm/README.md)."""

from pathlib import Path

import pytest

from myrmidon.core.observation import JobState
from myrmidon.execution.slurm import (
    sacct_core_hours,
    sacct_status,
    squeue_status,
    submitted_job_id,
)

SLURM = Path(__file__).parents[2] / "fixtures" / "slurm"


def test_the_job_id_is_read_from_what_sbatch_says():
    assert submitted_job_id((SLURM / "sbatch_submitted.txt").read_text()) == "15832962"


@pytest.mark.parametrize("answer,state", [("squeue_pending.txt", JobState.QUEUED),
                                          ("squeue_running.txt", JobState.RUNNING)])
def test_a_queued_or_running_jobs_state_is_read_from_squeue(answer, state):
    assert squeue_status((SLURM / answer).read_text()).state is state


def test_a_job_squeue_no_longer_holds_has_no_queue_state():
    """squeue says so on stderr and prints nothing on stdout."""
    assert squeue_status("") is None


# (sacct's answer, the state, the exit code)
ENDED = [("sacct_completed.txt", JobState.COMPLETED, 0),
         ("sacct_failed.txt", JobState.FAILED, 1),
         ("sacct_timeout.txt", JobState.TIMEOUT, 0),
         ("sacct_cancelled.txt", JobState.CANCELLED, 0)]


@pytest.mark.parametrize("answer,state,code", ENDED)
def test_an_ended_jobs_state_and_exit_code_are_read_from_sacct(answer, state, code):
    status = sacct_status((SLURM / answer).read_text())
    assert (status.state, status.exit_code) == (state, code)


def test_a_job_accounting_holds_no_line_for_yet_has_no_ended_state():
    assert sacct_status("") is None


# (cores a node bills, the core-hours): whole nodes on an exclusive site, else the CPUs
@pytest.mark.parametrize("cores_per_node,core_h", [(128, 0.498), (None, 0.996)])
def test_a_jobs_core_hours_are_read_from_its_accounting(cores_per_node, core_h):
    assert sacct_core_hours((SLURM / "sacct_usage.txt").read_text(), cores_per_node) == core_h
