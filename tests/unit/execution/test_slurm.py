"""What SlurmBackend reads of the scheduler's answers, on output recorded from a real Slurm
(tests/fixtures/slurm/README.md)."""

from pathlib import Path

import pytest

from myrmidon.config import SlurmDefaults
from myrmidon.core.observation import JobState
from myrmidon.execution.backend import CoupledCmd, JobSpec, Resources
from myrmidon.execution.slurm import (
    SlurmBackend,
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


# (the job, whether its program is threaded): every srun step gets the job's cores per task
STEPS = [(Resources(ntasks=1, cpus_per_task=48), None), (Resources(ntasks=48), 48)]


@pytest.mark.parametrize("res,ranks", STEPS)
def test_a_job_step_gets_the_cores_per_task_the_job_booked(tmp_path, res, ranks):
    spec = JobSpec(argv=["gmx", "mdrun"], cwd=tmp_path, stdout="o", stderr="e",
                   mpi_ranks=ranks, resources=res)
    lines = SlurmBackend().render_script(spec, "job").splitlines()
    export = lines.index("export SRUN_CPUS_PER_TASK=${SLURM_CPUS_PER_TASK:-1}")
    assert export < next(i for i, line in enumerate(lines) if line.startswith("srun"))


def _coupled(tmp_path) -> list[str]:
    """A coupled run's batch script under one multi-prog step: CPMD on four ranks, GROMACS on
    two."""
    spec = JobSpec(argv=["cpmd.x", "run.inp"], cwd=tmp_path, stdout="cpmd.out",
                   stderr="cpmd.err", mpi_ranks=4, resources=Resources(ntasks=6),
                   coupled=[CoupledCmd(argv=["gmx_mpi_d", "mdrun", "-deffnm", "mimic"],
                                       mpi_ranks=2, stdout="mimic.stdout",
                                       stderr="mimic.stderr")])
    backend = SlurmBackend(SlurmDefaults(coupled_launch="multi-prog"))
    return backend.render_script(spec, "job").splitlines()


def test_a_multi_prog_step_gives_each_program_its_contiguous_ranks(tmp_path):
    lines = _coupled(tmp_path)
    conf = lines[lines.index("cat > multiprog.conf <<'MYRMIDON_CONF'") + 1:][:2]
    assert (conf, any(ln.startswith("srun --ntasks=6 --multi-prog multiprog.conf")
                      for ln in lines)) == (["0-3 ./multiprog-0.sh", "4-5 ./multiprog-1.sh"],
                                            True)


def test_only_a_programs_first_rank_writes_its_stdout(tmp_path):
    lines = _coupled(tmp_path)
    assert [ln for ln in lines if ln.startswith("if [ \"$SLURM_PROCID\"")] == [
        'if [ "$SLURM_PROCID" = "0" ]; then', 'if [ "$SLURM_PROCID" = "4" ]; then']


# (what sbatch said, the attempt, the wait before the next): a per-user submit limit is
# retried after the site's waits, then given up; any other refusal is given up at once
REFUSALS = [
    ("sbatch: error: QOSMaxSubmitJobPerUserLimit", 0, 30),
    ("sbatch: error: QOSMaxSubmitJobPerUserLimit", 3, 300),
    ("sbatch: error: QOSMaxSubmitJobPerUserLimit", 4, None),
    ("sbatch: error: Invalid account or account/partition combination specified", 0, None),
]


@pytest.mark.parametrize("said,attempt,wait", REFUSALS)
def test_a_refused_submission_is_retried_only_on_the_sites_submit_limit(said, attempt, wait):
    assert SlurmBackend().retry_wait_for(said, attempt) == wait
