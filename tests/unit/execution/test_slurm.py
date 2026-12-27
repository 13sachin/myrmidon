"""What SlurmBackend reads of the scheduler's answers, on output recorded from a real Slurm
(tests/fixtures/slurm/README.md)."""

from datetime import UTC, datetime, timedelta
from pathlib import Path
from subprocess import CompletedProcess, TimeoutExpired

import pytest

from myrmidon.config import SlurmDefaults
from myrmidon.core.observation import JobState
from myrmidon.errors import MyrmidonError
from myrmidon.execution.backend import CoupledCmd, JobSpec, Resources
from myrmidon.execution.slurm import (
    SlurmBackend,
    sacct_status,
    submitted_job_id,
)

SLURM = Path(__file__).parents[2] / "fixtures" / "slurm"


@pytest.mark.parametrize(("lookup", "lookup_seconds", "timeouts", "state"), [
    ("attached", 0, [0.5, 0.375], JobState.RUNNING),
    ("attempt", 0.125, [0.5, 0.375, 0.25], JobState.RUNNING),
    ("attempt", 0.5, [0.5], JobState.QUEUED),
    ("spec", 0.125, [0.5, 0.375, 0.25], JobState.RUNNING),
    ("legacy", 0.125, [], JobState.QUEUED),
], ids=["attached", "recovered", "deadline-spent", "spec-capability", "legacy-capability"])
def test_poll_passes_only_remaining_time_to_accounting(
        ws_ctx, monkeypatch, lookup, lookup_seconds, timeouts, state):
    from types import SimpleNamespace

    from myrmidon.execution import jobs, slurm
    from myrmidon.execution.jobstore import open_jobstore

    clock = 100.0
    fake_time = SimpleNamespace(monotonic=lambda: clock)
    monkeypatch.setattr(slurm, "time", fake_time)
    monkeypatch.setattr(jobs, "time", fake_time)
    backend = ws_ctx.backend = SlurmBackend()
    store = open_jobstore(ws_ctx.workspace)
    spec = JobSpec(argv=["engine"], cwd=ws_ctx.workspace.root)
    if lookup == "attached":
        job_id = store.add(backend.name, "42", spec)
    else:
        job_id, _ = store.reserve(backend.name, spec, "test", {"core_h_estimate": 0},
                                  "attempt", float("inf"), set())

    reconcile = backend.reconcile
    if lookup == "spec":
        def reconcile_spec(reserved_spec, reserved_at, **options):
            assert reserved_spec.attempt_id == job_id
            return reconcile(reserved_spec.attempt_id, reserved_at, **options)

        def unexpected(*args, **kwargs):
            pytest.fail("the spec lookup must own reconciliation")

        monkeypatch.setattr(backend, "reconcile_spec", reconcile_spec, raising=False)
        monkeypatch.setattr(backend, "reconcile", unexpected)
    elif lookup == "legacy":
        def legacy_reconcile(attempt_id, reserved_at):
            return reconcile(attempt_id, reserved_at)

        monkeypatch.setattr(backend, "reconcile", legacy_reconcile)

    observed_timeouts = []

    def command(argv, *, capture_output, text, timeout):
        nonlocal clock
        observed_timeouts.append(timeout)
        if "--name" in argv:
            clock += lookup_seconds
            since = argv[argv.index("-S") + 1]
            return CompletedProcess(argv, 0, f"42|42|{job_id}|{since}", "")
        if argv[0] == "squeue":
            clock += 0.125
            return CompletedProcess(argv, 0, "", "")
        assert argv[0] == "sacct"
        return CompletedProcess(argv, 0, f"42|42|{job_id}|RUNNING|0:0|1|1", "")

    monkeypatch.setattr(slurm.subprocess, "run", command)
    record, observed, _, changed = jobs.refresh(ws_ctx, job_id, timeout=0.5)
    assert observed_timeouts == timeouts
    if lookup == "legacy":
        assert (record.handle, observed, changed) == ("", state, False)
        assert record.meta["refresh_status"] == "failed"
        assert f"job_status job_id={job_id}" in record.meta["refresh_error"]

        adopted, observed, _, changed = jobs.refresh(ws_ctx, job_id)
        assert observed_timeouts == [60, 60, 59.875]
        assert (adopted.handle, observed, changed) == ("42", JobState.RUNNING, True)
        assert adopted.meta["refresh_status"] == "observed"
        return
    assert (record.handle, observed, changed) == ("42", state, state == JobState.RUNNING)
    assert record.meta["refresh_status"] == ("observed" if changed else "failed")


def test_poll_does_not_start_accounting_after_deadline(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from myrmidon.execution import slurm

    clock = iter([100.0, 100.0, 106.0])
    monkeypatch.setattr(slurm.time, 'monotonic', lambda: next(clock))
    calls = []
    def command(argv, **kwargs):
        calls.append(argv)
        return SimpleNamespace(returncode=0, stdout='', stderr='')
    monkeypatch.setattr(slurm.subprocess, 'run', command)
    with pytest.raises(TimeoutError):
        SlurmBackend(SlurmDefaults()).poll(
            '42', JobSpec(argv=['engine'], cwd=tmp_path), timeout=5)
    assert len(calls) == 1


def test_failed_scheduler_commands_are_not_an_unknown_job_observation(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from myrmidon.execution import slurm

    monkeypatch.setattr(slurm.subprocess, 'run', lambda *args, **kwargs:
                        SimpleNamespace(returncode=1, stdout='', stderr='connection refused'))
    with pytest.raises(MyrmidonError, match='connection refused'):
        SlurmBackend(SlurmDefaults()).poll('42', JobSpec(argv=['engine'], cwd=tmp_path))


def test_the_job_id_is_read_from_what_sbatch_says():
    assert submitted_job_id((SLURM / "sbatch_submitted.txt").read_text()) == "15832962"


def test_submitted_attempt_can_be_identified_after_restart(tmp_path, monkeypatch):
    from myrmidon.execution import slurm

    attempt_id = "job-0123456789abcdef0123456789abcdef"
    submitted_before_midnight = datetime(2026, 12, 6, 23, 58, 12)
    reserved_at = submitted_before_midnight.replace(microsecond=500000).astimezone(UTC).isoformat()
    submitted = submitted_before_midnight.isoformat()
    older = (submitted_before_midnight - timedelta(seconds=1)).isoformat()
    accounting_rows = []
    commands = []

    def command(argv, **kwargs):
        commands.append(argv[0])
        if argv[0] == "sbatch":
            script = Path(argv[-1]).read_text()
            job_name = next(line.partition("=")[2] for line in script.splitlines()
                            if line.startswith("#SBATCH --job-name="))
            assert job_name == attempt_id
            accounting_rows.append(f"42|42|{job_name}|{submitted}")
            return CompletedProcess(argv, 0, stdout="Submitted batch job 42\n", stderr="")

        assert argv[0] == "sacct" and kwargs["timeout"] == 60
        # A query after midnight without -S would default to the new day and miss job 42.
        assert argv[argv.index("-S") + 1] == submitted
        assert "--duplicates" in argv
        rows = [f"43|43|{attempt_id}-other|{submitted}",
                f"42|42|previous-attempt|{submitted}",
                f"51|51|{attempt_id}|{older}",
                f"42.batch|42.batch|{attempt_id}|{submitted}",
                f"56|55_2|{attempt_id}|{submitted}", *accounting_rows]
        return CompletedProcess(argv, 0, stdout="\n".join(rows), stderr="")

    monkeypatch.setattr(slurm.subprocess, "run", command)
    spec = JobSpec(argv=["engine"], cwd=tmp_path, attempt_id=attempt_id)
    assert SlurmBackend().submit(spec) == "42"

    restarted_backend = SlurmBackend()
    assert restarted_backend.reconcile(attempt_id, reserved_at) == "42"
    accounting_rows.append(accounting_rows[0])
    assert restarted_backend.reconcile(attempt_id, reserved_at) is None
    accounting_rows[-1] = f"44|44|{attempt_id}|{submitted}"
    assert restarted_backend.reconcile(attempt_id, reserved_at) is None
    accounting_rows[-1] = f"44|44|{attempt_id}|Unknown"
    assert restarted_backend.reconcile(attempt_id, reserved_at) is None
    accounting_rows.clear()
    assert restarted_backend.reconcile(attempt_id, reserved_at) is None
    assert commands == ["sbatch", *["sacct"] * 5]


@pytest.mark.parametrize(
    "native,elapsed,limit,minutes,age,state,execution,effective,share,reason", [
        ("PENDING", "0:00", "1:00:00", 60, 0, JobState.QUEUED, 0, 3600, None, "not_running"),
        ("RUNNING", "5:00", "1:00:00", 60, 0, JobState.RUNNING, 300, 3600, 300 / 3600, None),
        ("RUNNING", "1-00:00:01", "2-00:00:00", 2880, 0, JobState.RUNNING,
         86401, 172800, 86401 / 172800, None),
        ("RUNNING", "5:00", "1:00:00", 60, 31, JobState.RUNNING,
         300, 3600, None, "stale_observation"),
        ("RUNNING", "5:00", "1:00:00", 60, -1, JobState.RUNNING,
         300, 3600, None, "stale_observation"),
        ("RUNNING", "5:00", "2:00:00", 60, 0, JobState.RUNNING,
         300, 7200, None, "conflicting_booking"),
        ("RUNNING", "5:00", "UNLIMITED", 60, 0, JobState.RUNNING,
         300, None, None, "invalid_effective_limit"),
        ("RUNNING", "5:00", "", 60, 0, JobState.RUNNING,
         300, None, None, "invalid_effective_limit"),
        ("RUNNING", "", "", 60, 0, JobState.RUNNING,
         None, None, None, "invalid_execution_time"),
        ("RUNNING", "-5:00", "1:00:00", 60, 0, JobState.RUNNING,
         None, 3600, None, "invalid_execution_time"),
        ("SUSPENDED", "5:00", "1:00:00", 60, 0, JobState.RUNNING,
         300, 3600, None, "not_running"),
    ],
)
def test_a_queued_or_running_jobs_state_is_read_from_squeue(
    tmp_path, monkeypatch, native, elapsed, limit, minutes, age, state, execution,
    effective, share, reason,
):
    from myrmidon.execution import slurm

    def command(argv, **kwargs):
        assert argv == ["squeue", "-j", "42", "-h", "-o", "%i|%j|%T|%M|%l|%C"]
        rows = (f"43|attempt|PENDING|0:00|1:00:00|1\n"
                f"42.batch|attempt|RUNNING|0:01|1:00:00|1\n"
                f"42|attempt|{native}|{elapsed}|{limit}|1\n")
        return CompletedProcess(argv, 0, stdout=rows, stderr="")

    monkeypatch.setattr(slurm.subprocess, "run", command)
    spec = JobSpec(argv=["engine"], cwd=tmp_path, attempt_id="attempt",
                   resources=Resources(walltime_min=minutes))
    status = SlurmBackend().poll("42", spec)
    assert (status.state, status.native_state, status.source) == (state, native, "squeue")
    assert (status.execution_s, status.effective_limit_s, status.requested_limit_s) == (
        execution, effective, minutes * 60)
    now = datetime.fromisoformat(status.observed_at) + timedelta(seconds=age)
    assert status.elapsed_share(now=now, max_age_s=30) == (share, reason)


@pytest.mark.parametrize("queue,code,error,accounting,state,reason", [
    ("43|attempt|RUNNING|5:00|1:00:00|1", 0, "", "42|42|attempt|COMPLETED|0:0|3|1",
     JobState.COMPLETED, "no_live_accounting_clock"),
    ("42|other|RUNNING|5:00|1:00:00|1", 0, "", "42|42|attempt|COMPLETED|0:0|3|1",
     JobState.COMPLETED, "no_live_accounting_clock"),
    ("42|other|RUNNING|5:00|1:00:00|1", 0, "", "42|42|attempt|RUNNING|0:0|3|1",
     JobState.UNKNOWN, "allocation_identity_mismatch"),
    ("42||RUNNING|5:00|1:00:00|1", 0, "", "", JobState.UNKNOWN, "allocation_identity_mismatch"),
    ("", 1, "Invalid job id specified", "42|42|attempt|COMPLETED|0:0|3|1",
     JobState.COMPLETED, "no_live_accounting_clock"),
    ("", 0, "", "", JobState.UNKNOWN, "missing_allocation"),
])
def test_a_job_squeue_no_longer_holds_has_no_queue_state(
    tmp_path, monkeypatch, queue, code, error, accounting, state, reason,
):
    from myrmidon.execution import slurm

    def command(argv, **kwargs):
        if argv[0] == "squeue":
            return CompletedProcess(argv, code, stdout=queue, stderr=error)
        assert argv == [
            "sacct", "-j", "42", "-n", "-X", "-P", "--duplicates", "-o",
            "JobIDRaw,JobID%64,JobName%64,State%64,ExitCode,ElapsedRaw,AllocCPUS",
        ]
        rows = (f"43|43|attempt|COMPLETED|0:0|81|2\n"
                f"42|42|other|FAILED|1:0|99|2\n"
                f"42.batch|42.batch|attempt|FAILED|1:0|89|1\n{accounting}")
        return CompletedProcess(argv, 0, stdout=rows, stderr="")

    monkeypatch.setattr(slurm.subprocess, "run", command)
    status = SlurmBackend().poll("42", JobSpec(argv=["engine"], cwd=tmp_path, attempt_id="attempt"))
    assert (status.state, status.unavailable_reason) == (state, reason)
    assert (status.exit_code, status.native_state) == (
        (0, "COMPLETED") if state.terminal else (None, None))


def test_slurm_clock_counts_execution_across_refreshes(tmp_path, monkeypatch):
    from myrmidon.execution import slurm

    tick = datetime(2000, 1, 1, tzinfo=UTC)

    class Clock(datetime):
        @classmethod
        def now(cls, tz):
            return tick

    rows = iter(["42|legacy|PENDING|0:00|1:00:00|1", "42|legacy|RUNNING|5:00|1:00:00|2",
                 "42|legacy|RUNNING|5:00|2:00:00|2"])
    monkeypatch.setattr(slurm, "datetime", Clock)
    monkeypatch.setattr(slurm.subprocess, "run", lambda argv, **_: CompletedProcess(
        argv, 0, stdout=next(rows), stderr=""))
    backend = SlurmBackend()
    spec = JobSpec(argv=["engine"], cwd=tmp_path)
    assert backend.poll("42", spec).state is JobState.QUEUED
    tick += timedelta(hours=2, minutes=5)
    running = backend.poll("42", spec)
    assert running.elapsed_share(now=tick, max_age_s=30) == (300 / 3600, None)
    assert (running.requested_cpus, running.allocated_cpus) == (1, 2)
    revised = backend.poll("42", spec)
    assert revised.unavailable_reason == "conflicting_booking"
    assert (revised.requested_limit_s, revised.effective_limit_s) == (3600, 7200)


# (sacct's answer, the state, the exit code, the exit signal)
ENDED = [((SLURM / name).read_text(), state, code, 0)
         for name, state, code in [("sacct_completed.txt", JobState.COMPLETED, 0),
                                   ("sacct_failed.txt", JobState.FAILED, 1),
                                   ("sacct_timeout.txt", JobState.TIMEOUT, 0),
                                   ("sacct_cancelled.txt", JobState.CANCELLED, 0)]]
# Grammar perturbations of the recorded failed row, not live scheduler recordings.
ENDED += [((SLURM / "sacct_failed.txt").read_text().replace("1:0", value),
           JobState.FAILED, code, signal)
          for value, code, signal in [("0:9", 0, 9), ("unknown", None, None),
                                      ("1:invalid", None, None)]]


@pytest.mark.parametrize("answer,state,code,signal", [
    *ENDED, ("RUNNING|0:0", JobState.RUNNING, None, None),
])
def test_an_ended_jobs_state_and_exit_code_are_read_from_sacct(
    tmp_path, answer, state, code, signal,
):
    spec = JobSpec(argv=["engine"], cwd=tmp_path, attempt_id="attempt")
    status = sacct_status(f"42|42|attempt|{answer}", "42", spec)
    assert (status.state, status.exit_code, status.exit_signal, status.detail) == (
        state, code, signal, f"sacct: {answer.strip()}")
    assert (status.scheduler_exit_code, status.scheduler_exit_source) == (
        code, "sacct.ExitCode" if code is not None else None)
    assert (status.program_exit_code, status.program_exit_source) == (None, None)


def test_a_job_accounting_holds_no_line_for_yet_has_no_ended_state(tmp_path):
    assert sacct_status("", "42", JobSpec(argv=["engine"], cwd=tmp_path)) is None


@pytest.mark.parametrize("elapsed,attempt_id,other_allocation", [
    ("14", "attempt", "42|42|other|COMPLETED|0:0|99|256\n"),
    ("0", "attempt", ""),
    ("", "attempt", ""),
    ("14", None, ""),
])
def test_a_jobs_elapsed_seconds_are_read_from_its_accounting(
    tmp_path, monkeypatch, elapsed, attempt_id, other_allocation,
):
    from myrmidon.execution import slurm

    rows = (f"43|43|attempt|COMPLETED|0:0|80|256\n"
            f"42.batch|42.batch|attempt|FAILED|1:0|90|256\n"
            f"{other_allocation}42|42|attempt|COMPLETED|0:0|{elapsed}|256")
    monkeypatch.setattr(slurm.subprocess, "run", lambda argv, **_: CompletedProcess(
        argv, 0, stdout=rows, stderr=""))
    spec = JobSpec(argv=["engine"], cwd=tmp_path, attempt_id=attempt_id,
                   resources=Resources(ntasks=3))
    backend = SlurmBackend()
    status = backend.accounting("42", spec)
    expected = float(elapsed) if elapsed else None
    assert (status.execution_s, status.allocated_cpus, status.requested_cpus) == (expected, 256, 3)
    assert (status.source, status.native_state) == ("sacct", "COMPLETED")
    assert backend.elapsed_s("42", spec) == expected


@pytest.mark.parametrize("rows,code,attempt_id", [
    ("", 0, "attempt"),
    ("42|42|other|COMPLETED|0:0|14|256", 0, "attempt"),
    ("42|42||COMPLETED|0:0|14|256", 0, "attempt"),
    ("42|42_1|attempt|COMPLETED|0:0|14|256", 0, "attempt"),
    ("42.batch|42.batch|attempt|COMPLETED|0:0|14|256", 0, "attempt"),
    ("42|42|attempt|COMPLETED|0:0|14|256", 1, "attempt"),
    ("42|42|attempt|RUNNING|0:0|14|256", 0, "attempt"),
    ("42|42|attempt|COMPLETED|0:0|14|256\n42|42|attempt|FAILED|1:0|11|256", 0, "attempt"),
    ("42|42|attempt|COMPLETED|0:0|14|256\n42|42|other|FAILED|1:0|11|256", 0, None),
])
def test_a_job_without_unique_terminal_accounting_has_no_elapsed_time(
    tmp_path, monkeypatch, rows, code, attempt_id,
):
    from myrmidon.execution import slurm

    monkeypatch.setattr(slurm.subprocess, "run", lambda argv, **_: CompletedProcess(
        argv, code, stdout=rows, stderr=""))
    backend = SlurmBackend()
    spec = JobSpec(argv=["engine"], cwd=tmp_path, attempt_id=attempt_id)
    assert backend.accounting("42", spec) is None
    assert backend.elapsed_s("42", spec) is None


@pytest.mark.parametrize("source,row", [
    ("squeue", "42|attempt|RUNNING|5:00|1:00:00|1"),
    ("sacct", "42|42|attempt|COMPLETED|0:0|14|1"),
])
def test_duplicate_allocation_rows_cannot_supply_a_poll(tmp_path, monkeypatch, source, row):
    from myrmidon.execution import slurm

    def command(argv, **kwargs):
        assert source != "squeue" or argv[0] == "squeue"
        rows = f"{row}\n{row}" if argv[0] == source else ""
        return CompletedProcess(argv, 0, stdout=rows, stderr="")

    monkeypatch.setattr(slurm.subprocess, "run", command)
    spec = JobSpec(argv=["engine"], cwd=tmp_path, attempt_id="attempt")
    with pytest.raises(MyrmidonError, match="multiple rows for allocation 42"):
        SlurmBackend().poll("42", spec)


# (the job, whether its program is threaded): every srun step gets the job's cores per task
STEPS = [(Resources(ntasks=1, cpus_per_task=48), None), (Resources(ntasks=48), 48)]


@pytest.mark.parametrize("res,ranks", STEPS)
def test_a_job_step_gets_the_cores_per_task_the_job_booked(tmp_path, res, ranks):
    spec = JobSpec(argv=["gmx", "mdrun"], cwd=tmp_path, stdout="o", stderr="e",
                   mpi_ranks=ranks, resources=res)
    lines = SlurmBackend().render_script(spec, "job").splitlines()
    export = lines.index("export SRUN_CPUS_PER_TASK=${SLURM_CPUS_PER_TASK:-1}")
    assert export < next(i for i, line in enumerate(lines) if line.startswith("srun"))


# (the policy file a command runs under, whether its line is the sandbox's): a model-written
# script carries one and is wrapped; an engine's command carries none and runs as it is
WRAPS = [("/study/.myrmidon/sandbox-1.json", True), (None, False)]


@pytest.mark.parametrize("policy,wrapped", WRAPS)
def test_a_model_written_command_is_wrapped_and_an_engine_command_is_not(tmp_path, policy,
                                                                         wrapped):
    spec = JobSpec(argv=["analysis.py"], cwd=tmp_path, sandbox=policy, env={"LABEL": "data"})
    lines = SlurmBackend().render_script(spec, "job").splitlines()
    run = next(line for line in lines if "analysis.py" in line)
    assert ("sandbox.py --policy" in run, "LABEL=data" in run,
            "export LABEL=data" in lines) == (wrapped, wrapped, not wrapped)


# (the policy file, the tasks booked, whether the command is kept from its step's variables):
# a script of one task starts programs of its own; one of several is an MPI program's ranks
ALONE = [("/study/.myrmidon/sandbox-1.json", 1, True),
         ("/study/.myrmidon/sandbox-1.json", 4, False), (None, 1, False)]


@pytest.mark.parametrize("policy,ntasks,alone", ALONE)
def test_only_a_confined_command_of_one_task_is_kept_from_its_steps_variables(
        tmp_path, policy, ntasks, alone):
    spec = JobSpec(argv=["analysis.py"], cwd=tmp_path, sandbox=policy,
                   resources=Resources(ntasks=ntasks))
    lines = SlurmBackend().render_script(spec, "job").splitlines()
    assert ("--alone" in next(line for line in lines if "analysis.py" in line)) == alone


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


@pytest.mark.parametrize("reply,disposition,code,detail", [
    (CompletedProcess([], 0, "", ""), "accepted", 0, None),
    (CompletedProcess([], 1, "", "Permission denied"), "refused", 1, "Permission denied"),
    (CompletedProcess([], 1, "", "Invalid job id specified"), "unknown", 1,
     "Invalid job id specified"),
    (FileNotFoundError(2, "No such file"), "refused", 2, "No such file"),
    (TimeoutExpired(["scancel", "42"], 60, stderr=b"response lost"), "unknown", None,
     "response lost"),
])
def test_cancel_commands_distinguish_denial_from_uncertainty(
    tmp_path, monkeypatch, reply, disposition, code, detail,
):
    from myrmidon.execution import slurm

    def command(argv, *, capture_output, text, timeout):
        assert argv == ["scancel", "42"]
        assert capture_output and text and timeout == 60
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr(slurm.subprocess, "run", command)
    result = SlurmBackend().cancel("42", JobSpec(argv=["engine"], cwd=tmp_path))
    assert (result.disposition, result.native_code, result.native_error) == (
        disposition, code, detail)


@pytest.mark.parametrize("profile,allocation,step", [
    ({}, "--gpus=2", "srun --ntasks=4 --cpus-per-task=3 gmx mdrun"),
    ({"allocation": "gres", "gpu_type": "fast", "srun_args": ["--gpu-bind=closest"]},
     "--gres=gpu:fast:2", "srun --ntasks=4 --cpus-per-task=3 --gpu-bind=closest gmx mdrun"),
])
def test_one_gpu_allocation_and_its_step(tmp_path, profile, allocation, step):
    from myrmidon.config import GPUProfile

    res = Resources(gpus=2, ntasks=4, cpus_per_task=3, partition="accelerated",
                    gpu=GPUProfile(ranks_per_gpu=2, threads_per_rank=3, **profile))
    spec = JobSpec(argv=["gmx", "mdrun"], cwd=tmp_path, resources=res)
    lines = SlurmBackend().render_script(spec, "job").splitlines()
    assert [line for line in lines if line.startswith(("#SBATCH --gpu", "#SBATCH --gres"))] == [
        f"#SBATCH {allocation}"]
    assert [line for line in lines if line.startswith("srun ")] == [step]
    assert "#SBATCH --nodes=1" in lines


@pytest.mark.parametrize("gpus", [0, 1])
@pytest.mark.parametrize("extra", [
    "#SBATCH --gres=gpu:4", "#SBATCH --gpus=4", "#SBATCH -G4", "#SBATCH --time=90",
    "#SBATCH --partition=other", "#SBATCH --nodes=2", "#SBATCH --ntasks=4",
    "#SBATCH --cpus-per-task=6", "#SBATCH --account=other", "#SBATCH --exclusive",
    "#SBATCH --array=1-3", "#SBATCH -a1-3", "# comment\n#SBATCH --mem-per-cpu=8G",
    "#SLURM --exclusive", "#PBS -J 1-3", "#BSUB -n 8",
])
def test_extra_directives_cannot_override_the_priced_allocation(tmp_path, extra, gpus):
    from myrmidon.execution.backend import SubmissionRejected

    backend = SlurmBackend(SlurmDefaults(extra_sbatch_lines=[extra]))
    spec = JobSpec(argv=["engine"], cwd=tmp_path,
                   resources=Resources(gpus=gpus, cpus_per_task=2, partition="accelerated"))
    with pytest.raises(SubmissionRejected):
        backend.validate_submission(spec)


@pytest.mark.parametrize("fields", [
    {"resources": {"account": "project --exclusive"}},
    {"resources": {"account": "project\n#SBATCH --array=1-3"}},
    {"resources": {"walltime_min": 0}},
    {"stdout": "output --array=1-3"},
    {"stderr": "error\n#SBATCH --exclusive"},
])
def test_unpriced_batch_options_are_refused(tmp_path, fields):
    from myrmidon.execution.backend import SubmissionRejected

    spec = JobSpec(argv=["engine"], cwd=tmp_path, **fields)
    with pytest.raises(SubmissionRejected):
        SlurmBackend().render_script(spec, "job")


def test_step_binding_cannot_override_the_configured_ranks(tmp_path):
    from myrmidon.config import GPUProfile
    from myrmidon.execution.backend import SubmissionRejected

    profile = GPUProfile(ranks_per_gpu=1, threads_per_rank=1, srun_args=["--ntasks=4"])
    spec = JobSpec(argv=["engine"], cwd=tmp_path, resources=Resources(gpus=1, gpu=profile))
    with pytest.raises(SubmissionRejected):
        SlurmBackend().validate_submission(spec)


@pytest.mark.parametrize("gpus", [0, 1])
def test_sbatch_cannot_inherit_allocation_overrides(tmp_path, monkeypatch, gpus):
    import os

    overrides = {"SBATCH_GPUS": "4", "SBATCH_ARRAY_INX": "1-3", "SBATCH_PARTITION": "other",
                 "SBATCH_TIMELIMIT": "90", "SLURM_CLUSTERS": "other", "SLURM_HINT": "compute_bound"}
    for key, value in overrides.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv("OMP_NUM_THREADS", "2")
    command = tmp_path / "submit"
    command.write_text("#!/bin/sh\n" + "".join(
        f'test -z "${{{key}+x}}" || exit 1\n' for key in overrides)
        + 'test "$OMP_NUM_THREADS" = 2 || exit 1\necho Submitted batch job 42\n')
    command.chmod(0o700)
    spec = JobSpec(argv=["engine"], cwd=tmp_path,
                   resources=Resources(gpus=gpus, partition="compute", cpus_per_task=2))
    assert SlurmBackend(sbatch=str(command)).submit(spec) == "42"
    assert overrides.items() <= os.environ.items()
