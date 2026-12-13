"""Adapter checks with synthetic allocation data and harmless local payloads."""

import json
import os
import shlex
import shutil
import subprocess
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from myrmidon.config import MyrmidonConfig, SlurmDefaults
from myrmidon.execution.backend import CoupledCmd, JobSpec, JobState, Resources, SubmissionRejected
from myrmidon.execution.psij_backend import PsijBackend


@pytest.fixture
def isolated_commands(tmp_path, monkeypatch):
    commands = tmp_path / "bin"
    commands.mkdir()
    home = tmp_path / "home"
    home.mkdir()
    state = tmp_path / "state"
    state.mkdir()
    monkeypatch.setenv("PATH", str(commands))
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("BASH_ENV", raising=False)
    monkeypatch.delenv("ENV", raising=False)
    monkeypatch.setenv("FAKE_SLURM_STATE", str(state))
    for name in ("cat", "chmod", "date", "dirname", "mkfifo", "mv", "rm", "sha256sum", "sleep"):
        (commands / name).symlink_to(Path("/usr/bin") / name)
    fixtures = {
        "sbatch": """
            if [ -e "$FAKE_SLURM_STATE/reject" ]; then
                printf '%s\n' 'Invalid account or account/partition combination'
                exit 1
            fi
            n=710
            if [ -e "$FAKE_SLURM_STATE/count" ]; then
                read -r n < "$FAKE_SLURM_STATE/count"
            fi
            n=$((n + 1))
            printf '%s\n' "$n" > "$FAKE_SLURM_STATE/count"
            printf '%s\n' "$1" > "$FAKE_SLURM_STATE/submit.$n"
            printf 'Submitted batch job %s\n' "$n"
        """,
        "squeue": """
            if [ "$1" = "-O" ]; then printf 'ID STATE REASON\n'; exit 0; fi
            [ "$1" = "-j" ] || exit 98
            [ ! -e "$FAKE_SLURM_STATE/queue.$2" ] || cat "$FAKE_SLURM_STATE/queue.$2"
        """,
        "sacct": """
            case "$1" in
                -S) f=reconcile ;;
                -j) f="accounting.$2" ;;
                *) exit 98 ;;
            esac
            [ ! -e "$FAKE_SLURM_STATE/$f" ] || cat "$FAKE_SLURM_STATE/$f"
        """,
        "scancel": """printf '%s\n' "$*" > "$FAKE_SLURM_STATE/cancel" """,
        "scontrol": "exit 98",
        "srun": """
            printf '%s\n' "$*" >> "$FAKE_SLURM_STATE/steps"
            shift
            case "$1" in
                --exact) shift; exec "$@" ;;
                --distribution=block:cyclic)
                    [ "$2" = "--kill-on-bad-exit=1" ] && [ "$3" = "--multi-prog" ] || exit 98
                    while read -r ranks program; do
                        SLURM_PROCID="${ranks%%-*}" /bin/sh "$program" || exit "$?"
                    done < "$4" ;;
                *) exit 98 ;;
            esac
        """,
    }
    for name, body in fixtures.items():
        path = commands / name
        path.write_text("#!/bin/sh\n" + body)
        path.chmod(0o700)
        assert shutil.which(name) == str(path)
    assert shutil.which("mpirun") is None
    pytest.importorskip("psij")
    return state


def _in_isolated_process(worker, tmp_path, *args):
    # The PSI/J Slurm threads live and exit entirely within this command environment.
    call = (
        "import runpy, sys; "
        "runpy.run_path(sys.argv[1])[sys.argv[2]](*sys.argv[3:])"
    )
    proc = subprocess.run(
        [sys.executable, "-c", call, str(Path(__file__).resolve()), worker,
         str(tmp_path), *args],
        capture_output=True, text=True, timeout=20,
    )
    assert proc.returncode == 0, proc.stderr[-2500:]


@pytest.mark.parametrize("mode", ["steps", "multi-prog"])
def test_the_adapter_maps_the_coupled_spec_once_and_preserves_receipts(
    isolated_commands, tmp_path, mode,
):
    _in_isolated_process("_check_coupled_slurm", tmp_path, mode)


def _check_coupled_slurm(root, mode):
    root = Path(root)
    state = root / "state"
    setup = root / "environment.sh"
    setup.write_text("export SITE_INIT=prepared\nexport TEST_VALUE=default\n")
    (root / "input").write_text("data\n")
    (root / "receipt").mkdir()
    config = MyrmidonConfig(
        backend="psij-slurm", env_script=setup,
        slurm=SlurmDefaults(partition="compute", account="project",
                            coupled_launch=mode, srun_args=["--distribution=block:cyclic"]),
    )
    backend = PsijBackend(config)
    spec = JobSpec(
        attempt_id="job-first", argv=["/bin/bash", "-c",
                                     'printf "%s:%s:%s" "$SITE_INIT" "$TEST_VALUE" "$1"; '
                                     'printf "primary error" >&2; : > primary.done', "_",
                                     "argument with spaces"],
        cwd=root, env={"TEST_VALUE": "override 'quoted'"},
        stdout="primary.out", stderr="primary.err",
        resources=Resources(ntasks=3, cpus_per_task=4, gpus=2, walltime_min=23),
        mpi_ranks=2, prelude=["/bin/bash", "-c", 'printf ready > prelude'],
        coupled=[CoupledCmd(argv=["/bin/bash", "-c",
                                  'until [ -e primary.done ]; do /bin/sleep 0.02; done; '
                                  'test -f prelude && printf "partner"; '
                                  'printf "partner error" >&2; exit 7'], mpi_ranks=1)],
        receipt="receipt", receipt_inputs=["input"], executor_work_dir=root / "psij",
    )
    backend.validate_submission(spec)
    handle = backend.submit(spec)
    assert handle == "711"
    name = Path((state / f"submit.{handle}").read_text().strip())
    batch = name.read_text()
    assert "#SBATCH --ntasks=3" in batch
    assert "#SBATCH --cpus-per-task=4" in batch
    assert '#SBATCH --gpus="2"' in batch
    assert '#SBATCH --partition="compute"' in batch
    assert '#SBATCH --account="project"' in batch
    assert "#SBATCH --time=0:23:0" in batch
    assert "#SBATCH --nodes=" not in batch
    assert "single_launch.sh" in batch
    assert "srun_launch.sh" not in batch
    assert "FAKE_SLURM_STATE=" not in batch
    wrapper = spec.executor_work_dir / spec.attempt_id / "launch.sh"
    exec_env = {**os.environ, "SLURM_JOB_ID": handle, "SLURM_CPUS_PER_TASK": "4"}
    result = subprocess.run(["/bin/bash", str(wrapper)], cwd=root, env=exec_env, timeout=5)
    assert result.returncode == 7
    assert (root / "primary.out").read_text() == "prepared:override 'quoted':argument with spaces"
    assert (root / "primary.err").read_text() == "primary error"
    assert (root / "coupled.out").read_text() == "partner"
    assert (root / "coupled.err").read_text() == "partner error"
    assert (root / "receipt" / "input_hashes.before").read_text().endswith("  input\n")
    execution = json.loads((root / "receipt" / "execution.json").read_text())
    assert execution["job"] == handle and execution["exit_code"] == 7
    steps = (state / "steps").read_text().splitlines()
    if mode == "steps":
        assert sorted(step.split()[:2] for step in steps) == [
            ["--ntasks=1", "--exact"], ["--ntasks=2", "--exact"],
        ]
    else:
        assert len(steps) == 1
        assert steps[0].startswith("--ntasks=3 --distribution=block:cyclic --kill-on-bad-exit=1")
        conf = root / shlex.split(steps[0])[-1]
        assert [line.split()[0] for line in conf.read_text().splitlines()] == ["0-1", "2-2"]


def test_a_restarted_adapter_adopts_only_its_original_allocation(isolated_commands, tmp_path):
    _in_isolated_process("_check_slurm_restart", tmp_path)


def _check_slurm_restart(root):
    root = Path(root)
    state = root / "state"
    config = MyrmidonConfig(backend="psij-slurm")
    first = PsijBackend(config)
    spec = JobSpec(attempt_id="job-one", argv=["/bin/true"], cwd=root,
                   executor_work_dir=root / "psij")
    other = spec.model_copy(update={"attempt_id": "job-two"})
    reserved = datetime.now(UTC) - timedelta(minutes=1)
    handle, other_handle = first.submit(spec), first.submit(other)
    assert (handle, other_handle) == ("711", "712")
    resumed = PsijBackend(config)
    assert resumed.poll(handle, spec, timeout=0.1).state is JobState.UNKNOWN

    submitted = datetime.now().replace(microsecond=0).isoformat()
    (state / "reconcile").write_text(
        f"{handle}|{handle}|job-one|{submitted}\n"
        f"{other_handle}|{other_handle}|job-two|{submitted}\n")
    assert resumed.reconcile_spec(spec, reserved.isoformat()) == handle
    assert resumed.reconcile_spec(other, reserved.isoformat()) == other_handle

    live = state / f"queue.{handle}"
    live.write_text(f"{handle}|job-two|RUNNING|0:10|1:00:00|1\n")
    assert resumed.poll(handle, spec).unavailable_reason == "allocation_identity_mismatch"
    live.write_text(f"{handle}|job-one|RUNNING|0:10|1:00:00|1\n")
    active = resumed.poll(handle, spec)
    assert active.state is JobState.RUNNING
    assert active.execution_s == 10 and active.allocated_cpus == 1
    assert resumed.cancel(handle, spec).disposition == "accepted"
    assert (state / "cancel").read_text().strip() == handle

    live.unlink()
    (state / f"accounting.{handle}").write_text(
        f"{handle}|{handle}|job-one|COMPLETED|0:0|18|1\n"
    )
    pending = resumed.poll(handle, spec)
    assert pending.state is JobState.UNKNOWN
    assert pending.scheduler_exit_code == 0 and pending.program_exit_code is None
    assert pending.unavailable_reason == "missing_program_exit"
    executor = resumed._executor(spec.executor_work_dir)
    exit_file = executor.work_directory / f"{handle}.ec"
    exit_file.write_text("7\n")
    failure = resumed.poll(handle, spec)
    assert failure.state is JobState.FAILED
    assert (failure.scheduler_exit_code, failure.program_exit_code) == (0, 7)
    exit_file.write_text("0\n")
    completed = resumed.poll(handle, spec)
    assert completed.state is JobState.COMPLETED
    account = resumed.accounting(handle, spec)
    assert account is not None
    assert (account.execution_s, account.source, account.allocated_cpus) == (18, "sacct", 1)

    (state / "reconcile").write_text(
        f"{handle}|{handle}|job-one|{submitted}\n"
        f"{other_handle}|{other_handle}|job-one|{submitted}\n")
    assert resumed.reconcile_spec(spec, reserved.isoformat()) is None
    (state / "reject").touch()
    rejected = spec.model_copy(update={"attempt_id": "job-rejected"})
    with pytest.raises(SubmissionRejected):
        first.submit(rejected)
    assert (state / "count").read_text().strip() == other_handle


@pytest.mark.parametrize(("update", "after"), [
    ({}, True),
    ({"points": ["point"]}, False),
    ({"sandbox": "policy", "coupled": [CoupledCmd(argv=["/bin/true"])]}, False),
    ({"resources": Resources(gpus=1)}, False),
    ({"resources": Resources(ntasks=2), "mpi_ranks": 3}, False),
])
def test_unsupported_jobs_fail_before_executor_creation(isolated_commands, tmp_path, update, after):
    backend = PsijBackend(MyrmidonConfig(backend="psij-local"))
    spec = JobSpec(argv=["/bin/true"], cwd=tmp_path, executor_work_dir=tmp_path / "psij")
    with pytest.raises(SubmissionRejected):
        backend.validate_submission(spec.model_copy(update=update), after=after)
    assert backend._executors == {}
    assert not spec.executor_work_dir.exists()


@pytest.mark.parametrize("cancel", [False, True])
def test_local_wrapper_bounds_partner_failure_and_recovers_exit(
    isolated_commands, tmp_path, cancel,
):
    config = MyrmidonConfig(backend="psij-local")
    backend = PsijBackend(config)
    partner = CoupledCmd(
        argv=["/bin/bash", "-c", "echo $$ > child.pid; exec /bin/sleep 120"],
    )
    primary = (
        ["kill -0 $(cat child.pid); exit 7"] if not cancel else ["exec /bin/sleep 120"]
    )
    # Both programs start asynchronously. The failing program waits until its partner has
    # established its identity, so the test observes cleanup of a running peer.
    primary = ['until [ -s child.pid ]; do /bin/sleep 0.02; done', *primary]
    spec = JobSpec(
        attempt_id="job-local", cwd=tmp_path, executor_work_dir=tmp_path / "psij",
        argv=["/bin/bash", "-c", "; ".join(primary)], resources=Resources(ntasks=2),
        coupled=[partner],
    )
    before = datetime.now(UTC).isoformat()
    handle = backend.submit(spec)
    resumed = PsijBackend(config)
    deadline = time.monotonic() + 5
    try:
        if cancel:
            while not (tmp_path / "child.pid").exists() and time.monotonic() < deadline:
                time.sleep(0.02)
            assert resumed.poll(handle, spec).state is JobState.RUNNING
            result = resumed.cancel(handle, spec)
            assert result.disposition == "accepted", result
        while time.monotonic() < deadline:
            status = resumed.poll(handle, spec)
            if status.state.terminal:
                break
            time.sleep(0.02)
        assert status.state is (JobState.CANCELLED if cancel else JobState.FAILED)
        assert status.program_exit_code == (None if cancel else 7)
        assert resumed.reconcile_spec(spec, before) == handle
        child = (tmp_path / "child.pid").read_text().strip()
        try:
            proc_state = Path(f"/proc/{child}/stat").read_text().rpartition(") ")[2].split()[0]
        except FileNotFoundError:
            proc_state = None
        assert proc_state is None
    finally:
        resumed.cancel(handle, spec)


def test_local_completion_uses_the_attempt_exit_after_restart(isolated_commands, tmp_path):
    config = MyrmidonConfig(backend="psij-local")
    backend = PsijBackend(config)
    (tmp_path / "receipt").mkdir()
    (tmp_path / "input").write_text("data\n")
    spec = JobSpec(
        attempt_id="job-local", cwd=tmp_path, executor_work_dir=tmp_path / "psij",
        argv=["/bin/bash", "-c", 'test -f marker && printf "%s" "$1"', "_", "hello world"],
        stdout="log with spaces", prelude=["/bin/bash", "-c", ": > marker"],
        receipt="receipt", receipt_inputs=["input"],
    )
    handle = backend.submit(spec)
    resumed = PsijBackend(config)
    deadline = time.monotonic() + 5
    status = resumed.poll(handle, spec)
    while not status.state.terminal and time.monotonic() < deadline:
        time.sleep(0.02)
        status = resumed.poll(handle, spec)
    assert status.state is JobState.COMPLETED
    assert status.program_exit_code == 0
    assert (tmp_path / spec.stdout).read_text() == "hello world"
    assert json.loads((tmp_path / "receipt" / "execution.json").read_text())["job"] == handle
    assert resumed.elapsed_s(handle, spec) is not None

    (spec.executor_work_dir / spec.attempt_id / "exit").write_bytes(b"\xff")
    fresh = PsijBackend(config)
    unavailable = fresh.poll(handle, spec)
    while unavailable.state is JobState.RUNNING and time.monotonic() < deadline:
        time.sleep(0.02)
        unavailable = fresh.poll(handle, spec)
    assert unavailable.state is JobState.UNKNOWN
    assert unavailable.unavailable_reason == "missing_program_exit"
