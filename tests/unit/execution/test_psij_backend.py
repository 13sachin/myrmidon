"""Adapter checks with synthetic allocation data and harmless local payloads."""

import json
import os
import shlex
import shutil
import subprocess
import sys
import time
from datetime import UTC, datetime, timedelta
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import pytest

from myrmidon.config import MyrmidonConfig, SlurmDefaults
from myrmidon.errors import MyrmidonError
from myrmidon.execution.backend import CoupledCmd, JobSpec, JobState, Resources, SubmissionRejected
from myrmidon.execution.psij_backend import PsijBackend

_SCHEDULER_COMMANDS = ("sbatch", "squeue", "sacct", "scancel", "scontrol", "srun")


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
    for name in (
        "cat", "chmod", "date", "dirname", "mkfifo", "mv", "rm", "seq", "sha256sum", "sleep",
        "wc",
    ):
        (commands / name).symlink_to(Path("/usr/bin") / name)
    fixtures = {
        "sbatch": """
            test -z "${SBATCH_GPUS+x}" || exit 98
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
            if [ "$1" = "-O" ]; then
                printf 'ID STATE REASON\n'
                if [ -e "$FAKE_SLURM_STATE/monitor" ]; then
                    cat "$FAKE_SLURM_STATE/monitor"
                    : > "$FAKE_SLURM_STATE/monitored"
                fi
                exit 0
            fi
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
        "scontrol": """
            [ "$*" = "show hostnames" ] && [ "$SLURM_NODELIST" = "node-a" ] || exit 98
            printf 'node-a\n'
        """,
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
    _assert_isolated_commands(tmp_path)
    if find_spec("psij") is None:
        pytest.skip("requires myrmidon[psij]")
    return state


def _assert_isolated_commands(root):
    assert os.environ["PATH"] == str(root / "bin")
    assert os.environ["HOME"] == str(root / "home")
    for name in _SCHEDULER_COMMANDS:
        command = shutil.which(name)
        assert command == str(root / "bin" / name)
        assert Path(command).resolve() == (root / "bin").resolve() / name
    assert shutil.which("mpirun") is None


def _in_isolated_process(worker, tmp_path, *args):
    # The PSI/J Slurm threads live and exit entirely within this command environment.
    call = (
        "import runpy, sys; "
        "from pathlib import Path; "
        "scope = runpy.run_path(sys.argv[1]); "
        "scope['_assert_isolated_commands'](Path(sys.argv[3])); "
        "scope[sys.argv[2]](*sys.argv[3:])"
    )
    proc = subprocess.run(
        [sys.executable, "-c", call, str(Path(__file__).resolve()), worker,
         str(tmp_path), *args],
        env={key: os.environ[key] for key in ("PATH", "HOME", "FAKE_SLURM_STATE", "PYTHONPATH")
             if key in os.environ} | {"LC_ALL": "C", "PYTHONDONTWRITEBYTECODE": "1"},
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
    assert resumed.reconcile_spec(other, reserved.isoformat(), timeout=1.0) == other_handle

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
    assert resumed.accounting(handle, spec) is None
    executor = resumed._executor(spec.executor_work_dir)
    exit_file = executor.work_directory / f"{handle}.ec"
    exit_file.write_text("7\n")
    failure = resumed.poll(handle, spec)
    assert failure.state is JobState.FAILED
    assert (failure.scheduler_exit_code, failure.program_exit_code) == (0, 7)
    failed_account = resumed.accounting(handle, spec)
    assert failed_account is not None
    assert (failed_account.state, failed_account.native_state, failed_account.execution_s) == (
        JobState.FAILED, "COMPLETED", 18,
    )
    assert (failed_account.scheduler_exit_code, failed_account.program_exit_code) == (0, 7)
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
    ({"sandbox": "policy", "mpi_ranks": 1}, False),
    ({"sandbox": "policy", "resources": Resources(ntasks=2)}, False),
    ({"sandbox": "policy", "env": {"BASH_ENV": "shell-hook"}}, False),
    ({"resources": Resources(gpus=1)}, False),
    ({"resources": Resources(ntasks=2), "mpi_ranks": 3}, False),
    ({"stdout": "missing/output"}, False),
    ({"stderr": "missing/error"}, False),
    ({"stderr": "."}, False),
    ({"stdout": "output/"}, False),
    ({"stdout": "/dev/tty"}, False),
    ({"stderr": "/dev/zero"}, False),
])
def test_unsupported_jobs_fail_before_executor_creation(isolated_commands, tmp_path, update, after):
    backend = PsijBackend(MyrmidonConfig(backend="psij-local"))
    spec = JobSpec(argv=["/bin/true"], cwd=tmp_path, executor_work_dir=tmp_path / "psij")
    with pytest.raises(SubmissionRejected):
        backend.validate_submission(spec.model_copy(update=update), after=after)
    assert backend._executors == {}
    assert not spec.executor_work_dir.exists()
    assert not (tmp_path / "job.out").exists()


@pytest.mark.parametrize("cancel", [False, True])
def test_local_wrapper_bounds_partner_failure_and_recovers_exit(
    isolated_commands, tmp_path, cancel,
):
    _in_isolated_process("_check_local_partner", tmp_path, str(int(cancel)))


def _check_local_partner(root, cancel):
    tmp_path = Path(root)
    cancel = bool(int(cancel))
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
        assert status.exit_code == (None if cancel else 7)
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


@pytest.mark.parametrize(
    "outcome", ["completed", "launcher_failure", "unreadable_policy", "interrupted"],
)
def test_local_completion_uses_the_attempt_exit_after_restart(isolated_commands, tmp_path, outcome):
    _in_isolated_process("_check_local_completion", tmp_path, outcome)


def _check_local_completion(root, outcome):
    tmp_path = Path(root)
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
    if outcome == "completed":
        spec = spec.model_copy(update={"stderr": os.devnull})
    elif outcome == "launcher_failure":
        spec = spec.model_copy(update={"stdout": "missing/output"})
        parent = tmp_path / "missing"
        parent.mkdir()
    elif outcome == "interrupted":
        reserved = datetime.now(UTC).isoformat()
        directory = spec.executor_work_dir / spec.attempt_id
        directory.mkdir(parents=True)
        (directory / "launch.sh").touch()
        resumed = PsijBackend(config)
        assert resumed.reconcile_spec(spec, reserved) is None
        status = resumed.poll("711", spec)
        assert status.state is JobState.UNKNOWN and status.exit_code is None
        assert status.unavailable_reason == "missing_local_attempt_evidence"
        with pytest.raises(MyrmidonError) as unresolved:
            resumed.submit(spec)
        assert not isinstance(unresolved.value, SubmissionRejected)
        return
    elif outcome == "unreadable_policy":
        hook = tmp_path / "shell-hook"
        shell_marker = tmp_path / "shell-hook-ran"
        hook.write_text(f": > {shlex.quote(str(shell_marker))}\n")
        os.environ["BASH_ENV"] = str(hook)
        python_marker = tmp_path / "python-hook-ran"
        (tmp_path / "sitecustomize.py").write_text(
            f"from pathlib import Path\nPath({str(python_marker)!r}).touch()\n"
        )
        spec = spec.model_copy(update={
            "sandbox": str(tmp_path / "missing-policy"), "prelude": None,
            "env": {"PYTHONPATH": str(tmp_path)}, "receipt": None, "receipt_inputs": [],
        })
    reserved = datetime.now(UTC).isoformat()
    if outcome == "launcher_failure":
        executor = backend._executor(spec.executor_work_dir)
        submit = executor.submit

        def lose_log_directory(job):
            parent.rmdir()
            return submit(job)

        with patch.object(executor, "submit", lose_log_directory):
            handle = backend.submit(spec)
    else:
        handle = backend.submit(spec)
    resumed = PsijBackend(config)
    deadline = time.monotonic() + 5
    status = resumed.poll(handle, spec)
    while not status.state.terminal and time.monotonic() < deadline:
        time.sleep(0.02)
        status = resumed.poll(handle, spec)
    if outcome == "launcher_failure":
        assert status.state is JobState.FAILED
        assert status.scheduler_exit_source == "psij_local_launcher"
        assert status.scheduler_exit_code and status.program_exit_code is None
        assert resumed.elapsed_s(handle, spec) == 0
        assert resumed.reconcile_spec(spec, reserved) == handle
        assert not (spec.executor_work_dir / spec.attempt_id / "start").exists()
        return
    if outcome == "unreadable_policy":
        assert status.state is JobState.FAILED
        assert status.program_exit_code == 1
        assert not shell_marker.exists()
        assert not python_marker.exists()
        assert not (tmp_path / "marker").exists()
        assert not (tmp_path / spec.stdout).read_text()
        return
    assert status.state is JobState.COMPLETED
    assert status.exit_code == status.program_exit_code == 0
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


def test_confined_payload_preserves_executable_with_equals(isolated_commands, tmp_path):
    executable = tmp_path / "program=variant"
    executable.write_text('#!/bin/sh\nprintf "%s\\n" "$PAYLOAD_VALUE" "$1"\n')
    executable.chmod(0o700)
    backend = PsijBackend(MyrmidonConfig(backend="psij-local"))
    spec = JobSpec(argv=[str(executable), "/bin/false"], cwd=tmp_path, sandbox="policy",
                   env={"PAYLOAD_VALUE": "a=b"})
    # Exercise the generated payload vector at the confinement boundary without depending
    # on the kernel's sandbox support.
    command = next(line for line in backend._wrapper(spec, tmp_path).splitlines()
                   if " --policy " in line)
    argv = shlex.split(command.removesuffix(" & pids[0]=$!"))
    payload = argv[argv.index("--") + 1:]
    proc = subprocess.run(payload, cwd=tmp_path, capture_output=True, text=True, timeout=5)
    assert proc.returncode == 0
    assert proc.stdout.splitlines() == ["a=b", "/bin/false"]


def _run_batch(root, handle, cwd, *, block_sidecar=False):
    """Run the exact file passed to fake sbatch, with the scheduler's job environment."""
    batch = Path((root / "state" / f"submit.{handle}").read_text().strip())
    assert batch.is_relative_to(root) and batch.is_file()
    sidecar = batch.with_name(f"{handle}.ec")
    if block_sidecar:
        sidecar.mkdir()
    result = subprocess.run(
        ["/bin/bash", str(batch)], cwd=cwd,
        env={**os.environ, "SLURM_JOB_ID": handle, "SLURM_NODELIST": "node-a"},
        capture_output=True, text=True, timeout=5,
    )
    assert batch.with_name(f"{handle}.nodefile").read_text() == "node-a\n"
    log = batch.with_name(f"{handle}.out").read_text()
    assert "_PSI_J_LAUNCHER_DONE" in log.splitlines(), (log, result.stderr)
    return result.returncode, sidecar


def test_stock_psij_batch_masks_a_program_failure(isolated_commands, tmp_path):
    _in_isolated_process("_check_stock_slurm", tmp_path)


def _check_stock_slurm(root):
    from psij import Job, JobExecutor, __version__
    from psij import JobSpec as PsiSpec
    from psij.executors.batch.slurm import SlurmExecutorConfig

    assert __version__ == "0.9.11"
    root = Path(root)
    executor = JobExecutor.get_instance(
        "slurm", config=SlurmExecutorConfig(work_directory=root / "stock", keep_files=True),
    )
    job = Job(PsiSpec(
        executable="/usr/bin/false", directory=root, launcher="single", inherit_environment=False,
    ))
    executor.submit(job)
    shell_code, sidecar = _run_batch(root, job.native_id, root)
    assert (shell_code, int(sidecar.read_text())) == (0, 1)


@pytest.mark.parametrize(
    ("payload", "evidence", "batch_exit", "program_exit", "scheduler_exit", "state", "reason",
     "successors"),
    [
        (0, "intact", 0, 0, 0, "COMPLETED", None, 1),
        (1, "intact", 1, 1, 1, "FAILED", None, 0),
        (7, "intact", 7, 7, 7, "FAILED", None, 0),
        (0, "blocked", 1, None, 1, "FAILED", None, 0),
        (0, "absent", 0, None, 0, "UNKNOWN", "missing_program_exit", 0),
        (7, "conflicting", 7, 7, 0, "FAILED", "conflicting_program_exit", 0),
    ],
    ids=["success", "false", "exit-seven", "blocked-sidecar", "absent-sidecar", "conflict"],
)
def test_a_real_rendered_batch_script_cannot_hide_a_program_failure_from_the_adapter(
    isolated_commands, tmp_path, payload, evidence, batch_exit, program_exit, scheduler_exit,
    state, reason, successors,
):
    _in_isolated_process(
        "_submit_and_run_batch", tmp_path, str(payload), evidence, str(batch_exit),
    )
    expected = json.dumps([scheduler_exit, program_exit, state, reason, successors])
    _in_isolated_process("_reattach_and_check_successor", tmp_path, expected)


def _submit_and_run_batch(root, payload, evidence, batch_exit):
    from myrmidon.core.tool import ToolContext
    from myrmidon.core.workspace import Workspace
    from myrmidon.execution.jobs import submit_job
    from myrmidon.execution.jobstore import open_jobstore

    root = Path(root)
    workspace = Workspace.create(root / "study", "study")
    config = MyrmidonConfig(backend="psij-slurm")
    ctx = ToolContext(config=config, workspace=workspace, backend=PsijBackend(config),
                      person="researcher")
    argv = {"0": ["/usr/bin/true"], "1": ["/usr/bin/false"],
            "7": ["/bin/bash", "-c", "exit 7"]}[payload]
    spec = JobSpec(
        argv=argv, cwd=workspace.root,
        prelude=["/bin/bash", "-c", 'printf "stdout marker"; printf "stderr marker" >&2'],
    )
    submission = submit_job(ctx, spec, kind="script", label="predecessor")
    record = open_jobstore(workspace).get(submission.job_id)
    batch = Path((root / "state" / f"submit.{record.handle}").read_text().strip())
    assert f'#SBATCH --job-name="{record.job_id}"' in batch.read_text().splitlines()
    shell_code, sidecar = _run_batch(
        root, record.handle, spec.cwd, block_sidecar=evidence == "blocked",
    )
    assert shell_code == int(batch_exit)
    if evidence == "blocked":
        assert sidecar.is_dir()
    else:
        assert int(sidecar.read_text()) == int(payload)
        if evidence == "absent":
            sidecar.unlink()
    assert (spec.cwd / spec.stdout).read_text() == "stdout marker"
    assert (spec.cwd / spec.stderr).read_text() == "stderr marker"


def _reattach_and_check_successor(root, expected):
    from myrmidon.core.tool import ToolContext
    from myrmidon.core.workspace import Workspace
    from myrmidon.execution.jobs import JobStatusRequest, job_status_of, submit_job
    from myrmidon.execution.jobstore import open_jobstore
    from myrmidon.tools import register_all

    scheduler_exit, program_exit, state, reason, successor_count = json.loads(expected)
    root = Path(root)
    scheduler = root / "state"
    workspace = Workspace.open(root / "study")
    config = MyrmidonConfig(backend="psij-slurm")
    backend = PsijBackend(config)
    ctx = ToolContext(config=config, workspace=workspace, backend=backend, person="researcher")
    store = open_jobstore(workspace)
    record, = store.list()
    handle = record.handle
    queue = scheduler / f"queue.{handle}"
    queue.write_text(f"{handle}|{record.job_id}|RUNNING|0:10|1:00:00|1\n")
    (scheduler / "monitor").write_text(f"{handle} R None\n")
    assert backend.poll(handle, record.spec).state is JobState.RUNNING
    # PSI/J's scheduler poller only queries when a job is registered with it.
    deadline = time.monotonic() + 6
    monitored = scheduler / "monitored"
    while not monitored.exists() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert monitored.is_file()

    queue.unlink()
    native_state = "COMPLETED" if scheduler_exit == 0 else "FAILED"
    (scheduler / f"accounting.{handle}").write_text(
        f"{handle}|{handle}|{record.job_id}|{native_state}|{scheduler_exit}:0|7|1\n"
    )
    status = backend.poll(handle, record.spec)
    assert (status.state, status.scheduler_exit_code, status.program_exit_code,
            status.unavailable_reason) == (
                JobState(state), scheduler_exit, program_exit, reason or "no_live_accounting_clock",
            ), status
    register_all()
    collected = job_status_of(ctx, JobStatusRequest(job_id=record.job_id))
    # A caller checks verified completion before submitting its successor.
    if collected.ok and collected.state == JobState.COMPLETED and collected.exit_code == 0:
        submit_job(ctx, JobSpec(argv=["/usr/bin/true"], cwd=workspace.root),
                   kind="script", label="successor")
    assert len(list(scheduler.glob("submit.*"))) == 1 + successor_count, collected
    assert len(store.list()) == 1 + successor_count, collected


def test_an_ambiguous_sbatch_response_preserves_the_reservation_for_reconciliation(
    isolated_commands, tmp_path,
):
    sbatch = tmp_path / "bin" / "sbatch"
    with sbatch.open("a") as script:
        script.write("\nprintf 'Proxy response sequence 999\\n'\n")
    _in_isolated_process("_submit_with_ambiguous_response", tmp_path)
    _in_isolated_process("_recover_ambiguous_response", tmp_path)


def _submit_with_ambiguous_response(root):
    from myrmidon.core.tool import ToolContext
    from myrmidon.core.workspace import Workspace
    from myrmidon.execution.jobs import StandingBooking, submit_job
    from myrmidon.execution.jobstore import open_jobstore

    root = Path(root)
    workspace = Workspace.create(root / "study", "study")
    config = MyrmidonConfig(backend="psij-slurm")
    ctx = ToolContext(config=config, workspace=workspace, backend=PsijBackend(config),
                      person="researcher")
    spec = JobSpec(argv=["/usr/bin/true"], cwd=workspace.root)
    with pytest.raises(StandingBooking):
        submit_job(ctx, spec, kind="script", label="predecessor")
    record, = open_jobstore(workspace).list()
    assert not record.handle and not record.state.terminal, record
    state = root / "state"
    assert (state / "count").read_text().strip() == "711"
    assert len(list(state.glob("submit.*"))) == 1
    batch = Path((state / "submit.711").read_text().strip())
    assert f'#SBATCH --job-name="{record.job_id}"' in batch.read_text().splitlines()


def _recover_ambiguous_response(root):
    from myrmidon.core.tool import ToolContext
    from myrmidon.core.workspace import Workspace
    from myrmidon.execution.jobs import JobStatusRequest, job_status_of
    from myrmidon.execution.jobstore import open_jobstore

    root = Path(root)
    workspace = Workspace.open(root / "study")
    config = MyrmidonConfig(backend="psij-slurm")
    ctx = ToolContext(config=config, workspace=workspace, backend=PsijBackend(config),
                      person="researcher")
    store = open_jobstore(workspace)
    record, = store.list()
    state = root / "state"
    submitted = datetime.now().replace(microsecond=0).isoformat()
    (state / "reconcile").write_text(
        f"999|999|another-attempt|{submitted}\n711|711|{record.job_id}|{submitted}\n"
    )
    (state / "queue.711").write_text(f"711|{record.job_id}|RUNNING|0:10|1:00:00|1\n")

    observed = job_status_of(ctx, JobStatusRequest(job_id=record.job_id))
    assert observed.state == JobState.RUNNING
    recovered, = store.list()
    assert (recovered.job_id, recovered.handle) == (record.job_id, "711")
    assert len(list(state.glob("submit.*"))) == 1


@pytest.mark.parametrize("overrides", [{"allocation": "gres", "gpu_type": "fast"},
                                       {"srun_args": ["--gpu-bind=closest"]}])
def test_psij_refuses_a_gpu_profile_it_cannot_launch(isolated_commands, tmp_path, overrides):
    from psij import JobSpec as PsijJobSpec

    from myrmidon.config import GPUProfile
    from myrmidon.execution.psij_slurm import configure_slurm

    profile = GPUProfile(ranks_per_gpu=1, threads_per_rank=1, **overrides)
    spec = JobSpec(argv=["engine"], cwd=tmp_path, resources=Resources(gpus=1, gpu=profile))
    with pytest.raises(SubmissionRejected):
        configure_slurm(PsijJobSpec(), spec, MyrmidonConfig(backend="psij-slurm"))


def test_psij_renders_a_single_node_for_a_generic_gpu_stage(isolated_commands, tmp_path):
    _in_isolated_process("_check_gpu_stage", tmp_path)


def _check_gpu_stage(root):
    from myrmidon.config import GPUProfile

    root = Path(root)
    backend = PsijBackend(MyrmidonConfig(backend="psij-slurm"))
    profile = GPUProfile(ranks_per_gpu=1, threads_per_rank=3, offload={"nb": "gpu"})
    spec = JobSpec(
        attempt_id="stage", cwd=root, executor_work_dir=root / "psij",
        argv=["gmx", "mdrun", "-ntomp", "3", "-nb", "gpu"], env={"OMP_NUM_THREADS": "3"},
        resources=Resources(ntasks=2, cpus_per_task=3, gpus=2, gpu=profile, partition="compute"))
    backend.validate_submission(spec)
    os.environ["SBATCH_GPUS"] = "4"
    handle = backend.submit(spec)
    assert os.environ["SBATCH_GPUS"] == "4"
    batch = Path((root / "state" / f"submit.{handle}").read_text().strip()).read_text()
    assert [line for line in batch.splitlines() if line.startswith(("#SBATCH --gpu",
                                                                  "#SBATCH --gres"))] == [
        '#SBATCH --gpus="2"']
    assert '#SBATCH --nodes="1"' in batch
    assert "#SBATCH --ntasks=2" in batch and "#SBATCH --cpus-per-task=3" in batch
    wrapper = (spec.executor_work_dir / spec.attempt_id / "launch.sh").read_text()
    assert "export OMP_NUM_THREADS=3" in wrapper
    assert "srun --ntasks=2 --exact gmx mdrun -ntomp 3 -nb gpu" in wrapper
