"""Opt-in three-rank MPI exchange through the PSI/J execution backends."""

import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from myrmidon.config import MyrmidonConfig
from myrmidon.execution.accounting import spec_booking, spec_core_h
from myrmidon.execution.backend import CoupledCmd, JobSpec, JobState, Resources
from myrmidon.execution.jobs import billed_core_h
from myrmidon.execution.jobstore import JobStore
from myrmidon.execution.psij_backend import PsijBackend

SOURCE = Path(__file__).resolve().parents[1] / "fixtures" / "psij" / "exchange.c"
SCHEDULER_COMMANDS = ("sbatch", "squeue", "sacct", "scancel", "scontrol", "srun")
EXITS = pytest.mark.parametrize("case,expected", [("pass", 0), ("fail", 7)])
RANKS = 3
WORKER = [sys.executable, str(Path(__file__).resolve())]


def _find(command, *, path=None):
    if found := shutil.which(command, path=path):
        return Path(found).absolute()
    pytest.skip(f"{command} is required for the selected MPI toy")


def _compile(directory):
    executable = directory / "exchange"
    subprocess.run(
        [_find("mpicc"), "-std=c99", "-Wall", "-Wextra", "-Werror", SOURCE, "-o", executable],
        check=True, timeout=30,
    )
    return executable


def _isolated_env(directory, *, slurm=False):
    """Use a private HOME and a command allowlist for the executor and its workers."""
    commands = directory / "commands"
    home = directory / "home"
    temp = directory / "tmp"
    for path in (commands, home, temp):
        path.mkdir()
    utilities = ("date", "dirname", "mv", "sleep", "env", "timeout")
    if slurm:
        utilities += ("cat", "chmod", "seq", "wc")
    for command in utilities:
        (commands / command).symlink_to(_find(command, path=os.defpath))
    for command in SCHEDULER_COMMANDS:
        if slurm:
            (commands / command).symlink_to(_find(command))
        assert shutil.which(command, path=str(commands)) == (
            str(commands / command) if slurm else None
        )
    return {"PATH": str(commands), "HOME": str(home), "TMPDIR": str(temp)}


def _logs(directory):
    assert (directory / "sender.out").read_text().splitlines() == ["sender ranks=2"]
    assert (directory / "receiver.out").read_text().splitlines() == [
        "receiver ranks=1 payload=17,18"
    ]


def _terminal(backend, handle, spec, *, seconds, on_active=None):
    deadline = time.monotonic() + seconds
    status = None
    while (remaining := deadline - time.monotonic()) > 0:
        status = backend.poll(handle, spec, timeout=min(remaining, 10))
        if status.state.terminal:
            return status
        if status.native_state == "RUNNING" and on_active:
            on_active(status)
            on_active = None
        time.sleep(0.25 if backend.name == "psij-local" else 1)
    pytest.fail(f"{handle} did not reach a terminal state within {seconds}s: {status}")


@pytest.mark.psij_local_mpi
@EXITS
def test_local_mpi_exchange(tmp_path, case, expected):
    pytest.importorskip("psij")
    hydra = _find("mpiexec.hydra")
    _compile(tmp_path)
    isolated = _isolated_env(tmp_path)
    env = _worker_env(isolated, "MYRMIDON_TEST_LOCAL_MPI")
    subprocess.run(
        [*WORKER, "local", str(tmp_path), str(hydra), case, str(expected)],
        env=env, check=True, timeout=55,
    )


def _worker_env(isolated, *opt_ins):
    names = ("PYTHONPATH", "PYTHONDONTWRITEBYTECODE", "LD_LIBRARY_PATH", "USER", "LOGNAME")
    names += opt_ins
    return {name: os.environ[name] for name in names if name in os.environ} | isolated


def _local_worker(tmp_path, hydra, case, expected):
    assert os.getenv("MYRMIDON_TEST_LOCAL_MPI") == "1"
    assert all(shutil.which(name) is None for name in SCHEDULER_COMMANDS)
    executable = tmp_path / "exchange"
    isolated = {name: os.environ[name] for name in ("PATH", "HOME", "TMPDIR")}
    # Require the Hydra executable by name and pin both the launcher and the host list.
    mpi_env = isolated | {"HYDRA_LAUNCHER": "fork"}
    if libraries := os.getenv("LD_LIBRARY_PATH"):
        mpi_env["LD_LIBRARY_PATH"] = libraries
    argv = [
        "timeout", "--foreground", "--kill-after=5s", "30s",
        "env", "-i", *(f"{name}={value}" for name, value in mpi_env.items()),
        str(hydra), "-hosts", "localhost", "-launcher", "fork",
        "-n", "2", str(executable), "sender", case, "0", "sender.out",
        ":", "-n", "1", str(executable), "receiver", case, "0", "receiver.out",
    ]
    spec = JobSpec(
        argv=argv, cwd=tmp_path, attempt_id="exchange", executor_work_dir=tmp_path / "executor",
        resources=Resources(ntasks=RANKS, walltime_min=1),
    )
    backend = PsijBackend(MyrmidonConfig(backend="psij-local"))
    handle = backend.submit(spec)
    try:
        status = _terminal(backend, handle, spec, seconds=42)
    finally:
        backend.cancel(handle, spec)
    assert status.state is (JobState.FAILED if expected else JobState.COMPLETED), status
    assert status.program_exit_code == expected
    assert status.program_exit_source == "psij_local_wrapper"
    _logs(tmp_path)


@pytest.mark.slurm
@pytest.mark.timeout(420)
@EXITS
def test_slurm_mpi_exchange(case, expected):
    pytest.importorskip("psij")
    config = MyrmidonConfig.load()
    partition = config.slurm.partition or config.compute.default_partition
    assert partition in config.compute.partitions, "configure the selected partition's billing"
    rates = config.compute.partitions[partition]
    assert rates.cores_per_node >= RANKS
    rate = rates.billed_per_node_h
    if not rates.node_exclusive:
        rate *= RANKS / rates.cores_per_node
    ceiling = float(os.getenv("MYRMIDON_TEST_SLURM_MAX_CORE_H", "0"))
    assert math.isfinite(ceiling) and ceiling >= 2 * rate / 60, (
        "set MYRMIDON_TEST_SLURM_MAX_CORE_H to the approved ceiling for two one-minute jobs"
    )

    # The MPI plugin is site-specific. Keep arbitrary srun and sbatch options out of the toy.
    mpi_plugin = os.getenv("MYRMIDON_TEST_SLURM_MPI")
    assert mpi_plugin is None or re.fullmatch(r"[a-zA-Z0-9_+-]+", mpi_plugin)
    slurm = config.slurm.model_copy(update={
        "coupled_launch": "multi-prog",
        "extra_sbatch_lines": [],
        "srun_args": [f"--mpi={mpi_plugin}"] if mpi_plugin else [],
    })
    config = config.model_copy(update={"backend": "psij-slurm", "slurm": slurm, "env_script": None})

    # The submit host and allocation must see the same files.
    with TemporaryDirectory(prefix="psij-mpi-", dir=config.studies_root.resolve()) as temp:
        directory = Path(temp)
        executable = _compile(directory)
        isolated = _isolated_env(directory, slurm=True)
        job_env = isolated.copy()
        for name in ("LD_LIBRARY_PATH", "SLURM_CONF", "SLURM_CONF_SERVER"):
            if name in os.environ:
                job_env[name] = os.environ[name]
        spec = JobSpec(
            argv=[str(executable), "sender", case, "12", "-"],
            cwd=directory, env=job_env, mpi_ranks=2, stdout="sender.out", stderr="sender.err",
            coupled=[CoupledCmd(
                argv=[str(executable), "receiver", case, "12", "-"],
                mpi_ranks=1, stdout="receiver.out", stderr="receiver.err",
            )],
            resources=Resources(ntasks=RANKS, walltime_min=1, partition=partition,
                                account=config.slurm.account),
            executor_work_dir=directory / "executor",
        )
        store = JobStore(directory / "jobs.sqlite3")
        estimate = spec_core_h(spec, config.compute)
        job_id, owner = store.reserve(
            config.backend, spec, "MPI exchange", {
                "core_h_estimate": estimate, "booking": spec_booking(spec, config.compute),
            }, "exchange", ceiling, {None},
        )
        assert owner
        (directory / "config.json").write_text(config.model_dump_json())
        env = _worker_env(job_env, "MYRMIDON_REAL_ENGINES", "MYRMIDON_TEST_LIVE_SLURM")
        env["SBATCH_NODES"] = "1"
        command = [*WORKER, "slurm", str(directory), job_id]
        try:
            subprocess.run(
                ["timeout", "--kill-after=3s", "25s", *command, "submit"],
                env=env, check=True, timeout=35,
            )
            submitted = store.get(job_id)
            assert submitted.handle and submitted.handle.isdecimal()
            subprocess.run([*command, "observe", str(expected)], env=env, check=True, timeout=310)
        finally:
            if not store.get(job_id).state.terminal:
                _cancel_slurm(directory, job_id, env)

        _logs(directory)
        reopened = JobStore(store.path, read_only=True)
        (settled,) = reopened.list()
        assert settled.job_id == job_id and settled.handle == submitted.handle
        assert settled.state is (JobState.FAILED if expected else JobState.COMPLETED)
        assert settled.meta["program_exit_code"] == settled.meta["scheduler_exit_code"] == expected
        allocation = settled.meta["accounting"]
        assert allocation["source"] == "sacct" and allocation["allocated_cpus"] >= RANKS
        elapsed = allocation["execution_s"]
        assert 0 < elapsed <= 60
        assert settled.meta["core_h_billed"] == round(rate * elapsed / 3600, 3)


def _cancel_slurm(directory, job_id, env):
    # Confirm the reserved name even when submission loses its reply.
    result = subprocess.run(
        ["squeue", "--me", "--name", job_id, "-h", "-o", "%i|%j"], cwd=directory,
        env=env, text=True, capture_output=True, check=True, timeout=10,
    )
    for row in result.stdout.splitlines():
        handle, _, name = row.strip().partition("|")
        if name == job_id and handle.isascii() and handle.isdecimal():
            subprocess.run(["scancel", handle], env=env, check=True, timeout=10)


def _slurm_worker(directory, job_id, operation, *args):
    assert os.getenv("MYRMIDON_REAL_ENGINES") == os.getenv("MYRMIDON_TEST_LIVE_SLURM") == "1"
    for name in SCHEDULER_COMMANDS:
        assert shutil.which(name) == str(directory / "commands" / name)
    store = JobStore(directory / "jobs.sqlite3")
    config = MyrmidonConfig.model_validate_json((directory / "config.json").read_text())
    record = store.get(job_id)
    spec = record.spec
    backend = PsijBackend(config)
    if operation == "submit":
        assert not record.handle
        store.attach(job_id, backend.submit(spec))
        return

    assert operation == "observe" and record.handle
    handle, expected = record.handle, int(args[0])
    active = []

    def see_active(status):
        assert status.source == "squeue"
        assert status.requested_limit_s == status.effective_limit_s == 60
        assert status.execution_s is not None and 0 <= status.execution_s < 60
        active.append(status)

    status = _terminal(backend, handle, spec, seconds=230, on_active=see_active)
    assert active, f"allocation {handle} was never observed running"
    assert status.state is (JobState.FAILED if expected else JobState.COMPLETED), status
    assert status.scheduler_exit_code == status.program_exit_code == expected, status
    assert status.program_exit_source == "psij_exit_file"
    assert status.exit_signal == 0
    (batch_output,) = spec.executor_work_dir.glob(f"*/{handle}.out")
    assert "_PSI_J_LAUNCHER_DONE" in batch_output.read_text().splitlines()
    nodes = batch_output.with_suffix(".nodefile").read_text().splitlines()
    assert nodes and len(set(nodes)) == 1

    ended, _ = store.observe(
        job_id, status.state, status.exit_code, program_exit_code=status.program_exit_code,
        scheduler_exit_code=status.scheduler_exit_code,
    )
    bill = billed_core_h(store, ended, backend, config.compute)
    assert bill is not None
    settled = store.get(job_id)
    assert billed_core_h(store, settled, backend, config.compute) == bill
    assert store.get(job_id).revision == settled.revision


if __name__ == "__main__":
    mode, location, *args = sys.argv[1:]
    if mode == "local":
        hydra, case, expected = args
        _local_worker(Path(location), hydra, case, int(expected))
    else:
        assert mode == "slurm"
        _slurm_worker(Path(location), *args)
