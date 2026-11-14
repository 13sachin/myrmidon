"""The GROMACS run writer is held to what GROMACS's readers take back from a run."""

import json
from pathlib import Path

import pytest

from myrmidon.core.observation import JobState
from myrmidon.engines.gromacs.collect import collect_run
from myrmidon.engines.gromacs.parse import run_facts
from myrmidon.engines.gromacs.run import sha256_cached, write_sidecar
from myrmidon.engines.gromacs.simulated import simulate
from myrmidon.engines.synthetic import written
from myrmidon.execution.backend import JobSpec
from myrmidon.execution.jobstore import JobRecord
from myrmidon.execution.simulated import Completed, Failed, TimedOut

FIXTURES = Path(__file__).parents[3] / "fixtures"
ACETONE = FIXTURES / "acetone" / "acetone_equilibrated.gro"


def _run_input(stage: Path, integrator="md", nsteps=5000, every="500") -> Path:
    """A run input and what its compile stated: acetone in water, 10 ps, its frames and
    energies written ``every`` steps."""
    tpr = stage / "nvt.tpr"
    tpr.write_bytes(b"run input")
    write_sidecar(tpr, run_input={
        "sha256": sha256_cached(tpr), "nsteps": str(nsteps), "dt": "0.002", "init-step": "0",
        "integrator": integrator, "natoms": "1528", "structure": str(ACETONE),
        "nstxout-compressed": every, "nstenergy": every})
    return tpr


def _job(stage: Path, *extra) -> JobSpec:
    return JobSpec(argv=["gmx", "mdrun", "-s", str(stage / "nvt.tpr"), "-deffnm", "nvt", *extra],
                   cwd=stage, stdout="nvt.stdout", stderr="nvt.stderr")


def _collected(ctx, spec, state, code):
    record = JobRecord(job_id="j1", backend="simulated", handle="h", spec=spec, state=state,
                       submitted_at="0", label="stage:nvt")
    return collect_run(ctx, record, state, code)


@pytest.fixture
def stage(ws_ctx):
    stage = ws_ctx.workspace.stage("nvt")
    _run_input(stage)
    return stage


def test_a_completed_run_is_collected_with_every_output_by_its_role(ws_ctx, stage):
    code = simulate(_job(stage), Completed())
    done = _collected(ws_ctx, _job(stage), JobState.COMPLETED, code)
    assert (code, done.ok, sorted(a.role for a in done.artifacts)) == (
        0, True, sorted(["checkpoint", "energy", "log", "structure", "trajectory",
                         "trajectory"]))


def test_a_completed_runs_log_says_it_finished_its_steps(stage):
    simulate(_job(stage), Completed())
    facts = run_facts((stage / "nvt.log").read_text()).value
    assert (facts["finished_normally"], facts.get("atoms")) == (True, 1528)


def test_a_simulated_run_records_no_pace(stage):
    """A run that took no time has no pace to size a booking from."""
    simulate(_job(stage), Completed())
    assert run_facts((stage / "nvt.log").read_text()).value.get("performance_ns_per_day") is None


def test_a_simulated_runs_trajectory_is_read_with_the_run_inputs_atoms(stage):
    mda = pytest.importorskip("MDAnalysis")
    simulate(_job(stage), Completed())
    u = mda.Universe(str(ACETONE), str(stage / "nvt.xtc"))
    assert (len(u.atoms), len(u.trajectory)) == (1528, 11)


def test_every_file_a_simulated_run_writes_says_it_is_synthetic(stage):
    simulate(_job(stage), Completed())
    written = [p for p in stage.glob("nvt.*") if not p.name.endswith(".json")
               and p.suffix in (".log", ".gro", ".xtc", ".trr", ".edr", ".cpt")]
    assert {json.loads(p.with_name(p.name + ".myrmidon.json").read_text())["synthetic"]
            for p in written} == {True}


def test_a_run_stopped_at_its_walltime_is_told_how_to_go_on(ws_ctx, stage):
    code = simulate(_job(stage), TimedOut(0.5))
    stopped = _collected(ws_ctx, _job(stage), JobState.TIMEOUT, code)
    assert (stopped.ok, "continue_run" in stopped.diagnosis) == (False, True)


def test_a_failed_run_leaves_the_engines_own_log(ws_ctx, stage):
    crashed = FIXTURES / "gromacs" / "mdrun_settle_crash.log"
    code = simulate(_job(stage), Failed(crashed))
    failed = _collected(ws_ctx, _job(stage), JobState.FAILED, code)
    assert (code, failed.ok, failed.log_tail.strip().splitlines()[-1]) == (
        1, False, crashed.read_text().strip().splitlines()[-1])


def test_a_continuation_goes_on_from_the_step_its_checkpoint_holds(stage):
    simulate(_job(stage), TimedOut(0.5))
    simulate(_job(stage, "-cpi", str(stage / "nvt.cpt"), "-append"), Completed())
    assert "Reading checkpoint file" in (stage / "nvt.log").read_text()


def test_a_minimisation_leaves_its_structure_and_a_converged_log(ws_ctx):
    stage = ws_ctx.workspace.stage("em")
    _run_input(stage, integrator="steep", nsteps=500)
    simulate(_job(stage), Completed())
    assert (run_facts((stage / "nvt.log").read_text()).value["finished_normally"],
            (stage / "nvt.gro").is_file(), (stage / "nvt.cpt").exists()) == (True, True, False)


def test_a_job_that_is_no_mdrun_is_not_this_writers(stage):
    assert simulate(JobSpec(argv=["cpmd.x", "run.inp"], cwd=stage), Completed()) is None


def test_a_run_input_named_relative_to_where_the_job_runs_is_read(stage):
    simulate(JobSpec(argv=["gmx", "mdrun", "-s", "nvt.tpr", "-deffnm", "nvt"], cwd=stage),
             Completed())
    assert run_facts((stage / "nvt.log").read_text()).value.get("atoms") == 1528


def test_a_minimisation_stopped_at_its_walltime_is_not_converged(ws_ctx):
    stage = ws_ctx.workspace.stage("em")
    _run_input(stage, integrator="steep", nsteps=500)
    code = simulate(_job(stage), TimedOut(0.5))
    assert (code, run_facts((stage / "nvt.log").read_text()).value.get("minimisation_converged")) \
        == (1, None)


def test_a_rerun_trajectory_carries_forces_on_every_frame(stage):
    mda = pytest.importorskip("MDAnalysis")
    simulate(_job(stage), Completed())
    simulate(JobSpec(argv=["gmx", "mdrun", "-s", "nvt.tpr", "-rerun", "nvt.xtc",
                           "-o", "rerun.trr", "-e", "rerun.edr", "-g", "rerun.log"],
                     cwd=stage), Completed())
    u = mda.Universe(str(ACETONE), str(stage / "rerun.trr"))
    assert [ts.has_forces for ts in u.trajectory] == [True] * 11


def test_a_simulated_stage_writes_the_frames_its_intervals_state(ws_ctx):
    """A stage of 5000 steps written every 50 leaves 101 trajectory and 101 energy frames."""
    mda = pytest.importorskip("MDAnalysis")
    stage = ws_ctx.workspace.stage("nvt")
    _run_input(stage, every="50")
    simulate(_job(stage), Completed())
    u = mda.Universe(str(ACETONE), str(stage / "nvt.xtc"))
    assert (len(u.trajectory), len(written(stage / "nvt.edr")["time_ps"])) == (101, 101)
