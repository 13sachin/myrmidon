"""The MiMiC run writers are held to what MiMiC's collectors take back from a run."""

import re
from pathlib import Path

import pytest

from myrmidon.core.observation import JobState
from myrmidon.engines.mimic.diagnostics import parse_cpmd_output
from myrmidon.engines.mimic.simulated import simulate
from myrmidon.execution.backend import CoupledCmd, JobSpec
from myrmidon.execution.collect import collect_job
from myrmidon.execution.jobstore import JobRecord
from myrmidon.execution.simulated import Completed, Failed, TimedOut

FIXTURES = Path(__file__).parents[3] / "fixtures"
#: a coupled NVE run's input as a stage renders it, starting afresh
NVE = re.sub(r"(?m)^\s*RESTART.*\n", "",
             (FIXTURES / "mimic_stages" / "nve_test_run_real.inp").read_text())


def _coupled(cwd: Path) -> JobSpec:
    (cwd / "run.inp").write_text(NVE)
    return JobSpec(argv=["cpmd.x", "run.inp"], cwd=cwd, stdout="cpmd.out", stderr="cpmd.err",
                   coupled=[CoupledCmd(argv=["gmx", "mdrun", "-s", "mimic.tpr", "-deffnm",
                                             "run"])])


def _collected(ctx, spec, kind, state, code, **meta):
    record = JobRecord(job_id="j1", backend="simulated", handle="h", spec=spec, state=state,
                       submitted_at="0", label="stage:run", meta={"kind": kind, **meta})
    return collect_job(ctx, record, state, code)


@pytest.fixture
def stage(ws_ctx):
    return ws_ctx.workspace.stage("run")


def test_a_completed_coupled_run_is_collected_as_finished(ws_ctx, stage):
    spec = _coupled(stage)
    code = simulate(spec, Completed())
    done = _collected(ws_ctx, spec, "mimic", JobState.COMPLETED, code)
    assert (code, done.ok) == (0, True)


def test_a_coupled_runs_log_reads_as_cpmds(stage):
    simulate(_coupled(stage), Completed())
    facts = parse_cpmd_output((stage / "cpmd.out").read_text())
    assert (facts["finished_normally"], facts["md_steps_completed"] > 0) == (True, True)


def test_a_coupled_run_leaves_what_its_next_segment_restarts_from(stage):
    simulate(_coupled(stage), Completed())
    assert {p.name for p in stage.iterdir()} >= {"RESTART.1", "LATEST", "ENERGIES", "GEOMETRY"}


def test_a_coupled_run_stopped_at_its_walltime_did_not_finish(stage):
    simulate(_coupled(stage), TimedOut(0.5))
    assert parse_cpmd_output((stage / "cpmd.out").read_text())["finished_normally"] is False


def test_a_failed_coupled_run_leaves_cpmds_own_words(ws_ctx, stage):
    spec = _coupled(stage)
    crashed = FIXTURES / "cpmd" / "multiplicity_without_lsd.out"
    code = simulate(spec, Failed(crashed))
    failed = _collected(ws_ctx, spec, "mimic", JobState.FAILED, code)
    assert (code, failed.ok, "INCOMPATIBLE WITH LDA" in failed.log_tail) == (1, False, True)


def test_a_restarted_segment_without_its_restart_stops_as_cpmd_does(stage):
    spec = _coupled(stage)
    (stage / "run.inp").write_text("&CPMD\nRESTART WAVEFUNCTION COORDINATES LATEST\n&END\n")
    assert simulate(spec, Completed()) != 0


def test_a_scan_runs_each_of_its_points(ws_ctx, stage):
    spec = _coupled(stage)
    spec.points = ["f00001", "f00003"]
    code = simulate(spec, Completed())
    scanned = _collected(ws_ctx, spec, "mimic_scan", JobState.COMPLETED, code, deffnm="run",
                         frames=[1, 3])
    assert (code, scanned.n_computed) == (0, 2)


def test_a_fit_is_collected_with_its_fitted_molecule(ws_ctx, stage):
    for name in ("acetone_equilibrated.top", "acetone.itp"):
        (stage / name).write_text((FIXTURES / "acetone" / name).read_text())
    spec = JobSpec(argv=["mimicpy", "fm", "-top", str(stage / "acetone_equilibrated.top")],
                   cwd=stage)
    code = simulate(spec, Completed())
    fitted = _collected(ws_ctx, spec, "parameter_fit", JobState.COMPLETED, code)
    assert (code, fitted.ok, (stage / "opt_acetone.itp").is_file()) == (0, True, True)


def test_a_job_that_is_no_mimic_runs_is_not_this_writers(stage):
    assert simulate(JobSpec(argv=["gmx", "mdrun"], cwd=stage), Completed()) is None


def test_a_failed_fit_leaves_its_own_words_where_the_collector_reads_them(ws_ctx, stage):
    spec = JobSpec(argv=["mimicpy", "fm", "-dresp"], cwd=stage, stderr="fm.stderr")
    code = simulate(spec, Failed(FIXTURES / "fm" / "fm_production_mdp.stderr"))
    failed = _collected(ws_ctx, spec, "parameter_fit", JobState.FAILED, code)
    assert (code, failed.ok, "is a MiMiC production mdp" in failed.log_tail) == (1, False, True)


def test_each_scan_point_runs_its_mm_half_on_the_scans_structure(stage):
    """The job's prelude names the structure each frame is cut from: the point's MM
    trajectory holds its atoms."""
    import json

    import MDAnalysis as mda

    acetone = FIXTURES / "acetone" / "acetone_equilibrated.gro"
    params = stage / "frames_params.json"
    params.write_text(json.dumps({"frames": [4], "structure": str(acetone)}))
    spec = _coupled(stage)
    spec.points, spec.prelude = ["f00004"], ["python", "-m", "batch", str(params)]
    spec.coupled[0].argv = ["gmx", "mdrun", "-s", "frame.tpr", "-deffnm", "run"]
    simulate(spec, Completed())
    trr = mda.coordinates.TRR.TRRReader(str(stage / "f00004" / "run.trr"))
    prepared = json.loads((stage / "prepared.json").read_text())["frames"]
    assert (trr.n_atoms, prepared) == (1528, [{"index": 4, "prepared": True}])
