from dataclasses import replace
from pathlib import Path

from myrmidon.engines.mimic.collect import coupled_findings

PREPQM = Path(__file__).parents[3] / "fixtures" / "mimicpy"


def test_what_a_selection_wrote_is_no_stages_input_until_its_spin_is_settled(ws_ctx, engine):
    """prepqm's input carries no confirmed multiplicity: a run on it is refused."""
    stage = ws_ctx.workspace.stage("qmmm")
    (stage / "cpmd.inp").write_text((PREPQM / "prepqm_sel_act.inp").read_text())
    (stage / "mimic.tpr").write_text("run input\n")
    found, _ = coupled_findings(replace(ws_ctx, process=engine), "01_qmmm/cpmd.inp",
                                "01_qmmm/mimic.tpr", None, None)
    assert "QM_MULTIPLICITY_UNCONFIRMED" in {w.id for w in found if w.severity == "block"}


def test_a_single_point_stopped_at_its_step_cap_is_collected_as_a_run_that_did_not_work(
        ws_ctx):
    """CPMD ends a wavefunction optimisation at MAXSTEP normally, exit 0 and a RESTART
    written; its own facts say the wavefunction did not converge, so collection does not call
    it a success, and the log goes with it (a real unconverged single point)."""
    from myrmidon.core.observation import JobState
    from myrmidon.engines.mimic.simulated import simulate
    from myrmidon.execution.backend import JobSpec
    from myrmidon.execution.collect import collect_job
    from myrmidon.execution.jobstore import JobRecord
    from myrmidon.execution.simulated import Completed

    stage = ws_ctx.workspace.stage("reference")
    (stage / "run.inp").write_text("&CPMD\n OPTIMIZE WAVEFUNCTION\n&END\n")
    spec = JobSpec(argv=["cpmd.x", "run.inp"], cwd=stage, stdout="cpmd.out", stderr="cpmd.err")
    log = Path(__file__).parents[3] / "fixtures" / "cpmd_singlepoint" / "unconverged.out"
    code = simulate(spec, Completed(log=log))
    record = JobRecord(job_id="j1", backend="simulated", handle="h", spec=spec,
                       state=JobState.COMPLETED, submitted_at="0", label="stage:reference",
                       meta={"kind": "mimic"})
    obs = collect_job(ws_ctx, record, JobState.COMPLETED, code)
    assert (code, obs.ok, "wavefunction optimisation stopped" in obs.diagnosis,
            bool(obs.log_tail), any(a.role == "restart" for a in obs.artifacts)) == (
        0, False, True, True, True)


def _told_to_read_geometry(tmp_path):
    from myrmidon.engines.mimic.collect import _reads_geometry

    source = tmp_path / "restarting.inp"
    source.write_text("&CPMD\n RESTART COORDINATES VELOCITIES WAVEFUNCTION\n&END\n")
    run_dir = tmp_path / "01_hot"
    run_dir.mkdir()
    return source, _reads_geometry(source, run_dir)


def test_a_restarting_input_is_told_to_read_the_snapshots_geometry(tmp_path):
    from myrmidon.engines.mimic.cpmd_input import parse_cpmd

    _, told = _told_to_read_geometry(tmp_path)
    assert parse_cpmd(told.read_text())["CPMD"][0].strip().endswith("GEOFILE")


def test_the_input_as_written_is_left_as_it_was(tmp_path):
    source, _ = _told_to_read_geometry(tmp_path)
    assert "GEOFILE" not in source.read_text()
