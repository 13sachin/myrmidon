from dataclasses import replace
from pathlib import Path

import pytest

from myrmidon.engines.mimic.collect import coupled_findings, diagnose_log

FIXTURES = Path(__file__).parents[3] / "fixtures"
PREPQM = FIXTURES / "mimicpy"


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


# (a real CPMD log, the error file CPMD left beside it, the code the diagnosis states)
DIAGNOSED = [
    ("cpmd/multiplicity_without_lsd.out", "cpmd/multiplicity_without_lsd.LocalError.log",
     "CPMD_ABORTED"),
    ("cpmd_singlepoint/unconverged.out", None, "CPMD_WAVEFUNCTION_NOT_CONVERGED"),
    ("cpmd/acetone_bomd_running.out", None, "CPMD_NOT_FINISHED"),
]


@pytest.mark.parametrize("log,local_error,code", DIAGNOSED)
def test_a_run_that_did_not_work_is_coded_by_what_stopped_it(ws_ctx, log, local_error, code):
    stage = ws_ctx.workspace.stage("qmmm")
    (stage / "cpmd.out").write_text((FIXTURES / log).read_text())
    if local_error:
        (stage / "LocalError-0-0-0.log").write_text((FIXTURES / local_error).read_text())
    assert diagnose_log(ws_ctx, stage / "cpmd.out").error.code == code


def test_a_coupled_run_input_outside_the_study_builds_a_job_run_in_the_study(ws_ctx, tmp_path):
    from types import SimpleNamespace as NS

    from myrmidon.engines.mimic.collect import build_job
    from myrmidon.engines.registry import Layout
    from myrmidon.execution.backend import Resources

    where = tmp_path / "researcher"
    where.mkdir()
    (where / "run.inp").write_text((FIXTURES / "mimic_stages" / "nve_test_run_real.inp")
                                   .read_text())
    (where / "mimic.tpr").write_text("run input\n")
    job = build_job(ws_ctx, NS(kind="dynamics", name="nve"),
                    {"cpmd_input": where / "run.inp", "tpr": where / "mimic.tpr"},
                    Layout(ntasks=1, partner_ntasks=1),
                    NS(resources=Resources, continue_run=False, snapshot=None))
    assert Path(job.spec.cwd).resolve().is_relative_to(ws_ctx.workspace.root.resolve())


def test_unread_partition_charge_keeps_its_source(ws_ctx):
    from types import SimpleNamespace

    from myrmidon.engines.mimic.collect import _sidecar_charge

    path = ws_ctx.workspace.root / "region.json"
    path.write_text("{")
    partition = SimpleNamespace(outputs=[SimpleNamespace(role="provenance", path="region.json")])
    charge, findings = _sidecar_charge(ws_ctx.workspace, partition)
    assert charge is None
    assert findings[0].details["file"] == "region.json"
    assert findings[0].details["first_row"] == "{"
    path.write_text('{"charge": 0}')
    assert _sidecar_charge(ws_ctx.workspace, partition) == (0, [])
    path.write_text('{"charge": null}')
    assert _sidecar_charge(ws_ctx.workspace, partition) == (None, [])


@pytest.mark.parametrize("text", ["{", "[]"])
def test_unread_spin_review_is_visible_in_coupled_prechecks(ws_ctx, engine, text):
    from myrmidon.core.observation import Observation, model_view
    from myrmidon.engines.mimic.collect import _reviewed

    stage = ws_ctx.workspace.stage("qmmm")
    (stage / "cpmd.inp").write_text((PREPQM / "prepqm_sel_act.inp").read_text())
    (stage / "mimic.tpr").write_text("run input\n")
    side = stage / "cpmd.inp.myrmidon.json"
    side.write_text(text)
    reading = _reviewed(side)
    assert reading.value is False
    assert reading.unread[0].first_row == text
    found, _ = coupled_findings(replace(ws_ctx, process=engine), "01_qmmm/cpmd.inp",
                                "01_qmmm/mimic.tpr", None, None)
    view = model_view(Observation(ok=False, summary="checked", findings=found))
    unread = [f for f in view["findings"] if f["id"] == "READER_DATA_UNREAD"]
    assert unread[0]["details"]["file"] == "01_qmmm/cpmd.inp.myrmidon.json"


def test_absent_spin_review_is_unconfirmed_without_parse_failure(tmp_path):
    from myrmidon.engines.mimic.collect import _reviewed

    reading = _reviewed(tmp_path / "absent.json")
    assert reading.value is False and not reading.unread


def test_scan_input_selection_retains_failed_trajectory_reads(ws_ctx, monkeypatch):
    from types import SimpleNamespace

    from tests.unit.analysis.test_tools_snapshot import MINI_GRO, _write_trr

    from myrmidon.core import lineage
    from myrmidon.engines.mimic.collect import stage_inputs

    root = ws_ctx.workspace.root
    (root / "system.gro").write_text(MINI_GRO)
    _write_trr(root / "valid.trr", root / "system.gro", n_frames=2)
    # An absent preferred trajectory must not hide why the next one was chosen.
    outputs = [SimpleNamespace(path=p, role="trajectory") for p in ("missing.xtc", "valid.trr")]
    monkeypatch.setattr(lineage, "stage_run", lambda *args: (outputs, None))
    monkeypatch.setattr(lineage, "stage_parameters", lambda *args: (None, None))
    monkeypatch.setattr(lineage, "system_file", lambda *args: None)
    mandate = SimpleNamespace(
        system=SimpleNamespace(files=[SimpleNamespace(path="system.gro", kind="structure")]),
        method=SimpleNamespace(starts_from=lambda stage: SimpleNamespace(name="prior")))
    stage = SimpleNamespace(name="scan", kind="single_point",
                            scan=SimpleNamespace(parameter="frames"))
    chosen, findings = stage_inputs(ws_ctx, mandate, stage, {}, False)
    assert chosen["trajectory"] == "valid.trr"
    assert findings[0].details["file"] == "missing.xtc"
    assert findings[0].details["section"] == "trajectory frames"


def test_scan_prechecks_expose_unread_frame_count(ws_ctx):
    from types import SimpleNamespace

    from myrmidon.engines.mimic.collect import job_findings

    stage = SimpleNamespace(name="scan", kind="single_point",
                            scan=SimpleNamespace(parameter="frames", values=[0]))
    inputs = {kind: ws_ctx.workspace.root / kind for kind in (
        "cpmd_input", "mdp", "trajectory", "topology", "qm_selection", "structure")}
    findings = job_findings(ws_ctx, stage, inputs, 10)
    assert findings[0].details["file"] == "trajectory"
    assert findings[0].details["section"] == "trajectory frames"


# (the CPMD log, the error file CPMD 4.3 left, its stderr, the failed run's code and the
# first line it states; {stderr} is the MM half's stderr): an abort CPMD wrote down, a crash
# only its stderr saw, a stderr holding only the Fortran runtime's floating-point notes
LAST_WORDS = [
    ("cpmd/multiplicity_without_lsd.out", "cpmd/multiplicity_without_lsd.LocalError.log", None,
     "CPMD_ABORTED", "Multiplicity requires local spin density approximation (LSDA)"),
    ("cpmd/acetone_bomd_running.out", None, "cpmd/segfault_tight_cell.err", "CPMD_ABORTED",
     (FIXTURES / "cpmd/segfault_tight_cell.err").read_text().splitlines()[0]),
    ("cpmd/acetone_bomd_running.out", None, "cpmd/fpe_notes.err", "GMX_MDRUN_FAILED",
     "job failed (exit 1); its stderr {stderr} holds no GROMACS error block"),
]


@pytest.mark.parametrize("log,local_error,stderr,code,first", LAST_WORDS)
def test_a_failed_coupled_run_states_the_qm_programs_last_words(ws_ctx, log, local_error,
                                                                stderr, code, first):
    from types import SimpleNamespace

    from myrmidon.core.observation import JobState
    from myrmidon.engines.mimic.collect import _collect_mimic_job

    stage = ws_ctx.workspace.stage("qmmm")
    (stage / "cpmd.out").write_text((FIXTURES / log).read_text())
    for name, fixture in (("LocalError-0-0-0.log", local_error), ("cpmd.err", stderr)):
        (stage / name).write_text((FIXTURES / fixture).read_text() if fixture else "")
    record = SimpleNamespace(job_id="job", label="qmmm", meta={"deffnm": "mimic"},
                             spec=SimpleNamespace(cwd=str(stage), stderr="mimic.stderr"))
    obs = _collect_mimic_job(ws_ctx, record, JobState.FAILED, 1)
    where = ws_ctx.workspace.relpath(stage / "mimic.stderr")
    assert (obs.ok, obs.error.code, obs.error.message.splitlines()[0],
            len(obs.error.message) <= 1200) == (False, code, first.format(stderr=where), True)
