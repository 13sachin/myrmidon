"""collect_fit on what a real fit left (tests/fixtures/fm/README.md)."""

from pathlib import Path

import pytest

FM = Path(__file__).parents[3] / "fixtures" / "fm"


@pytest.fixture
def stopped_fit(ws_ctx):
    """A fit MiMiCPy stopped before it began, on a rerun mdp it refuses."""
    from myrmidon.engines.mimic.fit_collect import collect_fit

    stage = ws_ctx.workspace.stage("fit")
    (stage / "fm.log").write_text("Running Force matching in MiMiCPy\n")
    (stage / "fm.stderr").write_text((FM / "fm_production_mdp.stderr").read_text())
    return collect_fit(ws_ctx, stage, completed=False, stderr=stage / "fm.stderr")


def test_a_failed_fit_returns_why_it_stopped_from_its_stderr(stopped_fit):
    assert (stopped_fit.ok, "is a MiMiC production mdp" in stopped_fit.log_tail) == (False, True)


def test_a_fit_that_stopped_fails_under_mimicpys_code(stopped_fit):
    assert stopped_fit.error.code == "MIMICPY_FM_FAILED"


def test_a_fit_that_stopped_states_the_error_mimicpy_raised(stopped_fit):
    assert stopped_fit.error.message.startswith(
        "mimicpy.utils.errors.MiMiCPyError: rerun mdp mimic_fm.mdp is a MiMiC production mdp")


def test_a_fit_without_its_log_fails_as_not_run(ws_ctx):
    from myrmidon.engines.mimic.fit_collect import collect_fit

    assert collect_fit(ws_ctx, ws_ctx.workspace.stage("fit")).error.code == "FM_LOG_MISSING"


def test_a_fits_inputs_outside_the_study_build_a_job_run_in_the_study(ws_ctx, tmp_path):
    from types import SimpleNamespace as NS

    from myrmidon.engines.mimic.fit_collect import build_job
    from myrmidon.engines.registry import Layout
    from myrmidon.execution.backend import Resources

    where = tmp_path / "researcher"
    where.mkdir()
    inputs = {kind: where / name for kind, name in (
        ("topology", "topol.top"), ("structure", "conf.gro"), ("reference_dataset", "ref.h5"),
        ("trajectory", "frames.trr"), ("index", "index.ndx"), ("qm_selection", "sele.dat"),
        ("fm_input", "fm.inp"), ("mdp", "rerun.mdp"))}
    for path in inputs.values():
        path.write_text("x\n")
    job = build_job(ws_ctx, NS(kind="parameter_fit", name="fit"), inputs, Layout(ntasks=1),
                    NS(resources=Resources, fit_mode=None))
    assert Path(job.spec.cwd).resolve().is_relative_to(ws_ctx.workspace.root.resolve())


def test_fit_collection_surfaces_unread_force_samples(ws_ctx):
    from myrmidon.engines.mimic.fit_collect import collect_fit

    stage = ws_ctx.workspace.stage("fit")
    (stage / "fm.log").write_text("Running Force matching in MiMiCPy\n")
    (stage / "validation_force_residuals.csv").write_text(
        "frame_index,gmx_id,res_x,res_y,res_z,ref_x,ref_y,ref_z\n"
        "0,1,bad,0,0,1,0,0\n")
    result = collect_fit(ws_ctx, stage, completed=False)
    assert [f.details for f in result.findings if f.id == "READER_DATA_UNREAD"] == [{
        "file": ws_ctx.workspace.relpath(stage / "validation_force_residuals.csv"),
        "section": "force_residuals", "count": 1,
        "first_row": "{'frame_index': '0', 'gmx_id': '1', 'res_x': 'bad', 'res_y': '0', "
                     "'res_z': '0', 'ref_x': '1', 'ref_y': '0', 'ref_z': '0'}",
        "reason": "missing or invalid force component or atom ID"}]
