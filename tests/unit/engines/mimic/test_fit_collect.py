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
