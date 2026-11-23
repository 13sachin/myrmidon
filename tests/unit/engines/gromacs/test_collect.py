from pathlib import Path

from myrmidon.engines.gromacs.collect import diagnose_log

GMX = Path(__file__).parents[3] / "fixtures" / "gromacs"


def test_an_mdrun_log_that_stopped_short_is_diagnosed_as_not_finished():
    assert diagnose_log(None, GMX / "mdrun_settle_crash.log").error.code == (
        "GMX_MDRUN_NOT_FINISHED")


def test_the_lincs_warnings_are_read_from_the_stderr_beside_the_log(tmp_path):
    import shutil

    shutil.copy(GMX / "mdrun_settle_crash.log", tmp_path / "crash.log")
    shutil.copy(GMX / "mdrun_settle_crash.err", tmp_path / "crash.stderr")
    assert diagnose_log(None, tmp_path / "crash.log").lincs_warnings == 2


def test_a_log_with_no_stderr_beside_it_states_no_lincs_count():
    assert "lincs_warnings" not in diagnose_log(None, GMX / "mdrun_settle_crash.log").model_extra
