from pathlib import Path

from myrmidon.engines.gromacs.collect import diagnose_log

GMX = Path(__file__).parents[3] / "fixtures" / "gromacs"


def test_an_mdrun_log_that_stopped_short_is_diagnosed_as_not_finished():
    assert diagnose_log(None, GMX / "mdrun_settle_crash.log").error.code == (
        "GMX_MDRUN_NOT_FINISHED")
