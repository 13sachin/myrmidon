from pathlib import Path

import pytest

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


# (the log, the name mdrun's stderr is kept under beside it, whether the reader says it could
# not count the LINCS warnings): only a dynamics run without its stderr leaves them uncounted
UNREAD = [
    ("mdrun_npt_completed.log", "other.stderr", ["lincs_warnings"]),
    ("mdrun_npt_completed.log", "run.stderr", []),
    ("mdrun_em_completed.log", "other.stderr", []),
]


@pytest.mark.parametrize(("log", "stderr", "unread"), UNREAD)
def test_a_warning_count_the_reader_could_not_take_is_said(tmp_path, log, stderr, unread):
    import shutil

    shutil.copy(GMX / log, tmp_path / "run.log")
    shutil.copy(GMX / "mdrun_settle_crash.err", tmp_path / stderr)
    facts = diagnose_log(None, tmp_path / "run.log").model_extra
    assert sorted(facts.get("warnings_unread") or {}) == unread
