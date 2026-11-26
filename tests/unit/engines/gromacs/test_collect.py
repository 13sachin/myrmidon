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


CRASH = (
    "Fatal error:\n"
    "16 particles communicated to PME rank 2 are more than 2/3 times the cut-off\n"
    "out of the domain decomposition cell of their charge group in dimension x.\n"
    "This usually means that your system is not well equilibrated.")
# (the stderr mdrun left, the failed run's message and hint; {stderr} is its path in the study)
FAILED_RUNS = [
    ("mdrun_settle_crash.err", CRASH, ""),
    (None, "job failed (exit 1); its stderr {stderr} holds no GROMACS error block",
     "file_read path={stderr}"),
]


@pytest.mark.parametrize("stderr, message, hint", FAILED_RUNS)
def test_a_failed_run_states_the_engines_error_text_not_its_header(ws_ctx, stderr, message,
                                                                   hint):
    from types import SimpleNamespace

    from myrmidon.core.observation import JobState
    from myrmidon.engines.gromacs.collect import collect_run

    stage = ws_ctx.workspace.stage("run")
    (stage / "md.log").write_text((GMX / "mdrun_settle_crash.log").read_text())
    (stage / "md.stderr").write_text((GMX / stderr).read_text() if stderr else "")
    record = SimpleNamespace(job_id="job", label="run", meta={"deffnm": "md"},
                             spec=SimpleNamespace(cwd=str(stage), stderr="md.stderr"))
    obs = collect_run(ws_ctx, record, JobState.FAILED, 1)
    where = ws_ctx.workspace.relpath(stage / "md.stderr")
    assert (obs.error.code, obs.error.message, obs.error.hint,
            obs.log_tail.rstrip().splitlines()[-1]) == (
        "GMX_MDRUN_FAILED", message.format(stderr=where), hint.format(stderr=where),
        (GMX / "mdrun_settle_crash.log").read_text().rstrip().splitlines()[-1])


# (a real minimisation's log, whether its run is collected, the code it fails on, the ids of
# what it leaves the researcher to accept): no step taken, steps taken short of the
# tolerance, converged
MINIMISATIONS = [
    ("mdrun_em_zero_steps.log", False, "MINIMISATION_DID_NOT_RUN", []),
    ("mdrun_em_not_converged.log", True, None, ["MINIMISATION_NOT_CONVERGED"]),
    ("mdrun_em_completed.log", True, None, []),
]


@pytest.mark.parametrize("log, ok, code, theirs", MINIMISATIONS)
def test_a_minimisation_of_no_steps_that_did_not_converge_is_a_failed_stage(ws_ctx, log, ok,
                                                                            code, theirs):
    from types import SimpleNamespace

    from myrmidon.core.observation import JobState
    from myrmidon.engines.gromacs.collect import collect_run
    from myrmidon.execution.backend import Resources

    stage = ws_ctx.workspace.stage("em")
    (stage / "em.log").write_text((GMX / log).read_text())
    record = SimpleNamespace(job_id="job", label="em", meta={"deffnm": "em"}, spec=SimpleNamespace(
        cwd=str(stage), stderr="em.stderr", resources=Resources()))
    obs = collect_run(ws_ctx, record, JobState.COMPLETED, 0)
    assert (obs.ok, obs.error.code if obs.error else None,
            [f.id for f in obs.findings if f.severity == "warn"]) == (ok, code, theirs)
