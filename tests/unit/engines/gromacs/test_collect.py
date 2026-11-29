from pathlib import Path

import pytest

from myrmidon.engines.gromacs.collect import diagnose_log

GMX = Path(__file__).parents[3] / "fixtures" / "gromacs"


def test_an_mdrun_log_that_stopped_short_is_diagnosed_as_not_finished():
    obs = diagnose_log(None, GMX / "mdrun_settle_crash.log")
    assert (obs.error.code, "step 0: One or more water molecules can not be settled."
            in obs.log_tail) == ("GMX_MDRUN_NOT_FINISHED", True)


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
    from myrmidon.execution.backend import JobSpec

    stage = ws_ctx.workspace.stage("run")
    (stage / "md.log").write_text((GMX / "mdrun_settle_crash.log").read_text())
    (stage / "md.stderr").write_text((GMX / stderr).read_text() if stderr else "")
    record = SimpleNamespace(job_id="job", label="run", meta={"deffnm": "md"},
                             spec=JobSpec(argv=["gmx", "mdrun"], cwd=stage, stderr="md.stderr"))
    obs = collect_run(ws_ctx, record, JobState.FAILED, 1)
    where = ws_ctx.workspace.relpath(stage / "md.stderr")
    assert (obs.error.code, obs.error.message, obs.error.hint,
            obs.log_tail.rstrip().splitlines()[-1]) == (
        "GMX_MDRUN_FAILED", message.format(stderr=where), hint.format(stderr=where),
        (GMX / "mdrun_settle_crash.log").read_text().rstrip().splitlines()[-1])


# a dynamics run's log after 50 ps on 48 cores booked for 10 minutes (the log test_pace reads)
STEP = "           Step           Time\n          {:d}       {:.5f}\n"
STOPPED = "There are: 33506 Atoms\n" + STEP.format(0, 0.0) + STEP.format(25000, 50.0)
# (the scheduler's end of the run, its code, the paces recorded under the studies root): a
# walltime kill records the pace its retry is sized from; a cancelled job is never read as a
# finished run, and measures no pace
ENDED_SHORT = [
    ("TIMEOUT", "RUN_WALLTIME_REACHED", [(33506, 48, 7.2)]),
    ("CANCELLED", "JOB_CANCELLED", []),
]


@pytest.mark.parametrize("state, code, paces", ENDED_SHORT)
def test_a_run_ended_by_the_scheduler_is_failed_and_a_walltime_kill_records_its_pace(
        ws_ctx, state, code, paces):
    from types import SimpleNamespace

    from myrmidon.core.observation import JobState
    from myrmidon.engines.gromacs.collect import collect_run
    from myrmidon.execution.backend import JobSpec, Resources
    from myrmidon.execution.pace import read_paces

    stage = ws_ctx.workspace.stage("md")
    (stage / "md.log").write_text(STOPPED)
    record = SimpleNamespace(job_id="job", label="md", meta={"deffnm": "md"}, spec=JobSpec(
        argv=["gmx", "mdrun"], cwd=stage, stderr="md.stderr",
        resources=Resources(ntasks=48, walltime_min=10)))
    obs = collect_run(ws_ctx, record, JobState[state], None)
    recorded = read_paces(ws_ctx.config.studies_root)
    assert (obs.ok, obs.error.code, [(p.atoms, p.cores, round(p.ns_per_day, 2))
                                     for p in recorded]) == (False, code, paces)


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
    from myrmidon.execution.backend import JobSpec

    stage = ws_ctx.workspace.stage("em")
    (stage / "em.log").write_text((GMX / log).read_text())
    record = SimpleNamespace(job_id="job", label="em", meta={"deffnm": "em"}, spec=JobSpec(
        argv=["gmx", "mdrun"], cwd=stage, stderr="em.stderr"))
    obs = collect_run(ws_ctx, record, JobState.COMPLETED, 0)
    assert (obs.ok, obs.error.code if obs.error else None,
            [f.id for f in obs.findings if f.severity == "warn"]) == (ok, code, theirs)


@pytest.mark.parametrize("recorded,argv,companions,prefix", [
    ("kept", ("cpmd", "input.inp"), (("gmx", "mdrun", "-deffnm", "partner"),), "kept"),
    (None, ("gmx", "mdrun", "-deffnm", "main"), (), "main"),
    (None, ("cpmd", "input.inp"), (("gmx", "mdrun", "-deffnm", "partner"),), "partner"),
    (None, ("gmx", "mdrun"), (), "md"),
])
def test_partner_collection_preserves_output_prefix_evidence(ws_ctx, recorded, argv,
                                                            companions, prefix):
    from myrmidon.core.artifacts import sha256_file
    from myrmidon.core.observation import JobState
    from myrmidon.engines.gromacs.collect import collect_partner
    from myrmidon.engines.partner import PartnerCollectionRequest, PartnerCommand, PartnerResources

    stage = ws_ctx.workspace.stage("coupled")
    log = stage / f"{prefix}.log"
    log.write_bytes((GMX / "mdrun_settle_crash.log").read_bytes())
    request = PartnerCollectionRequest(
        cwd=stage, job_id="job", label="coupled", state=JobState.FAILED, exit_code=1,
        resources=PartnerResources(1, 1, 10, None), stderr="partner.stderr",
        argv=argv, companions=tuple(PartnerCommand(a, "partner.stdout", "partner.stderr")
                                   for a in companions), prefix=recorded)
    obs = collect_partner(ws_ctx, request)
    assert [(a.path, a.sha256) for a in obs.artifacts] == [
        (ws_ctx.workspace.relpath(log), sha256_file(log))]
    assert obs.error.code == "GMX_MDRUN_FAILED"


def _frame(index, ok, converged):
    return {"index": index, "ok": ok, "converged": converged, "findings": []}


# (what the frame batch wrote of its frames, if anything; whether it is a minimised set, its
# error, the frames minimised and converged): a batch that wrote no results, or minimised no
# frame, is never read as one that did
BATCHES = [
    (None, False, "MINIMISATION_NO_RESULTS", None, None),
    ({"frames": [_frame(0, False, None)], "n_requested": 1, "n_minimised": 0, "output": None},
     False, "MINIMISATION_NO_FRAME_MINIMISED", 0, 0),
    ({"frames": [_frame(0, True, True), _frame(3, True, False), _frame(5, False, None)],
      "n_requested": 3, "n_minimised": 2, "output": "minimized.trr"}, True, None, 2, 1),
]


@pytest.mark.parametrize("results,ok,code,minimised,converged", BATCHES)
def test_a_frame_batch_is_read_as_the_frames_it_minimised(ws_ctx, results, ok, code,
                                                          minimised, converged):
    import json
    from types import SimpleNamespace as NS

    from myrmidon.engines.gromacs.batch import (
        LOG_FILENAME,
        RESULTS_FILENAME,
        collect_minimized,
    )

    stage = ws_ctx.workspace.stage("frames")
    (stage / LOG_FILENAME).write_text("Fatal error:\nNo such moleculetype SOL\n")
    (stage / "minimized.trr").write_bytes(b"frames")
    if results is not None:
        (stage / RESULTS_FILENAME).write_text(json.dumps(results))
    obs = collect_minimized(ws_ctx, NS(spec=NS(cwd=str(stage), stderr="minimize.stderr")),
                            None, 1 - ok)
    assert (obs.ok, getattr(obs.error, "code", None), getattr(obs, "n_minimised", None),
            getattr(obs, "n_converged", None)) == (ok, code, minimised, converged)
