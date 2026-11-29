from pathlib import Path

import pytest

from myrmidon.engines.mimic.collect import _collect_mimic_job, diagnose_log

FIXTURES = Path(__file__).parents[3] / "fixtures"

ABORT_WORDS = "Multiplicity requires local spin density approximation (LSDA)"

CRASH_WORDS = (FIXTURES / "cpmd/segfault_tight_cell.err").read_text().splitlines()[0]

LAST_WORDS = [
    ("cpmd/multiplicity_without_lsd.out", "cpmd/multiplicity_without_lsd.LocalError.log", None,
     "FAILED", "CPMD_ABORTED", [ABORT_WORDS]),
    ("cpmd/acetone_bomd_running.out", None, "cpmd/segfault_tight_cell.err", "FAILED",
     "CPMD_ABORTED", [CRASH_WORDS]),
    ("cpmd/acetone_bomd_running.out", None, "cpmd/fpe_notes.err", "FAILED",
     "GMX_MDRUN_FAILED", []),
    (None, "cpmd/multiplicity_without_lsd.LocalError.log", None, "FAILED",
     "CPMD_ABORTED", [ABORT_WORDS]),
    (None, "cpmd/multiplicity_without_lsd.LocalError.log", None, "COMPLETED",
     "CPMD_ABORTED", [ABORT_WORDS]),
    (None, None, "cpmd/segfault_tight_cell.err", "FAILED", "CPMD_ABORTED", [CRASH_WORDS]),
    (None, None, "cpmd/fpe_notes.err", "FAILED", "GMX_MDRUN_FAILED", []),
    (None, None, "cpmd/segfault_tight_cell.err", "CANCELLED", "JOB_CANCELLED", [CRASH_WORDS]),
    (None, None, "cpmd/segfault_tight_cell.err", "TIMEOUT", "RUN_WALLTIME_REACHED",
     [CRASH_WORDS]),
]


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


def _diagnostic_files(stage, log, local_error, stderr):
    files = {name: FIXTURES / fixture for name, fixture in (
        ("cpmd.out", log), ("LocalError-0-0-0.log", local_error), ("cpmd.err", stderr))
        if fixture is not None}
    for name, fixture in files.items():
        (stage / name).write_bytes(fixture.read_bytes())
    return {name: fixture for name, fixture in files.items() if name != "cpmd.out"}


@pytest.mark.parametrize("log,local_error,stderr,state,code,words", LAST_WORDS)
def test_a_failed_coupled_run_states_the_qm_programs_last_words(ws_ctx, log, local_error,
                                                              stderr, state, code, words):
    from types import SimpleNamespace

    from myrmidon.core.artifacts import sha256_file
    from myrmidon.core.observation import JobState
    from myrmidon.execution.backend import JobSpec

    stage = ws_ctx.workspace.stage("qmmm")
    sources = _diagnostic_files(stage, log, local_error, stderr)
    record = SimpleNamespace(job_id="job", label="qmmm", meta={"deffnm": "mimic"},
                             spec=JobSpec(argv=["cpmd.x"], cwd=stage, stderr="mimic.stderr"))
    obs = _collect_mimic_job(ws_ctx, record, JobState(state), 1)
    assert (obs.ok, obs.error.code, len(obs.error.message) <= 1200) == (False, code, True)
    evidence = obs.error.message + "\n" + (obs.log_tail or "")
    assert all(word in evidence for word in words)
    assert {a.path: a.sha256 for a in obs.artifacts if a.role == "log"} == {
        ws_ctx.workspace.relpath(stage / name): sha256_file(source)
        for name, source in sources.items()}



def test_coupled_collection_retains_the_recorded_mm_and_qm_error_streams(ws_ctx):
    from tests.unit.engines.gromacs.test_collect import CRASH

    from myrmidon.core.artifacts import sha256_file
    from myrmidon.core.observation import JobState
    from myrmidon.execution.backend import CoupledCmd, JobSpec
    from myrmidon.execution.jobstore import JobRecord

    stage = ws_ctx.workspace.stage("coupled")
    mm_error = stage / "mm-diagnostics.err"
    mm_error.write_bytes((FIXTURES / "gromacs/mdrun_settle_crash.err").read_bytes())
    qm_error = stage / "cpmd.err"
    qm_error.write_bytes((FIXTURES / "cpmd/fpe_notes.err").read_bytes())
    spec = JobSpec(argv=["cpmd.x", "run.inp"], cwd=stage, stderr="cpmd.err", coupled=[
        CoupledCmd(argv=["gmx", "mdrun", "-s", "run.tpr", "-deffnm", "partner"],
                   stderr="mm-diagnostics.err")])
    record = JobRecord(job_id="job", backend="simulated", handle="h", spec=spec,
                       state=JobState.FAILED, submitted_at="0", meta={"kind": "mimic"})
    obs = _collect_mimic_job(ws_ctx, record, JobState.FAILED, 1)
    assert (obs.ok, obs.error.code, obs.error.message) == (False, "GMX_MDRUN_FAILED", CRASH)
    assert qm_error.read_text().splitlines()[0] in obs.log_tail
    assert (ws_ctx.workspace.relpath(qm_error), sha256_file(qm_error)) in {
        (artifact.path, artifact.sha256) for artifact in obs.artifacts}


DIAGNOSED = [
    ("cpmd/multiplicity_without_lsd.out", "cpmd/multiplicity_without_lsd.LocalError.log",
     "CPMD_ABORTED"),
    ("cpmd_singlepoint/unconverged.out", None, "CPMD_WAVEFUNCTION_NOT_CONVERGED"),
    ("cpmd/acetone_bomd_running.out", None, "CPMD_NOT_FINISHED"),
    # an abort whose error file is gone leaves a log with no step in it
    ("cpmd/multiplicity_without_lsd.out", None, "CPMD_LOG_UNREAD"),
]


@pytest.mark.parametrize("log,local_error,code", DIAGNOSED)
def test_a_run_that_did_not_work_is_coded_by_what_stopped_it(ws_ctx, log, local_error, code):
    stage = ws_ctx.workspace.stage("qmmm")
    (stage / "cpmd.out").write_text((FIXTURES / log).read_text())
    if local_error:
        (stage / "LocalError-0-0-0.log").write_text((FIXTURES / local_error).read_text())
    assert diagnose_log(ws_ctx, stage / "cpmd.out").error.code == code


# (the MM outputs a completed coupled run left under its prefix, what collection says): the
# QM half is collected either way, and a run whose MM half wrote nothing is said to have
# left its trajectory and energies unrecorded
@pytest.mark.parametrize("written,said", [([], ["MM_OUTPUTS_NOT_FOUND"]),
                                          (["mimic.log", "mimic.edr"], [])])
def test_a_completed_coupled_run_without_its_mm_outputs_is_said(ws_ctx, written, said):
    from types import SimpleNamespace

    from myrmidon.core.observation import JobState
    from myrmidon.execution.backend import JobSpec

    stage = ws_ctx.workspace.stage("qmmm")
    (stage / "cpmd.out").write_text((FIXTURES / "cpmd/mimic_nve_finished.out").read_text())
    for name in written:
        (stage / name).write_bytes(b"recorded")
    record = SimpleNamespace(job_id="job", label="qmmm", meta={"deffnm": "mimic"},
                             spec=JobSpec(argv=["cpmd.x"], cwd=stage, stderr="mimic.stderr"))
    obs = _collect_mimic_job(ws_ctx, record, JobState.COMPLETED, 0)
    assert [f.id for f in obs.findings if f.id == "MM_OUTPUTS_NOT_FOUND"] == said
    assert "qm_log" in {a.role for a in obs.artifacts}


# (the restarts a run left, what its LATEST says, the one it ended in): restarts written in
# rotation leave an older one beside the latest, which the next segment must not read
@pytest.mark.parametrize("written,latest,ended", [
    (["RESTART.1"], None, "RESTART.1"),
    (["RESTART.1", "RESTART.2"], "./RESTART.2\n      3\n", "RESTART.2"),
    (["RESTART.1", "RESTART.2"], "/run/segment/RESTART.1\n      4\n", "RESTART.1"),
    (["RESTART.1", "RESTART.2"], "RESTART.3\n", "RESTART.1"),
    ([], "RESTART.1\n", None),
])
def test_the_restart_a_run_ended_in_is_the_one_latest_names(tmp_path, written, latest, ended):
    from myrmidon.engines.mimic.collect import latest_restart

    for name in written:
        (tmp_path / name).write_bytes(name.encode())
    if latest is not None:
        (tmp_path / "LATEST").write_text(latest)
    found = latest_restart(tmp_path)
    assert (found.name if found else None) == ended
