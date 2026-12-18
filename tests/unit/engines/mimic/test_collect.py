from datetime import UTC, datetime
from pathlib import Path

import pytest
from tests.unit.engines.mimic.test_diagnostics import OPEN_SHELL, OPEN_SHELL_READ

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
    ("cpmd/acetone_bomd_running.out", None, None, "TIMEOUT", "RUN_WALLTIME_REACHED", []),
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
                       state=JobState.COMPLETED, submitted_at="2000-01-01T00:00:00Z",
                       label="stage:reference", meta={"kind": "mimic"})
    obs = collect_job(ws_ctx, record, JobState.COMPLETED, code)
    assert (code, obs.ok, bool(obs.log_tail),
            any(a.role == "restart" for a in obs.artifacts)) == (0, False, True, True)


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
    from myrmidon.core.artifacts import sha256_file
    from myrmidon.core.observation import JobState
    from myrmidon.execution.backend import JobSpec
    from myrmidon.execution.jobstore import JobRecord

    stage = ws_ctx.workspace.stage("qmmm")
    sources = _diagnostic_files(stage, log, local_error, stderr)
    spec = JobSpec(argv=["cpmd.x"], cwd=stage, stdout="cpmd.out", stderr="cpmd.err")
    record = JobRecord(job_id="job", backend="local", handle="h", state=JobState(state),
                       label="qmmm", submitted_at="2000-01-01T00:00:00+00:00",
                       meta={"deffnm": "mimic"}, spec=spec)
    obs = _collect_mimic_job(ws_ctx, record, record.state, 1)
    assert (obs.ok, obs.error.code, len(obs.error.message) <= 1200) == (False, code, True)
    evidence = obs.error.message + "\n" + (obs.log_tail or "")
    assert all(word in evidence for word in words)
    assert {a.path: a.sha256 for a in obs.artifacts if a.role == "log"} == {
        ws_ctx.workspace.relpath(stage / name): sha256_file(source)
        for name, source in sources.items()}
    if code == "RUN_WALLTIME_REACHED" and log:
        assert obs.progress.steps_completed == 2
        assert obs.progress.time_ps == pytest.approx(2 * 10 * 2.4188843265857e-5)
        assert obs.progress.last_inner.iteration == 5
        assert obs.progress.inner.iteration == 3
        assert obs.summary.startswith("2 of 20 MD steps completed")
        assert obs.summary.endswith("scheduler walltime limit reached")


@pytest.mark.parametrize("thermostat,atoms,ions_k,qm_k", [
    (" TEMPERATURE RAMP\n 280 300 0.1\n", "", 281, None),
    (" NOSE IONS LOCAL\n 2\n 305 4000\n 300 4000\n 2\n 1 1 1\n 2 2 2\n",
     "&ATOMS\n *H_MT_BLYP.psp\n LMAX=S\n 1\n 0.0 0.0 0.0\n&END\n", None, 305),
], ids=["ionic-ramp", "local-qm-target"])
def test_a_running_coupled_job_reports_scf_iterations_of_the_step_in_progress(
    tmp_path, thermostat, atoms, ions_k, qm_k,
):
    from myrmidon.core.artifacts import sha256_cached
    from myrmidon.core.observation import MAX_TEMPERATURE_SAMPLES, JobState
    from myrmidon.engines.mimic.collect import _mimic_progress
    from myrmidon.execution.backend import JobSpec
    from myrmidon.execution.collect import progress_origin
    from myrmidon.execution.jobstore import JobRecord

    deck = tmp_path / "run.inp"
    deck.write_text(
        "&CPMD\n MIMIC\n MOLECULAR DYNAMICS BO\n MAXSTEP\n 20\n MAXITER\n 40\n"
        f" TIMESTEP\n 10\n{thermostat} CONVERGENCE ORBITALS\n 1.0E-5\n&END\n{atoms}")
    spec = JobSpec(argv=["cpmd.x", "run.inp"], cwd=tmp_path, stdout="cpmd.out")
    record = JobRecord(job_id="job", backend="local", handle="h", spec=spec,
                       state=JobState.RUNNING, submitted_at="2000-01-01T00:00:00+00:00",
                       meta={"kind": "mimic", "refresh_status": "observed",
                             "input_hashes": {str(deck): sha256_cached(deck)}})
    record.meta["progress_origin"] = progress_origin(record)
    log = tmp_path / spec.stdout
    log.touch()
    empty, _ = _mimic_progress(record)
    assert (empty.availability, empty.step, empty.steps_completed) == ("unavailable", None, None)

    def append(text):
        with log.open("a") as stream:
            stream.write(text)
        return _mimic_progress(record)

    record.meta["progress_clock"] = {"execution_s": 10, "effective_limit_s": 200}
    begin, line = append(
        " PROGRAM CPMD STARTED\n"
        " BORN-OPPENHEIMER MOLECULAR DYNAMICS\n"
        "        INFR         GEMAX            ETOT         DETOT     TCPU\n"
        "           1     5.153E-05      -36.530293     0.000E+00    31.66\n"
        "           2     9.846E-06      -36.530299    -1.839E-08     1.23")
    assert (begin.availability, begin.step, begin.steps_completed) == ("measured", 0, 0)
    assert (begin.inner.iteration, begin.inner.limit) == (1, 40)
    assert line == "0 of 20 MD steps completed · active SCF iteration 1 of 40"
    rising, _ = append("\n")
    assert rising.inner.iteration == 2
    assert rising.last_progress_change_at == begin.last_progress_change_at

    partial, _ = append(
        "        SUBSYSTEM TEMPERATURES:\n"
        "        T(QM) = 2.81\n        T(MM) = 0.42\n"
        "         1     0.4     -44.61965     -44.61750   0.577E-04   70.59")
    assert partial.step == 0 and partial.inner is None
    assert partial.last_inner.iteration == 2 and partial.last_inner.step is None
    assert "T(QM)" not in partial.facts and "target_ionic_temperature" not in partial.facts
    assert partial.temperature_samples == []
    record.meta["progress_clock"]["execution_s"] = 20
    current, line = append(
        "\n       NFI   TEMPP           EKS      ECLASSIC         DIS    TCPU\n"
        "        INFR         GEMAX            ETOT         DETOT     TCPU\n"
        "           1     8.505E-05      -36.530453     0.000E+00    31.63\n")
    assert (current.step, current.seconds_per_step,
            current.projected_additional_steps) == (1, 10, 18)
    assert current.inner.block != current.last_inner.block
    assert (current.inner.iteration, current.last_inner.iteration,
            current.last_inner.step) == (1, 2, 1)
    assert current.facts["last_SCF_converged"].value is True
    assert (current.facts["T(QM)"].value, current.facts["T(QM)"].step) == (2.81, 1)
    assert (current.facts["T(MM)"].value, current.facts["T(MM)"].step) == (0.42, 1)
    target = current.facts["target_ionic_temperature"]
    assert (target.value, target.unit, target.source, target.step) == (ions_k, "K", "run.inp", 1)
    qm_target = current.facts["target_T(QM)"]
    assert qm_target.value == qm_k
    assert bool(qm_target.unavailable_reason) == (qm_k is None)
    assert "T(QM) 2.81 K at step 1" in line
    sample, = current.temperature_samples
    assert (sample.step, sample.measured_k, sample.reference_k) == (1, 2.81, qm_k)
    assert sample.time_ps == pytest.approx(0.0002418884)
    assert sample.unavailable_reason == qm_target.unavailable_reason
    assert _mimic_progress(record)[0].temperature_samples == []

    def md_row(step):
        return f"         {step}     0.4     -44.61965     -44.61750   0.577E-04   70.59\n"

    batch, _ = append(
        "        T(QM) = 2.82\n" + md_row(2)
        + "        T(QM) = 2.83\n" + md_row(3))
    assert [(s.step, s.measured_k) for s in batch.temperature_samples] == [(2, 2.82), (3, 2.83)]
    assert batch.sample_gap is None

    last_step = MAX_TEMPERATURE_SAMPLES + 4
    capped, _ = append("".join(
        "        T(QM) = 2.90\n" + md_row(step)
        for step in range(4, last_step + 1)))
    assert [s.step for s in capped.temperature_samples] == list(range(5, last_step + 1))
    assert capped.sample_gap
    unchanged, _ = _mimic_progress(record)
    assert unchanged.sample_gap is None and unchanged.temperature_samples == []

    pending, _ = append("        T(QM) = 2.84\n")
    assert pending.temperature_samples == []
    log.write_text("")
    truncated, _ = _mimic_progress(record)
    assert truncated.sample_gap and truncated.temperature_samples == []
    restarted, _ = append(" PROGRAM CPMD STARTED\n" + md_row(1))
    assert restarted.segment != batch.segment
    assert restarted.step == 1 and restarted.temperature_samples == []
    assert restarted.sample_gap
    after_gap, _ = append(
        "        T(QM) = 340.00\n" + md_row(2)
        + "        T(QM) = ********\n" + md_row(3)
        + "        T(QM) = 341.00\n" + md_row(4)
        + "        T(QM) = 342.00\n" + md_row(5))
    assert after_gap.sample_gap and after_gap.sample_gap != restarted.sample_gap
    assert [(s.step, s.measured_k) for s in after_gap.temperature_samples] == [(4, 341), (5, 342)]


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


@pytest.mark.parametrize("affected,change,code", [
    ("", "", None),
    ("partner.edr", "stale", "MM_OUTPUTS_NOT_FOUND"),
    ("partner.trr", "rename", "MM_OUTPUTS_NOT_FOUND"),
    ("partner.edr", "corrupt", "MM_OUTPUTS_NOT_FOUND"),
    ("cpmd.out", "stale", "CPMD_LOG_MISSING"),
    ("cpmd.out", "same-time", "CPMD_LOG_MISSING"),
    ("cpmd.out", "sparse", "CPMD_NOT_FINISHED"),
    ("", "receipt-failed", "PROGRAM_EXIT_MISMATCH"),
    ("", "receipt-missing", "PROGRAM_EXIT_UNVERIFIED"),
])
def test_a_completed_coupled_run_without_its_mm_outputs_is_said(ws_ctx, affected, change, code):
    import json
    import os
    import re

    from myrmidon.core.artifacts import sha256_file
    from myrmidon.core.observation import JobState
    from myrmidon.engines.gromacs.run import write_sidecar
    from myrmidon.engines.mimic.simulated import simulate
    from myrmidon.execution.backend import CoupledCmd, JobSpec
    from myrmidon.execution.jobstore import JobRecord
    from myrmidon.execution.receipt import BEFORE, EXECUTION
    from myrmidon.execution.simulated import Completed

    stage = ws_ctx.workspace.stage("qmmm")
    receipt = stage / "receipt"
    receipt.mkdir()
    submitted = datetime(2000, 1, 1, tzinfo=UTC)
    began = int(submitted.timestamp()) * 1_000_000_000 + 500_000_000
    before = receipt / BEFORE
    before.touch()
    os.utime(before, ns=(began, began))
    deck, tpr = stage / "run.inp", stage / "run.tpr"
    deck.write_text("&CPMD\n MOLECULAR DYNAMICS\n MAXSTEP\n 10\n&END\n")
    tpr.write_bytes(b"compiled partner input")
    write_sidecar(tpr, run_input={"sha256": sha256_file(tpr), "integrator": "mimic",
                                  "nsteps": "3", "nstenergy": "1", "nstxout": "1"})
    spec = JobSpec(argv=["cpmd.x", deck.name], cwd=stage, stdout="cpmd.out", stderr="cpmd.err",
                   receipt=str(receipt), coupled=[CoupledCmd(
                       argv=["gmx", "mdrun", "-s", tpr.name, "-deffnm", "partner"])])
    assert simulate(spec, Completed()) == 0
    if change != "receipt-missing":
        (receipt / EXECUTION).write_text(json.dumps({"exit_code": int(change == "receipt-failed")}))
    path = stage / affected
    if change == "rename":
        path.rename(stage / "partner_backup.trr")
    elif change == "corrupt":
        path.write_bytes(b"invalid")
        path.with_name(path.name + ".myrmidon.json").unlink()
    elif change == "sparse":
        path.write_text(re.sub(r"^\s*10\s+\d+\.\d+\s+-.*$", "", path.read_text(),
                               flags=re.MULTILINE))
    # Receipt and output writes can share a filesystem clock tick. Order the fixture explicitly.
    finished = began + 100_000_000
    for output in stage.iterdir():
        if output.is_file() and output not in (deck, tpr):
            os.utime(output, ns=(finished, finished))
    if change in {"stale", "same-time"}:
        written = began if change == "same-time" else began - 100_000_000
        os.utime(path, ns=(written, written))
        assert path.stat().st_mtime_ns == written
    record = JobRecord(job_id="job", backend="simulated", handle="h", spec=spec,
                       state=JobState.COMPLETED, submitted_at=submitted.isoformat(),
                       meta={"kind": "mimic"})
    obs = _collect_mimic_job(ws_ctx, record, record.state, 0)
    assert (obs.ok, obs.error.code if obs.error else None) == (code is None, code)
    assert bool(obs.collection_pending) == (code in {
        "MM_OUTPUTS_NOT_FOUND", "CPMD_LOG_MISSING", "PROGRAM_EXIT_UNVERIFIED"})
    paths = {Path(a.path).name for a in obs.artifacts}
    assert "partner_backup.trr" not in paths
    if change in {"stale", "same-time", "rename", "corrupt"}:
        assert affected not in paths
    if code is None:
        assert {"partner.log", "partner.trr", "partner.edr", "cpmd.out", "RESTART.1"} <= paths
        # The MM partner ran three steps at its own clock; CPMD drove ten ionic
        # steps at ten atomic units of time each.
        assert obs.progress.time_ps == pytest.approx(10 * 10 * 2.4188843265857e-5)
        assert obs.progress.step == obs.progress.steps_completed == 10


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


def _diagnosed(ctx, log, **beside):
    """``diagnose_log`` of a stage's ``cpmd.out`` holding ``log``, with the files a run leaves
    beside it (stderr ``err``, ``local_error``, ``dipole``); each a fixture path or the text."""
    stage = ctx.workspace.stage("qmmm")
    for name, source in (("cpmd.out", log), *(
            ({"err": "cpmd.err", "local_error": "LocalError-0-0-0.log",
              "dipole": "DIPOLE"}[k], v) for k, v in beside.items())):
        if source is not None:
            (stage / name).write_text(source.read_text() if isinstance(source, Path)
                                      else source)
    return diagnose_log(ctx, stage / "cpmd.out")


# (cpmd.out, stderr, LocalError log, the engine's words the reader finds in log_tail, CPMD's
# own error message when it left one, as it begins, the code): nothing names the cause, the
# lines do
TAILS = [
    (FIXTURES / "cpmd/multiplicity_without_lsd.out", None,
     FIXTURES / "cpmd/multiplicity_without_lsd.LocalError.log", "INCOMPATIBLE WITH LDA",
     ABORT_WORDS, "CPMD_ABORTED"),
    (" ATRHO| CHARGE(R-SPACE):   24.0\n", FIXTURES / "cpmd/segfault_tight_cell.err", None,
     "Caught signal 11", "Caught signal 11", "CPMD_ABORTED"),
    # the line CPMD 4.3's RECPNEW writes for a pseudopotential it cannot find, before the
    # MPI abort that follows it
    (" RECPNEW| ECPFILE NOT FOUND S_MT_BLYP.psp\n",
     "application called MPI_Abort(MPI_COMM_WORLD, 999) - process 0\n", None,
     "ECPFILE NOT FOUND", None, "CPMD_LOG_UNREAD"),
    # CPMD died in SHAKE before the handshake; GROMACS then reported an MPI failure
    (" PCG DID NOT CONVERGE AFTER SHAKE_CG_ITER ITERATIONS\n",
     "MPI_ABORT was invoked on rank 0 in communicator MPI_COMM_WORLD\n",
     " error message: NEW_SHAKE| SHAKE failed\n", "SHAKE_CG_ITER", "NEW_SHAKE| SHAKE failed",
     "CPMD_ABORTED"),
    ("       1  0.00050  300.0  -17.123456  -17.120000\n"
     " ! SELF-CONSISTENCY NOT REACHED IN 100 STEPS\n", None, None,
     "SELF-CONSISTENCY NOT REACHED", None, "CPMD_NOT_FINISHED"),
]


@pytest.mark.parametrize("log,err,local_error,words,said,code", TAILS)
def test_a_failed_runs_tail_holds_the_engines_own_words(ws_ctx, log, err, local_error, words,
                                                       said, code):
    obs = _diagnosed(ws_ctx, log, err=err, local_error=local_error)
    assert (obs.ok, words in obs.log_tail, "--- stderr ---" in obs.log_tail,
            obs.cpmd_error[:len(said)] if said else obs.cpmd_error, obs.error.code) == (
        False, True, bool(err), said, code)


FINISHED = (FIXTURES / "cpmd/mimic_nve_finished.out").read_text()  # a real 1000-step NVE run
SCF_LINE = " ! SELF-CONSISTENCY NOT REACHED IN 100 STEPS\n"
STRAY = FINISHED.replace(" *                      AVERAGED QUANTITIES",
                         SCF_LINE + " *                      AVERAGED QUANTITIES", 1)
# CPMD 4.3's lines for an open-shell run's spin density under its electronic density
# (wrener_utils.mod.F90), and a PROPERTIES run's banner (proppt_utils.mod.F90) over the
# population analysis it prints, between the lines every run starts and ends with
R_SPACE = "    IN R-SPACE =                                    24.0000000000\n"
OPEN_SHELL_POINT = (FIXTURES / "cpmd_singlepoint/converged.out").read_text().replace(
    R_SPACE, R_SPACE
    + " TOTAL INTEGRATED SPIN DENSITY                           1.000000\n"
    " TOTAL INTEGRATED ABSOLUTE VALUE OF SPIN DENSITY         1.124000\n")
PROPERTIES = (
    " PROGRAM CPMD STARTED AT: x\n\n " + 64 * "*" + "\n"
    " *                    PROPERTY CALCULATIONS                     *\n"
    " " + 64 * "*" + "\n" + OPEN_SHELL
    + "       CPU TIME :    0 HOURS  0 MINUTES  1.00 SECONDS\n PROGRAM CPMD ENDED AT: x\n")
NVE = {"md_steps_completed": 1000, "md_steps_requested": 1000,
       "mean_temperature_k": pytest.approx(41.8833, rel=1e-4)}
# (cpmd.out, the files beside it, what the log reads as): a run that ended normally with every
# step it asked for is judged by its facts and by CPMD's own error file, never by a stray
# line; the dipole is the DIPOLE file's total times the cell volume (four steps of a real
# coupled production); a single point by its wavefunction, a finish at its step cap
# included; a BO-MD table is dynamics, not a wavefunction optimisation; a log that ended
# normally holding no step is not a run that worked; a heating run's final and tail-mean
# ionic temperature are the numbers a following stage's ramp starts from; an open-shell
# single point states its integrated spin density; a PROPERTIES run, which has no step, is
# judged by its property calculations, and its population analysis is read
READ = [
    (FINISHED, {}, {"ok": True, "log_tail": None, **NVE}),
    (FINISHED, {"dipole": FIXTURES / "cpmd/mimic_production.DIPOLE"},
     {"ok": True, "dipole_debye_mean": pytest.approx(8.3668, abs=1e-3), **NVE}),
    (STRAY, {}, {"ok": True, "diagnosis": None, **NVE}),
    (STRAY, {"local_error": " error message: SCF failed\n"},
     {"ok": False, "diagnosis": "CPMD aborted: SCF failed", **NVE}),
    (FIXTURES / "cpmd_singlepoint/converged.out", {},
     {"ok": True, "wavefunction_converged": True, "scf_iterations": 24,
      "gemax_last": pytest.approx(7.504e-6), "gemax_criterion": pytest.approx(1.0e-5),
      "energy_total": pytest.approx(-44.93909977), "md_steps_completed": None}),
    (FIXTURES / "cpmd_singlepoint/unconverged.out", {},
     {"ok": False, "finished_normally": True, "wavefunction_converged": False,
      "scf_iterations": 1, "scf_max_iterations": 1}),
    ("     NFI    TEMPP       EKS      ECLASSIC          DIS     TCPU\n"
     "       1   300.00   -36.5177   -44.9391   0.000E+00     1.00\n"
     "       2   299.10   -36.5180   -44.9390   1.000E-04     1.00\n"
     " CPU TIME : 0 HOURS 0 MINUTES 2.00 SECONDS\n PROGRAM CPMD ENDED AT: x\n", {},
     {"md_steps_completed": 2, "wavefunction_converged": None, "scf_iterations": None}),
    ("PROGRAM CPMD STARTED AT: x\n CPU TIME : 0 HOURS 0 MINUTES 1.00 SECONDS\n"
     " PROGRAM CPMD ENDED AT: x\n", {}, {"ok": False}),
    (FIXTURES / "cpmd/mimic_heating_berendsen.out", {},
     {"final_temperature_k": pytest.approx(95.5, rel=1e-3),
      "tail_mean_temperature_k": pytest.approx(95.1667, rel=1e-3)}),
    (OPEN_SHELL_POINT, {},
     {"ok": True, "wavefunction_converged": True, "total_spin_density": 1.0,
      "total_abs_spin_density": 1.124, "population_analysis": None}),
    (PROPERTIES, {},
     {"ok": True, "error": None, "md_steps_completed": None, "total_spin_density": None,
      "population_analysis": OPEN_SHELL_READ}),
]


@pytest.mark.parametrize("log,beside,read", READ)
def test_a_cpmd_log_reads_as_the_run_it_records(ws_ctx, log, beside, read):
    obs = _diagnosed(ws_ctx, log, **beside)
    assert {k: getattr(obs, k, None) for k in read} == read


def test_a_coupled_runs_reference_forces_are_its_force_reference():
    """A dataset reads a run's reference forces by role, never by guessing their name."""
    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.stage_run import Segment

    wrote = [ArtifactRef(path=f"02_qmmm/{name}", role=role, sha256="0" * 64, size_bytes=1)
             for name, role in (("cpmd.out", "qm_log"), ("FMTRAJECTORY.json", "fm_reference"),
                                ("qmmm.trr", "trajectory"))]
    segment = Segment(submission="e1", outputs=tuple(wrote))

    assert (segment.file("force_reference").path, segment.file("forces").path) == (
        "02_qmmm/FMTRAJECTORY.json", "02_qmmm/qmmm.trr")


@pytest.mark.parametrize("lines,passes,timing,completed", [
    (49, 3, "", None), (50, 3, "", 3), (128, 3, "", 6),
    (128, 3, "fitted", 9), (0, 1, "parent", 3), (0, 2, "parent", 3),
    (0, 2, "candidate", 6),
])
def test_a_running_fit_states_the_frames_it_has_rerun(tmp_path, lines, passes, timing, completed):
    from myrmidon.core.observation import JobState
    from myrmidon.engines.mimic.force_matching import JOB_KIND
    from myrmidon.engines.registry import live_history, live_sources
    from myrmidon.execution.backend import JobSpec
    from myrmidon.execution.collect import progress_origin, run_progress
    from myrmidon.execution.jobstore import JobRecord

    record = JobRecord(job_id="job", backend="local", handle="h", state=JobState.RUNNING,
                       submitted_at="2000-01-01T00:00:00Z",
                       spec=JobSpec(argv=["fit"], cwd=tmp_path),
                       meta={"kind": JOB_KIND, "frames": 3 if passes > 1 else None,
                             "reruns": passes})
    record.meta["progress_origin"] = progress_origin(record)
    fixture = FIXTURES / "force_matching" / "fit_bonded" / "fm.log"
    text = "".join(fixture.read_text().splitlines(keepends=True)[:lines])
    (tmp_path / "fm.log").write_text(text)
    if timing:
        (tmp_path / "reruns.log").write_text(f"Rerun {timing}: 3 frames in 1.5 s\n")
    value, _ = run_progress(record, for_watch=True)
    assert (value.steps_completed, value.steps_requested, value.work_unit) == (
        completed, 3 * passes, "frames")
    if timing:
        assert value.facts["rerun_seconds_per_frame"].value == 0.5
    assert value.steps_remaining == (3 * passes - completed if completed is not None else None)
    source = live_sources(record)["log"]
    assert source == ("fm.log" if passes == 3 else "reruns.log")
    history = live_history(record, log_text=(tmp_path / source).read_text(), header="", offset=0)
    assert history["last_step"] == (6 if timing == "fitted" else completed)
    assert history["available"] == (completed is not None)
