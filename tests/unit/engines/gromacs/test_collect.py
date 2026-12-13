from pathlib import Path

import pytest

from myrmidon.engines.gromacs.collect import diagnose_log

GMX = Path(__file__).parents[3] / "fixtures" / "gromacs"
EDR = GMX.parent / "mimic_stage" / "coupled_excerpt" / "qm_production.edr"
LAUNCH_NS = 946_684_800_500_000_000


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


# (a real minimisation's log, whether its run is collected, the code it fails on, the
# (id, severity) of its minimisation findings): no step taken, steps taken short of the
# tolerance, converged
MINIMISATIONS = [
    ("mdrun_em_zero_steps.log", True, False, "MINIMISATION_DID_NOT_RUN", []),
    ("mdrun_em_not_converged.log", True, True, None, [("MINIMISATION_NOT_CONVERGED", "info")]),
    ("mdrun_em_completed.log", True, True, None, []),
    ("mdrun_em_completed.log", False, False, "GMX_MDRUN_OUTPUTS_MISSING", []),
    (None, True, False, "GMX_MDRUN_OUTPUTS_MISSING", []),
]


@pytest.mark.parametrize("log, current, ok, code, findings", MINIMISATIONS)
def test_a_minimisation_collects_by_its_steps_and_convergence(
    ws_ctx, log, current, ok, code, findings,
):
    import os
    from types import SimpleNamespace

    from myrmidon.core.observation import JobState
    from myrmidon.engines.gromacs.collect import collect_run
    from myrmidon.execution.backend import JobSpec
    from myrmidon.execution.receipt import BEFORE, EXECUTION

    stage = ws_ctx.workspace.stage("em")
    receipt = stage / "receipt"
    receipt.mkdir()
    before = receipt / BEFORE
    before.touch()
    began = LAUNCH_NS
    os.utime(before, ns=(began, began))
    (receipt / EXECUTION).write_text('{"exit_code": 0}')
    (stage / "em.log").write_text((GMX / log).read_text() if log else "integrator = steep\n")
    gro = stage / "em.gro"
    gro.write_bytes((GMX / "acetate_water.gro").read_bytes())
    finished = began + 100_000_000
    os.utime(stage / "em.log", ns=(finished, finished))
    structure_time = finished if current else began - 1
    os.utime(gro, ns=(structure_time, structure_time))
    if not current:
        assert gro.stat().st_mtime_ns // 1_000_000_000 == began // 1_000_000_000
    record = SimpleNamespace(job_id="job", label="em", meta={"deffnm": "em"}, spec=JobSpec(
        argv=["gmx", "mdrun"], cwd=stage, stderr="em.stderr", receipt=str(receipt)))
    obs = collect_run(ws_ctx, record, JobState.COMPLETED, 0)
    assert (obs.ok, obs.error.code if obs.error else None,
            [(f.id, f.severity) for f in obs.findings if f.id.startswith("MINIMISATION_")]
            ) == (ok, code, findings)
    assert any(a.role == "structure" for a in obs.artifacts) == current
    assert bool(obs.collection_pending) == (not current or log is None)
    if log is None:
        assert set(obs.missing_outputs) == {ws_ctx.workspace.relpath(stage / "em.log")}


@pytest.mark.parametrize("enabled", [None, "nstxout", "nstvout", "nstfout", "energy-only"],
                         ids=["unknown", "positions", "velocities", "forces", "energy-only"])
def test_a_rerun_waits_for_its_declared_outputs(ws_ctx, enabled):
    import os
    from types import SimpleNamespace

    from myrmidon.core.artifacts import sha256_file
    from myrmidon.core.observation import JobState
    from myrmidon.engines.gromacs.collect import collect_run
    from myrmidon.engines.gromacs.run import write_sidecar
    from myrmidon.execution.backend import JobSpec
    from myrmidon.execution.receipt import BEFORE, EXECUTION

    stage = ws_ctx.workspace.stage("sp")
    receipt = stage / "receipt"
    receipt.mkdir()
    (receipt / BEFORE).touch()
    os.utime(receipt / BEFORE, ns=(LAUNCH_NS, LAUNCH_NS))
    (receipt / EXECUTION).write_text('{"exit_code": 0}')
    argv = ["gmx", "mdrun", "-s", "sp.tpr", "-rerun", "input.xtc", "-deffnm", "sp",
            "-o", "forces.trr", "-e", "energy.edr", "-g", "run.log"]
    record = SimpleNamespace(job_id="job", label="sp", meta={},
                             spec=JobSpec(argv=argv, cwd=stage, receipt=str(receipt)))
    if enabled is not None:
        tpr = stage / "sp.tpr"
        tpr.write_bytes(b"compiled input")
        digest = sha256_file(tpr)
        record.meta["input_hashes"] = {str(tpr): digest}
        intervals = {k: "1" if k == enabled else "0" for k in ("nstxout", "nstvout", "nstfout")}
        write_sidecar(tpr, run_input={"sha256": digest, "integrator": "md", **intervals,
                                      "nstenergy": "0", "nstxout-compressed": "1"})
    sources = {"energy.edr": EDR, "run.log": GMX / "mdrun_npt_completed.log"}
    if enabled != "energy-only":
        sources["forces.trr"] = GMX.parent / "force_matching" / "frame0_rerun.trr"
    missing = collect_run(ws_ctx, record, JobState.COMPLETED, 0)
    assert not missing.ok and missing.collection_pending
    assert {Path(path).name for path in missing.missing_outputs} == set(sources)
    finished = LAUNCH_NS + 100_000_000
    for name, source in sources.items():
        (stage / name).write_bytes(source.read_bytes())
        os.utime(stage / name, ns=(finished, finished))
    complete = collect_run(ws_ctx, record, JobState.COMPLETED, 0)
    assert complete.ok
    assert {Path(a.path).name for a in complete.artifacts} == set(sources)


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


@pytest.mark.parametrize(
    "start,resumed,last,count,output,program_exit,step,remaining,code",
    [
        (0, None, 3, 4, "good", 0, 3, 7, "GMX_MDRUN_SHORT"),
        (0, None, 0, 4, "good", 0, 3, 7, "GMX_MDRUN_SHORT"),
        (0, None, 10, 11, "missing", 0, 10, 0, "GMX_MDRUN_OUTPUTS_MISSING"),
        (0, None, 10, 11, "trajectory", 0, 10, 0, "GMX_MDRUN_OUTPUTS_MISSING"),
        (0, None, 10, 11, "energy", 0, 10, 0, None),
        (0, None, 10, 11, "frame-start", 0, 10, 0, "GMX_MDRUN_OUTPUTS_MISSING"),
        (0, None, 10, 11, "frame-short", 0, 10, 0, "GMX_MDRUN_OUTPUTS_MISSING"),
        (0, None, 10, 11, "truncated-energy", 0, 10, 0, "GMX_MDRUN_OUTPUTS_MISSING"),
        (0, None, 10, 11, "stale", 0, 10, 0, "GMX_MDRUN_OUTPUTS_MISSING"),
        (0, None, 3, 4, "missing", 0, 3, 7, "GMX_MDRUN_SHORT"),
        (0, None, 10, 11, "invalid", 0, 10, 0, "GMX_MDRUN_OUTPUTS_MISSING"),
        (0, None, 10, 11, "good", 0, 10, 0, None),
        (0, None, 3, 11, "good", 0, 10, 0, None),
        (0, None, 3, None, "good", 0, 3, None, "GMX_MDRUN_UNVERIFIED"),
        (100, 103, 110, None, "good", 0, 110, 0, None),
        (100, 103, 105, 11, "good", 0, 105, None, "GMX_MDRUN_UNVERIFIED"),
        (0, None, 10, 11, "good", 1, 10, 0, "GMX_MDRUN_FAILED"),
        (0, None, 10, 4, "good", 0, 10, None, "GMX_MDRUN_CONFLICT"),
        (0, None, 3, 11, "unfinished", 0, 3, None, "GMX_MDRUN_UNVERIFIED"),
        (0, None, 10, 11, "stale-log", 0, None, None, "GMX_MDRUN_UNVERIFIED"),
        (0, None, 10, 11, "subdirectory", 0, 10, 0, None),
        (0, None, 10, 11, "symlink", 0, 10, 0, None),
        (0, None, 10, 11, "noappend", 0, 10, 0, None),
    ],
    ids=["three-of-ten", "sparse-short", "missing-output", "declared-trajectory", "energy",
         "frame-start", "frame-short", "truncated-energy", "stale-output",
         "both-defects", "unreadable",
         "complete", "sparse-counted", "sparse-unverified", "resumed", "resumed-unverified",
         "program-failed", "conflicting-work", "missing-footer", "stale-log",
         "output-in-subdirectory", "symlinked-output", "noappend-parts"],
)
def test_bounded_dynamics_checks_work_and_current_outputs_independently(
    ws_ctx, start, resumed, last, count, output, program_exit, step, remaining, code,
):
    import json
    import os
    from datetime import UTC, datetime

    from myrmidon.core.artifacts import sha256_file
    from myrmidon.core.observation import JobState
    from myrmidon.engines.gromacs.collect import collect_run
    from myrmidon.engines.gromacs.run import write_sidecar
    from myrmidon.execution.backend import JobSpec
    from myrmidon.execution.jobstore import JobRecord
    from myrmidon.execution.receipt import BEFORE

    stage = ws_ctx.workspace.stage("md")
    tpr = stage / "md.tpr"
    tpr.write_bytes(b"compiled input")

    digest = sha256_file(tpr)
    # The excerpt's name table ends at byte 340 and its first double-precision
    # frame occupies bytes 340 through 511 inclusive.
    energy_files = {"energy": 512, "truncated-energy": 8, "frame-start": 344, "frame-short": 511}
    write_sidecar(tpr, run_input={"sha256": digest, "integrator": "md", "nsteps": "10",
                                  "init-step": str(start),
                                  "nstenergy": "5" if output in energy_files else "0",
                                  "nstxout-compressed": "5" if output == "trajectory" else "0"})
    log = "Input Parameters:\n  integrator = md\n  nsteps = 3\n" + STEP.format(last, last / 500)
    argv = ["gmx", "mdrun", "-s", tpr.name]
    if resumed is not None:
        log = "Input Parameters:\n" + STEP.format(100, 0.2) + "Finished mdrun on rank 0\n" \
            + "Restarting from checkpoint\n" + log + f"continuing from step {resumed}\n"
        argv += ["-cpi", "md.cpt"]
    if count is not None:
        log += f"Statistics over {count} steps using 2 frames\n"
    footer = "" if output == "unfinished" else "Finished mdrun on rank 0\n"
    (stage / "md.log").write_text(log + footer)
    gro = stage / "md.gro"
    (stage / "md_backup.gro").write_text("a file with the same prefix")
    if output != "missing":
        gro.write_text("invalid" if output == "invalid" else
                       "final structure\n    1\n    1MOL      X    1   0.000   0.000   0.000\n"
                       "   3.00000   3.00000   3.00000\n")
    if output in energy_files:
        with EDR.open("rb") as source:
            (stage / "md.edr").write_bytes(source.read(energy_files[output]))
    submitted = datetime.fromtimestamp(LAUNCH_NS // 1_000_000_000, UTC)
    receipt = stage / ".receipt"
    receipt.mkdir()
    before = receipt / BEFORE
    before.touch()
    began = LAUNCH_NS
    os.utime(before, ns=(began, began))
    finished = began + 100_000_000
    for candidate in (stage / "md.log", gro, stage / "md.edr"):
        if candidate.is_file():
            os.utime(candidate, ns=(finished, finished))
    if output in {"stale", "stale-log"}:
        stale = gro if output == "stale" else stage / "md.log"
        os.utime(stale, ns=(began - 1, began - 1))
        assert stale.stat().st_mtime_ns // 1_000_000_000 == began // 1_000_000_000
    (receipt / "execution.json").write_text(json.dumps({"exit_code": program_exit}))
    log_path = stage / "md.log"
    if output in {"subdirectory", "symlink"}:
        (stage / "out").mkdir()
        gro.rename(stage / "out" / "md.gro")
        if output == "symlink":
            gro.symlink_to(stage / "out" / "md.gro")
        else:
            argv += ["-c", "out/md.gro"]
    elif output == "noappend":
        gro.rename(stage / "md.part0002.gro")
        log_path = (stage / "md.log").rename(stage / "md.part0002.log")
        argv += ["-noappend"]
    record = JobRecord(job_id="job", backend="simulated", handle="job",
                       state=JobState.COMPLETED, submitted_at=submitted.isoformat(),
                       spec=JobSpec(argv=argv, cwd=stage, receipt=str(receipt)),
                       meta={"input_hashes": {str(tpr): digest}})
    obs = collect_run(ws_ctx, record, record.state, 0)
    assert (obs.ok, obs.error.code if obs.error else None) == (code is None, code)
    assert bool(obs.collection_pending) == (
        code in {"GMX_MDRUN_OUTPUTS_MISSING", "GMX_MDRUN_UNVERIFIED"})
    assert (obs.requested_steps, obs.start_step, obs.target_step,
            obs.observed_step, obs.remaining_steps) == (
                10, resumed if resumed is not None else start, start + 10, step, remaining)
    expected_missing = {"stale": {"md.gro"}, "missing": {"md.gro"}, "invalid": {"md.gro"},
                        "trajectory": {"md.xtc"}, "truncated-energy": {"md.edr"},
                        "frame-start": {"md.edr"}, "frame-short": {"md.edr"},
                        "stale-log": {"md.log"}}
    assert {Path(path).name for path in obs.missing_outputs} == expected_missing.get(output, set())
    assert obs.step_source == (None if step is None else ws_ctx.workspace.relpath(log_path))
    assert all(Path(artifact.path).name != "md_backup.gro" for artifact in obs.artifacts)
