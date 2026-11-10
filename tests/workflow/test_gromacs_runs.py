"""GROMACS runs through the stage tools on a planted system, each run's end stated: a run that
crashed and one stopped at its walltime, frames minimised and re-evaluated, and a run
extended from its checkpoint."""

from pathlib import Path

import pytest
from tests.conftest import (
    GROMACS_FIXTURES,
    NVT_STAGE,
    approved_study,
    compiles,
    planted_complex,
    prepare_and_run,
    wait_for,
)

from myrmidon.core.tool import REGISTRY
from myrmidon.execution.simulated import Failed, TimedOut

#: a real mdrun log of a run that blew up at its first step
CRASHED = GROMACS_FIXTURES / "mdrun_settle_crash.log"


@pytest.fixture
def system(ws_ctx):
    """The protein and ligand in the study under an approved mandate of one NVT stage;
    grompp answering each compile with the -pp it wrote for a stage that restrains nothing."""
    files = planted_complex(ws_ctx)
    compiles(ws_ctx.process, GROMACS_FIXTURES / "grompp_pp_complex_none.top")
    approved_study(ws_ctx, files["structure"], files["topology"], [NVT_STAGE])
    return files


def _ended(ws_ctx, files, outcome):
    """The stage's run, ended as ``outcome`` says, collected."""
    ws_ctx.backend.outcomes = lambda spec: outcome
    _, submitted = prepare_and_run(ws_ctx, "nvt", {"structure": files["structure"]})
    return wait_for(ws_ctx, submitted.job_id)


def test_a_crashed_run_returns_the_engines_own_words_unclassified(ws_ctx, system):
    collected = _ended(ws_ctx, system, Failed(CRASHED))
    assert (collected.state, collected.diagnosis,
            "can not be settled" in collected.log_tail) == ("FAILED", None, True)


def test_a_run_killed_at_its_walltime_is_told_how_far_it_got_and_that_it_can_go_on(ws_ctx,
                                                                                    system):
    collected = _ended(ws_ctx, system, TimedOut(0.5))
    steps = NVT_STAGE["steps"]
    assert (collected.ok, [phrase in collected.diagnosis for phrase in (
        "killed at its walltime", f"{steps // 2} of {steps}", "continue_run")]) == (
        False, [True, True, True])


@pytest.fixture
def frames(ws_ctx):
    """The complex under a mandate that minimises three frames of a reference and
    re-evaluates them; the reference's four frames, each moved on."""
    import MDAnalysis as mda

    files = planted_complex(ws_ctx)
    compiles(ws_ctx.process, GROMACS_FIXTURES / "grompp_pp_complex_none.top")
    approved_study(ws_ctx, files["structure"], files["topology"], [
        {"name": "frames", "kind": "minimize", "steps": 10,
         "scan": {"parameter": "frames", "values": [0, 2, 3]}},
        {"name": "again", "kind": "single_point", "starts_from": "frames"}])
    ws = ws_ctx.workspace
    u = mda.Universe(str(ws.resolve(files["structure"])))
    with mda.Writer(str(ws.stage("input") / "ref.trr"), n_atoms=4) as w:
        for i in range(4):
            u.atoms.positions = u.atoms.positions + 0.1
            u.trajectory.ts.time = float(i)
            w.write(u.atoms)
    return files


def _ran(ws_ctx, files, stage):
    reference = {"trajectory": "01_input/ref.trr"}
    assert REGISTRY.call("stage_prepare", ws_ctx, {"stage": stage,
                                                   "structure": files["structure"]}).ok
    job = REGISTRY.call("stage_run", ws_ctx, {"stage": stage, "inputs": reference,
                                              "walltime_min": 5})
    assert job.ok, job.summary
    return wait_for(ws_ctx, job.job_id)


def test_frames_minimised_in_one_job_are_each_accounted_for(ws_ctx, frames):
    done = _ran(ws_ctx, frames, "frames")
    assert (done.ok, done.n_requested, done.n_minimised, done.n_converged) == (True, 3, 3, 3)


def test_minimised_frames_are_measured_against_the_reference(ws_ctx, frames):
    """The comparison a force field is judged by: the minimised frames' geometry against the
    frames they were minimised from."""
    done = _ran(ws_ctx, frames, "frames")
    minimised = next(a.path for a in done.artifacts if a.role == "trajectory")
    geometry = REGISTRY.call("observable_measure", ws_ctx, {
        "structure": frames["structure"], "trajectory": minimised, "metric": "pair_distance",
        "pairs": {"CA-CB": [1, 2]}, "reference": "01_input/ref.trr"})
    assert (geometry.ok, geometry.n_frames, geometry.mae is not None) == (True, 3, True)


def test_frames_re_evaluated_leave_their_forces_energies_and_log(ws_ctx, frames):
    collected = _ran(ws_ctx, frames, "again")
    assert {"trajectory", "energy", "log"} <= {a.role for a in collected.artifacts}


def _steps_of(ws_ctx, submitted) -> int:
    """The steps the run input a submission runs states, as its compile or extension wrote."""
    from myrmidon.engines.gromacs.run import run_input_held

    tpr = ws_ctx.workspace.resolve(submitted.command[submitted.command.index("-s") + 1])
    return int(run_input_held(Path(tpr))["nsteps"])


@pytest.fixture
def ran_once(ws_ctx, system):
    _, first = prepare_and_run(ws_ctx, "nvt", {"structure": system["structure"]})
    assert wait_for(ws_ctx, first.job_id).ok
    return system


def test_a_stage_that_never_ran_has_nothing_to_extend(ws_ctx, system):
    assert not REGISTRY.call("stage_run", ws_ctx, {"stage": "nvt", "extend_ps": 1.0}).ok


def test_an_extension_without_continuing_is_refused(ws_ctx, ran_once):
    refused = REGISTRY.call("stage_run", ws_ctx, {"stage": "nvt", "extend_ps": 1.0})
    assert refused.error.code == "STAGE_EXTEND_WITHOUT_CONTINUE"


def _extended(ws_ctx, n: int) -> list[int]:
    """The steps each of ``n`` extensions in turn reaches; convert-tpr writing each one."""
    reach = []
    for i in range(n):
        ws_ctx.process.answer("gromacs", "convert-tpr", writes={"-o": f"extended {i}\n"})
        extended = REGISTRY.call("stage_run", ws_ctx, {"stage": "nvt", "continue_run": True,
                                                       "extend_ps": 1.0})
        assert extended.ok, extended.summary
        assert wait_for(ws_ctx, extended.job_id).ok
        reach.append(_steps_of(ws_ctx, extended))
    return reach


def test_each_extension_goes_further_than_the_last(ws_ctx, ran_once):
    first, second = _extended(ws_ctx, 2)
    assert second > first > NVT_STAGE["steps"]


def test_a_stage_prepared_afresh_continues_its_new_line_not_an_older_extension(ws_ctx,
                                                                              ran_once):
    _extended(ws_ctx, 1)
    _, again = prepare_and_run(ws_ctx, "nvt", {"structure": ran_once["structure"]})
    assert wait_for(ws_ctx, again.job_id).ok
    goes_on = REGISTRY.call("stage_run", ws_ctx, {"stage": "nvt", "continue_run": True})
    assert _steps_of(ws_ctx, goes_on) == NVT_STAGE["steps"]


def test_a_report_of_simulated_runs_says_its_numbers_are_invented(ws_ctx, ran_once):
    """Nothing ran: the study's record, the stage read from its run, and the run's
    collection on the ledger each say so."""
    import json

    assert REGISTRY.call("study_report", ws_ctx, {}).ok
    record = json.loads((ws_ctx.workspace.root / "report.json").read_text())
    collected = [e for e in ws_ctx.workspace.ledger.events()
                 if e.tool == "job_status" and e.kind == "call"]
    assert (record["synthetic"], [row["synthetic"] for row in record["stages"]],
            [e.synthetic for e in collected]) == (True, [True], [True])


def test_a_real_booking_on_what_a_simulated_run_wrote_is_refused(ws_ctx, ran_once):
    """The study ran simulated; its continuation booked for real would run on placeholders."""
    from tests.unit.findings_catalog import blocking

    from myrmidon.execution.local import LocalBackend

    ws_ctx.backend = LocalBackend()
    obs = REGISTRY.call("stage_run", ws_ctx, {"stage": "nvt", "continue_run": True,
                                              "extend_ps": 1.0, "preview": True})
    assert "BOOKING_ON_SYNTHETIC_INPUT" in {f.id for f in blocking(obs)}
