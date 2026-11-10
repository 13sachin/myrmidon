"""GROMACS runs through the stage tools on a planted system, each run's end stated: a run
that crashed, one stopped at its walltime, and a run extended from its checkpoint."""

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


