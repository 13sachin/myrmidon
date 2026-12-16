"""Unread log evidence accompanies unavailable rates."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from myrmidon.engines.gromacs.pace import (
    density_guided_slowdown,
    gromacs_pace,
    size_walltime,
    stopped_pace,
)
from myrmidon.execution.backend import Resources


@pytest.mark.parametrize("reader", [gromacs_pace, stopped_pace])
def test_missing_log_has_unread_evidence(tmp_path, reader):
    log = tmp_path / "missing.log"
    pace, findings = reader(log, Resources(), "here")
    assert pace is None
    assert findings[0].id == "READER_DATA_UNREAD"
    assert findings[0].details["file"] == str(log)


BLOCK = "           Step           Time\n          {:d}       {:.5f}\n"


def _log(tmp_path, text):
    log = tmp_path / "md.log"
    log.write_text(text)
    return log


# (the log of a run stopped at its 10-minute walltime on 48 cores): a fresh run's segment from
# zero; a continuation appended after its parent's log, its own segment only
PACES = [
    "There are: 33506 Atoms\n" + BLOCK.format(0, 0.0) + BLOCK.format(25000, 50.0),
    "There are: 33506 Atoms\n" + BLOCK.format(0, 0.0) + BLOCK.format(5000000, 10000.0)
    + "Reading checkpoint file md.cpt\n" + BLOCK.format(5000000, 10000.0)
    + BLOCK.format(5025000, 10050.0),
]


@pytest.mark.parametrize("text", PACES)
def test_a_run_stopped_at_its_walltime_measures_the_pace_its_retry_is_sized_from(
        tmp_path, text):
    pace, findings = stopped_pace(
        _log(tmp_path, text), Resources(ntasks=48, walltime_min=10), "here")
    assert (pace.atoms, pace.cores, round(pace.ns_per_day, 2)) == (33506, 48, 7.2)


def test_a_minimisation_stopped_at_its_walltime_has_no_pace(tmp_path):
    """Its "Time" counts steps."""
    text = ("There are: 33506 Atoms\nInput Parameters:\n   integrator                     = steep\n"
            + BLOCK.format(0, 0.0) + BLOCK.format(10995, 10995.0))
    assert stopped_pace(_log(tmp_path, text), Resources(ntasks=48, walltime_min=10),
                        "here") == (None, [])




@pytest.mark.parametrize("suffix", ["", "Performance: 100\n"])
def test_classical_pace_retains_unread_log_averages(tmp_path, suffix):
    text = ("There are: 1000 Atoms\nA V E R A G E S\nEnergies (kJ/mol)\n"
            f"{'Temperature':>15}\n{'bad':>15}\n\n")
    log = _log(tmp_path, text + suffix)
    _, findings = gromacs_pace(log, Resources(ntasks=2, walltime_min=10), "here")
    assert findings[0].details["file"] == str(log)


def test_a_classical_rate_carries_its_unread_averages(tmp_path):
    text = ("There are: 1000 Atoms\nA V E R A G E S\nEnergies (kJ/mol)\n"
            f"{'Temperature':>15}\n{'bad':>15}\n\nPerformance: 100\n")
    pace, findings = gromacs_pace(_log(tmp_path, text), Resources(ntasks=2), "here")
    assert pace.findings == findings


def test_classical_averages_without_performance_have_no_rate(tmp_path):
    text = ("There are: 1000 Atoms\nA V E R A G E S\nEnergies (kJ/mol)\n"
            f"{'Temperature':>15}\n{'bad':>15}\n\n")
    pace, _ = gromacs_pace(_log(tmp_path, text), Resources(), "here")
    assert pace is None


#: the parameters a recorded mdrun log states (gromacs/README.md), its density-guided block
#: among them, switched off
LOGGED = (Path(__file__).parents[3] / "fixtures" / "gromacs"
          / "mdrun_npt_input_parameters.log").read_text()


def _guided(said: str, active: str, nst: int) -> str:
    """Recorded parameters with their density-guided forces ``active`` every ``nst`` steps."""
    said = said.replace(f"{'active':<27}= false", f"{'active':<27}= {active}")
    return said.replace(f"{'nst':<27}= 1\n", f"{'nst':<27}= {nst}\n")


# (the stage's mdp values) -> how many times slower its density-guided forces make it: one
# evaluation every nst steps, every step where the stage names no interval (the engine's default)
@pytest.mark.parametrize("values,slowdown", [
    ({}, 1.0),
    ({"density_guided_simulation_active": "no", "density_guided_simulation_nst": "1"}, 1.0),
    ({"density_guided_simulation_active": "yes"}, 49.0),
    ({"density_guided_simulation_active": "true", "density_guided_simulation_nst": "2"}, 25.0),
    ({"density_guided_simulation_active": "Yes", "density_guided_simulation_nst": "10"}, 5.8),
    ({"density_guided_simulation_active": "yes", "density_guided_simulation_nst": "20"}, 3.4),
])
def test_density_guided_forces_slow_a_run_by_their_cost_over_their_interval(values, slowdown):
    assert density_guided_slowdown(values) == pytest.approx(slowdown)


# (what a completed run's log states of its density-guided forces) -> the slowdown its pace
# is recorded with
@pytest.mark.parametrize("active,nst,slowdown", [
    ("false", 1, 1.0),
    ("true", 2, 25.0),
    ("true", 10, 5.8),
])
def test_a_measured_pace_carries_the_slowdown_its_log_states(tmp_path, active, nst, slowdown):
    log = _log(tmp_path, _guided(LOGGED, active, nst)
               + "\nThere are: 1000 Atoms\nPerformance:        4.000        6.000\n")
    pace, _ = gromacs_pace(log, Resources(ntasks=8), "here")
    assert (pace.ns_per_day, pace.slowdown) == pytest.approx((4.0, slowdown))


#: what gmx dump printed of a run input (gromacs/README.md), its density-guided block off
DUMPED = (Path(__file__).parents[3] / "fixtures" / "gromacs" / "dump_s_solvated.out").read_text()


# (the stage's mdp, the files its run is given, the minutes its run input is sized at without
# the guidance) -> the minutes booked: by the mdp, else by what the run input itself holds,
# here density-guided forces every tenth step
@pytest.mark.parametrize("mdp,given,plain,booked", [
    ("integrator = md\n", ("mdp", "tpr"), 30, 30),
    ("density-guided-simulation-active = yes\ndensity-guided-simulation-nst = 10\n",
     ("mdp", "tpr"), 30, 175),
    ("density-guided-simulation-active = yes\n", ("mdp",), None, None),
    ("", ("tpr",), 30, 175),
])
def test_a_density_guided_stage_is_booked_longer_by_its_slowdown(
        ctx, engine, tmp_path, monkeypatch, mdp, given, plain, booked):
    from myrmidon.engines.gromacs import run

    monkeypatch.setattr(run, "size_walltime", lambda *args: (plain, "sized"))
    engine.answer("gromacs", "dump", stdout=_guided(DUMPED, "true", 10))
    (tmp_path / "md.mdp").write_text(mdp)
    minutes, _ = size_walltime(ctx, SimpleNamespace(name="md", gpus=0),
                               {kind: tmp_path / f"md.{kind}" for kind in given}, None, 8)
    assert minutes == booked
