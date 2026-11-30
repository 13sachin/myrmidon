"""Measured rates, their dispatch to the adapters and their cache, and the prices of a
stage and of a protocol's stages."""


from pathlib import Path
from types import SimpleNamespace

import pytest
from tests.conftest import NVT_100PS

from myrmidon.config import ComputeDefaults
from myrmidon.core.mandate import LockRule
from myrmidon.core.simulation import SimulationSpec
from myrmidon.engines.gromacs import pace as gromacs_pace
from myrmidon.execution.backend import Resources
from myrmidon.execution.pace import price_stage, walltime
from myrmidon.knowledge.methods import MethodStore, TemplateStore, methods_for


def test_a_stage_stated_in_steps_is_priced_at_the_settled_step():
    """Half the step over the same steps is half the simulated time."""
    def priced(decisions):
        spec = SimulationSpec.model_validate({
            "hamiltonian": {"mm": "amber"},
            "stages": [{**NVT_100PS, "duration_ps": None, "steps": 50000000}]})
        return price_stage(spec, spec.stages[0], templates=TemplateStore.builtin(),
                           methods=methods_for(spec, MethodStore.builtin()), atoms=10000,
                           paces=[], compute=ComputeDefaults(),
                           rules=[LockRule.model_validate(d) for d in decisions]).walltime_min

    assert priced([{"said": "a", "target": "nvt", "keys": {"dt": 0.001}}]) < priced([])


#: the parameters a recorded mdrun log states (gromacs/README.md), its density-guided block
#: among them, switched off
LOGGED = (Path(__file__).parents[2] / "fixtures" / "gromacs"
          / "mdrun_npt_input_parameters.log").read_text()


def _guided_log(tmp_path, active: str, nst: int) -> Path:
    """A completed run's log at 4 ns/day whose parameters state density-guided forces
    ``active`` every ``nst`` steps."""
    said = LOGGED.replace(f"{'active':<27}= false", f"{'active':<27}= {active}")
    said = said.replace(f"{'nst':<27}= 1\n", f"{'nst':<27}= {nst}\n")
    log = tmp_path / "md.log"
    log.write_text(said + "\nThere are: 1000 Atoms\nPerformance:        4.000        6.000\n")
    return log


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
    assert gromacs_pace.density_guided_slowdown(values) == pytest.approx(slowdown)


# (what the measured run's log states of its density-guided forces) -> the slowdown its pace
# is recorded with, and the minutes a plain run of the same system and length is sized at
# from it: a guided run's rate sizes a plain run at the rate without the guidance
@pytest.mark.parametrize("active,nst,slowdown,minutes", [
    ("false", 1, 1.0, 540.0),
    ("true", 2, 25.0, 21.6),
    ("true", 10, 5.8, 540.0 / 5.8),
])
def test_a_density_guided_runs_pace_sizes_a_plain_run_at_the_rate_without_the_guidance(
        tmp_path, active, nst, slowdown, minutes):
    pace, _ = gromacs_pace.gromacs_pace(_guided_log(tmp_path, active, nst),
                                        Resources(ntasks=8), "here")
    sized, _, measured = walltime(ns=1.0, atoms=1000, cores=8, paces=[pace],
                                  compute=ComputeDefaults())
    assert (pace.slowdown, sized, measured) == pytest.approx((slowdown, minutes, True))


# (the stage's mdp, the minutes its run input is sized at without the guidance) -> the
# minutes booked
@pytest.mark.parametrize("mdp,plain,booked", [
    ("integrator = md\n", 30, 30),
    ("density-guided-simulation-active = yes\ndensity-guided-simulation-nst = 10\n", 30, 175),
    ("density-guided-simulation-active = yes\n", None, None),
])
def test_a_density_guided_stage_is_booked_longer_by_its_slowdown(
        tmp_path, monkeypatch, mdp, plain, booked):
    from myrmidon.engines.gromacs import run

    monkeypatch.setattr(run, "size_walltime", lambda *args: (plain, "sized"))
    (tmp_path / "md.mdp").write_text(mdp)
    minutes, _ = gromacs_pace.size_walltime(
        None, SimpleNamespace(name="md"), {"mdp": tmp_path / "md.mdp"}, None, 8)
    assert minutes == booked
