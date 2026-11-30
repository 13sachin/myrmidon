"""Measured rates, their dispatch to the adapters and their cache, and the prices of a
stage and of a protocol's stages."""


import pytest
from tests.conftest import NVT_100PS

from myrmidon.config import ComputeDefaults
from myrmidon.core.mandate import LockRule
from myrmidon.core.simulation import SimulationSpec
from myrmidon.execution.pace import Pace, price_stage, walltime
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



# (the slowdown each measured run of 4 ns/day was recorded with) -> the minutes a run of the
# same system, cores and length is sized at: from the rate without the per-step work, and
# from a run measured without such work wherever one is, however recent the other
@pytest.mark.parametrize("slowdowns,minutes", [
    ([1.0], 540.0),
    ([25.0], 21.6),
    ([25.0, 1.0], 540.0),
    ([1.0, 25.0], 540.0),
])
def test_a_run_is_sized_from_the_rate_without_the_work_its_measure_carried(slowdowns, minutes):
    paces = [Pace(engine="gromacs", atoms=1000, cores=8, ns_per_day=4.0, slowdown=s)
             for s in slowdowns]
    sized, _, measured = walltime(ns=1.0, atoms=1000, cores=8, paces=paces,
                                  compute=ComputeDefaults())
    assert (sized, measured) == pytest.approx((minutes, True))
