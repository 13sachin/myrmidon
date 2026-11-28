"""Measured rates, their dispatch to the adapters and their cache, and the prices of a
stage and of a protocol's stages."""


from tests.conftest import NVT_100PS

from myrmidon.config import ComputeDefaults
from myrmidon.core.mandate import Decision
from myrmidon.core.simulation import SimulationSpec
from myrmidon.execution.pace import price_stage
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
                           rules=[Decision.model_validate(d) for d in decisions]).walltime_min

    assert priced([{"said": "a", "target": "nvt", "keys": {"dt": 0.001}}]) < priced([])
