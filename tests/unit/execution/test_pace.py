"""Measured rates, their dispatch to the adapters and their cache, and the prices of a
stage and of a protocol's stages."""


from tests.conftest import NVT_100PS

from myrmidon.config import ComputeDefaults
from myrmidon.core.mandate import Mandate
from myrmidon.execution.pace import price_stage
from myrmidon.knowledge.methods import MethodStore, TemplateStore, methods_for


def test_a_stage_stated_in_steps_is_priced_at_the_settled_step():
    """Half the step over the same steps is half the simulated time."""
    def priced(decisions):
        mandate = Mandate.model_validate({
            "question": "q", "system": {"hamiltonian": {"mm": "amber"}},
            "method": {"stages": [{**NVT_100PS, "duration_ps": None, "steps": 50000000}]},
            "decisions": {"yours": decisions}})
        return price_stage(mandate, mandate.method.stages[0], templates=TemplateStore.builtin(),
                           methods=methods_for(mandate, MethodStore.builtin()), atoms=10000,
                           paces=[], compute=ComputeDefaults()).walltime_min

    assert priced([{"said": "a", "target": "nvt", "keys": {"dt": 0.001}}]) < priced([])
