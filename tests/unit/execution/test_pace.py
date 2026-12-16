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


def test_gpu_preview_and_booking_use_only_a_matching_measurement(ws_ctx, complex_system):
    from tests.conftest import _approved, _prepared

    from myrmidon.core.simulation import read_protocol
    from myrmidon.engines.gromacs.pace import gromacs_pace
    from myrmidon.execution.accounting import estimate_core_h
    from myrmidon.execution.jobs import StageRunRequest
    from myrmidon.execution.pace import read_paces, record_pace

    ctx = ws_ctx
    compute = ctx.config.compute = ComputeDefaults(
        gpu_partition="accelerated", unmeasured_walltime_min=17, partitions={
            "accelerated": {"cores_per_node": 16, "gpus_per_node": 2, "node_exclusive": False,
                            "billed_per_node_h": 32, "cpu_weight": 1, "gpu_weight": 8,
                            "billing_rule": "sum", "gpu": {
                                "ranks_per_gpu": 1, "threads_per_rank": 2}}})
    _approved(ctx, complex_system, stages=[{**NVT_100PS, "gpus": 2}], locks=[])
    _prepared(ctx, complex_system, "none", stage="nvt")
    spec = read_protocol(ctx.workspace)
    cache = ctx.config.pace_file

    def priced():
        sized = StageRunRequest(stage="nvt").sized(ctx)
        price = price_stage(spec, spec.stages[0], templates=TemplateStore.builtin(),
                            methods=methods_for(spec, MethodStore.builtin()), atoms=4,
                            paces=read_paces(cache), compute=compute)
        assert price.core_h == estimate_core_h(sized.resources(), compute)
        assert price.resources == sized.resources()
        return price.measured, price.walltime_min

    record_pace(cache, Pace(engine="gromacs", atoms=4, cores=4, partition="accelerated",
                            ns_per_day=10.0, where="cpu"))
    assert priced() == (False, 17)
    resources = StageRunRequest(stage="nvt").sized(ctx).resources()
    log = ctx.workspace.root / "sample.log"
    log.write_text("There are: 4 Atoms\nPerformance: 10.000 6.000\n")
    measured, _ = gromacs_pace(log, resources, "sample")
    other = resources.gpu.model_copy(update={"ranks_per_gpu": 2, "threads_per_rank": 1})
    for key, value in (("partition", "other"), ("gpus", 1), ("slowdown", 25.0), ("gpu", other)):
        record_pace(cache, measured.model_copy(update={key: value}))
        assert priced() == (False, 17)
    record_pace(cache, measured)
    assert priced() == (True, 25)


def test_a_shorter_gpu_preview_keeps_the_unmeasured_booking_bound(ws_ctx, solvated):
    from myrmidon.orchestration.protocol import preview_stages

    ws_ctx.config.compute = ComputeDefaults(
        gpu_partition="accelerated", unmeasured_walltime_min=15, partitions={
            "accelerated": {"cores_per_node": 16, "gpus_per_node": 2, "billed_per_node_h": 32,
                            "gpu": {"ranks_per_gpu": 1, "threads_per_rank": 2}}})
    spec = SimulationSpec.model_validate({"hamiltonian": {"mm": "amber"},
                                          "stages": [{**NVT_100PS, "gpus": 1}]})
    protocol = ws_ctx.protocols.get("mimic_qmmm_solvated_solute").model_copy(update={
        "stages": spec.stages, "hamiltonian": spec.hamiltonian})
    preview, = preview_stages(ws_ctx, protocol, solvated, {"nvt": {"nsteps": 25000}})
    assert (preview.built, preview.core_h) == (True, 8), preview.said


def test_a_guided_gpu_preview_uses_the_log_at_its_own_interval(tmp_path):
    from tests.unit.engines.gromacs.test_pace import LOGGED, _guided

    from myrmidon.engines.gromacs.pace import gromacs_pace
    from myrmidon.execution.backend import Resources

    compute = ComputeDefaults(gpu_partition="accelerated", partitions={
        "accelerated": {"cores_per_node": 16, "gpus_per_node": 2, "billed_per_node_h": 32,
                        "gpu": {"ranks_per_gpu": 1, "threads_per_rank": 2}}})
    resources = Resources(partition="accelerated", gpus=1, cpus_per_task=2,
                          gpu=compute.partitions["accelerated"].gpu)
    log = tmp_path / "md.log"
    log.write_text(_guided(LOGGED, "true", 2) + "\nThere are: 1000 Atoms\nPerformance: 10.0 6.0\n")
    measured, _ = gromacs_pace(log, resources, "guided")
    spec = SimulationSpec(hamiltonian={"mm": "amber"}, stages=[{**NVT_100PS, "gpus": 1}])

    def preview(interval):
        lock = LockRule(said="guided", target="nvt", keys={
            "density-guided-simulation-active": "yes", "density-guided-simulation-nst": interval})
        price = price_stage(spec, spec.stages[0], templates=TemplateStore.builtin(),
                            methods=methods_for(spec, MethodStore.builtin()), atoms=1000,
                            paces=[measured], compute=compute, rules=[lock])
        return price.measured, price.walltime_min

    assert preview(2) == (True, 25)
    assert preview(10) == (False, compute.unmeasured_walltime_min)
