"""Measured rates, their dispatch to the adapters and their cache, and the prices of a
stage and of a protocol's stages."""


from tests.conftest import NVT_100PS

from myrmidon.config import ComputeDefaults
from myrmidon.core.mandate import Mandate
from myrmidon.execution.pace import Pace, price_stage
from myrmidon.knowledge.methods import MethodStore, TemplateStore, methods_for


def test_a_jobs_pace_is_read_by_the_adapter_of_its_kind(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from myrmidon.engines import registry
    from myrmidon.execution import jobs
    from myrmidon.execution.backend import JobState
    from myrmidon.execution.pace import study_paces

    expected = Pace(engine="new_engine", atoms=12, s_per_step=2.5)
    record = SimpleNamespace(meta={"kind": "new_job"}, state=JobState.COMPLETED,
                             label="run", job_id="job")
    seen = []

    def read(rec, where):
        seen.append((rec, where))
        return expected, []

    owner = registry.EngineAdapter(name="new_engine", pace_readers={"new_job": read})
    monkeypatch.setattr(registry, "adapters", lambda: (owner,))
    monkeypatch.setattr(jobs, "existing_jobstore",
                        lambda ws: SimpleNamespace(list=lambda: [record]))
    assert study_paces(SimpleNamespace(root=tmp_path)) == ([expected], [])
    assert seen == [(record, f"{tmp_path.name} run")]



def test_cached_pace_preserves_unread_evidence(tmp_path):
    from myrmidon.core.validation import Finding
    from myrmidon.execution.pace import read_paces, record_pace

    finding = Finding(id="READER_DATA_UNREAD", message="bad timing", details={"first_row": "bad"})
    pace = Pace(engine="cpmd", atoms=2, cores=1, s_per_step=2, cutoff_ry=80, findings=[finding])
    record_pace(tmp_path, pace)
    assert read_paces(tmp_path)[0].findings[0].details == finding.details


def test_a_protocols_stages_are_each_priced_or_say_why_not(ctx):
    from myrmidon.execution.pace import price_protocol
    from myrmidon.knowledge.methods import ProtocolStore

    protocol = ProtocolStore.default().get("mimic_qmmm_solvated_solute")
    prices = price_protocol(protocol, ctx.config.compute, [])
    assert list(prices) == [stage.name for stage in protocol.stages]
    assert all(p.core_h is not None or p.basis for p in prices.values())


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
