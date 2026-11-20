"""Adapter dispatch and persistent measured rates."""


def test_a_jobs_pace_is_read_by_the_adapter_of_its_kind(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from myrmidon.engines import registry
    from myrmidon.execution import jobs
    from myrmidon.execution.backend import JobState
    from myrmidon.execution.pace import Pace, study_paces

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
    from myrmidon.execution.pace import Pace, read_paces, record_pace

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
