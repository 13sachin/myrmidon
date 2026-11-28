"""The study tools: a study created and opened, where it stands, and the engines this machine
has.

doctor names the engines this machine has, where they are and their data."""

import pytest

from myrmidon.core.tool import REGISTRY


@pytest.fixture
def in_project(ctx, tmp_path, monkeypatch):
    """A session started in a project directory holding the researcher's structure."""
    project = tmp_path / "project"
    (project / "inputs").mkdir(parents=True)
    (project / "inputs" / "conf.gro").write_text("x\n")
    monkeypatch.chdir(project)
    return ctx


@pytest.mark.parametrize("open_workspace", [False, True])
def test_open_reports_missing_engine_data_explicitly(in_project, open_workspace):
    from myrmidon.core.observation import model_view
    from myrmidon.engines.discovery import EngineInfo

    in_project.engines = {"cpmd": EngineInfo(name="cpmd", available=True,
                                           path="/opt/cpmd", version="4.3")}
    if open_workspace:
        assert REGISTRY.call("study_create", in_project,
                             {"name": "study", "description": "a question"}).ok
    obs = REGISTRY.call("study_open", in_project, {})
    found = model_view(obs)["data"]["engine_environment"]["cpmd"]
    assert found["executable"] == "/opt/cpmd"
    assert found["data_dir_status"] == "unknown"
    assert found["data_dir"] == "not discovered"


def test_resume_observes_completion_without_collecting_or_changing_approval(ws_ctx, monkeypatch):
    from myrmidon.core.mandate import Mandate, approvals, record_approval, write_mandate
    from myrmidon.core.observation import JobState, model_view
    from myrmidon.core.provenance import ProvenanceEvent
    from myrmidon.execution.backend import JobSpec, JobStatus
    from myrmidon.execution.jobstore import open_jobstore

    ws = ws_ctx.workspace
    mandate = write_mandate(ws, Mandate(question='Measure motion', status='ready'))
    record_approval(ws, mandate, approver='researcher', via='terminal')
    signed = approvals(ws)
    submission = ProvenanceEvent(tool='script_run', mandate=mandate.digest)
    ws.ledger.append(submission)
    store = open_jobstore(ws)
    job = store.add(ws_ctx.backend.name, '42', JobSpec(argv=['engine'], cwd=ws.root),
                    meta={'kind': 'script', 'event_id': submission.event_id,
                          'mandate': mandate.digest})
    store.update(job, JobState.RUNNING)
    polls = []
    def poll(*args, **kwargs):
        polls.append(kwargs)
        return JobStatus(state=JobState.COMPLETED, exit_code=0)
    def never_submit(*args, **kwargs):
        raise AssertionError('resume and collection must not submit')
    monkeypatch.setattr(ws_ctx.backend, 'poll', poll)
    monkeypatch.setattr(ws_ctx.backend, 'submit', never_submit)
    for _ in range(2):
        ws_ctx.workspace = None
        opened = REGISTRY.call('study_open', ws_ctx, {'path': str(ws.root)})
        assert opened.ok
        assert any(job in line and 'not yet collected' in line for line in opened.jobs)
        fresh = model_view(opened)['freshness']['jobs'][0]
        assert fresh['state'] == 'COMPLETED' and fresh['refresh_status'] == 'observed'
        assert fresh['observed_at']
        assert not store.get(job).meta.get('collected')
    assert len(polls) == 1 and 0 < polls[0]['timeout'] <= 20
    for _ in range(2):
        assert REGISTRY.call('job_status', ws_ctx, {'job_id': job}).ok
    collections = [ev for ev in ws.ledger.events()
                   if f'collects:{submission.event_id}' in ev.knowledge_refs]
    assert len(collections) == 1 and collections[0].kind == 'call'
    assert approvals(ws) == signed
    assert len(store.list()) == 1


def test_resume_delivers_last_observation_and_timeout_details(ws_ctx, monkeypatch):
    from myrmidon.core.observation import JobState, model_view
    from myrmidon.execution.backend import JobSpec
    from myrmidon.execution.jobstore import open_jobstore

    ws = ws_ctx.workspace
    store = open_jobstore(ws)
    observed = '2026-01-01T00:00:00+00:00'
    job = store.add(ws_ctx.backend.name, '42', JobSpec(argv=['engine'], cwd=ws.root),
                    meta={'kind': 'test_job', 'observed_at': observed})
    store.update(job, JobState.RUNNING)
    def timeout(*args, **kwargs):
        raise TimeoutError('scheduler deadline expired')
    monkeypatch.setattr(ws_ctx.backend, 'poll', timeout)
    opened = REGISTRY.call('study_open', ws_ctx, {})
    assert opened.ok
    freshness = model_view(opened)['freshness']['jobs'][0]
    assert freshness['state'] == 'RUNNING' and freshness['observed_at'] == observed
    assert freshness['refresh_status'] == 'failed'
    assert 'scheduler deadline expired' in freshness['refresh_error']
    assert freshness['last_refresh_attempt_at'] > observed
    assert any('last known' in line and 'deadline expired' in line for line in opened.jobs)


def test_doctor_exposes_engine_locations_and_force_fields(ctx, tmp_path):
    from myrmidon.core.observation import model_view
    from myrmidon.core.tool import REGISTRY
    from myrmidon.engines.discovery import EngineInfo

    data = tmp_path / "top"
    data.mkdir()
    (data / "amber.ff").mkdir()
    (data / "charmm.ff").mkdir()
    (data / "ignored.ff").write_text("not a force-field directory")
    ctx.engines = {"gromacs": EngineInfo(name="gromacs", available=True,
                                       path="/opt/bin/gmx", version="2021.6", data_dir=str(data))}
    obs = REGISTRY.call("doctor", ctx, {})
    found = model_view(obs)["data"]["engine_environment"]["gromacs"]
    assert found["executable"] == "/opt/bin/gmx"
    assert found["version"] == "2021.6"
    assert found["data_dir"] == str(data)
    assert found["force_fields"] == ["amber.ff", "charmm.ff"]
    assert found["force_fields_status"] == "checked"
