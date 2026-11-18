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


def test_a_new_study_lists_the_projects_files_by_the_kind_a_tool_reads_them_as(in_project):
    made = REGISTRY.call("study_create", in_project, {"name": "s", "description": "a question"})
    assert {"path": "inputs/conf.gro", "kind": "structure"} in made.project_files


def test_looking_for_a_study_where_there_is_none_is_no_failure(in_project):
    assert REGISTRY.call("study_open", in_project, {}).ok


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


def test_resume_rechecks_prepared_files_instead_of_reading_status(ws_ctx):
    from tests.unit.orchestration.test_position import _built_system

    ws = ws_ctx.workspace
    _built_system(ws)
    (ws.root / 'system.gro').write_text('changed coordinates')
    (ws.root / 'STATUS.md').write_text('system built and current')
    opened = REGISTRY.call('study_open', ws_ctx, {})
    assert opened.ok
    assert opened.study_position['preparation']['system']['state'] == 'built, stale'
    assert 'system.gro' in opened.study_position['preparation']['system']['stale']


def test_resume_cli_context_keeps_position_freshness_and_evidence(ws_ctx):
    from tests.unit.orchestration.test_position import _built_system

    from myrmidon.cli.cli_call import render_observation

    event = _built_system(ws_ctx.workspace)
    opened = REGISTRY.call('study_open', ws_ctx, {})
    text = render_observation(opened)
    assert opened.study in text
    assert opened.freshness.generated_at in text
    assert opened.freshness.last_event.event_id in text
    assert event.event_id in text
    for artifact in event.outputs:
        assert artifact.path in text and artifact.sha256 in text


def test_result_boundary_sees_job_transition_observed_during_a_call(ws_ctx, monkeypatch):
    from myrmidon.core.observation import JobState, model_view
    from myrmidon.execution.backend import JobSpec
    from myrmidon.execution.jobstore import open_jobstore

    ws = ws_ctx.workspace
    store = open_jobstore(ws)
    job = store.add(ws_ctx.backend.name, '42', JobSpec(argv=['engine'], cwd=ws.root))
    store.update(job, JobState.RUNNING)
    spec, original = REGISTRY._tools['file_write']
    observed = '2026-01-01T00:00:00+00:00'
    def write_and_observe(ctx, params):
        result = original(ctx, params)
        store.update(job, JobState.COMPLETED, 0)
        store.set_meta(job, observed_at=observed, refresh_status='observed')
        return result
    def no_poll(*args, **kwargs):
        raise AssertionError('ordinary result finalization must not poll')
    monkeypatch.setitem(REGISTRY._tools, 'file_write', (spec, write_and_observe))
    monkeypatch.setattr(ws_ctx.backend, 'poll', no_poll)
    result = REGISTRY.call('file_write', ws_ctx, {'path': 'notes.txt', 'content': 'notes'})
    assert result.ok
    delivered = model_view(result)['freshness']['jobs'][0]
    assert delivered['state'] == 'COMPLETED' and delivered['observed_at'] == observed
