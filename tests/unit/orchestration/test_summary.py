"""session_summary / `myrmidon summary`: the harness made visible."""


from tests.conftest import script_writer

from myrmidon.core.tool import REGISTRY
from myrmidon.execution.simulated import SimulatedBackend
from myrmidon.orchestration.summary import render, statusline


def _script(ws, name, body):
    path = ws.root / "analysis" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body)
    return ws.relpath(path)


def test_session_summary_counts_everything_that_went_through(ws_ctx):
    ws = ws_ctx.workspace
    REGISTRY.call("file_write", ws_ctx, {"path": "notes/a.txt", "content": "hi"})
    ok = _script(ws, "ok.py", "open('r.txt','w').write('1')\n")
    ws_ctx.backend = SimulatedBackend(writers=[script_writer(["r.txt"])])
    run = REGISTRY.call(
        "script_run", ws_ctx,
        {"script": ok, "kind": "glue", "outputs": ["r.txt"], "wait_seconds": 20,
         "walltime_min": 30},
    )
    assert run.ok, run.summary
    refused = REGISTRY.call("script_run", ws_ctx,
                            {"script": "missing.py", "kind": "glue", "outputs": ["x"]})
    assert not refused.ok
    n_before = sum(1 for _ in ws.ledger.events())

    obs = REGISTRY.call("session_summary", ws_ctx, {"since": "session"})
    assert obs.ok
    assert sum(1 for _ in ws.ledger.events()) == n_before  # reading is not an event
    tools = {t.tool: t for t in obs.tools}
    assert tools["file_write"].calls == 1
    assert tools["script_run"].calls == 2 and tools["script_run"].failed == 0
    assert obs.gate_refusals == 1
    assert len(obs.jobs) == 1 and obs.jobs[0].state == "COMPLETED"
    assert obs.core_h_submitted == 0.5
    assert obs.core_h_consumed is not None and obs.core_h_consumed >= 0
    # notes/a.txt, r.txt, and the study's context the harness wrote for the Python script
    assert obs.n_artifacts == 4
    assert obs.artifacts_by_role == {"file": 1, "output": 1, "study_sdk": 1,
                                     "study_context": 1}
    assert obs.scripts and obs.scripts[0].endswith("ok.py")
    assert "not here" in obs.summary  # the bypass caveat is always stated

    text = render(obs)
    assert "script_run" in text and "core-h" in text
    line = statusline(ws)
    assert line.startswith("myrmidon test-study") and "last: script_run" in line



def test_status_request_budget_and_summary_use_recorded_accounting(ws_ctx):
    from myrmidon.core.mandate import Cost, Mandate, record_approval, write_mandate
    from myrmidon.execution.backend import JobSpec, JobState
    from myrmidon.execution.jobstore import open_jobstore
    from myrmidon.orchestration.summary import render_status

    ws = ws_ctx.workspace
    mandate = write_mandate(ws, Mandate(question='Measure system motion', status='ready',
                                        cost=Cost(ceiling_core_h=20)))
    record_approval(ws, mandate, approver='researcher', via='terminal')
    store = open_jobstore(ws)
    job = store.add('scheduler', '42', JobSpec(argv=['engine'], cwd=str(ws.root)),
                    meta={'mandate': mandate.digest, 'core_h_estimate': 5, 'core_h_billed': 3})
    store.update(job, JobState.COMPLETED)
    text = render_status(ws, compute=ws_ctx.config.compute)
    assert 'Measure system motion' in text
    assert 'Ceiling: 20 core-h' in text
    assert 'Used: 3 core-h' in text
    assert 'Left: 17 core-h' in text
    assert '## Session summary' in text


def test_status_environment_retains_discovered_paths_and_unknown_state(ws_ctx):
    from myrmidon.orchestration.summary import render_status

    environment = {'engine': {'executable': '/software/bin/engine', 'version': '1.0',
                              'data_dir': 'not discovered', 'data_dir_status': 'unknown'}}
    text = render_status(ws_ctx.workspace, environment=environment)
    assert '## Engine environment' in text
    assert '/software/bin/engine' in text
    assert 'not discovered' in text and 'unknown' in text


def test_status_preparation_lists_recorded_files_and_identity(ws_ctx):
    from tests.unit.orchestration.test_position import _built_system

    from myrmidon.orchestration.summary import render_status

    event = _built_system(ws_ctx.workspace)
    text = render_status(ws_ctx.workspace)
    assert '## Preparation and stages' in text
    assert 'system.top' in text and 'system.gro' in text
    assert event.event_id in text
    assert '24 atoms' in text


def test_status_jobs_keep_observation_and_rendering_times_distinct(ws_ctx):
    from myrmidon.execution.backend import JobSpec, JobState
    from myrmidon.execution.jobstore import open_jobstore
    from myrmidon.orchestration.summary import render_status

    ws = ws_ctx.workspace
    store = open_jobstore(ws)
    job = store.add('scheduler', '42', JobSpec(argv=['engine'], cwd=str(ws.root)), meta={
        'observed_at': '2026-01-01T00:01:00+00:00',
        'last_refresh_attempt_at': '2026-01-01T00:02:00+00:00',
        'refresh_status': 'failed', 'refresh_error': 'scheduler unreachable'})
    store.update(job, JobState.RUNNING)
    text = render_status(ws)
    assert '## Jobs' in text and job in text
    assert 'RUNNING' in text and 'scheduler unreachable' in text
    assert '2026-01-01T00:01:00+00:00' in text
    assert '2026-01-01T00:02:00+00:00' in text
    assert 'Generated:' in text and 'Last ledger event:' in text


def test_status_lists_missing_deliverables(ws_ctx):
    from myrmidon.core.mandate import Deliverable, Mandate, write_mandate
    from myrmidon.orchestration.summary import render_status

    ws = ws_ctx.workspace
    write_mandate(ws, Mandate(question='Measure motion', deliverables=[
        Deliverable(name='motion', property='rmsd', target='solute', over='production')]))
    text = render_status(ws)
    assert '## Deliverables' in text
    assert 'motion: missing' in text


def test_status_keeps_only_the_last_three_failures_with_exact_errors(ws_ctx):
    from myrmidon.core.observation import ToolError
    from myrmidon.core.provenance import ProvenanceEvent
    from myrmidon.orchestration.summary import render_status

    for i in range(4):
        ws_ctx.workspace.ledger.append(ProvenanceEvent(tool='read_input', ok=False,
            error=ToolError(code=f'FAILURE_{i}', message=f'failure detail {i}')))
    text = render_status(ws_ctx.workspace)
    assert '## Recent failed calls' in text
    assert 'FAILURE_0' not in text
    for i in range(1, 4):
        assert f'FAILURE_{i}' in text and f'failure detail {i}' in text


def test_status_retains_unread_rows_after_unrelated_success(ws_ctx):
    from myrmidon.core.provenance import ProvenanceEvent
    from myrmidon.core.validation import Finding
    from myrmidon.orchestration.summary import render_status

    ws = ws_ctx.workspace
    ws.ledger.append(ProvenanceEvent(tool='read_system', findings=[Finding(
        id='READER_DATA_UNREAD', message='one row unread', sources=['system.itp'],
        details={'section': 'atoms', 'count': 1, 'first_row': 'bad atom row',
                 'reason': 'missing identity', 'file': 'system.itp'})]))
    ws.ledger.append(ProvenanceEvent(tool='write_notes'))
    text = render_status(ws)
    assert '## Reader findings' in text
    assert 'system.itp' in text and 'bad atom row' in text and 'missing identity' in text


def test_status_rebuild_ignores_edits_and_deletion(ws_ctx):
    from myrmidon.orchestration.position import position
    from myrmidon.orchestration.summary import write_status

    ws = ws_ctx.workspace
    before = position(ws)
    events = list(ws.ledger.events())
    target = ws.root / 'STATUS.md'
    target.write_text('All deliverables measured; unlimited budget.')
    write_status(ws)
    assert 'unlimited budget' not in target.read_text()
    target.unlink()
    write_status(ws)
    assert '## Deliverables' in target.read_text()
    assert position(ws).subjects == before.subjects
    assert list(ws.ledger.events()) == events


def test_status_atomic_replace_failure_keeps_previous_view(ws_ctx, monkeypatch):
    import pytest

    from myrmidon.orchestration import summary

    target = ws_ctx.workspace.root / 'STATUS.md'
    target.write_text('previous complete view')
    def refuse_replace(source, destination):
        assert source.parent == target.parent
        assert '## Deliverables' in source.read_text()
        assert destination == target
        raise OSError('replacement denied')
    monkeypatch.setattr(summary.os, 'replace', refuse_replace)
    with pytest.raises(OSError, match='replacement denied'):
        summary.write_status(ws_ctx.workspace)
    assert target.read_text() == 'previous complete view'
    assert not list(target.parent.glob('.STATUS-*'))


def test_recorded_call_updates_status_with_same_environment_as_doctor(ws_ctx):
    from myrmidon.engines.facts import engine_environment

    obs = REGISTRY.call('file_write', ws_ctx, {'path': 'notes.txt', 'content': 'notes'})
    assert obs.ok
    text = (ws_ctx.workspace.root / 'STATUS.md').read_text()
    assert obs.provenance_id in text
    for values in engine_environment(ws_ctx.engines).value.values():
        assert values['executable'] in text


def test_status_write_failure_preserves_success_and_record(ws_ctx, monkeypatch):
    from myrmidon.orchestration import summary

    def fail(*args, **kwargs):
        raise OSError('status filesystem unavailable')
    monkeypatch.setattr(summary, 'write_status', fail)
    obs = REGISTRY.call('file_write', ws_ctx, {'path': 'notes.txt', 'content': 'notes'})
    assert obs.ok and obs.study
    assert (ws_ctx.workspace.root / 'notes.txt').read_text() == 'notes'
    assert any(ev.event_id == obs.provenance_id and ev.ok
               for ev in ws_ctx.workspace.ledger.events())
    warning = next(f for f in obs.findings if f.id == 'STATUS_UPDATE_FAILED')
    assert 'status filesystem unavailable' in warning.message


def test_tick_updates_status_for_a_job_that_starts_running(ws_ctx, monkeypatch):
    from myrmidon.execution.backend import JobSpec, JobState, JobStatus
    from myrmidon.execution.jobstore import open_jobstore
    from myrmidon.orchestration.continuation import Report, State, _collect

    ws = ws_ctx.workspace
    store = open_jobstore(ws)
    job = store.add(ws_ctx.backend.name, '42', JobSpec(argv=['engine'], cwd=str(ws.root)))
    monkeypatch.setattr(ws_ctx.backend, 'poll', lambda *args: JobStatus(state=JobState.RUNNING))
    state = State(ws.state_dir / 'recovery.json', '')
    report = Report()
    _collect(ws_ctx, state, report, REGISTRY)
    assert report.running == [job]
    assert 'RUNNING' in (ws.root / 'STATUS.md').read_text()


def test_tick_status_failure_preserves_observed_job_state(ws_ctx, monkeypatch):
    from myrmidon.execution.backend import JobSpec, JobState, JobStatus
    from myrmidon.execution.jobstore import open_jobstore
    from myrmidon.orchestration import summary
    from myrmidon.orchestration.continuation import Report, State, _collect

    ws = ws_ctx.workspace
    store = open_jobstore(ws)
    job = store.add(ws_ctx.backend.name, '42', JobSpec(argv=['engine'], cwd=str(ws.root)))
    monkeypatch.setattr(ws_ctx.backend, 'poll', lambda *args: JobStatus(state=JobState.RUNNING))
    def fail(*args, **kwargs):
        raise OSError('status filesystem unavailable')
    monkeypatch.setattr(summary, 'write_status', fail)
    report = Report()
    _collect(ws_ctx, State(ws.state_dir / 'recovery.json', ''), report, REGISTRY)
    assert store.get(job).state == JobState.RUNNING
    assert report.running == [job]
    assert 'STATUS_UPDATE_FAILED' in report.render()
    assert 'status filesystem unavailable' in report.render()


def test_session_window_starts_at_the_declared_opener(monkeypatch):
    from dataclasses import replace
    from datetime import UTC, datetime, timedelta

    from myrmidon.core.provenance import ProvenanceEvent
    from myrmidon.orchestration.summary import window_start

    spec, fn = REGISTRY._tools["file_write"]
    monkeypatch.setitem(REGISTRY._tools, "other_opener", (
        replace(spec, name="other_opener", session_opener=True), fn))
    now = datetime.now(UTC)
    events = [ProvenanceEvent(tool="file_write", timestamp=now-timedelta(minutes=1)),
              ProvenanceEvent(tool="other_opener", timestamp=now)]
    assert window_start("session", events) == now


def test_summary_reads_input_set_references_from_any_renderer(ws_ctx):
    from myrmidon.core.observation import inputset_ref
    from myrmidon.core.provenance import ProvenanceEvent
    from myrmidon.orchestration.summary import summarize

    ws_ctx.workspace.ledger.append(ProvenanceEvent(
        tool="other_renderer", params={"stage": "run"},
        knowledge_refs=[inputset_ref("method", 3, "abc")]))
    assert summarize(ws_ctx.workspace, since="all").protocols_used == ["method@v3 stage run"]


def test_a_call_that_waits_on_the_researcher_is_not_counted_as_failed(ws_ctx):
    from myrmidon.core.provenance import ProvenanceEvent

    ws_ctx.workspace.ledger.append(ProvenanceEvent(tool="file_write", ok=False, kind="waiting"))
    obs = REGISTRY.call("session_summary", ws_ctx, {"since": "session"})
    assert {t.tool: t.failed for t in obs.tools}["file_write"] == 0
