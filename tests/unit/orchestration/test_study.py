"""session_summary / `myrmidon summary`: the harness made visible."""

import pytest
from tests.conftest import script_writer

from myrmidon.core.tool import REGISTRY
from myrmidon.execution.simulated import SimulatedBackend
from myrmidon.orchestration.study import render, statusline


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
    assert obs.n_artifacts == 2  # notes/a.txt + r.txt
    assert obs.artifacts_by_role == {"file": 1, "output": 1}
    assert obs.scripts and obs.scripts[0].endswith("ok.py")

    text = render(obs)
    assert "script_run" in text and "core-h" in text
    line = statusline(ws)
    assert line.startswith("myrmidon test-study") and "last: script_run" in line


def test_status_write_failure_preserves_success_and_record(ws_ctx, monkeypatch):
    from myrmidon.orchestration import study

    def fail(*args, **kwargs):
        raise OSError('status filesystem unavailable')
    monkeypatch.setattr(study, 'write_status', fail)
    obs = REGISTRY.call('file_write', ws_ctx, {'path': 'notes.txt', 'content': 'notes'})
    assert obs.ok and obs.study
    assert (ws_ctx.workspace.root / 'notes.txt').read_text() == 'notes'
    assert any(ev.event_id == obs.provenance_id and ev.ok
               for ev in ws_ctx.workspace.ledger.events())
    warning = next(f for f in obs.findings if f.id == 'STATUS_UPDATE_FAILED')
    assert 'status filesystem unavailable' in warning.message


# (the job's state when the tick polls it, whether it is still running): a running job and one
# the tick collects each update the study's views, a failure to write them said
@pytest.mark.parametrize('polled,running', [('RUNNING', True), ('COMPLETED', False)])
def test_a_tick_updates_the_studys_views_for_every_job_it_polls(ws_ctx, monkeypatch, polled,
                                                                running):
    from myrmidon.execution.backend import JobSpec, JobState, JobStatus
    from myrmidon.execution.jobstore import open_jobstore
    from myrmidon.orchestration import study
    from myrmidon.orchestration.continuation import Report, State, _collect

    ws = ws_ctx.workspace
    store = open_jobstore(ws)
    job = store.add(ws_ctx.backend.name, '42', JobSpec(argv=['engine'], cwd=str(ws.root)))
    monkeypatch.setattr(ws_ctx.backend, 'poll',
                        lambda *args: JobStatus(state=JobState[polled]))
    def fail(*args, **kwargs):
        raise OSError('status filesystem unavailable')
    monkeypatch.setattr(study, 'write_status', fail)
    report = Report()
    _collect(ws_ctx, State(ws.state_dir / 'recovery.json', ''), report, REGISTRY)
    assert (store.get(job).state, report.running == [job], bool(report.collected),
            'STATUS_UPDATE_FAILED' in report.render()) == (
        JobState[polled], running, not running, True)


def test_a_study_opened_again_observes_an_ended_job_without_collecting_or_booking(
        ws_ctx, monkeypatch):
    """Opening a study sees a job end and leaves it to be collected; it books nothing and
    its mandate's approval stands."""
    from myrmidon.core.mandate import Mandate, approvals, record_approval, write_mandate
    from myrmidon.core.observation import JobState
    from myrmidon.core.provenance import ProvenanceEvent
    from myrmidon.execution.backend import JobSpec, JobStatus
    from myrmidon.execution.jobstore import open_jobstore
    from myrmidon.orchestration.study import StudyOpenRequest, open_study

    ws = ws_ctx.workspace
    mandate = write_mandate(ws, Mandate(question="Measure motion", status="ready"))
    record_approval(ws, mandate, approver="researcher", via="terminal")
    signed = approvals(ws)
    submission = ProvenanceEvent(tool="script_run", mandate=mandate.digest)
    ws.ledger.append(submission)
    store = open_jobstore(ws)
    job = store.add(ws_ctx.backend.name, "42", JobSpec(argv=["engine"], cwd=ws.root),
                    meta={"kind": "script", "event_id": submission.event_id,
                          "mandate": mandate.digest})
    store.update(job, JobState.RUNNING)

    def never(*args, **kwargs):
        raise AssertionError("opening a study submits nothing")

    monkeypatch.setattr(ws_ctx.backend, "submit", never)
    recorded = []
    # each opening meets the job as the scheduler then has it: an opening is recorded when it
    # follows another event or saw the job change state, never as a repeat of the one before
    for polled in (JobState.RUNNING, JobState.RUNNING, JobState.COMPLETED, JobState.COMPLETED):
        monkeypatch.setattr(ws_ctx.backend, "poll",
                            lambda *a, polled=polled, **k: JobStatus(state=polled, exit_code=0))
        ws_ctx.workspace = None
        opened = open_study(ws_ctx, StudyOpenRequest(path=str(ws.root)))
        recorded.append((opened.ok, opened.record))
    seen = store.get(job)
    assert (recorded, seen.state, seen.meta["refresh_status"],
            bool(seen.meta.get("collected"))) == (
        [(True, True), (True, False), (True, True), (True, False)], JobState.COMPLETED,
        "observed", False)
    assert ([ev.tool for ev in ws.ledger.events()],
            [ev for ev in ws.ledger.events()
             if f"collects:{submission.event_id}" in ev.knowledge_refs],
            approvals(ws), len(store.list())) == (
        ["study_create", "mandate_approve", "script_run", "study_open", "study_open"], [],
        signed, 1)


def test_doctor_states_the_warning_an_available_engine_carries(ctx):
    from myrmidon.core.observation import model_view
    from myrmidon.orchestration.study import DoctorRequest, check_doctor

    ctx.engines["gromacs"] = ctx.engines["gromacs"].model_copy(
        update={"available": True, "hint": "built without an MPI library"})

    shown = model_view(check_doctor(ctx, DoctorRequest()))["data"]

    assert "gromacs" in shown["engines"] and "gromacs" not in shown.get("missing", {})
    assert shown["engine_environment"]["gromacs"]["hint"] == "built without an MPI library"
