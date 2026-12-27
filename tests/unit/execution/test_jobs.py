"""Which backend holds a job, what an ended job was billed, and what a study's jobs hold
against its ceiling."""

import json
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from myrmidon.config import ComputeDefaults
from myrmidon.core.observation import JobState
from myrmidon.errors import WorkspaceError
from myrmidon.execution.accounting import spec_core_h
from myrmidon.execution.backend import JobSpec, Resources
from myrmidon.execution.jobs import Spend, billed_core_h, booked_on, spent_under_mandates
from myrmidon.execution.jobstore import open_jobstore
from myrmidon.execution.local import LocalBackend
from myrmidon.execution.simulated import Completed, Failed, SimulatedBackend, TimedOut


def test_a_simulated_job_is_held_by_a_simulated_backend_in_any_session():
    assert isinstance(booked_on(LocalBackend(), NS(backend="simulated")), SimulatedBackend)


# What a study's jobs hold against its ceiling: a job booked for 5 minutes on 128 cores
# (10.667 core-h at a rate of 1), on the simulated backend, under one mandate
DIGEST = "d" * 64
#: what a Slurm poll returns for a job neither squeue nor sacct knows
MISSING = {"state": JobState.UNKNOWN, "unavailable_reason": "missing_allocation",
           "detail": "job unknown to both squeue and sacct (accounting lag?)"}
COMPUTE = ComputeDefaults()


def _booked(tmp_path, outcome, polls: int, resources=None):
    """The job, its store and its backend after ``polls`` polls recorded in the store."""
    backend = SimulatedBackend(lambda spec: outcome, writers=[lambda spec, outcome: 0])
    spec = JobSpec(argv=["engine", "run"], cwd=tmp_path / "run",
                   resources=resources or Resources(ntasks=128, walltime_min=5))
    handle = backend.submit(spec)
    (tmp_path / ".myrmidon").mkdir(exist_ok=True)
    store = open_jobstore(NS(state_dir=tmp_path / ".myrmidon"))
    job = store.add(backend.name, handle, spec,
                    meta={"mandate": DIGEST, "core_h_estimate": spec_core_h(spec, COMPUTE)})
    for _ in range(polls):
        status = backend.poll(handle, spec)
        store.update(job, status.state, status.exit_code)
    return job, store, backend


def test_a_job_booked_for_5_minutes_that_ran_18_s_holds_what_it_was_billed(tmp_path):
    _, _, backend = _booked(tmp_path, Completed(elapsed_s=18), polls=2)
    spent = spent_under_mandates(NS(root=tmp_path), {DIGEST}, backend, COMPUTE)
    assert spent == Spend(used=0.64, in_flight=0.0)


def test_a_job_in_flight_holds_its_booking(tmp_path):
    _, _, backend = _booked(tmp_path, Completed(elapsed_s=18), polls=1)
    spent = spent_under_mandates(NS(root=tmp_path), {DIGEST}, backend, COMPUTE)
    assert spent == Spend(used=0.0, in_flight=10.667)


def test_an_ended_job_whose_billing_is_not_known_holds_its_booking(tmp_path):
    job, store, backend = _booked(tmp_path, Completed(elapsed_s=0), polls=0)
    store.update(job, JobState.COMPLETED, 0)
    spent = spent_under_mandates(NS(root=tmp_path), {DIGEST}, backend, COMPUTE)
    assert spent == Spend(used=10.667)
    assert "core_h_billed" not in store.get(job).meta

    record = store.get(job)
    backend.poll(record.handle, record.spec)
    backend.poll(record.handle, record.spec)
    assert spent_under_mandates(NS(root=tmp_path), {DIGEST}, backend, COMPUTE) == Spend()
    reopened = open_jobstore(NS(state_dir=store.path.parent))
    assert reopened.get(job).meta["core_h_billed"] == 0.0


@pytest.mark.parametrize("accounted,exit_pair", [
    ("FAILED", "1:0"),
    ("CANCELLED", "0:15"),
])
def test_partial_accounting_preserves_a_conflicting_terminal_exit(
    ws_ctx, monkeypatch, accounted, exit_pair,
):
    from subprocess import CompletedProcess

    from myrmidon.core.observation import Observation
    from myrmidon.execution import collect, slurm
    from myrmidon.execution.jobs import JobStatusRequest, job_status_of, refresh

    ws = ws_ctx.workspace
    ws_ctx.backend = slurm.SlurmBackend()
    monkeypatch.setitem(collect._COLLECTORS, "test", lambda *_: Observation(
        ok=False, summary="Job cancelled."))
    store = open_jobstore(ws)
    spec = JobSpec(argv=["engine"], cwd=ws.root)
    meta = {"kind": "test", "mandate": DIGEST, "core_h_estimate": 1.0}
    job, _ = store.reserve("slurm", spec, "stage:test", meta, "key", 1.0, {DIGEST})
    store.attach(job, "42")
    elapsed = ""

    def scheduler(argv, **kwargs):
        if argv[0] == "squeue":
            return CompletedProcess(argv, 0, stdout=f"42|{job}|CANCELLED|0:00|1:00:00|1")
        assert argv[0] == "sacct"
        return CompletedProcess(argv, 0, stdout=f"42|42|{job}|{accounted}|{exit_pair}|{elapsed}|1")

    monkeypatch.setattr(slurm.subprocess, "run", scheduler)
    terminal, state, _, _ = refresh(ws_ctx, job)
    assert state is JobState.CANCELLED and terminal.exit_code is None
    for _ in range(2):
        assert spent_under_mandates(ws, {DIGEST}, ws_ctx.backend, COMPUTE) == Spend(used=1.0)
        partial = open_jobstore(ws).get(job)
        assert partial.state is JobState.CANCELLED and partial.finished_at == terminal.finished_at
        assert "core_h_billed" not in partial.meta
        assert partial.revision == terminal.revision + 1
    if accounted == "FAILED":
        assert partial.exit_code is None
        conflict, = partial.meta["terminal_conflicts"]
        assert (conflict["state"], conflict["exit_code"], conflict["scheduler_exit_source"]) == (
            "FAILED", 1, "sacct.ExitCode")
        assert conflict["accounting"]["source"] == "sacct"
    else:
        assert not partial.meta.get("terminal_conflicts")
        assert (partial.exit_code, partial.meta["exit_signal"]) == (0, 15)
        observed = job_status_of(ws_ctx, JobStatusRequest(job_id=job))
        assert (observed.state, observed.exit_code, observed.scheduler["scheduler_exit_code"],
                observed.scheduler["exit_signal"], observed.scheduler["scheduler_exit_source"]) == (
            "CANCELLED", 0, 0, 15, "sacct.ExitCode")
    elapsed = "36"
    assert spent_under_mandates(ws, {DIGEST}, ws_ctx.backend, COMPUTE) == Spend(used=0.01)
    settled = open_jobstore(ws).get(job)
    assert settled.state is JobState.CANCELLED and settled.exit_code == partial.exit_code
    if accounted == "FAILED":
        assert conflict in settled.meta["terminal_conflicts"]
    else:
        assert settled.meta["exit_signal"] == 15 and not settled.meta.get("terminal_conflicts")


@pytest.mark.parametrize("resources,seconds,charge", [
    (Resources(ntasks=128, walltime_min=5), 18, 0.64),
    (Resources(ntasks=1, walltime_min=1), 16, 0.005),
])
def test_a_jobs_billing_is_recorded_on_it_once_known(tmp_path, resources, seconds, charge):
    from myrmidon.core.tool import Refused

    job, store, backend = _booked(tmp_path, Completed(elapsed_s=seconds), polls=2,
                                  resources=resources)
    record = store.get(job)
    billed_core_h(store, record, backend, COMPUTE)
    reopened = open_jobstore(NS(state_dir=store.path.parent))
    assert billed_core_h(reopened, reopened.get(job), None, COMPUTE) == charge
    booking = record.meta["core_h_estimate"]
    with pytest.raises(Refused) as refused:
        reopened.reserve(backend.name, record.spec, "retry", {"core_h_estimate": booking},
                         "retry", charge + booking - 0.0001, {DIGEST})
    assert [finding.id for finding in refused.value.findings] == ["MANDATE_CEILING"]
    _, owner = reopened.reserve(backend.name, record.spec, "retry",
                                {"core_h_estimate": booking}, "retry", charge + booking, {DIGEST})
    assert owner


@pytest.mark.parametrize("detail,signal", [("backend observation", 9), (None, None)])
def test_refresh_records_each_success_and_clears_previous_error(ws_ctx, monkeypatch,
                                                               detail, signal):
    from datetime import datetime

    from myrmidon.execution.backend import JobStatus
    from myrmidon.execution.jobs import refresh

    store = open_jobstore(ws_ctx.workspace)
    job = store.add(ws_ctx.backend.name, '42',
                    JobSpec(argv=['engine'], cwd=ws_ctx.workspace.root), meta={
                        'refresh_status': 'failed', 'refresh_error': 'scheduler unavailable',
                        'backend_detail': 'older observation', 'exit_signal': 15})
    monkeypatch.setattr(ws_ctx.backend, 'poll', lambda *args: JobStatus(
        state=JobState.QUEUED, detail=detail, exit_signal=signal))
    _, state, _, changed = refresh(ws_ctx, job)
    meta = store.get(job).meta
    assert state == JobState.QUEUED and not changed
    assert meta['refresh_status'] == 'observed'
    assert meta['refresh_error'] is None
    assert (meta['backend_detail'], meta['exit_signal']) == (detail, signal)
    assert datetime.fromisoformat(meta['observed_at']).utcoffset().total_seconds() == 0
    assert meta['last_refresh_attempt_at'] <= meta['observed_at']


def test_refresh_timeout_keeps_last_observation_and_records_failed_attempt(ws_ctx, monkeypatch):
    import subprocess

    from myrmidon.execution.jobs import refresh

    store = open_jobstore(ws_ctx.workspace)
    observed = '2026-01-01T00:00:00+00:00'
    job = store.add(ws_ctx.backend.name, '42',
                    JobSpec(argv=['engine'], cwd=ws_ctx.workspace.root),
                    meta={'observed_at': observed, 'backend_detail': 'last observation',
                          'exit_signal': None})
    store.update(job, JobState.RUNNING)
    def timeout(*args):
        raise subprocess.TimeoutExpired(['scheduler'], 2)
    monkeypatch.setattr(ws_ctx.backend, 'poll', timeout)
    record, state, _, changed = refresh(ws_ctx, job)
    assert state == JobState.RUNNING and not changed
    assert record.meta['refresh_status'] == 'failed'
    meta = store.get(job).meta
    assert meta['observed_at'] == observed
    assert (meta['backend_detail'], meta['exit_signal']) == ('last observation', None)
    assert meta['last_refresh_attempt_at'] > observed
    assert 'scheduler' in meta['refresh_error']
    assert 'timed out' in meta['refresh_error']


def test_explicit_unknown_is_an_observation_not_a_transport_failure(ws_ctx, monkeypatch):
    from myrmidon.execution.backend import JobStatus
    from myrmidon.execution.jobs import refresh
    from myrmidon.execution.jobstore import UNKNOWN_POLL_LIMIT

    store = open_jobstore(ws_ctx.workspace)
    job = store.add(ws_ctx.backend.name, '42',
                    JobSpec(argv=['engine'], cwd=ws_ctx.workspace.root))
    # An unanswered accounting query is a failed refresh and counts no unknown poll.
    outage = JobStatus(state=JobState.UNKNOWN, unavailable_reason="accounting_unavailable")
    monkeypatch.setattr(ws_ctx.backend, 'poll', lambda *args: outage)
    for _ in range(UNKNOWN_POLL_LIMIT):
        assert refresh(ws_ctx, job)[1] == JobState.QUEUED
    assert store.get(job).meta['refresh_status'] == 'failed'
    assert 'unknown_polls' not in store.get(job).meta
    monkeypatch.setattr(ws_ctx.backend, 'poll', lambda *args: JobStatus(**MISSING))
    _, state, _, changed = refresh(ws_ctx, job)
    assert state == JobState.UNKNOWN and changed
    assert store.get(job).meta['refresh_status'] == 'observed'
    assert store.get(job).meta['observed_at']
    # A job the scheduler keeps not knowing is ended as unknown, with the facts.
    states = [refresh(ws_ctx, job)[1] for _ in range(UNKNOWN_POLL_LIMIT - 1)]
    assert states == [JobState.UNKNOWN] * (UNKNOWN_POLL_LIMIT - 2) + [JobState.FAILED]
    assert store.get(job).meta['ended_unknown'] == {
        'unknown_polls': UNKNOWN_POLL_LIMIT, 'cancel_accepted': False,
        'last_known_state': 'QUEUED', 'backend_detail': MISSING["detail"]}


def test_terminal_refresh_does_not_invent_an_observation_time(ws_ctx, monkeypatch):
    from myrmidon.execution.jobs import refresh

    store = open_jobstore(ws_ctx.workspace)
    job = store.add(ws_ctx.backend.name, '42',
                    JobSpec(argv=['engine'], cwd=ws_ctx.workspace.root))
    store.update(job, JobState.COMPLETED, 0)
    def unexpected(*args):
        raise AssertionError('terminal jobs must not be polled')
    monkeypatch.setattr(ws_ctx.backend, 'poll', unexpected)
    assert refresh(ws_ctx, job)[1:] == (JobState.COMPLETED, 0, False)
    assert 'observed_at' not in store.get(job).meta


def test_resume_shares_one_refresh_budget_and_marks_unvisited_jobs(ws_ctx, monkeypatch):
    from myrmidon.execution import collect, jobs
    from myrmidon.execution.backend import JobStatus

    store = open_jobstore(ws_ctx.workspace)
    job_ids = [store.add(ws_ctx.backend.name, str(i),
                     JobSpec(argv=['engine'], cwd=ws_ctx.workspace.root),
                     meta={'kind': 'test_job'}) for i in range(2)]
    clock = iter([100.0, 100.0, 121.0])
    monkeypatch.setattr(collect, "time", NS(monotonic=lambda: next(clock)))
    monkeypatch.setattr(jobs, "time", NS(monotonic=lambda: 100.0))
    timeouts = []
    def poll(handle, spec, *, timeout):
        timeouts.append(timeout)
        return JobStatus(state=JobState.RUNNING)
    monkeypatch.setattr(ws_ctx.backend, 'poll', poll)
    lines = collect.pending_lines(ws_ctx)
    assert timeouts == [20.0]
    assert store.get(job_ids[0]).meta['refresh_status'] == 'observed'
    assert store.get(job_ids[1]).meta['refresh_status'] == 'not_refreshed'
    assert 'last_refresh_attempt_at' not in store.get(job_ids[1]).meta
    assert any(job_ids[1] in line and 'budget' in line for line in lines)


@pytest.fixture
def cancellation_job(ws_ctx, monkeypatch):
    from myrmidon.core.observation import Observation
    from myrmidon.execution import collect

    kind = "cancellation-test"

    def read(ctx, record, state, exit_code):
        return Observation(ok=state is JobState.COMPLETED, summary=state.value)

    monkeypatch.setitem(collect._COLLECTORS, kind, read)
    store = open_jobstore(ws_ctx.workspace)
    spec = JobSpec(argv=["engine"], cwd=ws_ctx.workspace.root)
    meta = {"kind": kind, "core_h_estimate": 1.0, "mandate": DIGEST}
    job, reserved = store.reserve("simulated", spec, "stage:test", meta, "stage", 2, {DIGEST})
    assert reserved
    return store, store.get(job).spec, job, meta


@pytest.mark.parametrize(
    "reply,outcome,delay,status,ended,sends",
    [
        ("accepted", Completed(), 2, "pending", JobState.CANCELLED, 1),
        ("refused", Completed(), None, "refused", JobState.COMPLETED, 1),
        ("timeout", Completed(), None, "unknown", JobState.COMPLETED, 1),
        ("legacy", Completed(), None, "unknown", JobState.COMPLETED, 1),
        ("finished", Completed(), None, None, JobState.COMPLETED, 1),
        ("accepted", TimedOut(), None, "pending", JobState.TIMEOUT, 1),
        ("already-finished", Completed(), None, None, JobState.COMPLETED, 0),
        ("failed-refresh", Completed(), None, "unknown", JobState.COMPLETED, 0),
        ("stale-refresh", Completed(), None, "unknown", JobState.COMPLETED, 0),
    ],
    ids=["delayed", "denied", "lost-reply", "legacy", "completion-race", "walltime",
         "already-ended", "failed-refresh", "stale-refresh"],
)
def test_a_cancel_request_leaves_the_job_live_until_the_scheduler_confirms_it(
    ws_ctx, monkeypatch, cancellation_job, reply, outcome, delay, status, ended, sends,
):
    from subprocess import TimeoutExpired

    from myrmidon.execution.jobs import (
        JobRequest,
        JobStatusRequest,
        cancel_job,
        job_status_of,
        refresh,
    )

    store, spec, job, meta = cancellation_job
    backend = SimulatedBackend(
        lambda spec: outcome, writers=[lambda *_: 0], cancel_delay_polls=delay,
        refuse_cancel=reply == "refused",
    )
    ws_ctx.backend = backend
    handle = backend.submit(spec)
    store.attach(job, handle)
    backend_cancel = backend.cancel
    calls = []

    def cancel(handle, spec):
        calls.append(handle)
        if reply == "timeout":
            raise TimeoutExpired(["cancel"], 1)
        if reply == "legacy":
            return None
        if reply == "finished":
            backend.poll(handle, spec)
        return backend_cancel(handle, spec)

    monkeypatch.setattr(backend, "cancel", cancel)
    if reply in {"legacy", "timeout"}:
        poll = backend.poll
        samples = iter([
            poll(handle, spec),
            NS(state=JobState.RUNNING, exit_code=None, detail=None, exit_signal=None),
        ])
        monkeypatch.setattr(backend, "poll", lambda *args, **kw: next(samples, None)
                            or poll(*args, **kw))
    if reply == "already-finished":
        backend.poll(handle, spec)

    with monkeypatch.context() as revalidation:
        if reply in {"failed-refresh", "stale-refresh"}:
            from myrmidon.execution.backend import JobStatus

            assert refresh(ws_ctx, job)[1] is JobState.RUNNING

            def concurrent_poll(*args, **kwargs):
                open_jobstore(ws_ctx.workspace).set_meta(job, progress_origin={"offset": 1})
                if reply == "failed-refresh":
                    raise OSError("scheduler unavailable")
                return JobStatus(state=JobState.RUNNING)

            revalidation.setattr(backend, "poll", concurrent_poll)
        request = cancel_job(ws_ctx, JobRequest(job_id=job))
    assert request.cancellation_status == status
    assert request.ok == (status not in {"refused", "unknown"})
    if not request.ok:
        assert request.error.code == f"JOB_CANCEL_{status.upper()}"
        assert request.error.hint
    assert calls == [handle] * sends
    saved = store.cancellation(job)
    if sends:
        assert saved.actor == ws_ctx.person
        assert saved.observation_ref
        assert saved.result.disposition == {"timeout": "unknown", "legacy": "unknown",
                                            "finished": "unknown"}.get(reply, reply)
    else:
        assert saved is None

    if status:
        assert request.state == JobState.RUNNING
        assert store.reserve("simulated", spec, "stage:test", meta, "stage", 2, {DIGEST}) == (
            job, False)
        assert not store.get(job).meta.get("collected")

    if delay:
        # A new session reads the outstanding request and polls the same attempt.
        ws_ctx.backend = SimulatedBackend(writers=[lambda *_: 0])
        repeated = cancel_job(ws_ctx, JobRequest(job_id=job))
        assert repeated.cancellation_status == "pending"
        assert not repeated.cancellation_dispatched
        live = job_status_of(ws_ctx, JobStatusRequest(job_id=job))
        assert (live.state, live.cancellation_status) == (JobState.RUNNING, "pending")

    final = job_status_of(ws_ctx, JobStatusRequest(job_id=job))
    assert final.state == store.get(job).state == ended
    assert final.cancellation_status == ("confirmed" if ended is JobState.CANCELLED else None)
    job_status_of(ws_ctx, JobStatusRequest(job_id=job))
    collections = [e for e in ws_ctx.workspace.ledger.events()
                   if e.kind == "call" and e.tool == "job_status"]
    assert len(collections) == 1
    assert calls == [handle] * sends


def test_concurrent_cancellation_callers_share_the_claim(ws_ctx, monkeypatch, cancellation_job):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    from myrmidon.execution.jobs import JobRequest, cancel_job

    store, spec, job, _ = cancellation_job
    backend = SimulatedBackend(writers=[lambda *_: 0], cancel_delay_polls=2)
    ws_ctx.backend = backend
    store.attach(job, backend.submit(spec))
    sent, release = Event(), Event()
    backend_cancel = backend.cancel
    calls = []

    def cancel(handle, spec):
        calls.append(handle)
        result = backend_cancel(handle, spec)
        sent.set()
        assert release.wait(5)
        return result

    monkeypatch.setattr(backend, "cancel", cancel)
    request = JobRequest(job_id=job)
    with ThreadPoolExecutor(max_workers=1) as pool:
        first = pool.submit(cancel_job, ws_ctx, request)
        try:
            assert sent.wait(5)
            second = cancel_job(ws_ctx, request)
            assert second.cancellation_status == "unknown"
            assert not second.cancellation_dispatched
            assert store.cancellation(job).result is None
        finally:
            release.set()
        assert first.result().cancellation_status == "pending"
    assert len(calls) == 1


def test_interrupted_cancellation_can_be_retried_after_a_live_poll(
    ws_ctx, monkeypatch, cancellation_job,
):
    from datetime import timedelta

    from myrmidon.core.workspace import Workspace
    from myrmidon.execution import jobstore
    from myrmidon.execution.jobs import JobRequest, cancel_job, refresh

    store, spec, job, _ = cancellation_job
    backend = SimulatedBackend(cancel_delay_polls=5)
    ws_ctx.backend = backend
    handle = backend.submit(spec)
    store.attach(job, handle)
    calls = []

    class Interrupted(BaseException):
        pass

    send = backend.cancel

    def cancel(handle, spec):
        calls.append(handle)
        result = send(handle, spec)
        if len(calls) == 1:
            raise Interrupted
        return result

    monkeypatch.setattr(backend, "cancel", cancel)
    request = JobRequest(job_id=job)
    with pytest.raises(Interrupted):
        cancel_job(ws_ctx, request)

    ws_ctx.workspace = Workspace.open(ws_ctx.workspace.root)
    reopened = open_jobstore(ws_ctx.workspace)
    abandoned = reopened.cancellation(job)
    assert abandoned.result is None
    assert refresh(ws_ctx, job)[1] is JobState.RUNNING
    assert calls == [handle]
    retried = cancel_job(ws_ctx, request)
    assert retried.cancellation_dispatched and retried.cancellation_status == "pending"
    assert reopened.cancellation(job).request_key != abandoned.request_key
    assert not cancel_job(ws_ctx, request).cancellation_dispatched
    assert calls == [handle, handle]
    # An accepted stop still unconfirmed after its wait can be sent again by hand.
    monkeypatch.setattr(jobstore, "CANCEL_RESEND_AFTER", timedelta(0))
    assert cancel_job(ws_ctx, request).cancellation_dispatched
    assert calls == [handle, handle, handle]


@pytest.mark.parametrize("reply,origin", [
    ("accepted", ("watch", "cancel_no_step_share", "event")),
    ("refused", ("researcher", None, None)),
])
def test_only_an_accepted_watch_stop_sent_again_by_hand_stays_the_watchs(
    ws_ctx, monkeypatch, cancellation_job, reply, origin,
):
    from datetime import timedelta

    from myrmidon.execution import jobs, jobstore
    from myrmidon.execution.jobs import JobRequest, cancel_job, refresh

    store, spec, job, _ = cancellation_job
    ws_ctx.backend = SimulatedBackend(cancel_delay_polls=5, run_for_s=3600,
                                      refuse_cancel=reply == "refused")
    store.attach(job, ws_ctx.backend.submit(spec))
    assert refresh(ws_ctx, job)[1] is JobState.RUNNING
    assert jobs.request_cancel(ws_ctx, job, request_key="watch-stop", actor="watch",
                               reason="no steps observed", observation_ref="event",
                               approved_term="cancel_no_step_share",
                               recheck_approval=lambda: True).cancellation_dispatched
    first = store.cancellation(job)
    assert first.result.disposition == reply
    monkeypatch.setattr(jobstore, "CANCEL_RESEND_AFTER", timedelta(0))
    assert refresh(ws_ctx, job)[1] is JobState.RUNNING
    assert cancel_job(ws_ctx, JobRequest(job_id=job)).cancellation_dispatched
    resent = store.cancellation(job)
    assert resent.request_key != first.request_key
    assert (resent.actor, resent.approved_term) == origin[:2]
    assert (resent.observation_ref == "event") is (origin[2] == "event")


@pytest.mark.parametrize("purged", [False, True], ids=["confirmed", "record-purged"])
def test_pending_cancellation_blocks_a_different_stage_booking(supplied_study, monkeypatch,
                                                               purged):
    from myrmidon.execution.backend import JobStatus
    from myrmidon.execution.jobs import (
        JobRequest,
        StageRunRequest,
        cancel_job,
        refresh,
        submit_stage,
    )

    ctx = supplied_study
    ctx.person = None
    ctx.backend = SimulatedBackend(cancel_delay_polls=2)
    submit = ctx.backend.submit
    bookings = []

    def book(spec):
        bookings.append(spec.attempt_id)
        return submit(spec)

    monkeypatch.setattr(ctx.backend, "submit", book)
    first = submit_stage(ctx, StageRunRequest(stage="supplied", cores=2, walltime_min=1))
    assert first.ok, first.summary
    stop = cancel_job(ctx, JobRequest(job_id=first.job_id))
    assert stop.cancellation_status == "pending"
    changed = StageRunRequest(stage="supplied", cores=2, walltime_min=2)
    replacement = submit_stage(ctx, changed)
    assert not replacement.ok and replacement.error.code == "STAGE_JOB_IN_FLIGHT"
    assert bookings == [first.job_id]
    assert [job.job_id for job in open_jobstore(ctx.workspace).list()] == bookings

    if purged:  # the scheduler has purged the record of the job a stop was accepted for
        monkeypatch.setattr(ctx.backend, "poll", lambda *a, **k: JobStatus(**MISSING))
        # accounting can lag an accepted stop, so a few unknown polls end the attempt
        assert [refresh(ctx, first.job_id)[1] for _ in range(3)] == [
            JobState.UNKNOWN, JobState.UNKNOWN, JobState.FAILED]
        assert open_jobstore(ctx.workspace).get(first.job_id).meta["ended_unknown"][
            "cancel_accepted"]
    else:
        assert [refresh(ctx, first.job_id)[1] for _ in range(3)] == [
            JobState.RUNNING, JobState.RUNNING, JobState.CANCELLED]
    replacement = submit_stage(ctx, changed)
    assert replacement.ok, replacement.summary
    assert bookings == [first.job_id, replacement.job_id]


def test_a_stale_poll_cannot_reopen_a_terminal_job(ws_ctx, monkeypatch, cancellation_job):
    from myrmidon.execution.backend import JobStatus
    from myrmidon.execution.jobs import refresh

    store, spec, job, _ = cancellation_job
    ws_ctx.backend = SimulatedBackend()
    store.attach(job, ws_ctx.backend.submit(spec))

    def poll(*args):
        store.update(job, JobState.COMPLETED, 0)
        return JobStatus(state=JobState.RUNNING)

    monkeypatch.setattr(ws_ctx.backend, "poll", poll)
    record, state, exit_code, changed = refresh(ws_ctx, job)
    assert record.finished_at
    assert (state, exit_code, changed) == (JobState.COMPLETED, 0, False)
    assert store.get(job).state is JobState.COMPLETED


@pytest.mark.parametrize("changed", ["run_input", "provenance", "execution"])
def test_run_preparation_requires_the_collected_attempts_evidence(ws_ctx, nvt_ran_once, changed):
    from myrmidon.core.access import SessionPolicy
    from myrmidon.core.stage_run import StageRun, StageRunError
    from myrmidon.execution import receipt
    from myrmidon.execution.jobs import existing_jobstore, run_preparation

    ws, policy = ws_ctx.workspace, SessionPolicy.of(ws_ctx)
    run = StageRun.of(ws, "nvt")
    job, = existing_jobstore(ws).list()
    launched = ws.root / run.file("run_input").path
    execution = Path(job.spec.receipt) / receipt.EXECUTION
    files = {"run_input": launched, "provenance": Path(str(launched) + ".myrmidon.json"),
             "execution": execution}
    assert run_preparation(ws, policy, run) is not None
    files[changed].write_text(json.dumps({**json.loads(execution.read_text()), "started": ""}))
    with pytest.raises(StageRunError):
        run_preparation(ws, policy, run)


def test_a_late_poll_cannot_reopen_a_finished_attempt_or_erase_its_receipts(tmp_path):
    from myrmidon.execution.jobstore import JobStore

    path = tmp_path / "jobs.sqlite"
    first, second = JobStore(path), JobStore(path)
    spec = JobSpec(argv=["engine"], cwd=tmp_path)
    receipt = {"input_hashes": {str(tmp_path / "input.txt"): "a" * 64}}
    job_id = first.add("fake", "42", spec, meta=receipt)
    live, changed = first.observe(job_id, JobState.RUNNING, None, execution_s=2)
    assert changed

    second.set_meta(job_id, collected=True)
    metadata = second.get(job_id)
    assert metadata.revision > live.revision
    for state, fields in [(None, {"refresh_status": "failed"}),
                          (JobState.RUNNING, {"execution_s": 3})]:
        stale, changed = first.observe(job_id, state, None, expected_revision=live.revision,
                                       **fields)
        assert not changed and stale == metadata

    terminal, changed = second.observe(
        job_id, JobState.COMPLETED, 0, expected_revision=metadata.revision, execution_s=7)
    assert changed and terminal.revision > metadata.revision
    stale, changed = first.observe(
        job_id, JobState.RUNNING, None, expected_revision=live.revision, execution_s=3)
    assert not changed and stale == terminal
    conflict, changed = first.observe(
        job_id, JobState.FAILED, 1, expected_revision=live.revision, native_state="FAILED")
    assert not changed
    evidence, = conflict.meta["terminal_conflicts"]
    assert (evidence["state"], evidence["exit_code"], evidence["native_state"]) == (
        "FAILED", 1, "FAILED")

    stale_bill = second.settle(terminal, 0.391)
    assert stale_bill == conflict and "core_h_billed" not in stale_bill.meta
    settled = second.settle(stale_bill, 0.249, billing_source="sacct")
    assert settled.revision > conflict.revision
    assert first.settle(settled, 0.391, billing_source="other") == settled

    reopened, = JobStore(path).list()
    assert reopened == settled
    assert (reopened.state, reopened.exit_code) == (JobState.COMPLETED, 0)
    assert reopened.finished_at == terminal.finished_at
    assert reopened.meta["input_hashes"] == receipt["input_hashes"]
    assert reopened.meta["collected"] is True
    assert reopened.meta["execution_s"] == 7
    assert reopened.meta["core_h_billed"] == 0.249
    assert reopened.meta["billing_source"] == "sacct"


def test_a_legacy_job_can_be_read_before_and_after_store_upgrade(tmp_path):
    import json
    import sqlite3
    from contextlib import closing
    from datetime import UTC, datetime

    from myrmidon.execution.jobstore import JobStore

    path = tmp_path / "jobs.sqlite"
    spec = JobSpec(argv=["engine"], cwd=tmp_path)
    retained = {"input_hashes": {str(tmp_path / "input.txt"): "a" * 64}}
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("""
            CREATE TABLE jobs (
                job_id TEXT PRIMARY KEY, backend TEXT NOT NULL, handle TEXT NOT NULL,
                spec TEXT NOT NULL, state TEXT NOT NULL, submitted_at TEXT NOT NULL,
                finished_at TEXT, exit_code INTEGER, label TEXT, meta TEXT, attempt_key TEXT
            )
        """)
        conn.execute(
            "INSERT INTO jobs VALUES (?, ?, ?, ?, ?, ?, NULL, NULL, ?, ?, ?)",
            ("legacy", "fake", "42", spec.model_dump_json(), JobState.RUNNING.value,
             datetime.fromtimestamp(0, UTC).isoformat(), "stage:nvt", json.dumps(retained),
             "legacy-key"),
        )

    original = path.read_bytes()
    legacy, = JobStore(path, read_only=True).list()
    assert path.read_bytes() == original
    assert legacy.revision == 0 and legacy.meta == retained

    upgraded = JobStore(path)
    assert upgraded.get(legacy.job_id) == legacy
    finished, changed = upgraded.observe(
        legacy.job_id, JobState.COMPLETED, 0, expected_revision=legacy.revision)
    assert changed and finished.revision > 0
    assert JobStore(path).get(legacy.job_id) == finished
    assert JobStore(path, read_only=True).get(legacy.job_id) == finished
    assert finished.meta == retained


def _event_line(tmp_path, stated):
    from myrmidon.core.provenance import ProvenanceEvent, ProvenanceLedger

    path = tmp_path / "myrmidon.ledger.jsonl"
    path.write_text(json.dumps({**ProvenanceEvent(tool="stage_run").model_dump(mode="json"),
                                **_stating(stated)}) + "\n")
    return path, lambda: [event.tool for event in ProvenanceLedger(path).events()]


def _store(tmp_path, stated, read_only):
    import sqlite3
    from contextlib import closing

    from myrmidon.execution.jobstore import JobStore

    path = tmp_path / "jobs.sqlite"
    JobStore(path).add("fake", "42", JobSpec(argv=["engine"], cwd=tmp_path))
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute(f"PRAGMA user_version = {stated or 0}")
    return path, lambda: [job.handle for job in JobStore(path, read_only=read_only).list()]


def _store_read(tmp_path, stated):
    return _store(tmp_path, stated, read_only=True)


def _store_opened_to_write(tmp_path, stated):
    return _store(tmp_path, stated, read_only=False)


def _script_context(tmp_path, stated):
    import myrmidon_study

    path = tmp_path / "_myrmidon_study.json"
    path.write_text(json.dumps({"root": str(tmp_path), "study": "s", **_stating(stated)}))
    return path, lambda: myrmidon_study.open(path).name


def _stating(stated):
    return {} if stated is None else {"schema": stated}


# (a record on disk, the schema it states: none as one written before records stated one, the
# number this code writes, a later one; whether reading it is refused; whether the read leaves
# the file's bytes as they were: only a store opened to write is stamped, once)
STATED_SCHEMAS = [
    (_event_line, None, None, True), (_event_line, 1, None, True),
    (_event_line, 2, WorkspaceError, True),
    (_store_read, None, None, True), (_store_read, 1, None, True),
    (_store_read, 2, WorkspaceError, True),
    (_store_opened_to_write, None, None, False), (_store_opened_to_write, 1, None, True),
    (_store_opened_to_write, 2, WorkspaceError, True),
    (_script_context, None, None, True), (_script_context, 1, None, True),
    (_script_context, 2, LookupError, True),
]


@pytest.mark.parametrize("record,stated,refusal,left", STATED_SCHEMAS)
def test_a_record_of_a_later_schema_is_refused_by_number(tmp_path, record, stated, refusal,
                                                         left):
    from contextlib import nullcontext

    path, read = record(tmp_path, stated)
    before = path.read_bytes()
    with pytest.raises(refusal) if refusal else nullcontext():
        assert read()
    assert (path.read_bytes() == before) == left


def test_automatic_cancellation_rechecks_approval_and_needs_an_explicit_retry(
    ws_ctx, monkeypatch, cancellation_job,
):
    from myrmidon.execution.backend import JobStatus
    from myrmidon.execution.jobs import JobRequest, cancel_job, request_cancel

    store, spec, job, _ = cancellation_job
    backend = SimulatedBackend(refuse_cancel=True)
    ws_ctx.backend = backend
    handle = backend.submit(spec)
    store.attach(job, handle)
    monkeypatch.setattr(backend, "poll", lambda *args: JobStatus(state=JobState.RUNNING))
    backend_cancel = backend.cancel
    calls = []

    def cancel(handle, spec):
        calls.append(handle)
        return backend_cancel(handle, spec)

    monkeypatch.setattr(backend, "cancel", cancel)
    args = {"request_key": "watch:term", "actor": "watch", "reason": "No step completed",
            "observation_ref": "observation", "approved_term": "term"}
    stale = request_cancel(ws_ctx, job, **args, recheck_approval=lambda: False)
    assert stale.cancellation_status == "refused"
    assert not calls and store.cancellation(job) is None

    def failed_poll(*args):
        open_jobstore(ws_ctx.workspace).set_meta(job, progress_origin={"offset": 1})
        raise OSError("scheduler unavailable")

    with monkeypatch.context() as revalidation:
        revalidation.setattr(backend, "poll", failed_poll)
        unknown = request_cancel(ws_ctx, job, **args, watch_recheck=lambda record: pytest.fail(
            "watch revalidation requires a fresh scheduler observation"))
        assert unknown.cancellation_status == "unknown"
        assert not calls and store.cancellation(job) is None

    for dispatched in (True, False):
        result = request_cancel(ws_ctx, job, **args, recheck_approval=lambda: True)
        assert (result.cancellation_status, result.cancellation_dispatched) == (
            "refused", dispatched)
    saved = store.cancellation(job)
    assert (saved.approved_term, saved.observation_ref, saved.reason) == (
        "term", "observation", "No step completed")

    backend.refuse_cancel = False
    manual = cancel_job(ws_ctx, JobRequest(job_id=job))
    assert manual.cancellation_status == "pending"
    assert calls == [handle, handle]


@pytest.fixture
def scanned(ws_ctx):
    """A coupled single point over three frames, each taken by a run submitted and not yet
    collected."""
    from tests.conftest import REGION, coupled_study

    from myrmidon.core.provenance import ProvenanceEvent

    coupled_study(ws_ctx, [
        {"name": "md", "kind": "molecular_dynamics", "ensemble": "NVT", "temperature_k": 300,
         "steps": 100},
        {"name": "reference", "kind": "single_point_calculation", "regime": "qmmm",
         "starts_from": "md", "scan": {"parameter": "frames", "values": [0, 1, 2]},
         "qm_region": REGION}])
    ws_ctx.workspace.ledger.append(ProvenanceEvent(
        tool="stage_run", params={"stage": "reference", "frames": [0, 1, 2]},
        knowledge_refs=["stage:reference"]))
    return ws_ctx


# (the study, the stage, what the call states; the refusal). A run no template prices states
# its walltime; a compiled seed runs on the layout it was compiled for and carries its own
# initialization; an extension continues a run, and a continuation needs one that left a
# state; a scan whose every frame is taken books nothing.
REFUSED_RUNS = [
    ("supplied_study", "supplied", {}, "STAGE_WALLTIME_REQUIRED"),
    ("supplied_study", "supplied", {"walltime_min": 1, "cores": 1}, "STAGE_LAYOUT_CAPACITY"),
    ("supplied_study", "supplied", {"walltime_min": 1, "continue_run": True},
     "SEED_TRANSFORMATION_UNAVAILABLE"),
    ("supplied_study", "supplied", {"walltime_min": 1, "extend_ps": 1},
     "SEED_TRANSFORMATION_UNAVAILABLE"),
    ("supplied_study", "supplied", {"walltime_min": 1, "snapshot": "anything"},
     "SEED_TRANSFORMATION_UNAVAILABLE"),
    ("nvt_ran_once", "nvt", {"extend_ps": 1.0}, "STAGE_EXTEND_WITHOUT_CONTINUE"),
    ("nvt_system", "nvt", {"continue_run": True}, "STAGE_NOTHING_TO_CONTINUE"),
    ("scanned", "reference", {}, "STAGE_NOTHING_TO_RUN"),
]


@pytest.mark.parametrize("study, stage, call, code", REFUSED_RUNS)
def test_a_stage_run_is_refused_before_it_books(request, ws_ctx, study, stage, call, code):
    from myrmidon.execution.jobs import StageRunRequest, run_findings

    request.getfixturevalue(study)
    params = StageRunRequest(stage=stage, **call).sized(ws_ctx)
    assert code in {f.id for f in run_findings(ws_ctx, params)}


# (what the call states; whether it is a call at all): one stage waited on keeps its own
# run's parameters; a walk through several sizes each stage itself
@pytest.mark.parametrize("call, accepted", [
    ({"continue_run": True, "extend_ps": 2.0, "wait_seconds": 60}, True),
    ({"walltime_min": 30, "wait_seconds": 60}, True),
    ({"through": "prod", "wait_seconds": 60}, True),
    ({"through": "prod", "gpus": 1}, False),
    ({"through": "prod", "continue_run": True}, False),
    ({"through": "prod", "walltime_min": 30, "wait_seconds": 60}, False),
])
def test_a_walk_through_stages_takes_no_one_stages_parameters(call, accepted):
    from pydantic import ValidationError

    from myrmidon.execution.jobs import StageRunRequest

    try:
        made = StageRunRequest(stage="nvt", **call) is not None
    except ValidationError:
        made = False
    assert made == accepted


def _prepared_nvt(ctx, structure):
    from myrmidon.execution.prepare import StagePrepareRequest, prepare_stage

    prepared = prepare_stage(ctx, StagePrepareRequest(stage="nvt", structure=structure))
    assert prepared.ok, prepared.summary
    return prepared


def test_a_preview_of_a_stage_run_submits_nothing(ws_ctx, nvt_system):
    from myrmidon.execution.jobs import StageRunRequest, existing_jobstore, submit_stage

    _prepared_nvt(ws_ctx, nvt_system["structure"])
    previewed = submit_stage(ws_ctx, StageRunRequest(stage="nvt", preview=True))
    store = existing_jobstore(ws_ctx.workspace)
    assert (previewed.ok, previewed.job_id, store.list() if store else []) == (True, None, [])


def test_a_preview_says_a_layout_fact_its_engine_could_not_read(ws_ctx, nvt_system,
                                                                monkeypatch):
    """A layout sized on an atom count the run input does not state is said in the preview,
    not sized as if it were read."""
    from dataclasses import replace

    from myrmidon.core.simulation import read_protocol
    from myrmidon.engines.reading import Reading
    from myrmidon.execution import jobs
    from myrmidon.execution.jobs import StageRunRequest, submit_stage

    _prepared_nvt(ws_ctx, nvt_system["structure"])
    engine = jobs._engine_of(read_protocol(ws_ctx.workspace).stage("nvt"))
    unread = replace(engine, layout_facts=lambda *args: Reading({"atoms": "invalid"}))
    monkeypatch.setattr(jobs, "_engine_of", lambda stage: unread)
    previewed = submit_stage(ws_ctx, StageRunRequest(stage="nvt", preview=True))
    assert [f.details["section"] for f in previewed.findings
            if f.id == "READER_DATA_UNREAD"] == ["atoms"]


@pytest.mark.parametrize("regime, edit, code", [
    ("classical", None, None),
    ("classical", "prepared", None),
    ("classical", "launch", "RECEIPT_INPUT_CHANGED"),
    ("legacy_classical", None, None),
    ("qmmm", None, None),
    ("qmmm", "prepared", None),
    ("qmmm", "launch", "RECEIPT_INPUT_CHANGED"),
    ("legacy_qmmm", None, None),
    ("legacy_qmmm", "launch", "RECEIPT_INPUT_CHANGED"),
])
def test_a_run_is_accepted_only_on_the_inputs_its_submission_hashed(
        request, ws_ctx, monkeypatch, regime, edit, code):
    from tests.conftest import REGION, coupled_study

    from myrmidon.core.artifacts import ArtifactRef, sha256_file
    from myrmidon.core.stage_run import StageRun, StageRunError
    from myrmidon.core.workspace import Workspace
    from myrmidon.execution import jobs
    from myrmidon.execution.jobs import (
        JobStatusRequest,
        StageRunRequest,
        existing_jobstore,
        job_status_of,
        submit_stage,
    )
    from myrmidon.execution.prepare import StagePrepareRequest, prepare_stage

    ws = ws_ctx.workspace
    legacy = regime.startswith("legacy_")
    if regime.endswith("classical"):
        stage = "nvt"
        system = request.getfixturevalue("nvt_system")
        prepared = _prepared_nvt(ws_ctx, system["structure"])
    else:
        stage = "md"
        coupled_study(ws_ctx, [{"name": stage, "kind": "molecular_dynamics", "regime": "qmmm",
                               "ensemble": "NVE", "steps": 5, "qm_region": REGION}])
        prepared = prepare_stage(ws_ctx, StagePrepareRequest(stage=stage))
        assert prepared.ok, prepared.summary
    prepared_tpr = ws.resolve(prepared.files["tpr"])
    if legacy:
        submit = jobs.submit_job

        def submit_legacy(ctx, spec, **kwargs):
            # Older bookings read the shared stage TPR. Only classical launches
            # also recorded that same file as a submission output.
            argv = spec.coupled[0].argv if spec.coupled else spec.argv
            index = argv.index("-s") + 1
            staged = ws.relpath(Path(argv[index]))
            outputs = kwargs["outputs"]
            outputs[:] = [a for a in outputs if a.path not in {staged, staged + ".myrmidon.json"}]
            if not spec.coupled:
                outputs.append(ArtifactRef.from_path(prepared_tpr, "tpr", root=ws.root))
            spec.receipt_inputs.remove(argv[index])
            argv[index] = str(prepared_tpr)
            spec.receipt_inputs.append(argv[index])
            return submit(ctx, spec, **kwargs)

        monkeypatch.setattr(jobs, "submit_job", submit_legacy)
    submitted = submit_stage(ws_ctx, StageRunRequest(stage=stage))
    assert submitted.ok, submitted.summary

    job = existing_jobstore(ws).get(submitted.job_id)
    argv = job.spec.coupled[0].argv if job.spec.coupled else job.spec.argv
    launch_tpr = Path(job.spec.cwd) / argv[argv.index("-s") + 1]
    digest = sha256_file(prepared_tpr)
    assert job.meta["input_hashes"][str(launch_tpr)] == digest
    if legacy:
        assert launch_tpr == prepared_tpr
    else:
        assert launch_tpr.parent == Path(job.spec.cwd) and launch_tpr != prepared_tpr
        assert str(prepared_tpr) not in job.meta["input_hashes"]

    if edit:
        target = launch_tpr if edit == "launch" else prepared_tpr
        target.chmod(0o644)
        target.write_bytes(target.read_bytes() + b"\0")
    done = job_status_of(ws_ctx, JobStatusRequest(job_id=submitted.job_id, wait_seconds=15))
    assert (done.ok, done.error.code if done.error else None) == (code is None, code)
    if done.ok:
        reopened = Workspace.open(ws.root)
        run = StageRun.resolve(reopened, stage=stage, run=submitted.provenance_id)
        actual = run.artifact("run_input")
        assert (actual.path, actual.sha256) == (ws.relpath(launch_tpr), digest)
        assert StageRun.of(reopened, stage).file("run_input") == actual
        assert StageRun.input_for(reopened, ws.root / run.artifact("log").path,
                                  "run_input") == actual
        if not legacy and edit is None:
            launch_tpr.unlink()
            with pytest.raises(StageRunError):
                StageRun.of(reopened, stage).artifact("run_input")


@pytest.mark.parametrize("case, code", [
    ("unchanged", None),
    # a replacement starts afresh from the prepared inputs, never from the stopped
    # attempt's checkpoint, even for a stage that starts from itself
    ("continuation", "RECOVERY_ASSIGNMENT"),
    ("starts_from_itself", None),
    ("sibling", "RECOVERY_ASSIGNMENT"),
    ("expired_at_booking", "RECOVERY_ASSIGNMENT"),
    # the replacement runs the stage's files as they stand, as any run of it does; its launch
    # receipt records the bytes it read
    ("changed_source", None),
    ("changed_staged_copy", "RECEIPT_INPUT_CHANGED"),
    ("extra_arguments", "RECOVERY_ASSIGNMENT"),
])
def test_a_recovery_booking_requires_its_assignment_and_unchanged_inputs(
        ws_ctx, monkeypatch, case, code):
    from dataclasses import replace
    from itertools import chain, repeat

    from tests.conftest import REGION, coupled_study, prepare_and_run, wait_for

    from myrmidon.core.artifacts import sha256_file
    from myrmidon.core.tool import RecoveryAssignment
    from myrmidon.execution import jobs
    from myrmidon.execution.jobs import StageRunRequest, existing_jobstore, submit_stage

    stage = {"kind": "molecular_dynamics", "regime": "qmmm", "ensemble": "NVE",
             "steps": 5, "qm_region": REGION}
    own = {"starts_from": "md"} if case == "starts_from_itself" else {}
    held = coupled_study(ws_ctx, [{"name": "md", **stage, **own},
                                  {"name": "sibling", **stage}])
    ws = ws_ctx.workspace
    ws_ctx.backend.outcomes = lambda spec: TimedOut()
    prepared, first = prepare_and_run(ws_ctx, "md")
    assert not wait_for(ws_ctx, first.job_id).ok
    job = existing_jobstore(ws).get(first.job_id)
    tpr = ws.resolve(prepared.files["tpr"])
    checks = chain([""], repeat("the recovery reservation expired" if case == "expired_at_booking"
                                else ""))
    assignment = RecoveryAssignment("md", first.provenance_id, held.digest, checks.__next__)
    ctx = replace(ws_ctx, recovery=assignment)
    params = {"stage": "md"}
    if case == "continuation":
        params["continue_run"] = True
    elif case == "sibling":
        params["stage"] = "sibling"
    elif case == "changed_source":
        tpr.chmod(0o644)
        tpr.write_bytes(tpr.read_bytes() + b"\0")
    elif case == "changed_staged_copy":
        submit = jobs.submit_job

        def submit_changed_copy(ctx, spec, **kwargs):
            argv = spec.coupled[0].argv
            copy = Path(argv[argv.index("-s") + 1])
            copy.write_bytes(copy.read_bytes() + b"\0")
            return submit(ctx, spec, **kwargs)

        monkeypatch.setattr(jobs, "submit_job", submit_changed_copy)
    elif case == "extra_arguments":
        params["cores"] = 16
    elif case == "starts_from_itself":
        assert jobs.left_a_restart(ws_ctx, "md")
        assert not jobs.size_run(ctx, StageRunRequest(**params)).continue_run
    submitted = submit_stage(ctx, StageRunRequest(**params))
    assert submitted.ok is (code is None), submitted.summary
    if code is not None:
        assert code in {f.id for f in submitted.findings}
    assert len(existing_jobstore(ws).list()) == (2 if code is None else 1)
    assert {path: sha256_file(Path(path)) for path in job.meta["input_hashes"]} == (
        job.meta["input_hashes"])


@pytest.mark.parametrize("change, code", [
    ("repeat", None),
    ("missing_hashes", None),
    ("empty_hashes", None),
    ("mismatched_hashes", None),
    ("race", "RECOVERY_ASSIGNMENT"),
    ("stale_parent", "RECOVERY_ASSIGNMENT"),
    ("intervening_run", "RECOVERY_ASSIGNMENT"),
    ("stale_mandate", "RECOVERY_ASSIGNMENT"),
    ("manual_stop", "RECOVERY_ASSIGNMENT"),
    ("unscoped_watch", "RECOVERY_ASSIGNMENT"),
    ("staged_sidecar", "RECEIPT_INPUT_CHANGED"),
    ("changed_ranks", "RECOVERY_ASSIGNMENT"),
    ("budget", "MANDATE_CEILING"),
    ("late_charge", "MANDATE_CEILING"),
])
def test_a_replacement_checks_both_receipts_and_can_be_claimed_only_once(
        ws_ctx, monkeypatch, change, code):
    import os
    from dataclasses import replace
    from datetime import datetime

    from tests.conftest import REGION, coupled_study, prepare_and_run, wait_for

    from myrmidon.core.artifacts import sha256_file
    from myrmidon.core.stage_run import tracked_attempt
    from myrmidon.core.tool import RecoveryAssignment, Refused
    from myrmidon.execution import jobs, receipt
    from myrmidon.execution.jobs import (
        JobRequest,
        JobStatusRequest,
        StageRunRequest,
        cancel_job,
        existing_jobstore,
        job_status_of,
        submit_stage,
    )
    from myrmidon.execution.jobstore import JobStore
    from myrmidon.execution.prepare import StagePrepareRequest, prepare_stage

    held = coupled_study(ws_ctx, [{
        "name": "md", "kind": "molecular_dynamics", "regime": "qmmm",
        "ensemble": "NVE", "steps": 5, "qm_region": REGION,
    }], ceiling_core_h=100.0)
    ws = ws_ctx.workspace
    failure = Failed(FIXTURES / "cpmd" / "multiplicity_without_lsd.out")
    ws_ctx.backend.outcomes = lambda spec: failure
    _, first = prepare_and_run(ws_ctx, "md", walltime_min=1)
    if change == "manual_stop":
        assert cancel_job(ws_ctx, JobRequest(job_id=first.job_id)).ok
    elif change == "unscoped_watch":
        stopped = jobs.request_cancel(ws_ctx, first.job_id, request_key="watch-stop",
                                      actor="watch", reason="no steps observed")
        assert stopped.ok
    assert not wait_for(ws_ctx, first.job_id).ok
    store = existing_jobstore(ws)
    parent = store.get(first.job_id)
    old_hashes = dict(parent.meta["input_hashes"])
    assignment = RecoveryAssignment("md", first.provenance_id, held.digest, lambda: "")
    ctx = replace(ws_ctx, recovery=assignment)
    prepared = prepare_stage(ctx, StagePrepareRequest(stage="md", recovery=True))
    if change == "manual_stop":  # a stop made by hand is not the operator's to recover
        assert prepared.error.code == "RECOVERY_ASSIGNMENT"
    assert prepared.ok or change == "manual_stop", prepared.summary
    tpr = ws.resolve(prepared.files["tpr"]) if prepared.ok else None

    def append(path):
        path.chmod(0o644)
        path.write_bytes(path.read_bytes() + b"\0")

    params = StageRunRequest(stage="md", walltime_min=2)
    if change == "stale_parent":
        ctx = replace(ctx, recovery=replace(assignment, submission="missing"))
    elif change == "stale_mandate":
        ctx = replace(ctx, recovery=replace(assignment, mandate_digest="stale"))
    elif change == "intervening_run":
        ws_ctx.backend.outcomes = lambda spec: Completed()
        intervening = submit_stage(ws_ctx, params)
        assert intervening.ok
        assert wait_for(ws_ctx, intervening.job_id).ok
    elif change == "staged_sidecar":
        submit = jobs.submit_job

        def submit_changed_copy(ctx, spec, **kwargs):
            path = next(Path(p) for p in spec.receipt_inputs
                        if p.endswith(tpr.name + ".myrmidon.json"))
            append(path)
            return submit(ctx, spec, **kwargs)

        monkeypatch.setattr(jobs, "submit_job", submit_changed_copy)
    elif change == "changed_ranks":
        submit = jobs.submit_job

        def submit_changed_ranks(ctx, spec, **kwargs):
            spec.resources.ntasks += 1
            return submit(ctx, spec, **kwargs)

        monkeypatch.setattr(jobs, "submit_job", submit_changed_ranks)
    elif change == "unscoped_watch":
        ctx = ws_ctx
    elif change == "budget":
        params = StageRunRequest(stage="md", walltime_min=60_000)
    elif change == "late_charge":
        reserve = JobStore.reserve

        def reserve_after_charge(self, *args, **kwargs):
            # A second writer settles the parent after the gate priced this request.
            JobStore(self.path).set_meta(parent.job_id, core_h_billed=held.ceiling_core_h)
            return reserve(self, *args, **kwargs)

        monkeypatch.setattr(JobStore, "reserve", reserve_after_charge)
    elif change == "race":
        reserve = JobStore.reserve

        def reserve_after_competitor(self, backend, spec, label, meta, key, ceiling, digests,
                                     **kwargs):
            other = JobStore(self.path)
            competing_spec = spec.model_copy(update={"resources": spec.resources.model_copy(
                update={"walltime_min": 1})})
            _, owner = reserve(other, backend, competing_spec, label, meta, "another-key",
                               ceiling, digests, **kwargs)
            assert owner
            return reserve(self, backend, spec, label, meta, key, ceiling, digests, **kwargs)

        monkeypatch.setattr(JobStore, "reserve", reserve_after_competitor)

    if change == "repeat":
        with pytest.raises(Refused) as refused:
            jobs.submit_job(ctx, parent.spec, kind=parent.meta["kind"], label=parent.label)
        assert refused.value.findings[0].id == "RECOVERY_ASSIGNMENT"
    before = len(store.list())
    result = submit_stage(ctx, params)
    assert result.ok is (code is None), result.summary
    if code:
        assert code in {f.id for f in result.findings}
    assert len(store.list()) == before + (result.ok or change == "race")
    assert store.get(parent.job_id).meta["input_hashes"] == old_hashes
    if change == "race":
        claimed = store.list()[-1]
        assert claimed.meta["recovery_parent"] == first.provenance_id
        assert not claimed.handle
        assert claimed.spec.resources.walltime_min == 1
    if change in {"missing_hashes", "empty_hashes", "mismatched_hashes"}:
        replacement = store.get(result.job_id)
        ws_ctx.backend.outcomes = lambda spec: Completed()
        request = JobStatusRequest(job_id=result.job_id)
        assert job_status_of(ws_ctx, request).state == "RUNNING"
        assert ws_ctx.backend.poll(replacement.handle, replacement.spec).state is JobState.COMPLETED
        node = Path(replacement.spec.receipt) / receipt.BEFORE
        saved = node.rename(node.with_suffix(".saved"))
        if change == "empty_hashes":
            node.touch()
        elif change == "mismatched_hashes":
            digest = next(iter(replacement.meta["input_hashes"].values()))
            node.write_text(saved.read_text().replace(digest, "0" * 64))

        # Without the node timestamp the collector requires writes past the submission second.
        finished = max(datetime.fromisoformat(replacement.submitted_at).timestamp(),
                       saved.stat().st_mtime) + 2
        inputs = replacement.meta["input_hashes"]
        for path in replacement.spec.cwd.iterdir():
            if path.is_file() and not path.is_symlink() and str(path) not in inputs:
                os.utime(path, (finished, finished))
        collected = job_status_of(ws_ctx, request)
        assert not collected.ok and collected.execution["exit_code"] == 0
        saved.replace(node)
        if change == "mismatched_hashes":
            assert collected.error.code == "RECEIPT_INPUT_CHANGED"
            assert not collected.collection_pending
            assert jobs.collection_recorded(ws, store.get(result.job_id))
            assert not job_status_of(ws_ctx, request).ok
        else:
            assert collected.collection_pending and collected.kind == "observe"
            assert collected.error.code == "RECEIPT_INPUT_UNAVAILABLE"
            assert not jobs.collection_recorded(ws, store.get(result.job_id))
            assert job_status_of(ws_ctx, request).ok
            assert jobs.collection_recorded(ws, store.get(result.job_id))
    if change == "repeat":
        replacement = store.get(result.job_id)
        assert replacement.meta["recovery_parent"] == first.provenance_id
        assert replacement.meta["core_h_estimate"] > 0
        assert replacement.meta.get("core_h_billed") is None
        assert all(Path(path).parent == Path(replacement.spec.cwd)
                   for path in replacement.meta["input_hashes"])
        argv = replacement.spec.coupled[0].argv
        staged_tpr = Path(argv[argv.index("-s") + 1])
        assert sha256_file(staged_tpr) == sha256_file(tpr) and staged_tpr != tpr
        assert all(sha256_file(Path(path)) == digest for path, digest in old_hashes.items())
        duplicate = submit_stage(ctx, StageRunRequest(stage="md", walltime_min=3))
        assert not duplicate.ok and len(store.list()) == before + 1
        assert job_status_of(ws_ctx, JobStatusRequest(job_id=result.job_id)).state == "RUNNING"
        live = tracked_attempt(ws, job_id=result.job_id, verify=True)
        assert live.submission in live.preparation


def test_reboxing_without_a_recorded_topology_requires_one_explicitly(ws_ctx):
    from myrmidon.execution.jobs import BuildRequest, build_system

    source = ws_ctx.workspace.stage("input") / "outside.gro"
    source.write_text("outside\n0\n3 3 3\n")
    obs = build_system(ws_ctx, BuildRequest(
        rebox_from=ws_ctx.workspace.relpath(source), box_type="cubic", distance_nm=1.2,
        water="spc"))
    assert obs.error.code == "REBOX_TOPOLOGY_UNRESOLVED"


FIXTURES = Path(__file__).parents[2] / "fixtures"
GMX = FIXTURES / "gromacs"
LIGAND = FIXTURES / "ligand"


# (the charge keywords): ACPYPE passes them inside double quotes in a shell command, so a
# quote, a substitution, a backslash or a line break would run another calculation than the
# one stated
@pytest.mark.parametrize("keyword", ['x="AM1"', "x=$(id)", "x=`id`", "x=1\ny=2", "x=\\x"])
def test_charge_keywords_cannot_escape_acpypes_quoted_argument(keyword):
    from myrmidon.execution.jobs import LigandRequest

    with pytest.raises(ValueError, match="charge_keywords"):
        LigandRequest(structure="ligand.pdb", smiles="CCCC1=CC=CC=C1O", net_charge=0,
                      atom_types="gaff2", charge_method="bcc", by="model",
                      charge_keywords=keyword)


# (a preparation choice): pdb2gmx makes it, so with a topology supplied it would be ignored
@pytest.mark.parametrize("choice", [
    {"termini": {"A": {"start": "NH3+"}}}, {"disulfides": "none"}, {"merge_chains": "all"},
])
def test_preparation_choices_cannot_be_silently_ignored_with_a_supplied_topology(choice):
    from myrmidon.execution.jobs import BuildRequest

    with pytest.raises(ValueError, match="existing topology"):
        BuildRequest(structure="system.gro", topology="system.top", solvate=False, **choice)


#: what acpype 2023.10.27 wrote for JZ4's dictionary form (ligand/README.md)
ACPYPE_WROTE = {"JZ4.acpype/JZ4_GMX.itp": LIGAND / "jz4_dictionary_GMX.itp",
                "JZ4.acpype/JZ4_GMX.gro": LIGAND / "jz4_dictionary_GMX.gro",
                "JZ4.acpype/JZ4_GMX.top": LIGAND / "jz4_dictionary_GMX.top",
                "JZ4.acpype/posre_JZ4.itp": LIGAND / "posre_jz4_dictionary.itp",
                "JZ4.acpype/sqm.out": LIGAND / "jz4_dictionary_sqm.out"}


# (the minutes the call states, where the charges are computed, whether acpype ran here, the
# job booked): unstated, the minutes are estimated and a small molecule's charges fit the
# session; longer than the session, they are booked as a job and nothing runs here. Either
# way the molecule is named after the deposited residue
PLACED = [(None, "session", True, None), (60, "job", False, "ligand_charges")]


@pytest.mark.parametrize("walltime,placement,ran,kind", PLACED)
def test_a_charge_calculation_runs_where_its_minutes_fit(ws_ctx, engine, walltime, placement,
                                                         ran, kind):
    import json

    from myrmidon.execution.jobs import LigandRequest, existing_jobstore, parametrize_ligand
    from myrmidon.knowledge.databases import ccd_table

    source = ws_ctx.workspace.stage("select") / "ligand.pdb"
    source.write_text((LIGAND / "jz4_deposit.pdb").read_text())
    source.with_name(source.name + ".myrmidon.json").write_text(json.dumps({"ccd": {
        "formula": "C9 H12 O", "reference_charge": 0,
        **ccd_table((FIXTURES / "ccd" / "JZ4.cif").read_text())}}))
    engine.answer("obabel", writes={"-O": LIGAND / "jz4_dictionary_obabel.mol2"})
    engine.answer("acpype", stdout=(LIGAND / "jz4_dictionary_acpype.out").read_text(),
                  writes=ACPYPE_WROTE)
    made = parametrize_ligand(ws_ctx, LigandRequest(
        structure=ws_ctx.workspace.relpath(source), smiles="CCCc1ccccc1O", net_charge=0,
        atom_types="gaff2", charge_method="bcc", by="model",
        walltime_min=walltime).sized(ws_ctx))
    store = existing_jobstore(ws_ctx.workspace)
    assert (made.ok, made.molecule, made.placement,
            any(e == "acpype" for e, _, _ in engine.calls),
            store.get(made.job_id).meta["kind"] if made.job_id else None) == (
        True, "JZ4", placement, ran, kind)


def test_a_component_without_restraints_takes_those_its_parametrization_recorded(ws_ctx):
    """A component's restraints left unnamed are the ones the call that wrote its molecule's
    bytes recorded with them, filled before the ledger records the call."""
    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.provenance import ProvenanceEvent
    from myrmidon.execution.jobs import BuildRequest

    ws = ws_ctx.workspace
    run = ws.stage("ligand")
    for name, text in (("LIG.gro", "lig\n"), ("LIG_GMX.itp", "[ moleculetype ]\nLIG 3\n"),
                       ("posre_LIG.itp", "[ position_restraints ]\n1 1 1000 1000 1000\n")):
        (run / name).write_text(text)
    ws.ledger.append(ProvenanceEvent(tool="ligand_parametrize", outputs=[
        ArtifactRef.from_path(run / "LIG_GMX.itp", "itp", root=ws.root),
        ArtifactRef.from_path(run / "posre_LIG.itp", "position_restraints", root=ws.root)]))
    params = BuildRequest(forcefield="amber99sb-ildn", solvate=False, ligands=[
        {"structure": ws.relpath(run / "LIG.gro"), "itp": ws.relpath(run / "LIG_GMX.itp")}])
    assert params.sized(ws_ctx).ligands[0].restraints == ws.relpath(run / "posre_LIG.itp")


def test_reboxing_uses_the_source_runs_parameters_instead_of_the_protocols_system(ws_ctx):
    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.provenance import ProvenanceEvent
    from myrmidon.core.simulation import SimulationSpec, write_protocol
    from myrmidon.execution.jobs import BuildRequest

    ws = ws_ctx.workspace
    root = ws.stage("source")
    original, fitted, coordinates = root / "original.top", root / "fitted.top", root / "end.gro"
    original.write_text("system parameters\n")
    fitted.write_text("fitted parameters\n")
    coordinates.write_text("run output coordinates\n")
    write_protocol(ws, SimulationSpec.model_validate({"system": {
        "files": [{"path": ws.relpath(original), "kind": "topology"}]}}))
    sub = ws.ledger.append(ProvenanceEvent(tool="stage_run", inputs=[
        ArtifactRef.from_path(fitted, "extra_files.topology", root=ws.root)]))
    ws.ledger.append(ProvenanceEvent(tool="job_status", knowledge_refs=[f"collects:{sub}"],
        outputs=[ArtifactRef.from_path(coordinates, "structure", root=ws.root)]))
    params = BuildRequest(rebox_from=ws.relpath(coordinates), box_type="cubic",
                          distance_nm=1.2, water="spc").sized(ws_ctx)
    assert params.topology == ws.relpath(fitted)


@pytest.fixture
def reboxed(ws_ctx, solvated, engine):
    """The solvated acetone given new solvent in a larger box, GROMACS answering each step
    as it did building acetone in water (build_* in tests/fixtures/gromacs/README.md)."""
    from myrmidon.execution.jobs import BuildRequest, build_system

    engine.answer("gromacs", "editconf", writes={"-o": GMX / "build_editconf.gro"})
    engine.answer("gromacs", "solvate", stderr=(GMX / "build_solvate.err").read_text(),
                  writes={"-o": GMX / "build_solvate.gro", "-p": GMX / "build_solvate.top"})
    engine.answer("gromacs", "genion", stdout=(GMX / "build_genion.out").read_text(),
                  stderr=(GMX / "build_genion.err").read_text(),
                  writes={"-o": GMX / "build_genion.gro", "-p": GMX / "build_genion.top"})
    engine.answer("gromacs", "make_ndx", writes={"-o": GMX / "build_make_ndx.ndx"})
    engine.answer("gromacs", "grompp", writes={
        "-pp": GMX / "grompp_pp_acetone_equilibrated.top", "-o": "run input\n"})
    engine.then("gromacs", "grompp", writes={
        "-pp": GMX / "build_grompp_pp.top", "-o": "run input\n"})
    obs = build_system(ws_ctx, BuildRequest(
        rebox_from=solvated["structure"], topology=solvated["topology"],
        box_type="cubic", distance_nm=1.2, water="spc"))
    assert obs.ok, obs.summary
    event = [ev for ev in ws_ctx.workspace.ledger.events() if ev.tool == "system_build"][-1]
    return ws_ctx.workspace, solvated, obs, event


def test_a_rebuilt_system_records_its_source_and_that_its_solvent_needs_equilibration(
        reboxed):
    _, source, obs, event = reboxed
    assert (obs.manifest["solvent_replacement"]["equilibrated"],
            source["structure"] in {i.path for i in event.inputs if i.role == "rebox_from"}) == (
        False, True)


def test_each_reboxed_structure_descends_from_the_source_by_its_own_atom_correspondence(
        reboxed):
    from myrmidon.core.artifacts import sha256_file
    from myrmidon.core.contracts import AtomMapping
    from myrmidon.core.lineage import atom_descent
    from myrmidon.core.observation import delivered_text, delivery_view

    ws, source, obs, event = reboxed
    record = next(i for i in event.inputs if i.role == "atom_mapping")
    mapping = AtomMapping.read(ws.resolve(record.path), record.sha256)
    delivered = delivered_text(delivery_view(obs))
    assert record.path not in delivered and record.sha256 not in delivered
    assert mapping.source in event.inputs
    assert mapping.omitted == [(11, mapping.source_atoms)]
    assert {t.target.path for t in mapping.targets} == {
        a.path for a in event.outputs if a.role == "structure"}
    for target in mapping.targets:
        assert target.target in event.outputs
        count = int(ws.resolve(target.target.path).read_text().splitlines()[1])
        assert all(target.sources(i) == [i] for i in range(1, 11))
        assert all(target.sources(i) == [] for i in range(11, count + 1))
        assert target.sources(count + 1) is None
    assert atom_descent(ws, sha256_file(ws.resolve(obs.structure)),
                        sha256_file(ws.resolve(source["structure"]))) == "mapped"


def _script(ctx, **call):
    from myrmidon.execution.scripts import ScriptRequest, run_script

    return run_script(ctx, ScriptRequest.model_validate({"kind": "glue", "walltime_min": 30,
                                                         **call}))


# (whether the job waited on wrote the input as its declared output, what the input holds
# once that job ended; whether the job is accepted): a job reading workspace/data.txt
# submitted to run after another that runs where it sits is held to the bytes its
# submission hashed — the same, or what the job it waited on wrote — never to a hand's edit
WAITED = [(False, "first\n", True), (False, "edited\n", False),
          (True, "written by a simulated run\n", True)]


@pytest.mark.parametrize("rewrites,held,accepted", WAITED)
def test_a_job_after_another_is_accepted_on_its_inputs_or_what_that_job_wrote(
        ws_ctx, rewrites, held, accepted):
    from pathlib import Path

    from tests.conftest import script_writer

    from myrmidon.execution.jobs import JobStatusRequest, job_status_of

    ws = ws_ctx.workspace
    for rel, text in (("workspace/data.txt", "first\n"),
                      ("analysis/first.py", "open('slow.txt', 'w').write('1')\n"),
                      ("analysis/second.py", "open('out.txt', 'w').write('2')\n")):
        (ws.root / rel).parent.mkdir(parents=True, exist_ok=True)
        (ws.root / rel).write_text(text)
    wrote = {"first.py": ["slow.txt", *(["data.txt"] if rewrites else [])],
             "second.py": ["out.txt"]}
    ws_ctx.backend = SimulatedBackend(writers=[
        lambda spec, outcome: script_writer(wrote[Path(spec.argv[-1]).name])(spec, outcome)])
    ws_ctx.person = "researcher"
    first = _script(ws_ctx, script="analysis/first.py", cwd="workspace",
                    outputs=wrote["first.py"])
    second = _script(ws_ctx, script="analysis/second.py", inputs=["workspace/data.txt"],
                     outputs=["out.txt"], after=[first.job_id])
    job_status_of(ws_ctx, JobStatusRequest(job_id=first.job_id, wait_seconds=30))
    (ws.root / "workspace" / "data.txt").write_text(held)
    done = job_status_of(ws_ctx, JobStatusRequest(job_id=second.job_id, wait_seconds=30))
    assert (done.ok, "RECEIPT_INPUT_CHANGED" in {f.id for f in done.findings},
            done.execution["exit_code"], bool(done.execution["started"])) == (
        accepted, not accepted, 0, True)


@pytest.mark.parametrize("legacy,ceiling", [
    pytest.param(False, 10.0, id="approved"),
    pytest.param(True, 10.0, id="backend-key"),
    pytest.param(True, 0.5, id="backend-key-at-ceiling"),
])
def test_a_job_booked_under_a_mandate_records_its_digest(ws_ctx, monkeypatch, legacy, ceiling):
    import hashlib
    import json

    from tests.conftest import sign, structure_mandate

    from myrmidon.core.artifacts import sha256_file
    from myrmidon.execution.jobstore import JobStore

    written, _ = structure_mandate(ws_ctx, ceiling_core_h=ceiling)
    sign(ws_ctx)
    ws = ws_ctx.workspace
    (ws.root / "analysis").mkdir()
    script = ws.root / "analysis" / "ok.py"
    script.write_text("open('ok.txt', 'w').write('1')\n")
    digest = sha256_file(script)
    ws_ctx.person = None
    held = ws.root / "held"
    held.write_text("reserved")
    ws.restrict_access((held.name,), blinded=False)
    call = {"script": "analysis/ok.py", "outputs": ["ok.txt"], "args": [str(held)]}
    reserve = JobStore.reserve
    opened = Path.open

    def checked(path, *args, **kwargs):
        if path == held:
            pytest.fail("the booking opened a file named only by an argument")
        return opened(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", checked)

    def reserve_with_backend(store, backend, spec, label, meta, key, limit, digests, **kwargs):
        params = meta["submission"]["params"]
        request = ["script_run", written.digest, backend, params, [(call["script"], digest)]]
        request_key = hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()
        identity = [request_key, [(script.name, digest)], [("script", digest)], []]
        key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        return reserve(store, backend, spec, label, {**meta, "request_key": request_key},
                       key, limit, digests)

    accepted = []

    def interrupted(spec):
        accepted.append(spec.attempt_id)
        raise OSError("submission reply lost")

    def unexpected(*args):
        pytest.fail("another dispatch or lookup on the wrong backend")

    ws_ctx.backend = NS(name="first", submit=interrupted)
    with monkeypatch.context() as original:
        if legacy:
            original.setattr(JobStore, "reserve", reserve_with_backend)
        pending = _script(ws_ctx, **call)
    assert not pending.ok and pending.state == JobState.UNKNOWN
    assert accepted == [pending.job_id]
    store = open_jobstore(ws)
    first = store.get(pending.job_id)
    assert first.meta["input_hashes"] == {str(script): digest}
    ws_ctx.backend = NS(name="other", submit=unexpected, reconcile=unexpected)
    switched = _script(ws_ctx, **call)
    assert not switched.ok and switched.state == JobState.UNKNOWN
    assert switched.job_id == first.job_id
    assert store.list() == [first]

    def reconcile(attempt, submitted_at):
        assert (attempt, submitted_at) == (first.job_id, first.submitted_at)
        return "42"

    ws_ctx.backend = NS(name="first", submit=unexpected, reconcile=reconcile)
    obs = _script(ws_ctx, **call)
    assert obs.ok and obs.job_id == first.job_id
    assert obs.provenance_id == first.meta["event_id"]
    recovered, = store.list()
    assert recovered.handle == "42" and recovered.spec.receipt == first.spec.receipt
    assert recovered.meta["input_hashes"] == first.meta["input_hashes"]
    assert ws.ledger.get(obs.provenance_id).mandate == recovered.meta["mandate"] == written.digest
    script.write_text("open('ok.txt', 'w').write('2')\n")
    ws_ctx.backend = NS(name="other", submit=lambda spec: "43", reconcile=unexpected)
    changed = _script(ws_ctx, **call)
    if ceiling == first.meta["core_h_estimate"]:
        assert not changed.ok and changed.error.code == "MANDATE_CEILING"
        assert store.list() == [recovered]
    else:
        assert changed.ok and changed.job_id != first.job_id
        assert store.get(changed.job_id).meta["input_hashes"] == {str(script): sha256_file(script)}


def _submit_recorded(ctx, spec, digest, event_id, *, label="analysis"):
    from myrmidon.core.provenance import CALL_EVENT, CALL_MANDATE
    from myrmidon.execution.jobs import submit_job

    mandate_token = CALL_MANDATE.set(digest)
    event_token = CALL_EVENT.set(event_id)
    try:
        return submit_job(ctx, spec, kind="script", label=label)
    finally:
        CALL_EVENT.reset(event_token)
        CALL_MANDATE.reset(mandate_token)


@pytest.mark.parametrize("duplicate", [False, True], ids=["distinct", "duplicate"])
def test_concurrent_admission_respects_the_remaining_ceiling(ws_ctx, duplicate):
    from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
    from dataclasses import replace
    from itertools import count
    from threading import Barrier, Event

    from tests.conftest import sign, structure_mandate

    from myrmidon.core.tool import Refused, StandingBooking
    from myrmidon.core.workspace import Workspace

    mandate, _ = structure_mandate(ws_ctx, ceiling_core_h=3.0)
    sign(ws_ctx)
    ws = ws_ctx.workspace
    spec = JobSpec(argv=["engine", "first"], cwd=ws.root)
    other = spec if duplicate else JobSpec(argv=["engine", "second"], cwd=ws.root)
    store = open_jobstore(ws)
    meta = {"mandate": mandate.digest, "core_h_estimate": 1.0}
    ended = store.add("fake", "40", spec, meta={**meta, "core_h_billed": 1.0})
    store.update(ended, JobState.COMPLETED, 0)
    store.add("fake", "41", spec, meta=meta)

    start = Barrier(2, timeout=5)
    entered_dispatch = Event()
    finish_dispatch = Event()
    submissions = []
    handles = count(42)

    def submit(job):
        handle = next(handles)
        submissions.append(getattr(job, "attempt_id", ""))
        if handle == 42:
            entered_dispatch.set()
            assert finish_dispatch.wait(10), "the second caller could not access the store"
        return str(handle)

    backend = NS(name="fake", submit=submit, reconcile=lambda attempt_id, reserved_at: None)

    def book(job, event_id):
        ctx = replace(ws_ctx, workspace=Workspace.open(ws.root), backend=backend)
        start.wait()
        try:
            return _submit_recorded(ctx, job, mandate.digest, event_id)
        except Refused as exc:
            return [finding.id for finding in exc.findings]
        except StandingBooking as pending:
            return pending.observation

    def balance():
        return spent_under_mandates(ws, {mandate.digest}, backend, ws_ctx.config.compute)

    with ThreadPoolExecutor(max_workers=2) as pool:
        calls = [pool.submit(book, spec, "first-call"), pool.submit(book, other, "second-call")]
        try:
            done, _ = wait(calls, timeout=5, return_when=FIRST_COMPLETED)
            assert len(done) == 1
            second = done.pop().result()
            assert entered_dispatch.wait(5)
            assert len(submissions) == 1
            assert submissions[0]
            assert balance() == Spend(used=1.0, in_flight=2.0)
        finally:
            finish_dispatch.set()
        results = [call.result() for call in calls]

    if duplicate:
        assert not second.ok and second.state == "UNKNOWN"
        assert len({r.job_id for r in results}) == 1
    else:
        assert second == ["MANDATE_CEILING"]
    admitted, = [rec for rec in store.list() if rec.handle == "42"]
    assert admitted.job_id in [result.job_id for result in results if not isinstance(result, list)]
    assert len(submissions) == 1
    assert balance() == Spend(used=1.0, in_flight=2.0)


@pytest.mark.parametrize("attached,key_version", [
    pytest.param(False, "current", id="before-attach"),
    pytest.param(True, "current", id="after-attach"),
    pytest.param(False, "legacy", id="legacy-before-attach"),
    pytest.param(True, "legacy", id="legacy-after-attach"),
    pytest.param(False, "ambiguous", id="ambiguous-legacy"),
])
def test_interrupted_submission_reconciles_its_reservation(
    ws_ctx, monkeypatch, attached, key_version,
):
    import hashlib
    import json
    from dataclasses import replace
    from datetime import UTC, datetime

    from tests.conftest import sign, structure_mandate

    from myrmidon.config import PartitionCompute
    from myrmidon.core.artifacts import sha256_file
    from myrmidon.core.tool import Refused, StandingBooking
    from myrmidon.core.workspace import Workspace
    from myrmidon.execution.backend import JobStatus
    from myrmidon.execution.jobs import refresh
    from myrmidon.execution.jobstore import JobStore

    class Interrupted(BaseException):
        pass

    mandate, _ = structure_mandate(ws_ctx, ceiling_core_h=2.4)
    sign(ws_ctx)
    ws = ws_ctx.workspace
    compute = ws_ctx.config.compute
    compute.partitions["batch"] = PartitionCompute(cores_per_node=128, billed_per_node_h=128)
    input_file = ws.root / "input.txt"
    input_file.write_text("first inputs")
    original_hash = sha256_file(input_file)
    resources = Resources(ntasks=3, cpus_per_task=1, walltime_min=1, partition="batch")

    def book(ctx, event):
        spec = JobSpec(argv=["engine"], cwd=ws.root, resources=resources,
                       receipt_inputs=[str(input_file)])
        return _submit_recorded(ctx, spec, mandate.digest, event, label="stage:nvt")

    accepted = []
    observed_seconds = {}
    lookups = []
    accounting_calls = []
    visible = {}
    started = datetime.now(UTC)

    def submit(spec):
        handle = str(42 + len(accepted))
        accepted.append((spec.attempt_id, handle))
        if handle == "42" and not attached:
            raise Interrupted
        return handle

    def reconcile(identity, reserved_at):
        lookups.append((identity, reserved_at))
        if key_version == "legacy" and identity in visible:
            with pytest.raises(StandingBooking) as overlapping:
                book(ctx, "overlapping-replay")
            assert overlapping.value.observation.job_id == identity
        return visible.get(identity)

    def poll(handle, spec):
        assert (spec.attempt_id, handle) in accepted
        return JobStatus(state=JobState.FAILED, exit_code=1)

    def accounting(handle, spec):
        assert (spec.attempt_id, handle) in accepted
        accounting_calls.append(handle)
        return JobStatus(state=JobState.FAILED, execution_s=observed_seconds.get(handle),
                         allocated_cpus=256, requested_cpus=3, source="sacct",
                         native_state="FAILED")

    backend = NS(name="slurm", submit=submit, reconcile=reconcile, poll=poll,
                 accounting=accounting, elapsed_s=lambda handle, spec: None)
    ctx = replace(ws_ctx, backend=backend)
    attach = JobStore.attach
    reserve = JobStore.reserve

    def legacy_key(backend_name, spec, label, hashes):
        # The historical JobSpec does not include an executor state directory.
        identity = [mandate.digest, backend_name, "script", label, None,
                    spec.model_dump(mode="json", exclude={
                        "attempt_id", "receipt", "executor_work_dir",
                    }),
                    hashes, {"input_hashes": hashes}]
        return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()

    def reserve_legacy(store, backend_name, spec, label, meta, key, ceiling, digests, **kwargs):
        meta = {name: value for name, value in meta.items() if name != "booking"}
        key = legacy_key(backend_name, spec, label, meta["input_hashes"])
        return reserve(store, backend_name, spec, label, meta, key, ceiling, digests)

    def interrupt_after_attach(store, *args, **kwargs):
        attach(store, *args, **kwargs)
        raise Interrupted

    with monkeypatch.context() as interrupted:
        if key_version != "current":
            interrupted.setattr(JobStore, "reserve", reserve_legacy)
        if attached:
            interrupted.setattr(JobStore, "attach", interrupt_after_attach)
        with pytest.raises(Interrupted):
            book(ctx, "interrupted-call")
    (attempt_id, handle), = accepted

    ctx = replace(ctx, workspace=Workspace.open(ws.root))

    def reopen():
        return open_jobstore(ctx.workspace)

    def balance():
        return spent_under_mandates(ctx.workspace, {mandate.digest}, backend, compute)

    reservation, = reopen().list()
    assert reservation.job_id == reservation.spec.attempt_id == attempt_id
    assert reservation.handle == (handle if attached else "")
    assert reservation.backend == "slurm"
    assert reservation.meta["input_hashes"] == {str(input_file): original_hash}
    assert reservation.meta["event_id"] == "interrupted-call"
    assert reservation.meta["mandate"] == mandate.digest
    assert reservation.spec.resources == resources
    assert reservation.meta["core_h_estimate"] == 2.134
    assert balance() == Spend(in_flight=2.134)

    def unexpected(*args, **kwargs):
        pytest.fail("the active backend was asked about another backend's attempt")

    switched = replace(ctx, backend=NS(name="other", submit=unexpected, poll=unexpected,
                                      reconcile=unexpected,
                                      accounting=unexpected, elapsed_s=unexpected))
    wrong_backend, state, _, changed = refresh(switched, attempt_id)
    assert (wrong_backend.backend, state, changed) == ("slurm", JobState.QUEUED, False)
    assert not lookups and len(accepted) == 1

    if key_version == "ambiguous":
        key = legacy_key("another", reservation.spec, reservation.label,
                         reservation.meta["input_hashes"])
        other, owner = reopen().reserve(
            "another", reservation.spec, reservation.label, reservation.meta,
            key, float("inf"), {mandate.digest},
        )
        assert owner
        with pytest.raises(Refused) as ambiguous:
            book(ctx, "ambiguous-replay")
        assert [finding.id for finding in ambiguous.value.findings] == [
            "JOB_RESERVATION_AMBIGUOUS"]
        assert {rec.job_id for rec in reopen().list()} == {attempt_id, other}
        assert not lookups and len(accepted) == 1
        return

    if not attached:
        with pytest.raises(StandingBooking) as on_other_backend:
            book(switched, "switched-call")
        assert on_other_backend.value.observation.job_id == attempt_id
        with pytest.raises(StandingBooking) as pending:
            book(ctx, "unresolved-call")
        assert pending.value.observation.job_id == attempt_id
        assert pending.value.observation.state == "UNKNOWN"
        assert balance() == Spend(in_flight=2.134)
        visible[attempt_id] = handle
    else:
        assert book(switched, "switched-call").job_id == attempt_id

    recovered = book(ctx, "recovery-call")
    assert recovered.job_id == attempt_id
    assert reopen().get(attempt_id).handle == handle
    assert len(accepted) == 1
    reserved_at = datetime.fromisoformat(reservation.submitted_at)
    assert started.replace(microsecond=0) <= reserved_at <= datetime.now(UTC)
    assert lookups == ([] if attached else [(attempt_id, reservation.submitted_at)] * 2)

    assert refresh(ctx, attempt_id)[1] is JobState.FAILED
    assert reopen().get(attempt_id).state is JobState.FAILED
    assert balance() == Spend(used=2.134)
    assert "core_h_billed" not in reopen().get(attempt_id).meta
    if key_version == "legacy":
        reopen().set_meta(attempt_id, collected=True)
    else:
        input_file.write_text("replacement inputs")

    with pytest.raises(Refused) as refused:
        book(ctx, "blocked-retry")
    assert [finding.id for finding in refused.value.findings] == ["MANDATE_CEILING"]
    assert len(accepted) == len(reopen().list()) == 1

    observed_seconds[handle] = 7
    calls = accounting_calls.copy()
    assert spent_under_mandates(ctx.workspace, {mandate.digest}, switched.backend,
                               compute) == Spend(used=2.134)
    assert accounting_calls == calls
    assert balance() == Spend(used=0.249)
    settled = reopen().get(attempt_id)
    assert settled.meta["core_h_billed"] == 0.249
    if key_version == "current":
        assert settled.meta["booking_shape_mismatch"] == {
            "booking": {"requested_cpus": 3, "billed_cores": 128},
            "allocation": {"requested_cpus": 3, "allocated_cpus": 256},
        }

    retry = book(ctx, "retry-call")
    assert retry.job_id != attempt_id
    assert book(switched, "retry-replay").job_id == retry.job_id
    first = reopen().get(attempt_id)
    second = reopen().get(retry.job_id)
    assert first.label == second.label == "stage:nvt"
    assert first.spec.receipt == reservation.spec.receipt
    assert first.meta["input_hashes"] == reservation.meta["input_hashes"]
    assert second.spec.receipt and second.spec.receipt != first.spec.receipt
    assert second.meta["input_hashes"] == {str(input_file): sha256_file(input_file)}
    assert second.meta["event_id"] == "retry-call"
    assert accepted == [(attempt_id, "42"), (retry.job_id, "43")]
    assert "core_h_billed" not in second.meta
    assert balance() == Spend(used=0.249, in_flight=2.134)

    assert refresh(ctx, retry.job_id)[1] is JobState.FAILED
    assert balance() == Spend(used=2.383)
    observed_seconds[second.handle] = 11
    assert balance() == Spend(used=0.641)
    assert reopen().get(retry.job_id).meta["core_h_billed"] == 0.392

    calls = accounting_calls.copy()
    del observed_seconds[handle], observed_seconds[second.handle]
    assert balance() == Spend(used=0.641)
    assert accounting_calls == calls
    input_file.write_text("another retry")
    with pytest.raises(Refused) as refused:
        book(ctx, "over-budget-retry")
    assert [finding.id for finding in refused.value.findings] == ["MANDATE_CEILING"]
    assert len(accepted) == len(reopen().list()) == 2


def test_confirmed_rejection_releases_the_reservation_for_retry(ws_ctx):
    from dataclasses import replace

    from tests.conftest import sign, structure_mandate

    from myrmidon.execution.backend import SubmissionRejected

    mandate, _ = structure_mandate(ws_ctx, ceiling_core_h=1.0)
    sign(ws_ctx)
    ws = ws_ctx.workspace
    spec = JobSpec(argv=["engine"], cwd=ws.root)
    submissions = []

    def submit(job):
        submissions.append(job.attempt_id)
        if len(submissions) == 1:
            raise SubmissionRejected("scheduler rejected the job")
        return "42"

    backend = NS(name="fake", submit=submit)
    ctx = replace(ws_ctx, backend=backend)
    with pytest.raises(SubmissionRejected, match="scheduler rejected the job"):
        _submit_recorded(ctx, spec, mandate.digest, "rejected-call")
    assert spent_under_mandates(ws, {mandate.digest}, backend, ctx.config.compute) == Spend()

    retried = _submit_recorded(ctx, spec, mandate.digest, "retry-call")
    assert len(submissions) == 2 and all(submissions)
    store = open_jobstore(ws)
    assert store.get(retried.job_id).handle == "42"
    booked = spent_under_mandates(ws, {mandate.digest}, backend, ctx.config.compute)
    assert booked == Spend(in_flight=1.0)


# --- a stage's run sized, submitted and collected on the study's ledger ------------------

#: what this machine measured of a classical engine's pace
PACE = {"engine": "gromacs", "atoms": 4, "cores": 48, "ns_per_day": 10.0}

# (the stage run, the switches its mdp turns on, the paces this machine measured, the walltime
# booked on one exclusive 48-core node). A minimisation books the template's walltime;
# dynamics its length at the measured pace scaled to the system, else at the plausible pace,
# with a margin, in the scheduler's 5-min steps. Ranks left unset fill the node.
SIZINGS = [
    ("em", "none", [], 5),
    ("nvt", "posres_posres_lig", [], 10),  # unmeasured: the plausible pace is a floor
    ("nvt", "posres_posres_lig", [PACE], 25),
    ("nvt", "posres_posres_lig", [{**PACE, "atoms": 8}], 15),  # measured on twice the atoms
]


@pytest.mark.parametrize("stage,switches,paces,minutes", SIZINGS)
def test_a_run_books_the_walltime_its_length_needs_at_the_measured_pace(
        ws_ctx, complex_system, stage, switches, paces, minutes):
    from tests.conftest import _approved, _prepared

    from myrmidon.execution.jobs import StageRunRequest, size_run
    from myrmidon.execution.pace import Pace, record_pace

    compute = ws_ctx.config.compute
    compute.cores_per_node, compute.node_exclusive = 48, True
    for pace in paces:
        record_pace(ws_ctx.config.studies_root, Pace(**pace, where="measured"))
    _approved(ws_ctx, complex_system)
    _prepared(ws_ctx, complex_system, switches, stage=stage)
    sized = size_run(ws_ctx, StageRunRequest(stage=stage))
    assert (sized.walltime_min, sized.cores) == (minutes, 48)


MD = {"name": "md", "kind": "molecular_dynamics", "ensemble": "NVT", "temperature_k": 300,
      "steps": 100}


def _qmmm_md():
    from tests.conftest import _qmmm

    return _qmmm("md")


# (the stage that starts from itself, how the backend ends its first run, whether that run
# completes, the call; whether the next run continues): it goes on from a run that left a
# state, and runs afresh after one that left nothing
FROM_ITSELF = [
    (MD, Completed(), True, {"extend_ps": 1.0}, True),
    (_qmmm_md(), Completed(), True, {"extend_ps": 1.0}, True),
    (MD, Failed(FIXTURES / "gromacs" / "mdrun_settle_crash.log"), False, {}, False),
]


@pytest.mark.parametrize("own,outcome,completed,call,continues", FROM_ITSELF,
                         ids=["classical", "coupled", "after_a_failed_run"])
def test_a_stage_that_starts_from_itself_runs_afresh_until_a_run_left_a_state(
        ws_ctx, own, outcome, completed, call, continues):
    from tests.conftest import coupled_study, prepare_and_run, wait_for

    from myrmidon.execution.jobs import StageRunRequest, size_run

    coupled_study(ws_ctx, [{**own, "starts_from": "md"}])
    ws_ctx.backend.outcomes = lambda spec: outcome
    _, first = prepare_and_run(ws_ctx, "md")
    assert (wait_for(ws_ctx, first.job_id).ok,
            size_run(ws_ctx, StageRunRequest(stage="md", **call)).continue_run) == (
        completed, continues)


def test_a_restarted_segment_hashes_the_restart_it_stages(ws_ctx):
    """What the node reads of a continued stage includes the restart staged into its directory,
    found in the ledger: an edit to the staged copy while the job waits is seen at collection."""
    from tests.conftest import REGION, coupled_study, prepare_and_run, wait_for

    from myrmidon.execution.jobs import StageRunRequest, existing_jobstore, submit_stage
    from myrmidon.execution.prepare import StagePrepareRequest, prepare_stage

    region = {"regime": "qmmm", "ensemble": "NVE", "steps": 5, "qm_region": REGION}
    coupled_study(ws_ctx, [{"name": "first", "kind": "molecular_dynamics", **region},
                           {"name": "second", "kind": "molecular_dynamics", **region}])
    _, first = prepare_and_run(ws_ctx, "first")
    wait_for(ws_ctx, first.job_id)
    assert prepare_stage(ws_ctx, StagePrepareRequest(stage="second")).ok
    second = submit_stage(ws_ctx, StageRunRequest(stage="second"))
    assert second.ok, second.summary
    spec = existing_jobstore(ws_ctx.workspace).get(second.job_id).spec
    assert any(p.endswith("RESTART") for p in spec.receipt_inputs), spec.receipt_inputs


def _unread_frames(engine, finding):
    from dataclasses import replace

    return replace(engine, scan_frames=lambda *args: (None, [finding]))


def _unread_inputs(supplied):
    def unread(engine, finding):
        from dataclasses import replace

        return replace(engine, stage_inputs=lambda *args: (supplied, [finding]))
    return unread


def _unread_job(engine, finding):
    from dataclasses import replace

    def build(*args):
        return replace(engine.build_job(*args), findings=[finding])
    return replace(engine, build_job=build)


# (what the engine could not read, whether the call is a preview): a frame history, the files
# chosen as a stage's inputs, and what its job was built from are said with the run, not
# sized or submitted as if they were read
UNREAD = [(_unread_frames, True), (_unread_inputs({}), True),
          (_unread_inputs({"trajectory": "absent.xtc"}), True), (_unread_job, False)]


@pytest.mark.parametrize("unread,preview", UNREAD,
                         ids=["frames", "inputs", "named_inputs", "job"])
def test_what_a_run_was_sized_or_built_on_and_could_not_read_is_said(
        ws_ctx, nvt_system, monkeypatch, unread, preview):
    from myrmidon.core.simulation import read_protocol
    from myrmidon.engines.reading import Unread
    from myrmidon.execution import jobs
    from myrmidon.execution.jobs import StageRunRequest, submit_stage

    _prepared_nvt(ws_ctx, nvt_system["structure"])
    engine = jobs._engine_of(read_protocol(ws_ctx.workspace).stage("nvt"))
    finding = Unread("what the run reads", 1, "{", "invalid JSON").finding("record.json")
    unread_engine = unread(engine, finding)
    monkeypatch.setattr(jobs, "_engine_of", lambda stage: unread_engine)
    obs = submit_stage(ws_ctx, StageRunRequest(stage="nvt", preview=preview))
    assert finding.details in [f.details for f in obs.findings]


# how a coupled stage is told of the snapshot it starts from
SNAPSHOT_AS = [lambda path: {"snapshot": path}, lambda path: {"inputs": {"geometry": path}}]


@pytest.mark.parametrize("named", SNAPSHOT_AS, ids=["snapshot", "inputs"])
def test_a_coupled_snapshot_is_what_the_next_stage_reads(ws_ctx, named):
    """Recorded geometry passes lineage and is staged with GEOFILE, the harness's lines no
    edit by hand; unrelated bytes refuse."""
    from tests.conftest import _qmmm, coupled_study, prepare_and_run, wait_for

    from myrmidon.core.lineage import stage_run
    from myrmidon.engines.file_origin import edit_findings
    from myrmidon.engines.mimic.cpmd_deck import has_keyword
    from myrmidon.engines.mimic.cpmd_input import parse_cpmd
    from myrmidon.execution.jobs import StageRunRequest, submit_stage
    from myrmidon.execution.prepare import StagePrepareRequest, prepare_stage

    ws = ws_ctx.workspace
    coupled_study(ws_ctx, [_qmmm("a"), _qmmm("b")])
    _, a = prepare_and_run(ws_ctx, "a")
    wait_for(ws_ctx, a.job_id)
    geometry = next(f for f in stage_run(ws, "a")[0] if f.role == "geometry")
    assert prepare_stage(ws_ctx, StagePrepareRequest(stage="b")).ok
    stranger = ws.stage("elsewhere") / "GEOMETRY"
    stranger.write_text(" 2 2 2 0 0 0\n")
    assert not submit_stage(ws_ctx, StageRunRequest(stage="b",
                                                    **named(ws.relpath(stranger)))).ok
    submitted = submit_stage(ws_ctx, StageRunRequest(stage="b", **named(geometry.path)))
    assert submitted.ok, submitted.summary
    run_input = Path(submitted.command[1])
    sections = parse_cpmd(run_input.read_text())
    restart = next(ln for ln in sections["CPMD"] if ln.strip().upper().startswith("RESTART"))
    assert (has_keyword(sections, "CPMD", "RESTART"), "GEOFILE" in restart.upper(),
            (run_input.parent / "GEOMETRY").read_bytes(),
            edit_findings(ws_ctx, ws.relpath(run_input))) == (
        True, True, ws.resolve(geometry.path).read_bytes(), [])


def test_a_coupled_stage_runs_at_the_step_settled_on_it_by_name(ws_ctx):
    """The stage's other engine's input does not hold the key, and is not held to it."""
    from tests.conftest import REGION, coupled_study

    from myrmidon.core.mandate import researcher_locks
    from myrmidon.execution.jobs import StageRunRequest, submit_stage
    from myrmidon.execution.prepare import StagePrepareRequest, prepare_stage

    coupled_study(ws_ctx, [{"name": "md", "kind": "molecular_dynamics", "regime": "qmmm",
                            "qm_region": REGION, "ensemble": "NVT", "temperature_k": 300,
                            "steps": 100}],
                  locks=[{"said": "4 au", "target": "md", "keys": {"&CPMD/TIMESTEP": 4}}])
    rules = researcher_locks(ws_ctx.workspace)
    assert prepare_stage(ws_ctx, StagePrepareRequest(stage="md"), rules=rules).ok
    submitted = submit_stage(ws_ctx, StageRunRequest(stage="md"), rules=rules)
    assert submitted.ok, submitted.summary


def test_a_job_whose_refresh_failed_is_said_as_last_known(ws_ctx, monkeypatch):
    """A scheduler that cannot be reached: the job's last observed state, when it was
    observed and why it is not fresher, and nothing collected or recorded."""
    from myrmidon.execution.jobs import JobStatusRequest, job_status_of

    observed = "2026-01-01T00:00:00+00:00"
    store = open_jobstore(ws_ctx.workspace)
    job = store.add(ws_ctx.backend.name, "42",
                    JobSpec(argv=["engine"], cwd=ws_ctx.workspace.root), meta={
                        "kind": "mimic", "observed_at": observed,
                        "backend_detail": "last backend response", "exit_signal": 9})
    store.update(job, JobState.RUNNING)

    def unavailable(handle, spec, *, timeout):
        assert 0 < timeout <= 1
        raise OSError("scheduler unavailable")

    monkeypatch.setattr(ws_ctx.backend, "poll", unavailable)
    events = len(list(ws_ctx.workspace.ledger.events()))
    obs = job_status_of(ws_ctx, JobStatusRequest(job_id=job, wait_seconds=1))
    meta = store.get(job).meta
    assert (obs.ok, obs.state, obs.record, meta["observed_at"], meta["refresh_status"],
            meta["refresh_error"], meta["backend_detail"], meta["exit_signal"]) == (
        True, "RUNNING", False, observed, "failed", "OSError: scheduler unavailable",
        "last backend response", 9)
    assert len(list(ws_ctx.workspace.ledger.events())) == events


def test_replayed_scheduled_script_keeps_its_inputs_and_standing_command(ws_ctx):
    from tests.conftest import sign, structure_mandate

    from myrmidon.core.evidence import DecisionRequest
    from myrmidon.core.studies import record_decision

    structure_mandate(ws_ctx)
    sign(ws_ctx)
    bare = {"code": "print(42)", "outputs": ["out.txt"]}
    first = _script(ws_ctx, **bare)
    replayed = _script(ws_ctx, **bare)
    assert first.ok and replayed.ok
    assert (replayed.job_id, replayed.command, replayed.provenance_id) == (
        first.job_id, first.command, first.provenance_id)
    sdk = {"code": "import myrmidon_study\nprint(myrmidon_study.open())",
           "outputs": ["out.txt"]}
    before = _script(ws_ctx, **sdk)
    assert before.ok
    decided = record_decision(ws_ctx, DecisionRequest.model_validate({
        "category": "analysis", "subject": "window", "choice": "the recorded interval",
        "by": "model",
        "basis": {"says": "The interval bounds the observed signal."}}))
    assert decided.ok
    after = _script(ws_ctx, **sdk)
    assert after.ok and before.job_id != after.job_id
    store = open_jobstore(ws_ctx.workspace)
    assert store.get(before.job_id).meta["context_sha256"] != store.get(after.job_id).meta[
        "context_sha256"]
    assert store.get(after.job_id).spec.argv == after.command


@pytest.mark.parametrize("receipt", ["staged", "alias", "backend-alias", "ambiguous"])
def test_reconciled_stage_recovers_its_original_submission_before_collection(
        ws_ctx, nvt_system, monkeypatch, receipt):
    import hashlib
    import json

    from tests.conftest import wait_for

    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.stage_run import StageRun
    from myrmidon.core.workspace import Workspace
    from myrmidon.execution import gate, jobs
    from myrmidon.execution.jobs import StageRunRequest, submit_stage
    from myrmidon.execution.prepare import StagePrepareRequest, prepare_stage
    from myrmidon.orchestration.pipeline import advance

    prepared = prepare_stage(ws_ctx, StagePrepareRequest(stage="nvt"))
    assert prepared.ok
    ws = ws_ctx.workspace
    source = ws.resolve(prepared.files["tpr"])
    alias = source.with_name("alias.tpr")
    params = StageRunRequest(stage="nvt")
    if receipt != "staged":
        alias.symlink_to(source)
        sidecar = source.with_name(source.name + ".myrmidon.json")
        alias.with_name(alias.name + ".myrmidon.json").symlink_to(sidecar)
        params = StageRunRequest(stage="nvt", inputs={"tpr": str(alias.relative_to(ws.root))})
    dispatch = ws_ctx.backend.submit
    submit = jobs.submit_job
    handles = {}

    class Interrupted(BaseException):
        pass

    def accepted(spec):
        assert not handles, "replay submitted a second allocation"
        handles[spec.attempt_id] = dispatch(spec)
        raise Interrupted

    def shared_input(ctx, spec, **kwargs):
        spec.cwd = source.parent
        spec.argv[spec.argv.index("-s") + 1] = str(alias)
        kwargs["outputs"] = [ArtifactRef.from_path(alias, "tpr", root=ws.root)]
        spec.receipt_inputs = sorted({str(ws.resolve(a.path)) for a in [
            *jobs.CALL_INPUTS.get(), *kwargs["outputs"]]})
        return submit(ctx, spec, **kwargs)

    monkeypatch.setattr(ws_ctx.backend, "submit", accepted)
    with monkeypatch.context() as initial:
        if receipt != "staged":
            initial.setattr(jobs, "submit_job", shared_input)
        if receipt == "backend-alias":
            initial.setattr(jobs, "request_identity", lambda **_: gate.request_identity(
                legacy_backend=ws_ctx.backend.name))
        with pytest.raises(Interrupted):
            submit_stage(ws_ctx, params)
    ws_ctx.workspace = Workspace.open(ws_ctx.workspace.root)
    store = open_jobstore(ws_ctx.workspace)
    job, = store.list()
    original = job.meta["event_id"]
    assert ws_ctx.workspace.ledger.get(original) is None
    if receipt != "staged":
        assert {str(alias), str(source)} <= set(job.meta["input_hashes"])
    if receipt == "ambiguous":
        staged = sorted((Path(p).name, sha) for p, sha in job.meta["input_hashes"].items()
                        if p != str(source))
        identity = [job.meta["request_key"], staged, [], None]
        key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        _, owner = store.reserve(job.backend, job.spec, job.label, job.meta, key,
                                 float("inf"), set())
        assert owner
        monkeypatch.setattr(ws_ctx.backend, "reconcile", lambda *_: pytest.fail("ambiguous lookup"))
        refused = submit_stage(ws_ctx, params)
        assert not refused.ok and refused.error.code == "JOB_RESERVATION_AMBIGUOUS"
        assert len(store.list()) == 2 and len(handles) == 1
        return
    monkeypatch.setattr(ws_ctx.backend, "reconcile", lambda key, at: handles[key])
    if receipt != "staged":
        with monkeypatch.context() as unavailable:
            unavailable.setattr(ws_ctx.backend, "reconcile", lambda key, at: None)
            pending = submit_stage(ws_ctx, params)
        assert not pending.ok and pending.job_id == job.job_id and pending.state == "UNKNOWN"
        recovered = submit_stage(ws_ctx, params)
        assert recovered.ok and recovered.job_id == job.job_id
        assert recovered.provenance_id == original
        assert store.get(job.job_id).meta["input_hashes"] == job.meta["input_hashes"]
    from myrmidon.core.lineage import COLLECTS
    from myrmidon.core.provenance import ProvenanceLedger

    append = ProvenanceLedger.append

    def interrupt_collection(ledger, event, **options):
        if f"{COLLECTS}{original}" in event.knowledge_refs:
            raise Interrupted
        return append(ledger, event, **options)

    with monkeypatch.context() as during_collection:
        during_collection.setattr(ProvenanceLedger, "append", interrupt_collection)
        with pytest.raises(Interrupted):
            advance(ws_ctx, wait_seconds=5)
    ws_ctx.workspace = Workspace.open(ws_ctx.workspace.root)
    assert open_jobstore(ws_ctx.workspace).get(job.job_id).meta["collected"]
    wait_for(ws_ctx, job.job_id)
    assert advance(ws_ctx).status == "complete"
    run = StageRun.of(ws_ctx.workspace, "nvt")
    assert run.root_submission == original and run.segments[-1].collection
    assert ws_ctx.workspace.ledger.get(original).params["stage"] == "nvt"
    assert len(open_jobstore(ws_ctx.workspace).list()) == len(handles) == 1


@pytest.mark.parametrize("candidate,continue_run,code", [
    ("recorded", True, None),
    ("modified", True, "STAGE_CHECKPOINT_CHANGED"),
    ("different", True, None),
    ("different", False, None),
    ("unreadable", True, "CPT_UNREADABLE"),
])
def test_an_automatic_continuation_requires_the_latest_recorded_checkpoint(
    ws_ctx, nvt_ran_once, monkeypatch, candidate, continue_run, code,
):
    """The harness continues only from the checkpoint the latest collection recorded; a
    checkpoint the caller names runs, with its origin on the record."""
    from myrmidon.core.stage_run import StageRun
    from myrmidon.engines.gromacs import run
    from myrmidon.execution.jobs import StageRunRequest, submit_stage

    ws = ws_ctx.workspace
    recorded = StageRun.of(ws, "nvt")
    checkpoint = recorded.file("checkpoint")
    path = ws.resolve(checkpoint.path)
    inputs = {}
    if candidate == "modified":
        path.write_bytes(b"checkpoint replaced since collection")
    elif candidate == "different":
        different = path.with_name("another.cpt")
        different.write_bytes(path.read_bytes())
        inputs["checkpoint"] = ws.relpath(different)
        side = path.with_name(path.name + ".myrmidon.json")
        side.with_name("another.cpt.myrmidon.json").write_bytes(side.read_bytes())
    elif candidate == "unreadable":
        monkeypatch.setattr(run, "checkpoint_output_names", lambda *_: [])
    ws_ctx.process.answer("gromacs", "convert-tpr", writes={"-o": "extended run input"})

    result = submit_stage(ws_ctx, StageRunRequest(stage="nvt", continue_run=continue_run,
                                                  inputs=inputs))
    assert (result.ok, result.error.code if result.error else None) == (code is None, code)
    assert len(open_jobstore(ws).list()) == (2 if code is None else 1)
    if result.ok:
        event = ws.ledger.get(result.provenance_id)
        source = next(f for f in event.findings if f.id == "STAGE_CHECKPOINT_SOURCE")
        assert source.details == ({"path": inputs["checkpoint"], "named": True,
                                   "latest_collection": "STAGE_CHECKPOINT_UNRECORDED"}
                                  if inputs else {
            "path": checkpoint.path, "sha256": checkpoint.sha256,
            "submission": recorded.segments[-1].submission,
            "collection": recorded.segments[-1].collection,
        })
        assert event.params["continue_run"] is True


@pytest.mark.parametrize("effective, share, reason", [
    (100, 0.3, None),
    (120, None, "conflicting_booking"),
])
def test_passive_job_status_reports_the_scheduler_clock_without_a_progress_reader(
        ws_ctx, monkeypatch, effective, share, reason):
    from datetime import UTC, datetime

    from myrmidon.core.observation import model_view
    from myrmidon.execution.backend import JobStatus
    from myrmidon.execution.jobs import JobStatusRequest, job_status_of

    store = open_jobstore(ws_ctx.workspace)
    job = store.add(ws_ctx.backend.name, "handle",
                    JobSpec(argv=["script"], cwd=ws_ctx.workspace.root), meta={"kind": "script"})
    sample = JobStatus(state=JobState.RUNNING, execution_s=30, requested_limit_s=100,
                       effective_limit_s=effective, observed_at=datetime.now(UTC).isoformat(),
                       source="squeue", native_state="RUNNING")
    monkeypatch.setattr(ws_ctx.backend, "poll", lambda *args: sample)
    obs = job_status_of(ws_ctx, JobStatusRequest(job_id=job))
    assert obs.ok and obs.progress is None and obs.watch is None
    clock = model_view(obs)["data"]["scheduler"]
    assert (clock["execution_s"], clock["requested_limit_s"], clock["effective_limit_s"],
            clock["source"], clock["observed_at"]) == (30, 100, effective, "squeue",
                                                       sample.observed_at)
    # The share runs on from the poll's execution time to the moment of the look.
    assert (clock.get("elapsed_share"), clock.get("elapsed_share_unavailable_reason")) == (
        pytest.approx(share, abs=0.01) if share else None, reason)


def test_job_status_projects_structured_progress_from_the_live_clock(ws_ctx, monkeypatch):
    from datetime import UTC, datetime

    from myrmidon.core.observation import DeliveryBudget, delivery_view
    from myrmidon.execution.backend import JobStatus
    from myrmidon.execution.jobs import JobStatusRequest, job_status_of, submit_job

    spec = JobSpec(argv=["gmx", "mdrun"], cwd=ws_ctx.workspace.root)
    log = spec.cwd / "md.log"
    log.write_text("Input Parameters:\n   init-step = 0\n   nsteps = 500\n"
                   "           Step           Time\n          500        1.00000\n")
    offset = log.stat().st_size

    def launched(spec):
        with log.open("a") as out:
            out.write("Input Parameters:\n   init-step = 0\n   nsteps = 50\n"
                      "           Step           Time\n            0        0.00000\n")
        return "handle"

    poll = JobStatus(state=JobState.RUNNING, source="squeue", native_state="RUNNING",
                     requested_limit_s=100, effective_limit_s=100)

    def poll_backend(*args):
        poll.observed_at = datetime.now(UTC).isoformat()
        return poll

    monkeypatch.setattr(ws_ctx.backend, "submit", launched)
    monkeypatch.setattr(ws_ctx.backend, "poll", poll_backend)
    submitted = submit_job(ws_ctx, spec, kind="gromacs", label="stage:run")
    request = JobStatusRequest(job_id=submitted.job_id)
    first = job_status_of(ws_ctx, request)
    assert (first.progress.step, first.progress.start_offset) == (0, offset)
    assert "0 of 50 steps this attempt" in first.summary

    poll.execution_s = 9
    idle = job_status_of(ws_ctx, request)
    assert idle.progress.step == 0 and idle.progress.seconds_per_step is None

    with log.open("a") as out:
        out.write("           Step           Time\n           10        0.02000\n")
    poll.execution_s = 10
    second = job_status_of(ws_ctx, request)
    assert second.progress.seconds_per_step is second.progress.projected_additional_steps is None

    with log.open("a") as out:
        out.write("           Step           Time\n           20        0.04000\n")
    poll.execution_s = 30
    third = job_status_of(ws_ctx, request)
    third.summary += " details" * 1000
    payload = delivery_view(third, budget=DeliveryBudget(limit=4000, unit="characters"),
                            unkept="This view omits some summary text.")
    progress = payload["data"]["progress"]
    assert progress["attempt_id"] == submitted.job_id
    assert (progress["step"], progress["seconds_per_step"],
            progress["projected_additional_steps"]) == (20, 2, 30)
    assert "summary" in payload["omitted_fields"]


@pytest.mark.parametrize("scenario", [
    "accepted", "refused", "unknown",
    "interrupted_dispatch", "further_progress", "sparse_log",
    "approval_changed", "readerless", "default_terms",
])
def test_a_long_active_wait_checks_terms_before_its_deadline_and_inspection_is_passive(
    ws_ctx, monkeypatch, scenario,
):
    from concurrent.futures import ThreadPoolExecutor
    from datetime import UTC, datetime, timedelta

    from tests.conftest import sign, structure_mandate

    from myrmidon.core.workspace import Workspace
    from myrmidon.execution import collect, jobs
    from myrmidon.execution.backend import CancelResult, JobStatus
    from myrmidon.execution.jobs import JobStatusRequest, job_status_of

    class Interrupted(BaseException):
        pass

    # A mandate that states no watch terms is watched under the defaults.
    stated = {} if scenario == "default_terms" else {
        "watch": {"wake_no_step_share": 0.1, "cancel_no_step_share": 0.25}}
    mandate, pinned = structure_mandate(ws_ctx, **stated)
    sign(ws_ctx)
    store = open_jobstore(ws_ctx.workspace)
    spec = JobSpec(argv=["engine"], cwd=ws_ctx.workspace.root)
    kind = {"readerless": "watch-test", "sparse_log": "gromacs"}.get(scenario, "mimic")
    log = spec.cwd / (spec.stdout if kind == "mimic" else "md.log")
    job, reserved = store.reserve(
        ws_ctx.backend.name, spec, "stage:run",
        {"kind": kind, "mandate": mandate.digest, "core_h_estimate": 1.0},
        "run", 10, {mandate.digest},
    )
    assert reserved
    if kind != "watch-test":
        store.set_meta(job, progress_origin=collect.progress_origin(store.get(job)))
    if kind == "mimic":
        log.write_text(" PROGRAM CPMD STARTED\n BORN-OPPENHEIMER MOLECULAR DYNAMICS\n"
                       "        INFR         GEMAX            ETOT         DETOT     TCPU\n"
                       "           1     5.153E-05      -36.530293     0.000E+00    31.66\n")
    elif scenario == "sparse_log":
        log.write_text("Input Parameters:\n   init-step = 0\n   nsteps = 50\n   nstlog = 10\n"
                       "           Step           Time\n            0        0.00000\n")
    store.attach(job, "handle")
    request = JobStatusRequest(job_id=job)
    clock = NS(seconds=9.95, sleeps=[])
    start = datetime(2000, 1, 1, tzinfo=UTC)
    sends, polls = [], []
    terminal = False

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return (start + timedelta(seconds=clock.seconds)).astimezone(tz)

    def sleep(seconds):
        clock.sleeps.append(seconds)
        clock.seconds += seconds

    def poll(handle, spec, *, timeout=60):
        polls.append(timeout)
        if clock.seconds == 25 and polls.count(5.0) == 2:
            if scenario == "further_progress":
                with log.open("a") as out:
                    out.write("        SUBSYSTEM TEMPERATURES:\n        T(QM) = 300.0\n"
                              "         1     0.4     -44.61965     -44.61750   0.577E-04"
                              "   70.59\n")
            elif scenario == "approval_changed":
                pinned.write_text("changed system\n")
        if terminal:
            return JobStatus(state=JobState.CANCELLED)
        return JobStatus(state=JobState.RUNNING, execution_s=clock.seconds, requested_limit_s=100,
                         effective_limit_s=100, observed_at=Clock.now(UTC).isoformat())

    def cancel(handle, spec):
        sends.append(handle)
        if len(sends) == 2:
            return CancelResult(disposition="accepted", message="Retry accepted.")
        # A second driver must not prompt while the first is still dispatching.
        with ThreadPoolExecutor(max_workers=1) as pool:
            concurrent = pool.submit(job_status_of, ws_ctx, request, active=True).result(5)
        assert not (concurrent.watch or {}).get("pending")
        assert len(polls) == 2
        if scenario == "interrupted_dispatch":
            raise Interrupted
        return CancelResult(disposition=scenario, message="Scheduler reply.")

    monkeypatch.setattr(jobs, "datetime", Clock)
    monkeypatch.setattr(collect, "datetime", Clock)
    monkeypatch.setattr(jobs, "time", NS(monotonic=lambda: clock.seconds, sleep=sleep))
    monkeypatch.setattr(ws_ctx.backend, "poll", poll)
    monkeypatch.setattr(ws_ctx.backend, "cancel", cancel)
    monkeypatch.setitem(collect._COLLECTORS, kind, lambda *_: jobs.Observation(
        ok=False, summary="Job cancelled."))

    active = job_status_of(ws_ctx, request.model_copy(update={"wait_seconds": 30}))
    if scenario == "readerless":
        assert active.watch["unavailable"] == {
            "wake_no_step_share": "no_progress_reader",
            "cancel_no_step_share": "no_progress_reader",
        }
        assert active.watch["pending"] is None and not sends
        return

    if scenario == "sparse_log":
        reason = active.progress.facts["current_step"].unavailable_reason
        assert reason and reason in active.summary
        assert active.progress.initial_step == active.progress.step == 0
        assert active.progress.steps_completed == 0
        # The last report's count is a lower bound: it neither wakes nor cancels.
        assert active.watch["unavailable"] == dict.fromkeys(
            ("wake_no_step_share", "cancel_no_step_share"), reason)
        assert active.watch["pending"] is None
        assert not sends and store.cancellation(job) is None
        return

    wake = active.watch["pending"]
    assert clock.seconds == pytest.approx(10.05)
    assert len(clock.sleeps) == 1
    assert (wake["action"], wake["terms"]) == ("wake", ["wake_no_step_share"])
    assert active.progress.steps_completed == 0 and active.progress.inner.iteration == 1
    assert "cancel_no_step_share" not in active.watch["unavailable"]
    notification, = jobs.watch_records(ws_ctx.workspace, job_id=job)
    assert notification["evidence"]["progress"] == wake["evidence"]["progress"]
    assert wake["evidence"]["rules_source"] == ("mandate" if stated else "defaults")
    if not stated:
        return
    assert wake["evidence"]["progress"]["steps_completed"] == 0
    ws_ctx.workspace = Workspace.open(ws_ctx.workspace.root)
    assert open_jobstore(ws_ctx.workspace).pending_watch(job) == wake
    assert job_status_of(ws_ctx, request, active=True).watch["pending"] == wake
    awaiting_reply = scenario in ("accepted", "refused", "unknown")
    if not awaiting_reply:
        assert store.ack_watch(job, wake["event_id"])
        assert store.pending_watch(job) is None

    clock.seconds = 25
    passive = job_status_of(ws_ctx, request)
    assert passive.watch is None and not sends and store.cancellation(job) is None
    polls.clear()
    if awaiting_reply:
        observed = job_status_of(ws_ctx, request, active=True)
        ws_ctx.workspace = Workspace.open(ws_ctx.workspace.root)
        earlier, stop = jobs.watch_records(ws_ctx.workspace, job_id=job)
        assert earlier["state"] == "superseded" and earlier["delivered_at"] is None
        assert stop["action"] == "cancel" and stop["delivered_at"] is None
        assert stop["cancellation"]["status"] == (
            "pending" if scenario == "accepted" else scenario)
        assert sends == ["handle"]
        replay = job_status_of(ws_ctx, request, active=True)
        assert observed.watch["pending"] == replay.watch["pending"]
        if scenario == "accepted":
            assert replay.watch["pending"] is None
            assert replay.cancellation_status == "pending"
            assert stop["state"] == "requested"
        else:
            assert replay.watch["pending"]["event_id"] == stop["event_id"]
            token = jobs.WATCH_CANCEL_EVENT.set((job, stop["event_id"]))
            try:
                retry = jobs.cancel_job(ws_ctx, jobs.JobRequest(job_id=job))
                assert retry.cancellation_dispatched and retry.cancellation_status == "pending"
                repeated = jobs.cancel_job(ws_ctx, jobs.JobRequest(job_id=job))
                assert not repeated.cancellation_dispatched
            finally:
                jobs.WATCH_CANCEL_EVENT.reset(token)
            assert sends == ["handle", "handle"]
            assert store.ack_watch(job, stop["event_id"])
        assert store.pending_watch(job) is None
        terminal = True
        assert job_status_of(ws_ctx, request, active=True).cancellation_status == "confirmed"
        assert store.pending_watch(job) is None
        earlier, stop = jobs.watch_records(ws_ctx.workspace, job_id=job)
        assert earlier["state"] == "superseded"
        assert stop["state"] == ("superseded" if scenario == "accepted" else "delivered")
        assert stop["cancellation"]["confirmed"]
    elif scenario == "interrupted_dispatch":
        with pytest.raises(Interrupted):
            job_status_of(ws_ctx, request, active=True)
        ws_ctx.workspace = Workspace.open(ws_ctx.workspace.root)
        replay = job_status_of(ws_ctx, request, active=True).watch["pending"]
        assert replay["terms"] == ["cancel_no_step_share"]
        assert store.cancellation(job).observation_ref == replay["event_id"]
        assert store.cancellation(job).result is None
        assert sends == ["handle"]
        terminal = True
        assert job_status_of(ws_ctx, request, active=True).cancellation_status == "confirmed"
        assert store.pending_watch(job) is None
    else:
        observed = job_status_of(ws_ctx, request, active=True)
        assert len(polls) == 2
        assert not sends and store.cancellation(job) is None and store.pending_watch(job) is None
        if scenario == "further_progress":
            assert observed.progress.steps_completed == 1
        else:
            assert observed.watch is None


def test_a_watched_wait_asks_a_batch_scheduler_once_a_minute_and_samples_only_running_jobs(
        ws_ctx, monkeypatch):
    from datetime import UTC, datetime, timedelta

    from tests.conftest import sign, structure_mandate

    from myrmidon.execution import collect, jobs
    from myrmidon.execution.backend import JobStatus
    from myrmidon.execution.jobs import JobStatusRequest, job_status_of

    mandate, _ = structure_mandate(ws_ctx)  # states no terms: the defaults apply
    sign(ws_ctx)
    monkeypatch.setattr(ws_ctx.backend, "name", "slurm")
    store = open_jobstore(ws_ctx.workspace)
    job, _ = store.reserve("slurm", JobSpec(argv=["engine"], cwd=ws_ctx.workspace.root),
                           "stage:run", {"kind": "mimic", "mandate": mandate.digest,
                                         "core_h_estimate": 1.0}, "run", 10, {mandate.digest})
    store.attach(job, "handle")
    clock = NS(seconds=0.0)
    start = datetime(2000, 1, 1, tzinfo=UTC)
    polls, reads = [], []

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return (start + timedelta(seconds=clock.seconds)).astimezone(tz)

    def poll(handle, spec, *, timeout=60):
        polls.append(clock.seconds)
        queued = clock.seconds < 300
        return JobStatus(state=JobState.QUEUED if queued else JobState.RUNNING,
                         execution_s=None if queued else clock.seconds - 300,
                         requested_limit_s=3600, effective_limit_s=3600,
                         observed_at=Clock.now(UTC).isoformat())

    def progress(record, *, for_watch=False):
        reads.append((clock.seconds, for_watch))
        return None, ""

    monkeypatch.setattr(jobs, "datetime", Clock)
    monkeypatch.setattr(jobs, "time", NS(monotonic=lambda: clock.seconds,
                                         sleep=lambda s: setattr(clock, "seconds",
                                                                 clock.seconds + s)))
    monkeypatch.setattr(ws_ctx.backend, "poll", poll)
    monkeypatch.setattr(collect, "run_progress", progress)
    job_status_of(ws_ctx, JobStatusRequest(job_id=job, wait_seconds=600))
    gaps = [later - earlier for earlier, later in zip(polls, polls[1:], strict=False)]
    assert len(polls) >= 9 and min(gaps) == pytest.approx(60)
    assert not any(watch for at, watch in reads if at < 300)
    assert any(watch for at, watch in reads if at >= 300)


@pytest.mark.parametrize("second_batch", [[2], [3, 4]], ids=["continuous", "missing-step-2"])
def test_passive_polls_leave_new_temperature_samples_for_the_active_driver(
    ws_ctx, monkeypatch, second_batch,
):
    from datetime import UTC, datetime

    from tests.conftest import sign, structure_mandate

    from myrmidon.execution import collect
    from myrmidon.execution.backend import JobStatus
    from myrmidon.execution.jobs import JobStatusRequest, job_status_of

    mandate, pinned = structure_mandate(ws_ctx, watch={"wake_qm_temperature": {
        "reference": "fixed", "reference_k": 300.0, "deviation_k": 20.0,
        "consecutive_samples": 2,
    }})
    sign(ws_ctx)
    store = open_jobstore(ws_ctx.workspace)
    spec = JobSpec(argv=["engine"], cwd=ws_ctx.workspace.root, stdout="run.log")
    job, reserved = store.reserve(
        ws_ctx.backend.name, spec, "stage:run",
        {"kind": "mimic", "mandate": mandate.digest, "core_h_estimate": 1.0},
        "run", 10, {mandate.digest},
    )
    assert reserved
    store.set_meta(job, progress_origin=collect.progress_origin(store.get(job)))
    store.attach(job, "handle")
    monkeypatch.setattr(ws_ctx.backend, "poll", lambda *_, **__: JobStatus(
        state=JobState.RUNNING, observed_at=datetime.now(UTC).isoformat()))
    request = JobStatusRequest(job_id=job)
    log = spec.cwd / spec.stdout
    log.write_text(" PROGRAM CPMD STARTED\n")
    read = collect.run_progress

    def read_with_passive_poll(record, *, for_watch=False):
        sample = read(record, for_watch=for_watch)
        if for_watch:
            assert job_status_of(ws_ctx, request).watch is None
            if first_step == 2:  # the pin changes after the watch terms were read
                pinned.write_text("changed system\n")
        return sample

    monkeypatch.setattr(collect, "run_progress", read_with_passive_poll)

    for first_step, samples in ((1, [1]), (2, second_batch)):
        with log.open("a") as out:
            for step in range(first_step, samples[-1] + 1):
                if step in samples:
                    out.write("        T(QM) = 350.0\n")
                out.write(f"{step:10}     0.4     -44.61965     -44.61750   0.577E-04   70.59\n")
        passive = job_status_of(ws_ctx, request)
        assert [sample.step for sample in passive.progress.temperature_samples] == samples
        assert passive.watch is None
        active = job_status_of(ws_ctx, request, active=True)
        assert [sample.step for sample in active.progress.temperature_samples] == samples
        assert bool(active.progress.sample_gap) == (first_step not in samples)
        assert bool(active.watch["pending"]) == (first_step == 2)

    wake = active.watch["pending"]
    assert wake["terms"] == ["wake_qm_temperature"]
    assert wake["evidence"]["rules_source"] == "mandate"
    assert wake["evidence"]["core_h_remaining"] == 9
    assert wake["evidence"]["temperature"]["consecutive_samples"] == 2
    assert wake["evidence"]["temperature"]["step"] == second_batch[-1]


def test_a_collected_job_states_what_its_stage_ended_at(ws_ctx, nvt_system):
    """A completed stage's status states the values its engine names first of such a run,
    as the run's log holds them; a later look at the collected job states the same."""
    from tests.conftest import prepare_and_run, wait_for

    from myrmidon.core.tool import REGISTRY
    from myrmidon.engines.facts import engine_log, headline_values
    from myrmidon.execution.jobstore import open_jobstore

    _, run = prepare_and_run(ws_ctx, "nvt", {"structure": nvt_system["structure"]})
    first = wait_for(ws_ctx, run.job_id)
    log = engine_log(open_jobstore(ws_ctx.workspace).get(run.job_id))
    stated = headline_values(log.read_text(), "molecular_dynamics", "NVT", log=log).value
    again = REGISTRY.call("job_status", ws_ctx, {"job_id": run.job_id})
    assert stated and first.stage_end == again.stage_end == [
        {"label": label, "value": value, "unit": unit} for label, value, unit in stated]


#: (how a stage's run in the session ends; its state, and whether its collection succeeded)
IN_SESSION = [
    pytest.param(Completed(elapsed_s=360), "COMPLETED", True, id="completed"),
    pytest.param(Failed(Path(__file__).parents[2] / "fixtures" / "gromacs"
                        / "mdrun_settle_crash.log"), "FAILED", False, id="failed"),
    pytest.param(TimedOut(), "TIMEOUT", False, id="timed-out"),
]


@pytest.mark.parametrize("outcome,state,ok", IN_SESSION)
def test_a_stage_that_fits_the_session_runs_there_and_is_collected_as_a_job(
        ws_ctx, nvt_system, outcome, state, ok):
    """A run within the session's envelope runs before the call returns, on a job record
    that says where it ran and what it was billed; its collection, the stage's run and a
    second attempt after a failure read it as they read a job's."""
    from myrmidon.core.provenance import collection_event_id
    from myrmidon.core.stage_run import StageRun
    from myrmidon.core.tool import REGISTRY

    ws = ws_ctx.workspace
    ws_ctx.backend.outcomes = lambda spec: outcome
    _prepared_nvt(ws_ctx, nvt_system["structure"])
    run = REGISTRY.call("stage_run", ws_ctx, {"stage": "nvt", "cores": 1, "walltime_min": 2})
    record = open_jobstore(ws).get(run.job_id)
    assert (run.ok, run.placement, run.state, record.state.value, record.meta["placement"],
            record.meta["booking"]["billed_cores"], record.meta["core_h_estimate"]) == (
        True, "session", state, state, "session", 1, 0.034)
    assert record.meta["core_h_billed"] == run.core_h_actual == (
        0.1 if state == "COMPLETED" else 0.0 if state == "FAILED" else 0.034)
    collected = REGISTRY.call("job_status", ws_ctx, {"job_id": run.job_id})
    last = StageRun.all(ws, "nvt", include_failed=True)[-1]
    assert (collected.ok, last.root_submission, last.segments[-1].collection,
            last.status) == (ok, run.provenance_id, collection_event_id(run.job_id),
                             "collected" if ok else "failed")
    if state == "FAILED":
        again = REGISTRY.call("stage_run", ws_ctx,
                              {"stage": "nvt", "cores": 1, "walltime_min": 2})
        assert (again.ok, again.placement, again.job_id != run.job_id) == (True, "session", True)


def test_a_stage_beyond_the_session_envelope_is_submitted_as_a_job(ws_ctx, nvt_system):
    """Above the envelope's minutes the same call is a job: queued, priced by the machine,
    and its record names no placement."""
    from myrmidon.core.tool import REGISTRY

    _prepared_nvt(ws_ctx, nvt_system["structure"])
    run = REGISTRY.call("stage_run", ws_ctx, {"stage": "nvt", "cores": 1, "walltime_min": 6})
    record = open_jobstore(ws_ctx.workspace).get(run.job_id)
    assert (run.ok, run.state, "placement" in record.meta, record.state) == (
        True, "QUEUED", False, JobState.QUEUED)


def test_a_walk_books_the_gpu_stage_even_within_the_session_envelope(ws_ctx):
    from tests.conftest import (
        GROMACS_FIXTURES,
        NVT_STAGE,
        approved_study,
        compiles,
        planted_complex,
    )

    from myrmidon.core.simulation import read_protocol
    from myrmidon.execution.jobs import StageRunRequest, submit_stage
    from myrmidon.orchestration.pipeline import run_through

    ctx = ws_ctx
    ctx.config.session.max_minutes = 60
    ctx.config.compute = ComputeDefaults(gpu_partition="accelerated", partitions={
        "accelerated": {"cores_per_node": 1, "gpus_per_node": 1, "billed_per_node_h": 8,
                        "gpu": {"ranks_per_gpu": 1, "threads_per_rank": 1}}})
    files = planted_complex(ctx)
    compiles(ctx.process, GROMACS_FIXTURES / "grompp_pp_complex_none.top")
    approved_study(ctx, files["structure"], files["topology"], [
        NVT_STAGE, {**NVT_STAGE, "name": "sample", "gpus": 1}])
    walk = run_through(ctx, StageRunRequest(stage="nvt", through="sample"),
                       read_protocol(ctx.workspace))
    assert walk.ok, walk.summary
    cpu, gpu = open_jobstore(ctx.workspace).list()
    assert (cpu.meta["placement"], cpu.spec.resources.gpus, "placement" in gpu.meta,
            gpu.spec.resources.gpus, gpu.spec.resources.partition) == (
        "session", 0, False, 1, "accelerated")
    for request in (StageRunRequest(stage="sample", preview=True),
                    StageRunRequest(stage="sample", continue_run=True)):
        assert request.sized(ctx).resources().gpus == 1
    for override in ({"partition": "other"}, {"gpus": 0}, {"cores": 2}):
        conflict = submit_stage(ctx, StageRunRequest(stage="sample", **override))
        assert conflict.error.code == "STAGE_GPU_REQUEST"
    assert len(open_jobstore(ctx.workspace).list()) == 2


def test_a_coupled_engine_cannot_book_a_gpu_stage(ws_ctx):
    from tests.conftest import REGION, coupled_study

    from myrmidon.execution.jobs import StageRunRequest, submit_stage

    ws_ctx.config.compute = ComputeDefaults(gpu_partition="accelerated", partitions={
        "accelerated": {"cores_per_node": 8, "gpus_per_node": 1, "billed_per_node_h": 8,
                        "gpu": {"ranks_per_gpu": 1, "threads_per_rank": 1}}})
    coupled_study(ws_ctx, [{"name": "md", "kind": "molecular_dynamics", "regime": "qmmm",
                            "ensemble": "NVE", "steps": 5, "qm_region": REGION, "gpus": 1}])
    result = submit_stage(ws_ctx, StageRunRequest(stage="md"))
    assert result.error.code == "STAGE_GPU_REQUEST"
    assert not open_jobstore(ws_ctx.workspace).list()


@pytest.mark.parametrize("recover", [False, True])
def test_a_gpu_run_keeps_its_booking_on_continuation_or_recovery(ws_ctx, recover):
    from dataclasses import replace

    from tests.conftest import (
        GROMACS_FIXTURES,
        NVT_STAGE,
        approved_study,
        compiles,
        planted_complex,
        prepare_and_run,
        wait_for,
    )

    from myrmidon.core.tool import RecoveryAssignment
    from myrmidon.execution.jobs import StageRunRequest, submit_stage

    ctx = ws_ctx
    ctx.config.compute = ComputeDefaults(gpu_partition="accelerated", partitions={
        "accelerated": {"cores_per_node": 8, "gpus_per_node": 2, "billed_per_node_h": 24,
                        "gpu": {"ranks_per_gpu": 1, "threads_per_rank": 2,
                                "offload": {"nb": "gpu"}}}})
    files = planted_complex(ctx)
    compiles(ctx.process, GROMACS_FIXTURES / "grompp_pp_complex_none.top")
    held = approved_study(ctx, files["structure"], files["topology"], [{**NVT_STAGE, "gpus": 2}])
    ctx.backend.outcomes = lambda spec: TimedOut()
    _, first = prepare_and_run(ctx, "nvt")
    assert not wait_for(ctx, first.job_id).ok
    ctx.backend.outcomes = lambda spec: Completed(elapsed_s=300)
    if recover:
        assignment = RecoveryAssignment("nvt", first.provenance_id, held.digest, lambda: "")
        ctx = replace(ctx, recovery=assignment)
    else:
        ctx.process.answer("gromacs", "convert-tpr", writes={"-o": "extended run input"})
    next_run = submit_stage(ctx, StageRunRequest(stage="nvt", continue_run=not recover))
    assert next_run.ok, next_run.summary
    assert wait_for(ctx, next_run.job_id).ok
    original, resumed = open_jobstore(ctx.workspace).list()
    for job in (original, resumed):
        res, argv = job.spec.resources, job.spec.argv
        assert (res.partition, res.gpus, res.ntasks, res.cpus_per_task,
                argv[argv.index("-nb") + 1]) == ("accelerated", 2, 2, 2, "gpu")
    assert ("-cpi" in resumed.spec.argv, "-append" in resumed.spec.argv,
            resumed.meta["core_h_billed"]) == (not recover, not recover, 2)


#: (the backend, how the job ended, seconds since it was first seen ended, what brings its
#: output into view: a reopened directory, a pause or nothing; whether it is collected, and
#: the seconds the collection paused)
LATE_OUTPUTS = [
    pytest.param("slurm", JobState.COMPLETED, 0, 0, "reopen", True, 0, id="stale-listing"),
    pytest.param("slurm", JobState.COMPLETED, 0, 0, "pause", True, 0.5, id="late-write"),
    pytest.param("slurm", JobState.COMPLETED, 0, 0, None, False, 10, id="never-written"),
    pytest.param("slurm", JobState.COMPLETED, 0, 3600, None, False, 0, id="looked-at-later"),
    pytest.param("slurm", JobState.FAILED, 1, 0, "reopen", False, 0, id="failed"),
    pytest.param("slurm", JobState.COMPLETED, 1, 0, "reopen", False, 0, id="nonzero-exit"),
    pytest.param("local", JobState.COMPLETED, 0, 0, "reopen", False, 0, id="same-host"),
]


@pytest.mark.parametrize("backend,state,exit_code,age_s,shown_by,ok,paused", LATE_OUTPUTS)
def test_a_completed_jobs_missing_output_is_looked_for_again_within_a_bound(
        ws_ctx, monkeypatch, backend, state, exit_code, age_s, shown_by, ok, paused):
    """A file written on a compute node can be absent from this host's cached view of its
    directory just after the job completes; one never written is still reported."""
    import os
    from datetime import UTC, datetime, timedelta

    from myrmidon.core.observation import Observation, failed
    from myrmidon.execution import collect
    from myrmidon.execution.jobstore import JobRecord

    cwd = ws_ctx.workspace.stage("run")
    output, slept, scandir = cwd / "run.gro", [], os.scandir

    def shows(by):
        if by == shown_by:
            output.write_text("written\n")

    def reopened(path):
        shows("reopen")
        return scandir(path)

    def sleep(seconds):
        slept.append(seconds)
        shows("pause")

    def read(ctx, record, state, exit_code):
        if output.is_file():
            return Observation(ok=True, summary="read")
        return failed("OUTPUT_MISSING", "missing", "", collection_pending=True)

    monkeypatch.setitem(collect._COLLECTORS, "late", read)
    monkeypatch.setattr(collect.os, "scandir", reopened)
    monkeypatch.setattr(collect.time, "sleep", sleep)
    ended = (datetime.now(UTC) - timedelta(seconds=age_s)).isoformat()
    record = JobRecord(job_id="job", backend=backend, handle="1", state=state,
                       spec=JobSpec(argv=["engine"], cwd=cwd), submitted_at=ended,
                       finished_at=ended, exit_code=exit_code, label="", meta={"kind": "late"})
    found = collect.collect_job(ws_ctx, record, state, exit_code)
    assert (found.ok, bool(found.collection_pending)) == (ok, not ok)
    assert sum(slept) == pytest.approx(paused, abs=0.1)
