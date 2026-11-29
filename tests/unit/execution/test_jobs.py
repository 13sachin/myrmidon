"""Which backend holds a job, what an ended job was billed, and what a study's jobs hold
against its ceiling."""

from types import SimpleNamespace as NS

import pytest

from myrmidon.config import ComputeDefaults
from myrmidon.core.observation import JobState
from myrmidon.execution.accounting import spec_core_h
from myrmidon.execution.backend import JobSpec, Resources
from myrmidon.execution.jobs import Spend, billed_core_h, booked_on, spent_under_mandates
from myrmidon.execution.jobstore import open_jobstore
from myrmidon.execution.local import LocalBackend
from myrmidon.execution.simulated import Completed, SimulatedBackend


def test_a_simulated_job_is_held_by_a_simulated_backend_in_any_session():
    assert isinstance(booked_on(LocalBackend(), NS(backend="simulated")), SimulatedBackend)


# What a study's jobs hold against its ceiling: a job booked for 5 minutes on 128 cores
# (10.667 core-h at a rate of 1), on the simulated backend, under one mandate
DIGEST = "d" * 64
COMPUTE = ComputeDefaults()


def _booked(tmp_path, outcome, polls: int):
    """The job, its store and its backend after ``polls`` polls recorded in the store."""
    backend = SimulatedBackend(lambda spec: outcome, writers=[lambda spec, outcome: 0])
    spec = JobSpec(argv=["engine", "run"], cwd=tmp_path / "run",
                   resources=Resources(ntasks=128, walltime_min=5))
    handle = backend.submit(spec)
    store = open_jobstore(NS(state_dir=tmp_path))
    job = store.add(backend.name, handle, spec,
                    meta={"mandate": DIGEST, "core_h_estimate": spec_core_h(spec, COMPUTE)})
    for _ in range(polls):
        status = backend.poll(handle, spec)
        store.update(job, status.state, status.exit_code)
    return job, store, backend


def test_a_job_booked_for_5_minutes_that_ran_18_s_holds_what_it_was_billed(tmp_path):
    _, _, backend = _booked(tmp_path, Completed(elapsed_s=18), polls=2)
    spent = spent_under_mandates(NS(state_dir=tmp_path), {DIGEST}, backend, COMPUTE)
    assert spent == Spend(used=0.64, in_flight=0.0)


def test_a_job_in_flight_holds_its_booking(tmp_path):
    _, _, backend = _booked(tmp_path, Completed(elapsed_s=18), polls=1)
    spent = spent_under_mandates(NS(state_dir=tmp_path), {DIGEST}, backend, COMPUTE)
    assert spent == Spend(used=0.0, in_flight=10.667)


def test_an_ended_job_whose_billing_is_not_known_holds_its_booking(tmp_path):
    job, store, backend = _booked(tmp_path, Completed(elapsed_s=18), polls=0)
    store.update(job, JobState.COMPLETED, 0)  # ended, and nothing accounts its time yet
    spent = spent_under_mandates(NS(state_dir=tmp_path), {DIGEST}, backend, COMPUTE)
    assert spent == Spend(used=10.667, in_flight=0.0)


def test_a_jobs_billing_is_recorded_on_it_once_known(tmp_path):
    job, store, backend = _booked(tmp_path, Completed(elapsed_s=18), polls=2)
    billed_core_h(store, store.get(job), backend, COMPUTE)
    assert billed_core_h(store, store.get(job), None, COMPUTE) == 0.64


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

    store = open_jobstore(ws_ctx.workspace)
    job = store.add(ws_ctx.backend.name, '42',
                    JobSpec(argv=['engine'], cwd=ws_ctx.workspace.root))
    monkeypatch.setattr(ws_ctx.backend, 'poll', lambda *args: JobStatus(state=JobState.UNKNOWN))
    _, state, _, changed = refresh(ws_ctx, job)
    assert state == JobState.UNKNOWN and changed
    assert store.get(job).meta['refresh_status'] == 'observed'
    assert store.get(job).meta['observed_at']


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
    from myrmidon.execution import collect
    from myrmidon.execution.backend import JobStatus

    store = open_jobstore(ws_ctx.workspace)
    jobs = [store.add(ws_ctx.backend.name, str(i),
                     JobSpec(argv=['engine'], cwd=ws_ctx.workspace.root),
                     meta={'kind': 'test_job'}) for i in range(2)]
    clock = iter([100.0, 100.0, 121.0])
    monkeypatch.setattr(collect.time, 'monotonic', lambda: next(clock))
    timeouts = []
    def poll(handle, spec, *, timeout):
        timeouts.append(timeout)
        return JobStatus(state=JobState.RUNNING)
    monkeypatch.setattr(ws_ctx.backend, 'poll', poll)
    lines = collect.pending_lines(ws_ctx)
    assert timeouts == [20.0]
    assert store.get(jobs[0]).meta['refresh_status'] == 'observed'
    assert store.get(jobs[1]).meta['refresh_status'] == 'not_refreshed'
    assert 'last_refresh_attempt_at' not in store.get(jobs[1]).meta
    assert any(jobs[1] in line and 'budget' in line for line in lines)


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


# (whether the run input is edited between the submission and the job's start on the node;
# the refusal at collection): a run that read other bytes than were booked is not accepted
@pytest.mark.parametrize("edited, code", [(False, None), (True, "RECEIPT_INPUT_CHANGED")])
def test_a_run_is_accepted_only_on_the_inputs_its_submission_hashed(ws_ctx, nvt_system,
                                                                    edited, code):
    from myrmidon.execution.jobs import (
        JobStatusRequest,
        StageRunRequest,
        job_status_of,
        submit_stage,
    )

    prepared = _prepared_nvt(ws_ctx, nvt_system["structure"])
    tpr = ws_ctx.workspace.resolve(prepared.files["tpr"])
    submitted = submit_stage(ws_ctx, StageRunRequest(stage="nvt"))
    assert submitted.ok, submitted.summary
    if edited:
        tpr.chmod(0o644)
        tpr.write_bytes(tpr.read_bytes() + b"\0")
    done = job_status_of(ws_ctx, JobStatusRequest(job_id=submitted.job_id, wait_seconds=15))
    assert (done.ok, done.error.code if done.error else None) == (code is None, code)


def test_reboxing_without_a_recorded_topology_requires_one_explicitly(ws_ctx):
    from myrmidon.execution.jobs import BuildRequest, build_system

    source = ws_ctx.workspace.stage("input") / "outside.gro"
    source.write_text("outside\n0\n3 3 3\n")
    obs = build_system(ws_ctx, BuildRequest(
        rebox_from=ws_ctx.workspace.relpath(source), box_type="cubic", distance_nm=1.2,
        water="spc"))
    assert obs.error.code == "REBOX_TOPOLOGY_UNRESOLVED"
