"""Which backend holds a job, what an ended job was billed, and what a study's jobs hold
against its ceiling."""

from types import SimpleNamespace as NS

from myrmidon.config import ComputeDefaults
from myrmidon.core.mandate import Spend
from myrmidon.core.observation import JobState
from myrmidon.execution.accounting import spec_core_h
from myrmidon.execution.backend import JobSpec, Resources
from myrmidon.execution.jobs import billed_core_h, booked_on, spent_under_mandates
from myrmidon.execution.jobstore import open_jobstore
from myrmidon.execution.local import LocalBackend
from myrmidon.execution.simulated import Completed, SimulatedBackend


def test_a_simulated_job_is_held_by_a_simulated_backend_in_any_session():
    assert isinstance(booked_on(LocalBackend(), NS(backend="simulated")), SimulatedBackend)


def test_a_job_the_sessions_backend_booked_is_held_by_it():
    session = LocalBackend()
    assert booked_on(session, NS(backend="local")) is session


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
