"""Which backend holds a job: the session's, or the simulated one for a simulated job."""

from types import SimpleNamespace as NS

from myrmidon.execution.jobs import booked_on
from myrmidon.execution.local import LocalBackend
from myrmidon.execution.simulated import SimulatedBackend


def test_a_simulated_job_is_held_by_a_simulated_backend_in_any_session():
    assert isinstance(booked_on(LocalBackend(), NS(backend="simulated")), SimulatedBackend)


def test_a_job_the_sessions_backend_booked_is_held_by_it():
    session = LocalBackend()
    assert booked_on(session, NS(backend="local")) is session
