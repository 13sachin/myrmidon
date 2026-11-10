from pathlib import Path

import pytest

from myrmidon.core.observation import JobState
from myrmidon.execution.backend import JobSpec
from myrmidon.execution.simulated import Completed, Failed, SimulatedBackend, TimedOut


def _wrote(spec, outcome):
    """A run writer that writes nothing and fails a failed run."""
    return 1 if isinstance(outcome, Failed) else 0


def _job(tmp_path):
    return JobSpec(argv=["engine", "run"], cwd=tmp_path)


def _states(backend, handle, spec, polls=3):
    return [backend.poll(handle, spec).state for _ in range(polls)]


def test_a_job_is_seen_running_once_then_lands(tmp_path):
    backend = SimulatedBackend(writers=[_wrote])
    spec = _job(tmp_path)
    assert _states(backend, backend.submit(spec), spec) == [
        JobState.RUNNING, JobState.COMPLETED, JobState.COMPLETED]


# (the outcome stated, the state the job lands in)
@pytest.mark.parametrize("outcome,state", [(Completed(), JobState.COMPLETED),
                                           (Failed(Path("run.log")), JobState.FAILED),
                                           (TimedOut(0.5), JobState.TIMEOUT)])
def test_a_job_lands_in_the_state_its_outcome_states(tmp_path, outcome, state):
    backend = SimulatedBackend(lambda spec: outcome, writers=[_wrote])
    spec = _job(tmp_path)
    assert _states(backend, backend.submit(spec), spec)[-1] is state


def test_a_later_session_polls_the_job_where_the_last_one_left_it(tmp_path):
    spec = _job(tmp_path)
    first = SimulatedBackend(writers=[_wrote])
    handle = first.submit(spec)
    first.poll(handle, spec)
    assert SimulatedBackend(writers=[_wrote]).poll(handle, spec).state is JobState.COMPLETED


def test_a_cancelled_job_never_lands(tmp_path):
    backend = SimulatedBackend(writers=[_wrote])
    spec = _job(tmp_path)
    handle = backend.submit(spec)
    backend.cancel(handle, spec)
    assert _states(backend, handle, spec, 2) == [JobState.CANCELLED, JobState.CANCELLED]


def test_a_simulated_job_books_no_compute(tmp_path):
    backend = SimulatedBackend(writers=[_wrote])
    spec = _job(tmp_path)
    assert backend.usage(backend.submit(spec), spec) == 0.0


def test_a_job_no_engine_here_writes_is_said_when_it_lands(tmp_path):
    backend = SimulatedBackend(writers=[lambda spec, outcome: None])
    spec = _job(tmp_path)
    handle = backend.submit(spec)
    backend.poll(handle, spec)
    with pytest.raises(ValueError):
        backend.poll(handle, spec)
