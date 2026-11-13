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


# (the outcome stated, the seconds the job ran): none unless told, its walltime when the
# scheduler stopped it
@pytest.mark.parametrize("outcome,elapsed_s", [(Completed(), 0.0),
                                               (Completed(elapsed_s=18), 18.0),
                                               (TimedOut(0.5), 3600.0)])
def test_a_landed_job_ran_the_seconds_its_outcome_states(tmp_path, outcome, elapsed_s):
    backend = SimulatedBackend(lambda spec: outcome, writers=[_wrote])
    spec = _job(tmp_path)
    handle = backend.submit(spec)
    _states(backend, handle, spec, 2)
    assert backend.elapsed_s(handle, spec) == elapsed_s


def test_a_job_that_has_not_landed_has_no_elapsed_time(tmp_path):
    backend = SimulatedBackend(writers=[_wrote])
    spec = _job(tmp_path)
    assert backend.elapsed_s(backend.submit(spec), spec) is None


def test_a_job_no_engine_here_writes_is_said_when_it_lands(tmp_path):
    backend = SimulatedBackend(writers=[lambda spec, outcome: None])
    spec = _job(tmp_path)
    handle = backend.submit(spec)
    backend.poll(handle, spec)
    with pytest.raises(ValueError):
        backend.poll(handle, spec)


def test_a_job_this_backend_never_booked_is_left_alone(tmp_path):
    """A scheduler's job met by a session that simulates: unknown here, and nothing is
    written beside it."""
    spec = _job(tmp_path)
    backend = SimulatedBackend(writers=[_wrote])
    states = _states(backend, "4242", spec)
    backend.cancel("4242", spec)
    assert (states, list(tmp_path.iterdir())) == ([JobState.UNKNOWN] * 3, [])


def _chained(tmp_path, first_outcome, mode="ok"):
    """A job, and one submitted to start after it; the second polled until it settles."""
    first_dir, then_dir = tmp_path / "first", tmp_path / "then"
    first, then = JobSpec(argv=["engine"], cwd=first_dir), JobSpec(argv=["engine"], cwd=then_dir)
    backend = SimulatedBackend(lambda spec: first_outcome if spec.cwd == first_dir
                               else Completed(), writers=[_wrote])
    handle = backend.submit(first)
    after = backend.submit_with_deps(then, [backend.dep_for(first, handle)], mode=mode)
    return _states(backend, after, then, 4)


def test_a_chained_job_starts_only_after_its_dependency_completed(tmp_path):
    """The second's polls move the first on, as a scheduler runs it: queued while the first
    runs, started once it has landed."""
    assert _chained(tmp_path, Completed()) == [
        JobState.QUEUED, JobState.RUNNING, JobState.COMPLETED, JobState.COMPLETED]


# (how the dependency ended, what the chain asks of it, how the chained job ends)
@pytest.mark.parametrize("outcome,mode,ends", [
    (Failed(Path("run.log")), "ok", JobState.CANCELLED),
    (Failed(Path("run.log")), "any", JobState.COMPLETED)])
def test_a_chained_job_after_a_failure_runs_only_when_its_chain_allows(tmp_path, outcome, mode,
                                                                       ends):
    assert _chained(tmp_path, outcome, mode)[-1] is ends


def test_a_chained_job_whose_dependency_nothing_holds_is_cancelled(tmp_path):
    from myrmidon.execution.backend import ChainDep

    backend = SimulatedBackend(writers=[_wrote])
    spec = _job(tmp_path)
    handle = backend.submit_with_deps(spec, [ChainDep(handle="gone",
                                                      exit_sentinel=tmp_path / ".gone.json")])
    assert backend.poll(handle, spec).state is JobState.CANCELLED
