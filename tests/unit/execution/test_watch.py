import json
from datetime import UTC, datetime, timedelta

import pytest

from myrmidon.core.mandate import WatchTerms
from myrmidon.core.observation import InnerProgress, JobState, RunProgress, TemperatureSample
from myrmidon.execution.backend import JobStatus
from myrmidon.execution.watch import evaluate_watch

WAKE = "wake_no_step_share"
CANCEL = "cancel_no_step_share"
INNER = "wake_on_inner_limit"
STALL = "wake_stalled_share"
TEMP = "wake_qm_temperature"

FIXED = {"reference": "fixed", "reference_k": 300, "deviation_k": 20, "consecutive_samples": 2}
TARGET = {"reference": "stage_target", "deviation_k": 20, "consecutive_samples": 2}
INNER_LIMIT = InnerProgress(label="iteration", block=200, iteration=5, limit=5)
CLOCK_START = datetime.fromtimestamp(1000, UTC)
STALE_TIME = (CLOCK_START - timedelta(seconds=20)).isoformat()
SPARSE = {"facts": {"current_step": {"unavailable_reason": "between reports"}}}


def sample(step, measured=330, reference=None):
    return TemperatureSample(
        step=step, measured_k=measured, reference_k=reference, time_ps=step / 2,
    )


def tick(at, *, action=None, matched=(), unavailable=None, delay=None, streak=None, stall=None,
         steps=0, limit=100, status=None, progress=None, job_id="job-a", continuous=True,
         claimed=(), pending_stop=False):
    return locals()


@pytest.mark.parametrize(("approved", "ticks"), [
    pytest.param({WAKE: 0.1, CANCEL: 0.25}, [
        tick(9.9, delay=0.1),
        tick(10, action="wake", matched=(WAKE,), delay=15),
        tick(24.9, claimed=(WAKE,), delay=0.1),
        tick(25, claimed=(WAKE,), action="cancel", matched=(CANCEL,)),
        tick(26, claimed=(WAKE, CANCEL)),
    ], id="elapsed-boundaries-and-claimed-terms"),
    pytest.param({WAKE: 0.1, CANCEL: 0.25}, [
        tick(10, progress=SPARSE, unavailable={WAKE: "between reports", CANCEL: "between reports"}),
        tick(25, progress=SPARSE, unavailable={WAKE: "between reports", CANCEL: "between reports"}),
        tick(26, progress=SPARSE, steps=10),
    ], id="last-reported-zero-cannot-authorize-either-action"),
    pytest.param({WAKE: 0.1, CANCEL: 0.1, INNER: True}, [
        tick(11, action="cancel", matched=(WAKE, CANCEL, INNER), progress={"inner": INNER_LIMIT}),
    ], id="cancel-takes-priority-over-simultaneous-wakes"),
    pytest.param({WAKE: 0.1, INNER: True}, [
        tick(11, action="wake", matched=(WAKE, INNER), progress={"inner": INNER_LIMIT}),
    ], id="simultaneous-wakes"),
    pytest.param({INNER: True}, [
        tick(11, action="wake", matched=(INNER,), steps=None, progress={
            "availability": "unavailable", "inner": INNER_LIMIT,
        }),
        tick(12, progress={"last_inner": INNER_LIMIT},
             unavailable={INNER: "no_current_inner_iteration"}),
        tick(13, progress={"inner": INNER_LIMIT.model_copy(update={"limit": 0})},
             unavailable={INNER: "no_positive_inner_limit"}),
    ], id="current-inner-block-is-independent-of-outer-progress"),
    pytest.param(None, [
        tick(30, progress={"inner": INNER_LIMIT}),
    ], id="absent-authority"),
    pytest.param({WAKE: 0.1, INNER: False}, [
        tick(30, progress={"inner": INNER_LIMIT}, action="wake", matched=(WAKE,)),
    ], id="wake-does-not-authorize-cancellation"),
    pytest.param({CANCEL: 0.25}, [
        tick(30, status={"state": JobState.QUEUED}, unavailable={CANCEL: "not_running"}),
        tick(31, status={"state": JobState.COMPLETED}, unavailable={CANCEL: "not_running"}),
        tick(32, pending_stop=True, unavailable={CANCEL: "pending_stop"}),
        tick(33, status={"observed_at": None},
             unavailable={CANCEL: "missing_or_invalid_observation_time"}),
        tick(34, status={"observed_at": STALE_TIME},
             unavailable={CANCEL: "stale_observation"}),
        tick(35, status={"execution_s": float("inf")},
             unavailable={CANCEL: "invalid_execution_time"}),
    ], id="scheduler-confirmation-and-fresh-clock"),
    pytest.param({CANCEL: 0.25, INNER: True}, [
        tick(30, status={"requested_limit_s": 200}, progress={"inner": INNER_LIMIT},
             action="wake", matched=(INNER,), unavailable={CANCEL: "conflicting_booking"}),
    ], id="booking-conflict-blocks-only-share-terms"),
    pytest.param({CANCEL: 0.25}, [
        tick(30, progress=False, unavailable={CANCEL: "no_progress_reader"}),
        tick(31, progress={"attempt_id": "job-b"}, unavailable={CANCEL: "different_attempt"}),
        tick(32, progress={"segment": None}, unavailable={CANCEL: "unconfirmed_source_segment"}),
        tick(33, progress={"availability": "historical"},
             unavailable={CANCEL: "historical_progress"}),
        tick(34, progress={"availability": "unavailable"},
             unavailable={CANCEL: "unknown_completed_steps"}),
        tick(35, progress={"observed_at": STALE_TIME},
             unavailable={CANCEL: "stale_observation"}),
        tick(36, progress={"sample_gap": "log truncated"},
             unavailable={CANCEL: "incomplete_zero_step_evidence"}),
        tick(37, steps=None, unavailable={CANCEL: "unknown_completed_steps"}),
        tick(38, progress={"step": 501}, unavailable={CANCEL: "conflicting_step_counters"}),
        tick(39, progress={"work_unit": "steps", "time_ps": None},
             unavailable={CANCEL: "no_dynamics_step_evidence"}),
    ], id="ambiguous-progress-never-counts-as-zero"),
    pytest.param({CANCEL: 0.25}, [
        tick(24, steps=1),
        tick(25, progress=False, unavailable={CANCEL: "no_progress_reader"}),
        tick(26, progress={"segment": "different"}),
        tick(27, job_id="job-b", action="cancel", matched=(CANCEL,)),
    ], id="observed-advance-belongs-to-the-attempt"),
    pytest.param({STALL: 0.1}, [
        tick(0, unavailable={STALL: "no_completed_steps"}),
        tick(5, steps=1, delay=10, stall=0),
        tick(14.9, steps=1, delay=0.1, stall=9.9),
        tick(15, steps=1, action="wake", matched=(STALL,), stall=10),
        tick(16, steps=3, delay=10, stall=0, progress={
            "last_progress_change_at": (CLOCK_START + timedelta(seconds=15)).isoformat(),
        }),
    ], id="stall-on-short-booking-and-advance-seen-between-watch-ticks"),
    pytest.param({STALL: 0.1}, [
        tick(5, steps=1, limit=200, delay=20, stall=0),
        tick(15, steps=1, limit=200, delay=10, stall=10),
        tick(24.9, steps=1, limit=200, delay=0.1, stall=19.9),
        tick(25, steps=1, limit=200, action="wake", matched=(STALL,), stall=20),
    ], id="stall-on-long-booking"),
    pytest.param({STALL: 0.1}, [
        tick(5, steps=1, delay=10, stall=0),
        tick(10, steps=1, delay=5, stall=5),
        tick(12, steps=1, continuous=False, delay=10, stall=0),
        tick(35, steps=1, delay=10, stall=0),
        tick(40, progress=False, unavailable={STALL: "no_progress_reader"}),
        tick(45, steps=1, delay=10, stall=0),
        tick(50, steps=1, limit=200, delay=20, stall=0),
        tick(55, steps=1, limit=200, progress={"segment": "replacement"}, delay=20, stall=0),
        tick(60, steps=1, limit=200, unavailable={STALL: "incomplete_step_evidence"}, progress={
            "segment": "replacement", "facts": {
                "unread_log_tail": {"unavailable_reason": "incomplete log record"},
            },
        }),
        tick(65, steps=1, limit=200, progress={"segment": "replacement"}, delay=20, stall=0),
    ], id="stall-restarts-after-gap-booking-or-source-change"),
    pytest.param({TEMP: FIXED}, [
        tick(1, steps=1, progress={"temperature_samples": [sample(1)]}, streak=1),
        tick(2, steps=1, progress={"temperature_samples": [sample(1)]}, streak=1),
        tick(3, steps=1, streak=1),
        tick(4, steps=2, progress={"temperature_samples": [sample(2)]},
             action="wake", matched=(TEMP,), streak=2),
        tick(5, steps=2, progress={"temperature_samples": [sample(1)]},
             action="wake", matched=(TEMP,), streak=2),
        tick(6, steps=4, progress={"temperature_samples": [sample(3, 320), sample(4)]}, streak=1),
        tick(7, steps=5, progress={"temperature_samples": [sample(5)]}, streak=2,
             action="wake", matched=(TEMP,)),
        tick(8, steps=1, job_id="job-b", progress={"temperature_samples": [sample(1)]}, streak=1),
    ], id="distinct-new-batches-and-inclusive-temperature-band"),
    pytest.param({TEMP: FIXED}, [
        tick(1, steps=1, progress={"temperature_samples": [sample(1)]}, streak=1),
        tick(2, steps=4, action="wake", matched=(TEMP,), streak=2, progress={
            "sample_gap": "missing sample at step 2", "temperature_samples": [sample(3), sample(4)],
        }),
        tick(3, steps=6, streak=1, progress={
            "sample_gap": "missing sample at step 5", "temperature_samples": [sample(6)],
        }),
        tick(4, steps=7, action="wake", matched=(TEMP,), streak=2, progress={
            "sample_gap": "missing sample at step 5", "temperature_samples": [sample(7)],
        }),
    ], id="reader-gap-resets-prior-streak-and-retains-all-new-samples"),
    pytest.param({TEMP: TARGET}, [
        tick(1, steps=1, progress={"temperature_samples": [sample(1, 330, 300)]}, streak=1),
        tick(2, steps=2, progress={"temperature_samples": [sample(2)]}, streak=0,
             unavailable={TEMP: "no_temperature_reference"}),
        tick(3, steps=3, progress={"temperature_samples": [sample(3, 340, 310)]}, streak=1),
        tick(4, steps=4, progress={"temperature_samples": [sample(4, 350, 320)]},
             action="wake", matched=(TEMP,), streak=2),
        tick(5, progress=False, unavailable={TEMP: "no_progress_reader"}),
        tick(6, steps=6, streak=1, progress={
            "temperature_samples": [sample(5, 350, 320), sample(6, 350, 320)],
        }),
        tick(7, steps=1, progress={"temperature_samples": [sample(1, 350, 320)],
                                   "segment": "replacement"}, streak=1),
        tick(18, steps=1, progress={"temperature_samples": [sample(1, 350, 320)],
                                    "segment": "replacement"}, streak=0),
    ], id="temperature-targets-follow-sample-steps-and-gaps-break-streaks"),
])
def test_watch_decisions_require_current_evidence_and_respect_approved_actions(approved, ticks):
    terms = WatchTerms.model_validate(approved) if approved else None
    previous = None
    for row in ticks:
        now = CLOCK_START + timedelta(seconds=row["at"])
        observed_at = now.isoformat()
        limit, steps, job_id = row["limit"], row["steps"], row["job_id"]
        status = JobStatus.model_validate({
            "state": JobState.RUNNING, "execution_s": row["at"], "source": "scheduler",
            "observed_at": observed_at, "effective_limit_s": limit, "requested_limit_s": limit,
            **(row["status"] or {}),
        })
        progress = None if row["progress"] is False else RunProgress.model_validate({
            "attempt_id": job_id, "source": "run.log", "segment": "invocation", "start_offset": 800,
            "availability": "measured", "observed_at": observed_at, "steps_completed": steps,
            "initial_step": 500, "step": 500 + steps if steps is not None else None,
            **(row["progress"] or {}),
        })
        decision = evaluate_watch(
            terms, job_id=job_id, status=status, progress=progress, previous=previous,
            claimed=set(row["claimed"]), now=now, max_age_s=10, continuous=row["continuous"],
            pending_stop=row["pending_stop"],
        )
        assert decision.action == row["action"]
        assert decision.terms == row["matched"]
        assert decision.unavailable == (row["unavailable"] or {})
        assert decision.next_check_s == pytest.approx(row["delay"])
        if progress and "current_step" in progress.facts:
            report = decision.evidence["progress"]
            assert report["current_step_unavailable_reason"] == "between reports"
            assert report["initial_step"] == 500 and report["step"] == 500 + steps
            assert report["steps_completed_at_last_report"] == steps
            assert report["steps_completed"] is None
        if row["stall"] is not None:
            assert decision.evidence["stall"]["execution_s"] == pytest.approx(row["stall"])
        if row["streak"] is not None:
            reading = decision.evidence["temperature"]
            assert reading["consecutive_samples"] == row["streak"]
            assert reading["time_ps"] == reading["step"] / 2
            if reading["reference_k"] is not None:
                assert reading["deviation_k"] == abs(reading["measured_k"] - reading["reference_k"])
        previous = json.loads(json.dumps(decision.history, allow_nan=False))
        json.dumps(decision.evidence, allow_nan=False)
