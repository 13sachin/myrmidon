import json
from datetime import UTC, datetime, timedelta

import pytest

from myrmidon.core.mandate import WatchTerms
from myrmidon.core.observation import InnerProgress, JobState, RunProgress, TemperatureSample
from myrmidon.execution.backend import JobStatus
from myrmidon.execution.watch import evaluate_watch

WAKE = "wake_no_step_share"
CANCEL = "cancel_no_step_share"
FLOOR = "cancel_min_execution_s"
INNER = "wake_on_inner_limit"
TEMP = "wake_qm_temperature"
QUIET_0, QUIET_3 = f"{WAKE}@0", f"{WAKE}@3"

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


def tick(at, *, action=None, matched=(), unavailable=None, delay=None, streak=None, quiet=None,
         steps=0, limit=100, status=None, progress=None, job_id="job-a", claimed=(),
         pending_stop=False):
    return locals()


@pytest.mark.parametrize(("approved", "ticks"), [
    pytest.param({WAKE: 0.1, CANCEL: 0.25}, [
        tick(9.9, delay=0.1),
        tick(10, action="wake", matched=(WAKE,), delay=15),
        tick(24.9, claimed=(QUIET_0,), delay=0.1),
        tick(25, claimed=(QUIET_0,), action="cancel", matched=(CANCEL,)),
        tick(26, claimed=(QUIET_0, CANCEL)),
    ], id="elapsed-boundaries-and-claimed-terms"),
    pytest.param({WAKE: 0.1, CANCEL: 0.25}, [
        tick(5, delay=5, quiet=5),
        tick(8, steps=3, delay=10, quiet=0, unavailable={CANCEL: "steps_completed"}),
        tick(17.9, steps=3, delay=0.1, quiet=9.9, unavailable={CANCEL: "steps_completed"}),
        tick(18, steps=3, action="wake", matched=(WAKE,), quiet=10,
             unavailable={CANCEL: "steps_completed"}),
        tick(40, steps=3, claimed=(QUIET_0, QUIET_3), quiet=32,
             unavailable={CANCEL: "steps_completed"}),
        tick(41, steps=4, claimed=(QUIET_0, QUIET_3), delay=10, quiet=0,
             unavailable={CANCEL: "steps_completed"}),
    ], id="a-stall-after-progress-wakes-once-per-step-count"),
    pytest.param({WAKE: 0.1, CANCEL: 0.25, FLOOR: 60}, [
        tick(10, action="wake", matched=(WAKE,), delay=50),
        tick(25, claimed=(QUIET_0,), delay=35),
        tick(60, claimed=(QUIET_0,), action="cancel", matched=(CANCEL,)),
    ], id="no-cancel-before-the-minimum-execution-time"),
    pytest.param({WAKE: 0.1, CANCEL: 0.25}, [
        tick(10, progress=SPARSE, unavailable={WAKE: "between reports", CANCEL: "between reports"}),
        tick(25, progress=SPARSE, unavailable={WAKE: "between reports", CANCEL: "between reports"}),
        tick(30, steps=10, progress=SPARSE,
             unavailable={WAKE: "between reports", CANCEL: "steps_completed"}),
        tick(95, steps=10, progress=SPARSE,
             unavailable={WAKE: "between reports", CANCEL: "steps_completed"}),
    ], id="a-slow-run-reporting-steps-between-log-writes-never-wakes"),
    pytest.param({WAKE: 0.1}, [
        tick(10, action="wake", matched=(WAKE,)),
    ], id="a-run-stuck-at-step-zero-without-a-report-interval-wakes"),
    pytest.param({CANCEL: 0.25}, [
        tick(5, steps=2, unavailable={CANCEL: "steps_completed"}),
        tick(30, progress={"segment": "replacement"},
             unavailable={CANCEL: "zero_steps_not_seen_from_the_start"}),
    ], id="zero-steps-in-a-later-segment-cannot-cancel"),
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
        tick(33, status={"observed_at": None}, unavailable={CANCEL: "missing_observation_time"}),
        tick(34, status={"observed_at": STALE_TIME}, unavailable={CANCEL: "stale_observation"}),
        tick(35, status={"execution_s": float("inf")},
             unavailable={CANCEL: "invalid_execution_time"}),
    ], id="scheduler-confirmation-and-recent-clock"),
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
        tick(36, progress={"facts": {"unread_log_tail": {"unavailable_reason": "behind"}}},
             unavailable={CANCEL: "unread_log_bytes"}),
        tick(37, progress={"facts": {"unread_Step": {"unavailable_reason": "bad row"}}},
             unavailable={CANCEL: "unread_Step"}),
        tick(38, steps=None, unavailable={CANCEL: "unknown_completed_steps"}),
        tick(39, progress={"step": 501}, unavailable={CANCEL: "conflicting_step_counters"}),
        tick(40, progress={"work_unit": "steps", "time_ps": None},
             unavailable={CANCEL: "no_dynamics_step_evidence"}),
    ], id="ambiguous-progress-never-counts-as-zero"),
    pytest.param({CANCEL: 0.25}, [
        tick(24, steps=1, unavailable={CANCEL: "steps_completed"}),
        tick(25, progress=False, unavailable={CANCEL: "no_progress_reader"}),
        tick(27, job_id="job-b", action="cancel", matched=(CANCEL,)),
    ], id="observed-advance-belongs-to-the-attempt"),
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
            "temperature_samples": [sample(7)],
        }),
    ], id="a-gap-resets-the-streak-and-clears-on-the-next-continuous-batch"),
    pytest.param({TEMP: TARGET}, [
        tick(1, steps=1, progress={"temperature_samples": [sample(1, 330, 300)]}, streak=1),
        tick(2, steps=2, progress={"temperature_samples": [sample(2)]}, streak=0,
             unavailable={TEMP: "no_temperature_reference"}),
        tick(3, steps=3, progress={"temperature_samples": [sample(3, 340, 310)]}, streak=1),
        tick(4, steps=4, progress={"temperature_samples": [sample(4, 350, 320)]},
             action="wake", matched=(TEMP,), streak=2),
        tick(5, progress=False, unavailable={TEMP: "no_progress_reader"}),
        tick(6, steps=6, streak=4, action="wake", matched=(TEMP,), progress={
            "temperature_samples": [sample(5, 350, 320), sample(6, 350, 320)],
        }),
        tick(7, steps=1, progress={"temperature_samples": [sample(1, 350, 320)],
                                   "segment": "replacement"}, streak=1),
        tick(18, steps=1, progress={"temperature_samples": [sample(1, 350, 320)],
                                    "segment": "replacement"}, streak=1),
    ], id="temperature-targets-follow-sample-steps-and-segments"),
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
            claimed=set(row["claimed"]), now=now, max_age_s=10, pending_stop=row["pending_stop"],
        )
        assert decision.action == row["action"]
        assert decision.terms == row["matched"]
        assert decision.unavailable == (row["unavailable"] or {})
        assert decision.next_check_s == pytest.approx(row["delay"])
        if progress and "current_step" in progress.facts:
            report = decision.evidence["progress"]
            assert report["current_step_unavailable_reason"] == "between reports"
            assert report["initial_step"] == 500 and report["steps_completed"] == steps
        if row["quiet"] is not None:
            assert decision.evidence["no_new_step"]["execution_s"] == pytest.approx(row["quiet"])
        if row["streak"] is not None:
            reading = decision.evidence["temperature"]
            assert reading["consecutive_samples"] == row["streak"]
            assert reading["time_ps"] == reading["step"] / 2
            if reading["reference_k"] is not None:
                assert reading["deviation_k"] == abs(reading["measured_k"] - reading["reference_k"])
        previous = json.loads(json.dumps(decision.history, allow_nan=False))
        json.dumps(decision.evidence, allow_nan=False)
