"""Evaluate approved watch terms from the current job's observations."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from math import isfinite
from typing import Literal, Protocol

from myrmidon.core.observation import MAX_TEMPERATURE_SAMPLES, JobState, RunProgress
from myrmidon.execution.backend import JobStatus


class _TemperatureTerm(Protocol):
    reference: Literal["stage_target", "fixed"]
    reference_k: float | None
    deviation_k: float
    consecutive_samples: int


class _WatchTerms(Protocol):
    wake_no_step_share: float | None
    cancel_no_step_share: float | None
    wake_on_inner_limit: bool | None
    wake_stalled_share: float | None

    @property
    def wake_qm_temperature(self) -> _TemperatureTerm | None: ...


@dataclass(frozen=True)
class WatchDecision:
    action: Literal["wake", "cancel"] | None = None
    terms: tuple[str, ...] = ()
    evidence: dict = field(default_factory=dict)
    unavailable: dict[str, str] = field(default_factory=dict)
    history: dict = field(default_factory=dict)
    next_check_s: float | None = None


def _age(now: datetime, observed_at: str | None) -> float | None:
    if observed_at is None:
        return None
    try:
        return (now - datetime.fromisoformat(observed_at)).total_seconds()
    except (TypeError, ValueError):
        return None


def _freshness(now: datetime, observed_at: str | None, max_age_s: float) -> str | None:
    age = _age(now, observed_at)
    if age is None:
        return "missing_or_invalid_observation_time"
    if not isfinite(max_age_s) or not 0 <= age <= max_age_s:
        return "stale_observation"
    return None


def _progress_reason(
    progress: RunProgress | None, job_id: str, now: datetime, max_age_s: float,
) -> str | None:
    if progress is None:
        return "no_progress_reader"
    if progress.attempt_id != job_id:
        return "different_attempt"
    if progress.availability == "historical":
        return "historical_progress"
    if not progress.source or not progress.segment:
        return progress.unavailable_reason or "unconfirmed_source_segment"
    return _freshness(now, progress.observed_at, max_age_s)


def _covered(current: str, previous: str | None, max_age_s: float) -> bool:
    age = _age(datetime.fromisoformat(current), previous)
    return age is not None and 0 <= age <= max_age_s


def _temperature(
    term: _TemperatureTerm, progress: RunProgress, prior: dict, covered: bool, resume: bool,
) -> tuple[dict, str | None, bool]:
    # Each batch contains newly read samples. The step also deduplicates replayed batches.
    samples = sorted(progress.temperature_samples, key=lambda sample: sample.step)
    last_step = prior.get("step")
    if progress.availability != "measured":
        retained = {**prior, "consecutive_samples": 0} if prior else {}
        return retained, progress.unavailable_reason or "no_current_temperature", False
    truncated = progress.sample_gap and len(samples) == MAX_TEMPERATURE_SAMPLES
    evidence = dict(prior)
    count = evidence.get("consecutive_samples", 0) if covered and not truncated else 0
    reason = evidence.get("unavailable_reason")
    # The reader already discarded samples before a gap. Only a monitoring outage
    # leaves the start of an otherwise complete batch outside our coverage.
    if resume and not truncated:
        samples = samples[-1:]
    for sample in samples:
        if last_step is not None and sample.step <= last_step:
            continue
        measured = sample.measured_k
        reference = term.reference_k if term.reference == "fixed" else sample.reference_k
        if reference is not None and reference <= 0:
            reference = None
        reason = None
        if measured < 0:
            reason = sample.unavailable_reason or "invalid_temperature"
        elif reference is None:
            reason = sample.unavailable_reason or "no_temperature_reference"
        deviation = abs(measured - reference) if reason is None else None
        if deviation is None or deviation <= term.deviation_k:
            count = 0
        else:
            count += 1
        last_step = sample.step
        evidence = {
            "step": sample.step, "measured_k": measured, "reference_k": reference,
            "time_ps": sample.time_ps, "deviation_k": deviation, "unavailable_reason": reason,
        }
    if not evidence:
        return {}, progress.unavailable_reason or "no_temperature_samples", False
    evidence["consecutive_samples"] = count
    return evidence, reason, count >= term.consecutive_samples


def evaluate_watch(
    terms: _WatchTerms | None, *, job_id: str, status: JobStatus, progress: RunProgress | None,
    previous: dict | None, claimed: set[str], now: datetime, max_age_s: float,
    continuous: bool, pending_stop: bool,
) -> WatchDecision:
    """Propose one action from fresh evidence, with history for the next poll.

    The caller supplies authority and claims scoped to the current job and approval.
    """
    if terms is None:
        return WatchDecision()
    enabled = {
        "wake_no_step_share": terms.wake_no_step_share,
        "cancel_no_step_share": terms.cancel_no_step_share,
        "wake_on_inner_limit": terms.wake_on_inner_limit,
        "wake_stalled_share": terms.wake_stalled_share,
        "wake_qm_temperature": terms.wake_qm_temperature,
    }
    enabled = {name: term for name, term in enabled.items() if term and name not in claimed}
    prior = previous if previous and previous.get("job_id") == job_id else {}
    history = {"job_id": job_id, "has_progress": prior.get("has_progress", False)}
    if temperature := prior.get("temperature"):
        history["temperature"] = {**temperature, "consecutive_samples": 0}
        history["temperature_scope"] = prior["temperature_scope"]
    status_reason = _freshness(now, status.observed_at, max_age_s)
    if pending_stop or status.state is not JobState.RUNNING or status.unavailable_reason in (
        "not_running", "no_live_accounting_clock",
    ):
        status_reason = (
            "pending_stop" if pending_stop else status.unavailable_reason or "not_running"
        )
    if status_reason:
        return WatchDecision(
            unavailable=dict.fromkeys(enabled, status_reason), history=history,
        )

    share, clock_reason = status.elapsed_share(now=now, max_age_s=max_age_s)
    scheduler = status.model_dump(include={
        "source", "observed_at", "native_state", "execution_s", "requested_limit_s",
        "effective_limit_s",
    })
    evidence: dict = {"job_id": job_id, "scheduler": {
        **{key: None if isinstance(value, float) and not isfinite(value) else value
           for key, value in scheduler.items()},
        "elapsed_share": share,
    }}
    progress_reason = _progress_reason(progress, job_id, now, max_age_s)
    if progress_reason:
        return WatchDecision(
            evidence=evidence, unavailable=dict.fromkeys(enabled, progress_reason), history=history,
        )

    scope = progress.model_dump(
        include={"attempt_id", "source", "segment", "start_offset"}, mode="json",
    )
    same_scope = scope == prior.get("scope")
    covered = (
        continuous and same_scope
        and _covered(progress.observed_at, prior.get("progress_at"), max_age_s)
        and _covered(status.observed_at, prior.get("scheduler_at"), max_age_s)
    )
    history.update(scope=scope, sample_gap=progress.sample_gap,
                   progress_at=progress.observed_at, scheduler_at=status.observed_at)
    evidence["progress"] = {
        **scope, "observed_at": progress.observed_at, "step": progress.step,
        "initial_step": progress.initial_step, "steps_completed": progress.steps_completed,
        "sample_gap": progress.sample_gap,
    }

    matched = []
    unavailable = {}
    delays = []
    completed = progress.steps_completed
    step_reason = None
    if (progress.availability != "measured" or progress.unavailable_reason
            or completed is None or completed < 0):
        step_reason = progress.unavailable_reason or "unknown_completed_steps"
    elif progress.work_unit == "steps" and progress.time_ps is None:
        # A generic iteration count without simulation time may be minimization work.
        step_reason = "no_dynamics_step_evidence"
    elif progress.step is not None and progress.initial_step is not None and (
        progress.initial_step < 0 or progress.step - progress.initial_step != completed
    ):
        step_reason = "conflicting_step_counters"
    if not step_reason and completed > 0:
        history["has_progress"] = True
    current_step = progress.facts.get("current_step")
    uncertainty = current_step.unavailable_reason if current_step else None
    if uncertainty:
        # A printed count is a lower bound. Keep it separate from a verified live count.
        evidence["progress"].update(
            steps_completed_at_last_report=completed, steps_completed=None,
            current_step_unavailable_reason=uncertainty,
        )
    for name in ("wake_no_step_share", "cancel_no_step_share"):
        if (threshold := enabled.get(name)) is None:
            continue
        if reason := step_reason or clock_reason:
            unavailable[name] = reason
        elif completed == 0 and not history["has_progress"]:
            if progress.sample_gap or any(key.startswith("unread_") for key in progress.facts):
                unavailable[name] = "incomplete_zero_step_evidence"
            elif uncertainty:
                unavailable[name] = uncertainty
            elif share >= threshold:
                matched.append(name)
            else:
                delays.append((threshold - share) * status.effective_limit_s)

    name = "wake_on_inner_limit"
    if name in enabled:
        inner = progress.inner
        if inner is None or inner.iteration is None or inner.iteration < 0:
            unavailable[name] = "no_current_inner_iteration"
        elif inner.limit is None or inner.limit <= 0:
            unavailable[name] = "no_positive_inner_limit"
        else:
            evidence["inner"] = inner.model_dump(mode="json")
            if inner.iteration >= inner.limit:
                matched.append(name)

    name = "wake_stalled_share"
    if (threshold := enabled.get(name)) is not None:
        if reason := step_reason or clock_reason:
            unavailable[name] = reason
        elif "unread_log_tail" in progress.facts:
            unavailable[name] = "incomplete_step_evidence"
        elif completed == 0:
            unavailable[name] = "no_completed_steps"
        else:
            execution = status.execution_s
            booking = [status.source, status.effective_limit_s]
            baseline = execution
            if (covered and progress.sample_gap == prior.get("sample_gap")
                    and booking == prior.get("booking")
                    and completed == prior.get("completed")
                    and progress.step == prior.get("step")
                    and prior["execution_s"] <= execution):
                baseline = prior["last_advance_s"]
            history.update(booking=booking, execution_s=execution, completed=completed,
                           step=progress.step, last_advance_s=baseline)
            stalled = execution - baseline
            limit = status.effective_limit_s
            evidence["stall"] = {"execution_s": stalled, "share": stalled / limit}
            if stalled / limit >= threshold:
                matched.append(name)
            else:
                delays.append((threshold - stalled / limit) * limit)

    name = "wake_qm_temperature"
    if name in enabled:
        same_temperature_scope = scope == prior.get("temperature_scope")
        new_gap = bool(progress.sample_gap) and progress.sample_gap != prior.get("sample_gap")
        resume = (bool(prior) and not covered and not new_gap
                  and (same_temperature_scope or "scope" not in prior))
        if not same_temperature_scope:
            history.pop("temperature", None)
            history.pop("temperature_scope", None)
        reading, reason, match = _temperature(
            terms.wake_qm_temperature, progress,
            prior.get("temperature", {}) if same_temperature_scope else {},
            covered and not new_gap, resume,
        )
        if reading:
            history["temperature"] = reading
            history["temperature_scope"] = scope
            evidence["temperature"] = reading
        if reason:
            unavailable[name] = reason
        elif match:
            matched.append(name)

    action = "cancel" if "cancel_no_step_share" in matched else "wake" if matched else None
    return WatchDecision(action, tuple(matched), evidence, unavailable, history,
                         min(delays, default=None))
