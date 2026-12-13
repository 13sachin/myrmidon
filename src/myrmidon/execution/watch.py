"""Evaluate approved watch terms from the current job's observations."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from math import isfinite
from typing import Literal, Protocol

from myrmidon.core.observation import JobState, RunProgress
from myrmidon.execution.backend import JobStatus

WAKE = "wake_no_step_share"
CANCEL = "cancel_no_step_share"


class _TemperatureTerm(Protocol):
    reference: Literal["stage_target", "fixed"]
    reference_k: float | None
    deviation_k: float
    consecutive_samples: int


class _WatchTerms(Protocol):
    wake_no_step_share: float | None
    cancel_no_step_share: float | None
    cancel_min_execution_s: int | None
    wake_on_inner_limit: bool | None

    @property
    def wake_qm_temperature(self) -> _TemperatureTerm | None: ...


@dataclass(frozen=True)
class WatchDecision:
    action: Literal["wake", "cancel"] | None = None
    terms: tuple[str, ...] = ()
    #: what the matched terms claim for this attempt: a claimed term does not fire again
    claims: tuple[str, ...] = ()
    evidence: dict = field(default_factory=dict)
    unavailable: dict[str, str] = field(default_factory=dict)
    history: dict = field(default_factory=dict)
    next_check_s: float | None = None


def claim(term: str, steps: int | None = None) -> str:
    """A no-step wake fires once per completed-step count; every other term once."""
    return f"{term}@{steps}" if term == WAKE else term


def _progress_reason(progress: RunProgress | None, job_id: str) -> str | None:
    if progress is None:
        return "no_progress_reader"
    if progress.attempt_id != job_id:
        return "different_attempt"
    if progress.availability == "historical":
        return "historical_progress"
    if not progress.source or not progress.segment:
        return progress.unavailable_reason or "unconfirmed_source_segment"
    return None


def _step_reason(progress: RunProgress) -> str | None:
    completed = progress.steps_completed
    if (progress.availability != "measured" or progress.unavailable_reason
            or completed is None or completed < 0):
        return progress.unavailable_reason or "unknown_completed_steps"
    if progress.work_unit == "steps" and progress.time_ps is None:
        # A generic iteration count without simulation time may be minimization work.
        return "no_dynamics_step_evidence"
    if progress.step is not None and progress.initial_step is not None and (
            progress.initial_step < 0 or progress.step - progress.initial_step != completed):
        return "conflicting_step_counters"
    if "unread_log_tail" in progress.facts:
        return "unread_log_bytes"
    return None


def _temperature(term: _TemperatureTerm, progress: RunProgress, prior: dict
                 ) -> tuple[dict, str | None, bool]:
    """The run of consecutive deviating samples, carried from ``prior`` across samples."""
    if progress.availability != "measured":
        return {}, progress.unavailable_reason or "no_current_temperature", False
    evidence = dict(prior)
    count = evidence.get("consecutive_samples", 0)
    reason = evidence.get("unavailable_reason")
    for sample in sorted(progress.temperature_samples, key=lambda s: s.step):
        if evidence.get("step") is not None and sample.step <= evidence["step"]:
            continue
        reference = term.reference_k if term.reference == "fixed" else sample.reference_k
        reason = None
        if sample.measured_k < 0:
            reason = sample.unavailable_reason or "invalid_temperature"
        elif reference is None or reference <= 0:
            reason, reference = sample.unavailable_reason or "no_temperature_reference", None
        deviation = abs(sample.measured_k - reference) if reason is None else None
        count = count + 1 if deviation is not None and deviation > term.deviation_k else 0
        evidence = {"step": sample.step, "measured_k": sample.measured_k,
                    "reference_k": reference, "time_ps": sample.time_ps,
                    "deviation_k": deviation, "unavailable_reason": reason}
    if not evidence:
        return {}, progress.unavailable_reason or "no_temperature_samples", False
    evidence["consecutive_samples"] = count
    return evidence, reason, count >= term.consecutive_samples


def evaluate_watch(
    terms: _WatchTerms | None, *, job_id: str, status: JobStatus, progress: RunProgress | None,
    previous: dict | None, claimed: set[str], now: datetime, max_age_s: float,
    pending_stop: bool,
) -> WatchDecision:
    """Propose one action from the current evidence, with history for the next sample.

    Step counts within one log segment only rise, so the execution time since the count last
    changed needs no unbroken sampling: a sample missed between two equal counts saw no new
    step either. The caller supplies authority and claims scoped to the current job and
    approval.
    """
    if terms is None:
        return WatchDecision()
    enabled = {name: value for name, value in (
        (WAKE, terms.wake_no_step_share), (CANCEL, terms.cancel_no_step_share),
        ("wake_on_inner_limit", terms.wake_on_inner_limit),
        ("wake_qm_temperature", terms.wake_qm_temperature)) if value}
    prior = previous if previous and previous.get("job_id") == job_id else {}
    history = {key: prior[key] for key in ("scope", "steps", "since_s", "temperature")
               if key in prior}
    history["job_id"] = job_id
    if pending_stop or status.state is not JobState.RUNNING:
        reason = "pending_stop" if pending_stop else "not_running"
        return WatchDecision(unavailable=dict.fromkeys(enabled, reason), history=history)
    share, clock_reason = status.elapsed_share(now=now, max_age_s=max_age_s)
    limit = status.effective_limit_s
    scheduler = status.model_dump(include={
        "source", "observed_at", "native_state", "execution_s", "requested_limit_s",
        "effective_limit_s"})
    evidence: dict = {"job_id": job_id, "scheduler": {
        **{key: None if isinstance(value, float) and not isfinite(value) else value
           for key, value in scheduler.items()}, "elapsed_share": share}}
    if reason := _progress_reason(progress, job_id):
        return WatchDecision(evidence=evidence, unavailable=dict.fromkeys(enabled, reason),
                             history=history)

    scope = progress.model_dump(include={"attempt_id", "source", "segment", "start_offset"},
                                mode="json")
    completed = progress.steps_completed
    evidence["progress"] = {**scope, "observed_at": progress.observed_at, "step": progress.step,
                            "initial_step": progress.initial_step, "steps_completed": completed}
    # A count read from the last report is a lower bound on the steps done by now.
    current = progress.facts.get("current_step")
    between_reports = current.unavailable_reason if current is not None else None
    if between_reports:
        evidence["progress"]["current_step_unavailable_reason"] = between_reports
    matched, claims, unavailable, delays = [], [], {}, []

    def match(name: str, key: str) -> None:
        matched.append(name)
        claims.append(key)

    if step_reason := _step_reason(progress) or clock_reason:
        unavailable.update((name, step_reason) for name in (WAKE, CANCEL) if name in enabled)
    else:
        elapsed = share * limit
        if scope == prior.get("scope") and prior.get("steps") == completed:
            since = prior["since_s"]
        else:
            # Zero steps at the attempt's first readable sample count from its start;
            # any other count first seen counts from now.
            since = 0.0 if completed == 0 and "steps" not in prior else elapsed
        history.update(scope=scope, steps=completed, since_s=since)
        quiet = max(0.0, elapsed - since)
        evidence["no_new_step"] = {"steps_completed": completed, "since_execution_s": since,
                                   "execution_s": quiet, "share": quiet / limit}
        threshold = enabled.get(WAKE)
        if threshold and claim(WAKE, completed) not in claimed:
            if between_reports:
                # The count changes only when the engine writes a report, so time without a
                # new count does not show time without a new step.
                unavailable[WAKE] = between_reports
            elif quiet / limit >= threshold:
                match(WAKE, claim(WAKE, completed))
            else:
                delays.append(threshold * limit - quiet)
        threshold = enabled.get(CANCEL)
        if threshold and CANCEL not in claimed:
            due = max(threshold * limit, terms.cancel_min_execution_s or 0)
            unread = next((key for key in progress.facts if key.startswith("unread_")), None)
            if completed:
                unavailable[CANCEL] = "steps_completed"
            elif since:
                unavailable[CANCEL] = "zero_steps_not_seen_from_the_start"
            elif between_reports or unread:
                unavailable[CANCEL] = between_reports or unread
            elif elapsed >= due:
                match(CANCEL, CANCEL)
            else:
                delays.append(due - elapsed)

    name = "wake_on_inner_limit"
    if name in enabled and name not in claimed:
        inner = progress.inner
        if inner is None or inner.iteration is None or inner.iteration < 0:
            unavailable[name] = "no_current_inner_iteration"
        elif inner.limit is None or inner.limit <= 0:
            unavailable[name] = "no_positive_inner_limit"
        else:
            evidence["inner"] = inner.model_dump(mode="json")
            if inner.iteration >= inner.limit:
                match(name, name)

    name = "wake_qm_temperature"
    if name in enabled and name not in claimed:
        saved = prior.get("temperature") or {}
        carried = ({k: v for k, v in saved.items() if k != "scope"}
                   if saved.get("scope") == scope and not progress.sample_gap else {})
        reading, reason, deviates = _temperature(enabled[name], progress, carried)
        history.pop("temperature", None)
        if reading:
            history["temperature"] = {**reading, "scope": scope}
            evidence["temperature"] = reading
        if reason:
            unavailable[name] = reason
        elif deviates:
            match(name, name)

    action = "cancel" if CANCEL in matched else "wake" if matched else None
    return WatchDecision(action, tuple(matched), tuple(claims), evidence, unavailable, history,
                         min(delays, default=None))
