"""The inputs and terminal result of one workflow assignment."""

import json
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Literal, Protocol

from myrmidon.core.observation import Observation

Role = Literal["lead", "critic", "operator"]


@dataclass(frozen=True)
class Attachment:
    path: str
    sha256: str
    media_type: str
    content: bytes


class ScopedTools(Protocol):
    def call(self, name: str, arguments: dict) -> Observation: ...


@dataclass(frozen=True)
class Limits:
    """An absent bound is not enforced by the runner."""

    study_tokens: int | None
    session_tokens: int
    uncached_tokens: int | None
    model_calls: int
    output_tokens: int | None
    deadline: float | None


@dataclass(frozen=True)
class RoleRequest:
    """The rendered task already includes any handoff, exactly once."""

    instructions: str
    task: str
    role: Role
    phase: str
    checkpoint: str
    round: int
    model_route: str
    attachments: tuple[Attachment, ...]
    study: Path | None
    assignment_id: str
    assigned_job: str | None
    assigned_recovery: str | None
    unattended: bool
    tools: tuple[dict, ...]
    result_limits: dict
    channel: ScopedTools | None
    limits: Limits
    handoff: str


@dataclass(frozen=True)
class RoleResult:
    outcome: Literal["completed", "limit", "waiting_for_person", "failed"]
    reason: str
    final_text: str | None
    usage: dict[str, int]
    transcript_ref: str


OPERATOR_TOKEN_LIMIT = 250_000


class StopReason(StrEnum):
    COMPLETED = "COMPLETED"
    MAX_TURNS = "MAX_TURNS"
    TOKEN_BUDGET = "TOKEN_BUDGET"
    WALL_CLOCK = "WALL_CLOCK"
    MODEL_ERROR = "MODEL_ERROR"
    # the reply hit the output-token limit: what was cut off is not an answer
    TRUNCATED = "TRUNCATED"
    # the researcher pressed Ctrl-C (chat): the session is kept, the question unanswered
    INTERRUPTED = "INTERRUPTED"
    # the model looked at a job that is still running: the
    # episode ends there, the job named in ``Episode.waiting_on``, for its caller to wait on
    WAITING = "WAITING"
    JOB_STOPPED = "JOB_STOPPED"
    # the tokens every call of the episode was billed reached what its caller may still
    # spend: the caller's ceiling, not the episode's work
    TOKEN_CEILING = "TOKEN_CEILING"


BUDGET_STOPS = (StopReason.TOKEN_BUDGET, StopReason.MAX_TURNS, StopReason.WALL_CLOCK)


def watch_reply(answer: str, observations: Sequence[str]) -> dict:
    """The lead's reply to a watch event as the recorded reason to keep waiting.

    A JSON object anywhere in the reply (bare, fenced or within prose) gives the reason; else
    the reply's text is the reason. The decision cites the provisional observations read in
    the episode; another ID the reply names is kept as a note. Unknown keys are ignored."""
    stated: dict = {}
    decoder = json.JSONDecoder()
    for at, char in enumerate(answer):
        if char != "{":
            continue
        try:
            value, _ = decoder.raw_decode(answer, at)
        except ValueError:
            continue
        if isinstance(value, dict):
            stated = value
            break
    reason = stated.get("reason")
    if not isinstance(reason, str) or not reason.strip():
        reason = answer.strip() or "The lead's reply was empty."
    decision = {"action": "wait", "reason": reason.strip()[:2000],
                "observations": list(dict.fromkeys(observations))}
    named = stated.get("observations")
    notes = [str(ref) for ref in named if str(ref) not in observations] if isinstance(
        named, list) else []
    if notes:
        decision["notes"] = notes
    return decision
