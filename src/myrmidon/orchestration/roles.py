"""The inputs and terminal result of one workflow assignment."""

from dataclasses import dataclass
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
