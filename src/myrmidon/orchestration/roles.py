"""The inputs and terminal result of one workflow assignment."""

import fcntl
import json
import os
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from tempfile import gettempdir
from threading import Event, Thread
from typing import Literal, Protocol

from myrmidon.core.observation import Observation
from myrmidon.core.tool import ToolContext

Role = Literal["lead", "critic", "operator"]
BINDING_FIELDS = ("assignment_id", "role", "phase", "checkpoint", "round", "review_digest",
                  "mandate_digest")


@dataclass(frozen=True)
class Attachment:
    path: str
    sha256: str
    media_type: str
    content: bytes


class ScopedTools(Protocol):
    provenance_ids: list[str]
    settled: bool

    def call(self, name: str, arguments: dict) -> Observation: ...

    def unavailable(self, name: str, arguments: dict) -> None: ...


@dataclass(frozen=True)
class Limits:
    """An absent bound is not enforced by the runner."""

    study_tokens: int | None
    session_tokens: int
    uncached_tokens: int | None
    model_calls: int
    output_tokens: int | None
    deadline: float | None  # Unix time in seconds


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
    billed_tokens: int | None = None
    stop_on_wait: bool = False
    watch_event: dict | None = None
    mandate_digest: str | None = None
    assigned_stage: str | None = None
    review_digest: str = ""
    transcript_ref: str | None = None
    journal: "Journal | None" = None
    study_ceiling: int | None = None
    continued: bool = False
    runner_info: dict[str, str] | None = None

    @property
    def runtime_dir(self) -> Path:
        return Path(gettempdir()) / f"myrmidon-{self.assignment_id}"

    @property
    def binding(self) -> dict:
        """The assignment coordinates the conductor records with each result."""
        binding = {key: getattr(self, key) for key in BINDING_FIELDS}
        binding["mandate_digest"] = self.mandate_digest or ""
        return binding


@dataclass(frozen=True)
class RoleResult:
    outcome: Literal["completed", "limit", "waiting_for_person", "failed"]
    reason: str
    final_text: str | None
    usage: dict[str, int]
    transcript_ref: str
    error: str | None = None
    waiting_on: str | None = None
    watch: dict | None = None
    binding: dict | None = None

    @property
    def turns(self) -> int:
        return self.usage.get("n_turns", self.usage.get("model_calls", 0))

    @property
    def calls(self) -> int:
        return max(self.turns, self.usage.get("model_calls", 0))

    @property
    def tokens(self) -> int:
        return max(0, self.usage["prompt_tokens"]) + max(0, self.usage["completion_tokens"])

    @property
    def stop(self) -> "StopReason":
        try:
            return StopReason(self.reason)
        except ValueError:
            pass
        if self.outcome == "limit":
            if self.reason == "study_tokens":
                return StopReason.TOKEN_CEILING
            return StopReason.MAX_TURNS if self.reason == "model_calls" else StopReason.TOKEN_BUDGET
        return StopReason.COMPLETED if self.outcome == "completed" else StopReason.MODEL_ERROR


class Runner(Protocol):
    def run(self, request: RoleRequest, cancel: Event) -> RoleResult: ...


# Installed by the server alongside the tools.
tool_session: Callable[[ToolContext, RoleRequest, Event], AbstractContextManager[RoleRequest]]


class Journal:
    """The append-only workflow events shared with the lead's transcript."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.listener = None

    @contextmanager
    def locked(self, *, durable=False, cancel: Event | None = None):
        """Serialize the balance read and append. Notify observers only after unlocking."""
        records = []
        with self.path.open("a") as fh:
            fcntl.flock(fh, fcntl.LOCK_EX)

            def append(kind: str, **payload):
                record = {"ts": datetime.now(UTC).isoformat(timespec="seconds"),
                          "kind": kind, **payload}
                fh.write(json.dumps(record, default=str, sort_keys=True) + "\n")
                if durable:
                    fh.flush()
                    os.fsync(fh.fileno())
                records.append(record)

            yield append
        if self.listener is not None:
            for record in records:
                if cancel is None:
                    self.listener(record)
                    continue
                # A listener can itself request a stop and then block indefinitely.
                observer = Thread(target=self.listener, args=(record,), daemon=True)
                observer.start()
                while observer.is_alive() and not cancel.is_set():
                    observer.join(0.01)

    def emit(self, kind: str, **payload) -> None:
        with self.locked() as append:
            append(kind, **payload)

    def events(self) -> list[dict]:
        if not self.path.exists():
            return []
        out = []
        with self.path.open() as fh:
            for line in fh:
                if not line.endswith("\n"):  # still being written
                    break
                line = line.strip()
                if line:
                    out.append(json.loads(line))
        return out


CANCEL_SECONDS = 1.0
ROLE_SECONDS = 3600
OPERATOR_SECONDS = 900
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
