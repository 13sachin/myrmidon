"""Episode transcripts: every message, tool call, result, and usage record.

One JSONL file per episode, keyed to the workspace ledger via provenance ids. The format
is documented, with every event and field, in ``docs/FORMATS.md``.

Every request to the model is in it verbatim (``model_call``): the messages added since
the previous request, the hash of the tool schemas offered (each set written once, as
``tool_schemas``), the settings, and the reply — reasoning included — or the error.
:func:`model_calls` rebuilds exactly what each request carried.

A message's ``content`` is JSON: a text, or — a user message that shows the model an image —
a list of parts, ``{"type": "text", "text": ...}`` and :func:`image_part` references. An
image is recorded by its path and digest, never as bytes or as a provider's object, so a
history read back is the one that was sent.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from datetime import UTC, datetime
from pathlib import Path


class Transcript:
    def __init__(self, directory: Path, episode_id: str | None = None):
        directory.mkdir(parents=True, exist_ok=True)
        self.episode_id = episode_id or "ep-" + uuid.uuid4().hex[:8]
        self.path = directory / f"{self.episode_id}.jsonl"
        # sees each record as it is written (a terminal rendering the session)
        self.listener = None

    def emit(self, kind: str, **payload) -> None:
        record = {
            "ts": datetime.now(UTC).isoformat(timespec="seconds"),
            "kind": kind,
            **payload,
        }
        with self.path.open("a") as fh:
            fh.write(json.dumps(record, default=str, sort_keys=True) + "\n")
        if self.listener is not None:
            self.listener(record)

    def events(self) -> list[dict]:
        if not self.path.exists():
            return []
        out = []
        with self.path.open() as fh:
            for line in fh:
                line = line.strip()
                if line:
                    out.append(json.loads(line))
        return out


#: the transcript format (docs/FORMATS.md), stated by the `trace` event that opens every
#: session. Adding an optional field keeps it; removing, renaming or changing the meaning of
#: an event or a field moves it.
TRANSCRIPT_FORMAT = 1


def image_part(path: str, media_type: str, sha256: str) -> dict:
    """The content part by which a user message shows the model an image the study holds:
    its path within the study, its media type and the SHA-256 of its content. The model's
    adapter reads the file as each request is made, and sends it only as that content."""
    return {"type": "image", "path": path, "media_type": media_type, "sha256": sha256}


class TraceError(ValueError):
    """A transcript whose trace does not add up to the history it claims."""


def digest(messages: list[dict]) -> str:
    return hashlib.sha256(json.dumps(messages, sort_keys=True, default=str)
                          .encode()).hexdigest()


def _replay(events: list[dict], check: bool):
    """(history, calls): the message history the trace implies after each event, and one
    entry per ``model_call``."""
    schemas: dict[str, list] = {}
    history: list[dict] = []
    calls: list[dict] = []
    for ev in events:
        kind = ev.get("kind")
        if kind == "tool_schemas":
            schemas[ev["sha256"]] = ev["schemas"]
        elif kind == "resumed":
            history = list(ev["replace"]) if "replace" in ev else history + ev["append"]
            if check and digest(history) != ev["sha256"]:
                raise TraceError(f"the history restored at call {len(calls) + 1} is not "
                                 "the one the trace records")
        elif kind == "model_call":
            history = history + ev["append"]
            call = {"model": ev["model"], "messages": history,
                    "tools": schemas.get(ev["tools"]), "settings": ev["settings"]}
            if check and call["tools"] is None:
                raise TraceError(f"call {ev['call']} names schemas {ev['tools'][:12]} the "
                                 "transcript never wrote")
            call["response" if "response" in ev else "error"] = ev.get("response",
                                                                         ev.get("error"))
            calls.append(call)
    return history, calls


def model_calls(events: list[dict]) -> list[dict]:
    """Each request as it was made: ``model``, ``messages``, ``tools``, ``settings``, and the
    ``response`` (or ``error``) it got. Raises :class:`TraceError` where the trace does not
    add up."""
    return _replay(events, check=True)[1]


def trace_history(events: list[dict], check: bool = True) -> list[dict]:
    """The message history as far as the trace has recorded it."""
    return _replay(events, check)[0]


def restored_history(events: list[dict]) -> list[dict]:
    """Close the final recorded reply with its durable results in provider call order."""
    history = trace_history(events, check=False)
    for index in range(len(events) - 1, -1, -1):
        event = events[index]
        if event["kind"] == "resumed":
            return history
        if event["kind"] == "model_call":
            break
    else:
        return history
    reply = event.get("response")
    if not reply:
        return history
    assistant = {"role": "assistant", "content": reply.get("content")}
    calls = reply.get("tool_calls", [])
    if not calls:
        return [*history, assistant]
    assistant["tool_calls"] = [
        {"id": c["id"], "type": "function",
         "function": {"name": c["name"], "arguments": c["arguments"]}} for c in calls]
    answers = {e["tool_call_id"]: e["result_text"] for e in events[index + 1:]
               if e.get("tool_call_id") and "result_text" in e}
    missing = json.dumps({
        "ok": False, "interrupted": True,
        "summary": "Interrupted before a result was recorded. Check the workspace and job_status "
                   "before repeating this action."})
    return [*history, assistant, *({"role": "tool", "tool_call_id": c["id"],
                                    "content": answers.get(c["id"], missing)} for c in calls)]
