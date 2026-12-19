"""Append-only provenance ledger: the trail every study leaves behind.

One JSONL file per workspace. Every tool call becomes a ProvenanceEvent with
the exact validated params, the exact argv (when a binary ran), engine
versions, and hashed input/output artifacts: the record of what ran, read by the
report, the summary and anyone checking a number.
"""

from __future__ import annotations

import fcntl
import json
import uuid
from collections.abc import Iterator
from contextvars import ContextVar
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, Field, SerializeAsAny, field_validator

from myrmidon.core.artifacts import ArtifactRef
from myrmidon.core.evidence import PreparedForm  # noqa: F401 — a result type events carry
from myrmidon.core.fitting import FitSummary  # noqa: F401 — a result type events carry
from myrmidon.core.lineage import COLLECTS
from myrmidon.core.observable import Measurement  # noqa: F401 — a result type events carry
from myrmidon.core.observation import Result, ToolError, read_result
from myrmidon.core.validation import Finding
from myrmidon.errors import WorkspaceError

LEDGER_FILENAME = "myrmidon.ledger.jsonl"

#: the digest of the approved mandate a submitting call is made under ("" for none), set by
#: the registry, read by the ledger event and the job store, so a mandate counts its own jobs
CALL_MANDATE: ContextVar[str] = ContextVar("CALL_MANDATE", default="")
#: the findings a running tool's own checks noticed (core/tool.py ``precheck``), gathered by
#: the registry onto the call's result; None outside a registry call
CALL_FINDINGS: ContextVar[list | None] = ContextVar("CALL_FINDINGS", default=None)
#: the event id the running call will be recorded under, minted when the call starts, so a
#: job submitted during the call can name the event that submitted it
CALL_EVENT: ContextVar[str] = ContextVar("CALL_EVENT", default="")
#: the artifacts the call the registry is running consumes, hashed before the tool ran:
#: what a job it submits must still read on the node (execution/receipt.py)
CALL_INPUTS: ContextVar[list | None] = ContextVar("CALL_INPUTS", default=None)


def new_event_id() -> str:
    return "ev-" + uuid.uuid4().hex[:12]


def collection_event_id(job_id: str) -> str:
    """One ledger identity for a job's terminal evidence, across collectors."""
    return "ev-" + uuid.uuid5(uuid.NAMESPACE_OID, job_id).hex


class ProvenanceEvent(BaseModel):
    event_id: str = Field(default_factory=new_event_id)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    tool: str
    params: dict = Field(default_factory=dict)
    command: list[str] | None = None
    engine_versions: dict[str, str] = Field(default_factory=dict)
    myrmidon_version: str = ""
    inputs: list[ArtifactRef] = Field(default_factory=list)
    outputs: list[ArtifactRef] = Field(default_factory=list)
    # warn-severity finding ids the call ran under, accepted by the person making it
    warnings_acknowledged: list[str] = Field(default_factory=list)
    ok: bool = True
    error: ToolError | None = None
    findings: list[Finding] = Field(default_factory=list)
    duration_s: float | None = None
    exit_code: int | None = None
    # the last lines of what a failed call's binary wrote, as the observation carried them:
    # the ledger is the one record of a call that ran in the session and left no job
    log_tail: str | None = None
    # "call" | "observe" | "gate_refused" | "waiting" | "session_start" | "session_end"
    kind: str = "call"
    # ids of the findings the call surfaced (gate, advisory, diagnosis): the durable
    # knowledge in play, by the name the code gives it
    knowledge_refs: list[str] = Field(default_factory=list)
    # Hash of the tool's params model JSON schema at the time of the call, so a reader
    # of an old ledger can tell which tools have changed what they take since
    params_schema: str = ""
    # the digest of the approved mandate the call was made under (core/mandate.py): set on
    # a submission, on the approval itself, and on a measurement made while one holds
    mandate: str = ""
    # what a measuring call read: the quantities it states, each with its statistics and
    # unit, the file they were read from, and the deliverable or stage they are of
    measured: dict = Field(default_factory=dict)
    # what the call found, as the typed result its observation carried; read back as that
    # type by the name it states
    result: SerializeAsAny[Result] | None = None
    # how each atom-bearing output's atoms stand to an input's, as the tool's contract
    # declared for these parameters (core/contracts.layout_records), bound to the hashes
    # of the files this call read and wrote
    layouts: list[dict] = Field(default_factory=list)
    # the call read or wrote a file a simulated run wrote, or one made from such a file: its
    # numbers are invented, whatever it computed from them
    synthetic: bool = False
    # an older record's ``choices_stated`` and ``choices_settled`` are read past: the
    # study's decisions are its results (core/evidence.py::study_decisions)

    @field_validator("findings", mode="before")
    @classmethod
    def _findings(cls, value):
        return [Finding.read(f) for f in value] if isinstance(value, list) else value

    @field_validator("result", mode="before")
    @classmethod
    def _typed(cls, value):
        return read_result(value)


#: the event that opens a session's calls in a study
SESSION_START = "session_start"


def session_start(session: str, sandbox: str, client: str) -> ProvenanceEvent:
    """The record that a session reached this study: its id, the sandbox it ran under
    (``enforce``, ``off``, or ``none`` for a client started without the launcher) and its
    client, so a report says under which mode its calls were made."""
    return ProvenanceEvent(tool=SESSION_START, kind=SESSION_START,
                           params={"session": session, "sandbox": sandbox, "client": client})


#: the event that closes a session's calls in a study, with the model tokens it spent
SESSION_END = "session_end"


def session_end(session: str, tokens: int | None) -> ProvenanceEvent:
    """The record that a session has ended: its id and the model tokens it spent through the
    relay, the client's requests and its shell's together (None: no relay counted them)."""
    return ProvenanceEvent(tool=SESSION_END, kind=SESSION_END,
                           params={"session": session, "tokens": tokens})


#: the last ledger's synthetic outputs, by its path, size and modification time
_SYNTHETIC_OUTPUTS: dict = {}


def said_synthetic(path: Path) -> bool:
    """Whether the sidecar beside ``path`` says a simulated run wrote it."""
    try:
        return bool(json.loads(path.with_name(path.name + ".myrmidon.json").read_text())
                    .get("synthetic"))
    except (OSError, ValueError, AttributeError):
        return False


#: the layout of a ledger line as this code writes it, stated on the line (``schema``)
#: beside the event's fields; a line that states none was written before lines stated one
EVENT_SCHEMA = 1


class ProvenanceLedger:
    def __init__(self, path: Path):
        self.path = path

    def append(self, event: ProvenanceEvent, *, once: bool = False,
               collected_inline: str = "") -> str:
        with self.path.open("a") as fh:
            fcntl.flock(fh, fcntl.LOCK_EX)
            if once and self.get(event.event_id) is not None:
                if not collected_inline:
                    return event.event_id
                # A concurrent poll restored the accepted submission while its caller
                # waited. Preserve the caller's terminal evidence as a linked collection.
                collection = collection_event_id(collected_inline)
                if self.get(collection) is not None:
                    return collection
                event = event.model_copy(update={
                    "knowledge_refs": [*event.knowledge_refs, f"{COLLECTS}{event.event_id}"],
                    "event_id": collection})
            fh.write(json.dumps({**event.model_dump(mode="json"), "schema": EVENT_SCHEMA},
                                sort_keys=True) + "\n")
        return event.event_id

    def events(self) -> Iterator[ProvenanceEvent]:
        if not self.path.exists():
            return
        with self.path.open() as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                held = json.loads(line)
                stated = held.get("schema", 0)
                if stated > EVENT_SCHEMA:
                    raise WorkspaceError(
                        f"{self.path.name} holds an event of schema {stated}, and this "
                        f"version of myrmidon reads events up to schema {EVENT_SCHEMA}: a "
                        "later version wrote it")
                yield ProvenanceEvent.model_validate(held)

    def synthetic(self, inputs, outputs=()) -> bool:
        """Whether a call that read ``inputs`` and wrote ``outputs`` stands on a simulated run:
        one of its files says a simulated run wrote it, or it read, at its path and in its
        bytes, one a synthetic call wrote."""
        root = self.path.parent
        if any(said_synthetic(root / ref.path) for ref in (*inputs, *outputs)):
            return True
        return bool(inputs) and bool({(ref.path, ref.sha256) for ref in inputs}
                                     & self.synthetic_outputs())

    def synthetic_outputs(self) -> set[tuple[str, str]]:
        """(path, SHA-256) of every file a synthetic call wrote, but a copy of a real file it
        read; read once per state of the ledger."""
        try:
            stat = self.path.stat()
        except OSError:
            return set()
        key = (str(self.path), stat.st_size, stat.st_mtime_ns)
        if _SYNTHETIC_OUTPUTS.get("key") != key:
            found: set[tuple[str, str]] = set()
            for ev in self.events():
                if ev.synthetic:
                    real = {ref.sha256 for ref in ev.inputs
                            if (ref.path, ref.sha256) not in found
                            and not said_synthetic(self.path.parent / ref.path)}
                    found |= {(a.path, a.sha256) for a in ev.outputs if a.sha256 not in real}
            _SYNTHETIC_OUTPUTS.update(key=key, found=found)
        return _SYNTHETIC_OUTPUTS["found"]

    def get(self, event_id: str) -> ProvenanceEvent | None:
        for ev in self.events():
            if ev.event_id == event_id:
                return ev
        return None

    def producer(self, ref: ArtifactRef, *, before: str = "") -> str:
        """Unique successful writer of the exact artifact before the consuming event."""
        found = ""
        for ev in self.events():
            if ev.event_id == before:
                break
            if ev.ok and ref in ev.outputs:
                if found:
                    return ""
                found = ev.event_id
        return found

    def last_output(self, path: str) -> ArtifactRef | None:
        """The most recent record of ``path`` (workspace-relative) as a call's output: what
        the file hashed to when the harness produced it. None when no call produced it."""
        found = None
        for ev in self.events():
            for art in ev.outputs:
                if art.path == path:
                    found = art
        return found


def shquote(arg: str) -> str:
    """Quote one argument for a POSIX shell: the job backends write scripts with it."""
    if arg and all(c.isalnum() or c in "@%+=:,./-_" for c in arg):
        return arg
    return "'" + arg.replace("'", "'\\''") + "'"
