"""Job store: sqlite tracking of async jobs, persistent across server restarts.

``meta`` is a free JSON column for what the submitting tool needs back at
collection time (declared script outputs, the core-hour estimate, ...).
"""

from __future__ import annotations

import fcntl
import json
import sqlite3
import uuid
from collections.abc import Callable
from contextlib import closing, contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path

from pydantic import BaseModel, Field

from myrmidon.core.provenance import CALL_EVENT, CALL_MANDATE
from myrmidon.core.tool import Refused
from myrmidon.core.validation import Precondition, Theirs
from myrmidon.errors import JobNotFoundError, WorkspaceError
from myrmidon.execution.accounting import remaining_core_h
from myrmidon.execution.backend import CancelResult, JobSpec, JobState

_SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    job_id TEXT PRIMARY KEY,
    backend TEXT NOT NULL,
    handle TEXT NOT NULL,
    spec TEXT NOT NULL,
    state TEXT NOT NULL,
    submitted_at TEXT NOT NULL,
    finished_at TEXT,
    exit_code INTEGER,
    label TEXT,
    meta TEXT,
    attempt_key TEXT,
    revision INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS job_cancellations (
    job_id TEXT NOT NULL REFERENCES jobs(job_id),
    request_key TEXT NOT NULL,
    intent TEXT NOT NULL,
    result TEXT,
    PRIMARY KEY (job_id, request_key)
);
"""


class JobRecord(BaseModel):
    job_id: str
    backend: str
    handle: str
    spec: JobSpec
    state: JobState
    submitted_at: str
    finished_at: str | None = None
    exit_code: int | None = None
    label: str | None = None
    meta: dict = Field(default_factory=dict)
    revision: int = 0

    def watch_state(self, entry: dict, latest: CancelRequest | None) -> str:
        """Delivery state of a saved trigger, independent of the job's final outcome."""
        if entry.get("late"):
            return "superseded"
        if entry["delivered_at"] is not None:
            return "delivered"
        event = entry["event"]
        if self.state.terminal or event["digest"] != self.meta.get("mandate"):
            return "superseded"
        # A stop takes precedence over earlier wakes, including after an explicit retry.
        if latest and latest.actor == "watch":
            if event["action"] != "cancel" or latest.observation_ref != event["event_id"]:
                return "superseded"
            if latest.result and latest.result.disposition == "accepted":
                return "requested"
        elif self.meta["watch"]["events"][-1]["event"]["action"] == "cancel":
            return "superseded"
        return "pending"


class CancelIntent(BaseModel):
    request_key: str
    actor: str
    reason: str
    observation_ref: str
    approved_term: str | None = None
    requested_at: datetime


class CancelRequest(CancelIntent):
    result: CancelResult | None = None


JOBSTORE_FILENAME = "jobs.sqlite"
#: the layout of the store as this code leaves it, stated in the file (sqlite's
#: ``user_version``); a store that states none was written before stores stated one
STORE_SCHEMA = 1
#: consecutive polls a scheduler answers without knowing a job before it is ended as unknown
UNKNOWN_POLL_LIMIT = 10
#: the same once a stop was accepted: a few, since accounting can lag the scheduler's queue
UNKNOWN_POLLS_AFTER_STOP = 3
#: how long an accepted stop may stay unconfirmed before a manual request sends it again
CANCEL_RESEND_AFTER = timedelta(minutes=5)


_COLUMNS = ("job_id", "backend", "handle", "spec", "state", "submitted_at", "finished_at",
            "exit_code", "label", "meta", "revision")


def open_jobstore(workspace) -> JobStore:
    """The workspace's job store — the one durable record of every submission."""
    return JobStore(workspace.state_dir / JOBSTORE_FILENAME)


class JobStore:
    def __init__(self, path: Path, *, read_only: bool = False):
        """The store at ``path``: made, or brought to the current columns and stamped with
        their number, when opened to write; ``read_only`` opens an existing one as it
        stands, and every read of it leaves its file, schema and rows as they were. A store
        a later layout was written to is refused either way."""
        self.path = path
        self.read_only = read_only
        with closing(self._conn()) as conn, conn:
            stated = conn.execute("PRAGMA user_version").fetchone()[0]
            if stated > STORE_SCHEMA:
                raise WorkspaceError(
                    f"{self.path.name} states schema {stated}, and this version of myrmidon "
                    f"reads a job store up to schema {STORE_SCHEMA}: a later version wrote "
                    "it")
            if read_only:
                return
            conn.executescript("BEGIN IMMEDIATE;\n" + _SCHEMA)
            columns = {row[1] for row in conn.execute("PRAGMA table_info(jobs)")}
            if "meta" not in columns:  # stores created before the column existed
                conn.execute("ALTER TABLE jobs ADD COLUMN meta TEXT")
            if "attempt_key" not in columns:
                conn.execute("ALTER TABLE jobs ADD COLUMN attempt_key TEXT")
            if "revision" not in columns:
                conn.execute("ALTER TABLE jobs ADD COLUMN revision INTEGER NOT NULL DEFAULT 0")
            conn.execute("CREATE UNIQUE INDEX IF NOT EXISTS job_attempt ON jobs(attempt_key)")
            if stated != STORE_SCHEMA:
                conn.execute(f"PRAGMA user_version = {STORE_SCHEMA}")

    def _conn(self) -> sqlite3.Connection:
        if self.read_only:
            return sqlite3.connect(f"{Path(self.path).resolve().as_uri()}?mode=ro", uri=True)
        return sqlite3.connect(self.path)

    @contextmanager
    def _write(self):
        """Read guards and update the attempt under one SQLite writer lock."""
        with closing(self._conn()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            yield conn

    def _rows(self, where: str = "", args: tuple = ()) -> list[tuple]:
        """The records' columns in ``_COLUMNS`` order, submission order."""
        with closing(self._conn()) as conn:
            have = {row[1] for row in conn.execute("PRAGMA table_info(jobs)")}
            columns = ", ".join(c if c in have else "NULL" for c in _COLUMNS)
            return conn.execute(f"SELECT {columns} FROM jobs {where} "
                                "ORDER BY submitted_at, rowid", args).fetchall()

    @staticmethod
    def _record(row: tuple) -> JobRecord:
        return JobRecord(job_id=row[0], backend=row[1], handle=row[2],
                         spec=JobSpec.model_validate(json.loads(row[3])),
                         state=JobState(row[4]), submitted_at=row[5], finished_at=row[6],
                         exit_code=row[7], label=row[8],
                         meta=json.loads(row[9]) if row[9] else {}, revision=row[10] or 0)

    def _current(self, conn, job_id: str) -> JobRecord:
        columns = ", ".join(_COLUMNS)
        row = conn.execute(f"SELECT {columns} FROM jobs WHERE job_id = ?",  # noqa: S608
                           (job_id,)).fetchone()
        if row is None:
            raise JobNotFoundError(f"unknown job '{job_id}'")
        return self._record(row)

    @staticmethod
    def _save(conn, current: JobRecord, *, fields: dict | None = None,
              clear_attempt: bool = False, **changes) -> JobRecord:
        """Apply changes to the current row read under the writer lock."""
        record = current.model_copy(update={
            **changes, "meta": {**current.meta, **(fields or {})}, "revision": current.revision + 1,
        })
        conn.execute(
            "UPDATE jobs SET handle=?, state=?, finished_at=?, exit_code=?, meta=?, revision=?,"
            " attempt_key=CASE WHEN ? THEN NULL ELSE attempt_key END WHERE job_id=?",
            (record.handle, record.state.value, record.finished_at, record.exit_code,
             json.dumps(record.meta), record.revision, clear_attempt, record.job_id),
        )
        return record

    def add(
        self,
        backend: str,
        handle: str,
        spec: JobSpec,
        label: str | None = None,
        meta: dict | None = None,
    ) -> str:
        with self._write() as conn:
            return self._insert(conn, backend, handle, spec, label, meta)

    def _insert(self, conn, backend, handle, spec, label, meta, key=None):
        job_id = "job-" + uuid.uuid4().hex
        if key:
            spec = spec.model_copy(update={"attempt_id": job_id})
        meta = dict(meta or {})
        if CALL_EVENT.get():
            meta["event_id"] = CALL_EVENT.get()
        if CALL_MANDATE.get():
            meta["mandate"] = CALL_MANDATE.get()
        conn.execute(
            "INSERT INTO jobs (job_id, backend, handle, spec, state, submitted_at,"
            " label, meta, attempt_key) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (job_id, backend, handle, spec.model_dump_json(), JobState.QUEUED.value,
             datetime.now(UTC).isoformat(timespec="seconds"), label, json.dumps(meta), key))
        return job_id

    def reserve(self, backend, spec, label, meta, key, ceiling, digests, *,
                legacy_key: Callable[[str], str | tuple[str, ...]] | None = None,
                recovery_parent: JobRecord | None = None,
                allowance_limit: Callable[[float, float], Theirs | None] | None = None
                ) -> tuple[str, bool]:
        """Resolve existing reservations and charge a new attempt in one transaction."""
        with self._write() as conn:
            if recovery_parent is not None:
                key = self._recovery_key(conn, label, recovery_parent)
                legacy_key = None
            keys = [key]
            if legacy_key is not None:
                backends = conn.execute("SELECT DISTINCT backend FROM jobs "
                                        "WHERE attempt_key IS NOT NULL")
                for (name,) in backends:
                    prior = legacy_key(name)
                    keys.extend((prior,) if isinstance(prior, str) else prior)
            standing, predecessors = [], []
            for root in dict.fromkeys(keys):
                candidate = root
                while found := conn.execute(
                    "SELECT job_id, state, meta FROM jobs WHERE attempt_key=?", (candidate,)
                ).fetchone():
                    previous, state, raw = found
                    collected = json.loads(raw or "{}").get("collected")
                    if state != JobState.FAILED.value or not collected:
                        standing.append(previous)
                        break
                    candidate = previous
                else:
                    if candidate != root:
                        predecessors.append(candidate)

            matches = standing or predecessors
            if len(matches) > 1:
                attempts = ", ".join(sorted(matches))
                raise Refused([Precondition(
                    id="JOB_RESERVATION_AMBIGUOUS",
                    message=f"Multiple reservations match this submission: {attempts}.",
                    suggestion="Use job_status with each job ID to check the attempts.")])
            if standing:
                return standing[0], False
            if predecessors:
                key = predecessors[0]

            # A change in resources or inputs gives the request a new key. Keep
            # the stage reserved until the attempt being stopped actually ends.
            if label and label.startswith("stage:"):
                stage = label.split(":", 2)[1]
                if recovery_parent is None:
                    latest = conn.execute(
                        "SELECT job_id, state, meta FROM jobs WHERE label=? "
                        "ORDER BY rowid DESC LIMIT 1", (f"stage:{stage}",)).fetchone()
                    if (latest and latest[1] == JobState.CANCELLED.value
                            and json.loads(latest[2]).get("mandate") == CALL_MANDATE.get()
                            and (cancel := self._last_cancel(conn, latest[0]))
                            and cancel.actor == "watch" and cancel.result
                            and cancel.result.disposition == "accepted"):
                        raise Refused([Precondition(
                            id="RECOVERY_ASSIGNMENT",
                            message=f"stage {stage} has a watch-stopped attempt {latest[0]}",
                            suggestion="use its assigned operator to prepare and run a revision")])
                stopping = conn.execute(
                    "SELECT job_id, label FROM jobs WHERE state IN (?, ?, ?) "
                    "AND label LIKE 'stage:%' AND EXISTS (SELECT 1 FROM job_cancellations "
                    "WHERE job_cancellations.job_id = jobs.job_id)",
                    (JobState.QUEUED.value, JobState.RUNNING.value, JobState.UNKNOWN.value))
                for job_id, active_label in stopping:
                    if active_label.split(":", 2)[1] == stage:
                        raise Refused([Precondition(
                            id="STAGE_JOB_IN_FLIGHT",
                            message=f"Stage {stage} is awaiting the outcome of job {job_id}.",
                            suggestion=f"Use job_status job_id={job_id} to confirm its outcome.")])

            rows = conn.execute("SELECT meta FROM jobs")
            left = remaining_core_h(ceiling, (
                billed if (billed := m.get("core_h_billed")) is not None
                else m.get("core_h_estimate", 0.0)
                for (raw,) in rows
                if (m := json.loads(raw or "{}")).get("mandate") in digests))
            estimate = meta["core_h_estimate"]
            if allowance_limit and (refusal := allowance_limit(estimate, left)):
                raise Refused([refusal])
            if estimate > left:
                raise Refused([Theirs(id="MANDATE_CEILING", message=(
                    f"job needs {estimate:g} core-h and the mandate has {left:g} left"),
                    suggestion="wait for collection or ask the researcher to revise the ceiling")])
            return self._insert(conn, backend, "", spec, label, meta, key), True

    def _recovery_key(self, conn, label: str, parent: JobRecord) -> str:
        """Claim a stopped submission once, regardless of the replacement's booking shape."""
        submission, mandate = parent.meta.get("event_id"), parent.meta.get("mandate")
        key = f"recovery:{mandate}:{submission}"
        claimed = conn.execute("SELECT job_id FROM jobs WHERE attempt_key=?", (key,)).fetchone()
        # a replacement the scheduler rejected never ran and leaves the parent the latest
        latest = next(((job_id,) for job_id, raw in conn.execute(
            "SELECT job_id, meta FROM jobs WHERE label=? ORDER BY rowid DESC", (label,))
            if not json.loads(raw or "{}").get("rejected")), None)
        if claimed:
            raise Refused([Precondition(
                id="RECOVERY_ASSIGNMENT",
                message=f"submission {submission} already has replacement {claimed[0]}",
                suggestion=f"use job_status job_id={claimed[0]} to verify the replacement")])
        if latest == (parent.job_id,) and parent.label == label:
            current = self._current(conn, parent.job_id)
            keys = ("event_id", "mandate", "input_hashes", "collected", "collection_event")
            if (submission and mandate == CALL_MANDATE.get()
                    and current.state == parent.state
                    and current.state.terminal and current.spec == parent.spec
                    and current.meta.get("collected")
                    and all(current.meta.get(k) == parent.meta.get(k) for k in keys)):
                return key
        raise Refused([Precondition(
            id="RECOVERY_ASSIGNMENT",
            message=f"submission {submission} or its input receipt changed before reservation",
            suggestion="check the latest stage submission and collection before recovering")])

    def attach(self, job_id: str, handle: str, *, expected_revision: int | None = None) -> None:
        with self._write() as conn:
            try:
                current = self._current(conn, job_id)
            except JobNotFoundError:
                return
            if (handle and not current.handle and not current.state.terminal
                    and expected_revision in (None, current.revision)):
                self._save(conn, current, handle=handle)

    def reject(self, job_id: str, reason: str, *, expected_revision: int | None = None) -> None:
        with self._write() as conn:
            try:
                current = self._current(conn, job_id)
            except JobNotFoundError:
                return
            if (not current.handle and not current.state.terminal
                    and expected_revision in (None, current.revision)):
                self._save(conn, current, state=JobState.FAILED, clear_attempt=True,
                           finished_at=datetime.now(UTC).isoformat(),
                           fields={"core_h_billed": 0.0, "rejected": reason})

    def get(self, job_id: str) -> JobRecord:
        rows = self._rows("WHERE job_id = ?", (job_id,))
        if not rows:
            raise JobNotFoundError(f"unknown job '{job_id}'")
        return self._record(rows[0])

    def update(self, job_id: str, state: JobState, exit_code: int | None = None) -> None:
        self.observe(job_id, state, exit_code)

    def observe(self, job_id: str, state: JobState | None, exit_code: int | None,
                *, expected_revision: int | None = None, **fields) -> tuple[JobRecord, bool]:
        """Apply a current poll or preserve terminal evidence that arrives out of order."""
        with self._write() as conn:
            record = self._current(conn, job_id)
            if record.state.terminal:
                if state is not None and state.terminal:
                    record = self._merge_terminal(conn, record, state, exit_code, fields)
                return record, False
            attempted = fields.get("last_refresh_attempt_at")
            terminal = state is not None and state.terminal
            if not terminal and (
                expected_revision not in (None, record.revision)
                or attempted and attempted < (record.meta.get("last_refresh_attempt_at") or "")
            ):
                return record, False
            state = state or record.state
            if state == JobState.UNKNOWN and fields.get("refresh_status") == "observed":
                state, terminal = self._unknown(conn, record, fields)
            if exit_code is None:
                exit_code = record.exit_code
            finished = datetime.now(UTC).isoformat(timespec="seconds") if terminal else None
            updated = self._save(conn, record, state=state, exit_code=exit_code,
                                 finished_at=finished, fields=fields)
            return updated, state != record.state

    def _unknown(self, conn, record: JobRecord, fields: dict) -> tuple[JobState, bool]:
        """A poll the scheduler answered without knowing the job (its record purged, say).
        After ``UNKNOWN_POLL_LIMIT`` such polls in a row, or ``UNKNOWN_POLLS_AFTER_STOP`` once
        a stop was accepted, the attempt is ended as unknown with those facts, and its stage
        is free."""
        if record.state == JobState.UNKNOWN:
            polls, known = record.meta.get("unknown_polls", 0) + 1, record.meta.get("known_state")
        else:
            polls, known = 1, record.state.value
        fields.update(unknown_polls=polls, known_state=known)
        cancel = self._last_cancel(conn, record.job_id)
        stopped = bool(cancel and cancel.result and cancel.result.disposition == "accepted")
        if polls < (UNKNOWN_POLLS_AFTER_STOP if stopped else UNKNOWN_POLL_LIMIT):
            return JobState.UNKNOWN, False
        fields["ended_unknown"] = {
            "unknown_polls": polls, "cancel_accepted": stopped,
            "last_known_state": known,
            "backend_detail": fields.get("backend_detail")}
        return JobState.FAILED, True

    def _merge_terminal(self, conn, current, state, exit_code, fields) -> JobRecord:
        """Fill gaps in a confirmed exit or retain a contradictory observation separately."""
        exit_fields = ("exit_signal", "scheduler_exit_code", "program_exit_code")
        conflicting_exit = (
            exit_code is not None and current.exit_code not in (None, exit_code)
        ) or any(fields.get(key) is not None and current.meta.get(key) not in (None, fields[key])
                 for key in exit_fields)
        saved_clock = current.meta.get("progress_clock") or {}
        observed_clock = fields.get("progress_clock") or fields.get("accounting") or {}
        saved_native = current.meta.get("native_state") or saved_clock.get("native_state")
        observed_native = fields.get("native_state") or observed_clock.get("native_state")
        if (state == current.state and not conflicting_exit
                and (not observed_native or saved_native in (None, observed_native))):
            missing = {key: fields[key] for key in exit_fields
                       if fields.get(key) is not None and current.meta.get(key) is None}
            for actor in ("scheduler", "program"):
                source = f"{actor}_exit_source"
                if (fields.get(f"{actor}_exit_code") is not None and fields.get(source)
                        and current.meta.get(source) is None):
                    missing[source] = fields[source]
            code = current.exit_code if current.exit_code is not None else exit_code
            if not missing and code == current.exit_code:
                return current
            return self._save(conn, current, exit_code=code, fields=missing)
        conflicts = current.meta.get("terminal_conflicts", [])
        evidence = {**fields, "state": state.value, "exit_code": exit_code}
        if "accounting" in evidence:
            # Repeated accounting queries can report the same conflict at a later time.
            def facts(entry):
                return {k: v for k, v in entry.get("accounting", {}).items() if k != "observed_at"}

            if any(facts(entry) == facts(evidence) for entry in conflicts):
                return current
        elif evidence in conflicts:
            return current
        return self._save(conn, current, fields={"terminal_conflicts": [*conflicts, evidence]})

    def settle(self, record: JobRecord, billed: float, **fields) -> JobRecord:
        """Settle a terminal attempt once, using accounting read at the given revision."""
        with self._write() as conn:
            current = self._current(conn, record.job_id)
            if (current.revision != record.revision or not current.state.terminal
                    or current.meta.get("core_h_billed") is not None):
                return current
            return self._save(conn, current, fields={**fields, "core_h_billed": billed})

    def _cancel_requests(self, conn, job_id: str, *, latest: bool = False) -> list[CancelRequest]:
        if self.read_only and not conn.execute(
            "SELECT 1 FROM sqlite_schema WHERE type='table' AND name='job_cancellations'"
        ).fetchone():
            return []
        order = "ORDER BY rowid DESC LIMIT 1" if latest else "ORDER BY rowid"
        rows = conn.execute(
            f"SELECT intent, result FROM job_cancellations WHERE job_id=? {order}",  # noqa: S608
            (job_id,),
        )
        return [CancelRequest(**json.loads(intent), result=json.loads(result) if result else None)
                for intent, result in rows]

    def _last_cancel(self, conn, job_id: str) -> CancelRequest | None:
        requests = self._cancel_requests(conn, job_id, latest=True)
        return requests[0] if requests else None

    def cancellation(self, job_id: str) -> CancelRequest | None:
        with closing(self._conn()) as conn:
            return self._last_cancel(conn, job_id)

    def cancellations(self, job_id: str) -> list[CancelRequest]:
        """Return the attempt's cancellation requests in dispatch order."""
        with closing(self._conn()) as conn:
            return self._cancel_requests(conn, job_id)

    def pending_watch(self, job_id: str) -> dict | None:
        """Return a live wake or an automatic stop that needs a decision about retry."""
        record = self.get(job_id)
        watch = record.meta.get("watch") or {}
        if (record.state.terminal or not watch.get("events")
                or watch.get("digest") != record.meta.get("mandate")):
            return None
        latest = self.cancellation(job_id)
        if latest and latest.actor == "watch" and latest.result is None:
            # A missing reply becomes uncertain once the sender has released its lock.
            try:
                with (self.path.parent / f"{job_id}.cancel.lock").open("rb") as lock:
                    fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
                    latest = self.cancellation(job_id)
            except BlockingIOError:
                return None
            except FileNotFoundError:
                pass
        return next((entry["event"] for entry in watch["events"]
                     if record.watch_state(entry, latest) == "pending"), None)

    def ack_watch(self, job_id: str, event_id: str, *, decision: dict | None = None) -> bool:
        """Record delivery and its first decision, including for a superseded event."""
        def acknowledge(entry, state, meta):
            if entry["delivered_at"] is not None and (
                decision is None or entry.get("decision") is not None
            ):
                return False
            if entry["delivered_at"] is None:
                entry["delivered_at"] = datetime.now(UTC).isoformat()
            if decision is not None:
                entry["decision"] = decision
            if state.terminal or entry["event"]["digest"] != meta.get("mandate"):
                entry["late"] = True
            return True

        return self._update_watch_entry(job_id, event_id, acknowledge)

    def note_watch_cancel_refusal(self, job_id: str, event_id: str, report: dict) -> None:
        """Preserve the reason a lead stop could not reach dispatch."""
        def note(entry, _state, _meta):
            entry["cancel_refusal"] = report
            return True

        self._update_watch_entry(job_id, event_id, note)

    def _update_watch_entry(self, job_id, event_id, update) -> bool:
        with self._write() as conn:
            try:
                current = self._current(conn, job_id)
            except JobNotFoundError:
                return False
            watch = current.meta.get("watch")
            for entry in (watch or {}).get("events", []):
                if (entry["event"]["event_id"] == event_id
                        and update(entry, current.state, current.meta)):
                    self._save(conn, current, fields={"watch": watch})
                    return True
            return False

    @staticmethod
    def _merge_watch(current: JobRecord, record: JobRecord, watch: dict) -> dict | None:
        # A later passive poll in the same state leaves the active sample usable.
        if (current.state.terminal or current.state != record.state
                or current.handle != record.handle or current.meta.get("mandate") != watch["digest"]
                or current.meta.get("refresh_status") != record.meta.get("refresh_status")):
            return None
        saved = current.meta.get("watch") or {}
        previous = record.meta.get("watch") or {}
        persisted = {entry["event"]["event_id"]: entry for entry in saved.get("events", [])}
        sampled_events = {entry["event"]["event_id"] for entry in previous.get("events", [])}
        if ({key: value for key, value in saved.items() if key != "events"}
                != {key: value for key, value in previous.items() if key != "events"}
                or persisted.keys() != sampled_events):
            return None
        # A lead can acknowledge a wake while the scheduler or engine reader is busy.
        return {**watch, "events": [
            persisted.get(entry["event"]["event_id"], entry)
            for entry in watch["events"]
        ]}

    def save_watch(self, record: JobRecord, watch: dict, *, waking: bool) -> bool:
        """Store a bounded watch sample and claim its wake against the sampled job row."""
        with self._write() as conn:
            try:
                current = self._current(conn, record.job_id)
            except JobNotFoundError:
                return False
            if waking and self._last_cancel(conn, record.job_id):
                return False
            merged = self._merge_watch(current, record, watch)
            if merged is None:
                return False
            self._save(conn, current, fields={"watch": merged})
            return True

    def watch_tick(self, record: JobRecord):
        """Own one active sample across clients without holding a database transaction."""
        return self._attempt_lock(record, "watch")

    def reconcile_submission(self, record: JobRecord):
        """Own one scheduler lookup for an unattached reservation across clients."""
        return self._attempt_lock(record, "submission")

    def cancel_dispatch(self, record: JobRecord):
        """Own one attempt through reconciliation, dispatch and saving the reply."""
        return self._attempt_lock(record, "cancel")

    @contextmanager
    def _attempt_lock(self, record: JobRecord, purpose: str):
        # Keep the inode in place. The kernel releases ownership on process exit.
        with (self.path.parent / f"{record.job_id}.{purpose}.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                yield False
            else:
                yield True

    def claim_cancel(self, record: JobRecord, intent: CancelIntent, *,
                     retry_of: str | None = None,
                     watch: dict | None = None,
                     watch_event_id: str | None = None) -> tuple[CancelRequest | None, bool]:
        """Reserve one send for a live attempt. Release the transaction before dispatch."""
        with self._write() as conn:
            prior = self._last_cancel(conn, record.job_id)
            # An accepted stop the scheduler has not confirmed can be sent again by hand once
            # it has had time to land; never by the watch, and never on every poll.
            unconfirmed = (prior is not None and intent.actor != "watch"
                           and intent.requested_at - prior.requested_at >= CANCEL_RESEND_AFTER)
            if prior and (prior.request_key != retry_of
                          or prior.result and prior.result.disposition == "accepted"
                          and not unconfirmed):
                return prior, False
            if (unconfirmed and prior.actor == "watch" and prior.result is not None
                    and prior.result.disposition == "accepted"):
                # sent again, the watch's accepted stop is still the watch's
                intent = intent.model_copy(update={
                    "actor": "watch", "approved_term": prior.approved_term,
                    "observation_ref": prior.observation_ref})
            try:
                current = self._current(conn, record.job_id)
            except JobNotFoundError:
                return prior, False
            # Metadata such as a wake acknowledgement can advance the revision during
            # revalidation. Dispatch still requires the same confirmed scheduler poll.
            if (not current.handle or current.handle != record.handle
                    or current.state not in (JobState.QUEUED, JobState.RUNNING)
                    or current.state != record.state
                    or current.meta.get("refresh_status") != "observed"
                    or any(current.meta.get(key) != record.meta.get(key) for key in (
                        "mandate", "last_refresh_attempt_at", "observed_at", "cancel_poll_id",
                    ))):
                return prior, False
            if watch_event_id is not None:
                events = (current.meta.get("watch") or {}).get("events", [])
                if not any(entry["event"]["event_id"] == watch_event_id
                           and current.watch_state(entry, prior) == "pending" for entry in events):
                    return prior, False
            fields = {}
            if watch is not None:
                merged = self._merge_watch(current, record, watch)
                if merged is None:
                    return prior, False
                fields["watch"] = merged
            cur = conn.execute(
                "INSERT INTO job_cancellations (job_id, request_key, intent) VALUES (?, ?, ?)"
                " ON CONFLICT (job_id, request_key) DO NOTHING",
                (record.job_id, intent.request_key, intent.model_dump_json()),
            )
            if cur.rowcount == 0:
                return prior, False
            self._save(conn, current, fields=fields)
            return CancelRequest(**intent.model_dump()), True

    def finish_cancel(self, job_id: str, request_key: str, result: CancelResult) -> None:
        """Attach the backend's reply even if a poll has since observed job termination."""
        with self._write() as conn:
            if conn.execute(
                "UPDATE job_cancellations SET result=? WHERE job_id=? AND request_key=? "
                "AND result IS NULL", (result.model_dump_json(), job_id, request_key)
            ).rowcount:
                self._save(conn, self._current(conn, job_id))

    def set_meta(self, job_id: str, **fields) -> None:
        with self._write() as conn:
            self._save(conn, self._current(conn, job_id), fields=fields)

    def list(self, pending_only: bool = False) -> list[JobRecord]:
        records = [self._record(row) for row in self._rows()]
        if pending_only:
            records = [r for r in records if not r.state.terminal]
        return records
