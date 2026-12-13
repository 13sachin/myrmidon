"""Job store: sqlite tracking of async jobs, persistent across server restarts.

``meta`` is a free JSON column for what the submitting tool needs back at
collection time (declared script outputs, the core-hour estimate, ...).
"""

from __future__ import annotations

import fcntl
import json
import sqlite3
import uuid
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, Field

from myrmidon.core.provenance import CALL_EVENT, CALL_MANDATE
from myrmidon.core.tool import Refused
from myrmidon.core.validation import Precondition, Theirs
from myrmidon.errors import JobNotFoundError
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
    attempt_key TEXT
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


#: what a record is read from, in order; a column an older store lacks reads as NULL
_COLUMNS = ("job_id", "backend", "handle", "spec", "state", "submitted_at", "finished_at",
            "exit_code", "label", "meta")


def open_jobstore(workspace) -> JobStore:
    """The workspace's job store — the one durable record of every submission."""
    return JobStore(workspace.state_dir / JOBSTORE_FILENAME)


class JobStore:
    def __init__(self, path: Path, *, read_only: bool = False):
        """The store at ``path``: made, or brought to the current columns, when opened to
        write; ``read_only`` opens an existing one as it stands, and every read of it
        leaves its file, schema and rows as they were."""
        self.path = path
        self.read_only = read_only
        if read_only:
            return
        with self._conn() as conn:
            conn.executescript(_SCHEMA)
            conn.execute("BEGIN IMMEDIATE")
            columns = {row[1] for row in conn.execute("PRAGMA table_info(jobs)")}
            if "meta" not in columns:  # stores created before the column existed
                conn.execute("ALTER TABLE jobs ADD COLUMN meta TEXT")

            if "attempt_key" not in columns:
                conn.execute("ALTER TABLE jobs ADD COLUMN attempt_key TEXT")
            conn.execute("CREATE UNIQUE INDEX IF NOT EXISTS job_attempt ON jobs(attempt_key)")

    def _conn(self) -> sqlite3.Connection:
        if self.read_only:
            return sqlite3.connect(f"{Path(self.path).resolve().as_uri()}?mode=ro", uri=True)
        return sqlite3.connect(self.path)

    def _rows(self, where: str = "", args: tuple = ()) -> list[tuple]:
        """The records' columns in ``_COLUMNS`` order, submission order."""
        with self._conn() as conn:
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
                         meta=json.loads(row[9]) if row[9] else {})

    def add(
        self,
        backend: str,
        handle: str,
        spec: JobSpec,
        label: str | None = None,
        meta: dict | None = None,
    ) -> str:
        with self._conn() as conn:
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

    def reserve(self, backend, spec, label, meta, key, ceiling, digests) -> tuple[str, bool]:
        """Claim a logical attempt and charge it before a backend can see it."""
        with self._conn() as conn:
            conn.execute("BEGIN IMMEDIATE")
            while found := conn.execute(
                "SELECT job_id, state, meta FROM jobs WHERE attempt_key=?", (key,)
            ).fetchone():
                previous, state, raw = found
                if state != JobState.FAILED.value or not json.loads(raw).get("collected"):
                    return previous, False
                # A collected failure is the predecessor of one identical retry.
                key = previous

            # A change in resources or inputs gives the request a new key. Keep
            # the stage reserved until the attempt being stopped actually ends.
            if label and label.startswith("stage:"):
                stage = label.split(":", 2)[1]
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
            spent = sum(m.get("core_h_billed", m.get("core_h_estimate", 0.0))
                        for (raw,) in rows if (m := json.loads(raw or "{}")).get("mandate")
                        in digests)
            left = round(ceiling - spent, 3)
            estimate = meta["core_h_estimate"]
            if estimate > left:
                raise Refused([Theirs(id="MANDATE_CEILING", message=(
                    f"job needs {estimate:g} core-h and the mandate has {left:g} left"),
                    suggestion="wait for collection or ask the researcher to revise the ceiling")])
            return self._insert(conn, backend, "", spec, label, meta, key), True

    def attach(self, job_id: str, handle: str) -> None:
        with self._conn() as conn:
            conn.execute("UPDATE jobs SET handle=? WHERE job_id=? AND handle=''",
                         (handle, job_id))

    def reject(self, job_id: str, reason: str) -> None:
        with self._conn() as conn:
            conn.execute("UPDATE jobs SET state=?, finished_at=?, attempt_key=NULL,"
                         " meta=json_set(meta, '$.core_h_billed', 0, '$.rejected', ?) "
                         "WHERE job_id=? AND handle=''",
                         (JobState.FAILED.value, datetime.now(UTC).isoformat(), reason, job_id))

    def get(self, job_id: str) -> JobRecord:
        rows = self._rows("WHERE job_id = ?", (job_id,))
        if not rows:
            raise JobNotFoundError(f"unknown job '{job_id}'")
        return self._record(rows[0])

    def update(self, job_id: str, state: JobState, exit_code: int | None = None) -> None:
        self.observe(job_id, state, exit_code)

    def observe(self, job_id: str, state: JobState | None, exit_code: int | None,
                **fields) -> tuple[JobRecord, bool]:
        """Apply one poll without reopening a terminal attempt or replacing a newer poll."""
        columns = ", ".join(_COLUMNS)
        with closing(self._conn()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(f"SELECT {columns} FROM jobs WHERE job_id = ?",  # noqa: S608
                               (job_id,)).fetchone()
            if row is None:
                raise JobNotFoundError(f"unknown job '{job_id}'")
            record = self._record(row)
            attempted = fields.get("last_refresh_attempt_at")
            if record.state.terminal or (
                attempted and attempted < (record.meta.get("last_refresh_attempt_at") or "")
                and (state is None or not state.terminal)
            ):
                return record, False
            state = state or record.state
            changed = state != record.state
            if exit_code is None:
                exit_code = record.exit_code
            finished = datetime.now(UTC).isoformat(timespec="seconds") if state.terminal else None
            meta = {**record.meta, **fields}
            conn.execute("UPDATE jobs SET state=?, exit_code=?, finished_at=?, meta=?"
                         " WHERE job_id=?",
                         (state.value, exit_code, finished, json.dumps(meta), job_id))
            return record.model_copy(update={"state": state, "exit_code": exit_code,
                                             "finished_at": finished, "meta": meta}), changed

    @staticmethod
    def _last_cancel(conn, job_id: str) -> CancelRequest | None:
        row = conn.execute(
            "SELECT intent, result FROM job_cancellations WHERE job_id=? "
            "ORDER BY rowid DESC LIMIT 1", (job_id,)
        ).fetchone()
        if row is None:
            return None
        intent, result = row
        return CancelRequest(**json.loads(intent), result=json.loads(result) if result else None)

    def cancellation(self, job_id: str) -> CancelRequest | None:
        with closing(self._conn()) as conn:
            return self._last_cancel(conn, job_id)

    def cancellations(self, job_id: str) -> list[CancelRequest]:
        """Return the attempt's cancellation requests in dispatch order."""
        with closing(self._conn()) as conn:
            rows = conn.execute(
                "SELECT intent, result FROM job_cancellations WHERE job_id=? ORDER BY rowid",
                (job_id,),
            ).fetchall()
        return [CancelRequest(**json.loads(intent), result=json.loads(result) if result else None)
                for intent, result in rows]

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
        with closing(self._conn()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT meta, state FROM jobs WHERE job_id=?", (job_id,)).fetchone()
            if row is None:
                return False
            raw, state = row
            meta = json.loads(raw or "{}")
            watch = meta.get("watch")
            for entry in (watch or {}).get("events", []):
                if entry["event"]["event_id"] == event_id and update(entry, JobState(state), meta):
                    conn.execute("UPDATE jobs SET meta=json_set(meta, '$.watch', json(?)) "
                                 "WHERE job_id=?", (json.dumps(watch), job_id))
                    return True
            return False

    @staticmethod
    def _save_watch(conn, record: JobRecord, watch: dict, *, dispatching: bool = False) -> bool:
        row = conn.execute("SELECT json_extract(meta, '$.watch') FROM jobs WHERE job_id=?",
                           (record.job_id,)).fetchone()
        current = json.loads(row[0]) if row and row[0] else {}
        previous = record.meta.get("watch") or {}
        persisted = {entry["event"]["event_id"]: entry for entry in current.get("events", [])}
        sampled_events = {entry["event"]["event_id"] for entry in previous.get("events", [])}
        if (current.get("sampled_at") != previous.get("sampled_at")
                or persisted.keys() != sampled_events):
            return False
        # A lead can acknowledge a wake while the scheduler or engine reader is busy.
        watch = {**watch, "events": [
            persisted.get(entry["event"]["event_id"], entry)
            for entry in watch["events"]
        ]}
        # A later passive poll in the same state leaves the active sample usable.
        # Dispatch also requires that its own revalidation remains the latest poll.
        return conn.execute(
            "UPDATE jobs SET meta=json_set(meta, '$.watch', json(?)) "
            "WHERE job_id=? AND handle=? AND state=? "
            "AND json_extract(meta, '$.mandate')=? "
            "AND json_extract(meta, '$.refresh_status') IS ? "
            "AND (? OR json_extract(meta, '$.last_refresh_attempt_at') IS ?)",
            (json.dumps(watch), record.job_id, record.handle, record.state.value, watch["digest"],
             record.meta.get("refresh_status"), not dispatching,
             record.meta.get("last_refresh_attempt_at")),
        ).rowcount == 1

    def save_watch(self, record: JobRecord, watch: dict, *, waking: bool) -> bool:
        """Store a bounded watch sample and claim its wake against the sampled job row."""
        with closing(self._conn()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            if record.state.terminal or (waking and self._last_cancel(conn, record.job_id)):
                return False
            return self._save_watch(conn, record, watch)

    def watch_tick(self, record: JobRecord):
        """Own one active sample across clients without holding a database transaction."""
        return self._attempt_lock(record, "watch")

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
        with closing(self._conn()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            prior = self._last_cancel(conn, record.job_id)
            if prior and (prior.request_key != retry_of
                          or prior.result and prior.result.disposition == "accepted"):
                return prior, False
            if watch_event_id is not None:
                row = conn.execute("SELECT meta FROM jobs WHERE job_id=?",
                                   (record.job_id,)).fetchone()
                meta = json.loads(row[0] or "{}") if row else {}
                events = (meta.get("watch") or {}).get("events", [])
                sampled_at = record.meta.get("last_refresh_attempt_at")
                current = record.model_copy(update={"meta": meta})
                if (meta.get("last_refresh_attempt_at") != sampled_at
                        or not any(
                            entry["event"]["event_id"] == watch_event_id
                            and current.watch_state(entry, prior) == "pending"
                            for entry in events
                        )):
                    return prior, False
            cur = conn.execute(
                "INSERT INTO job_cancellations (job_id, request_key, intent)"
                " SELECT job_id, ?, ? FROM jobs WHERE job_id=? AND handle=? AND handle<>''"
                " AND state IN (?, ?) AND json_extract(meta, '$.refresh_status')='observed'"
                " ON CONFLICT (job_id, request_key) DO NOTHING",
                (intent.request_key, intent.model_dump_json(), record.job_id, record.handle,
                 JobState.QUEUED.value, JobState.RUNNING.value),
            )
            if cur.rowcount == 0:
                return prior, False
            if watch is not None and not self._save_watch(conn, record, watch, dispatching=True):
                conn.rollback()
                return prior, False
            return CancelRequest(**intent.model_dump()), True

    def finish_cancel(self, job_id: str, request_key: str, result: CancelResult) -> None:
        """Attach the backend's reply even if a poll has since observed job termination."""
        with closing(self._conn()) as conn, conn:
            conn.execute(
                "UPDATE job_cancellations SET result=? WHERE job_id=? AND request_key=? "
                "AND result IS NULL", (result.model_dump_json(), job_id, request_key)
            )

    def set_meta(self, job_id: str, **fields) -> None:
        with self._conn() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT meta FROM jobs WHERE job_id=?", (job_id,)).fetchone()
            if row is None:
                raise JobNotFoundError(job_id)
            meta = {**json.loads(row[0] or "{}"), **fields}
            conn.execute(
                "UPDATE jobs SET meta = ? WHERE job_id = ?",
                (json.dumps(meta), job_id),
            )

    def list(self, pending_only: bool = False) -> list[JobRecord]:
        records = [self._record(row) for row in self._rows()]
        if pending_only:
            records = [r for r in records if not r.state.terminal]
        return records
