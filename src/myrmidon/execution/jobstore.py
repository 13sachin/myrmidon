"""Job store: sqlite tracking of async jobs, persistent across server restarts.

``meta`` is a free JSON column for what the submitting tool needs back at
collection time (declared script outputs, the core-hour estimate, ...).
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, Field

from myrmidon.core.provenance import CALL_EVENT, CALL_MANDATE
from myrmidon.core.tool import Refused
from myrmidon.core.validation import Theirs
from myrmidon.errors import JobNotFoundError
from myrmidon.execution.backend import JobSpec, JobState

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
        finished = (
            datetime.now(UTC).isoformat(timespec="seconds") if state.terminal else None
        )
        with self._conn() as conn:
            cur = conn.execute(
                "UPDATE jobs SET state = ?, exit_code = COALESCE(?, exit_code),"
                " finished_at = COALESCE(?, finished_at) WHERE job_id = ?",
                (state.value, exit_code, finished, job_id),
            )
            if cur.rowcount == 0:
                raise JobNotFoundError(f"unknown job '{job_id}'")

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
