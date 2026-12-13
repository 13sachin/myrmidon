"""What a job shows while it runs and returns once it has ended: one reader per job kind,
registered by the module whose tool submits that kind."""

from __future__ import annotations

import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from myrmidon.core.observation import Observation, RunProgress
from myrmidon.core.tool import ToolContext
from myrmidon.execution.backend import JobState
from myrmidon.execution.jobs import refresh
from myrmidon.execution.jobstore import JobRecord, open_jobstore
from myrmidon.execution.pace import MEASURED_HERE
from myrmidon.execution.receipt import BEFORE
from myrmidon.execution.simulated import SimulatedBackend

Collector = Callable[[ToolContext, JobRecord, JobState, "int | None"], Observation]
Progress = Callable[[JobRecord], "tuple[RunProgress | None, str]"]

_COLLECTORS: dict[str, Collector] = {}
_PROGRESS: dict[str, Progress] = {}


def collector(kind: str):
    """Register what ``job_status`` returns for a job of ``kind`` once it has ended."""
    def wrap(fn: Collector) -> Collector:
        _COLLECTORS[kind] = fn
        return fn
    return wrap


def progress(kind: str):
    """Register the engine's own counter for a job of ``kind`` while it runs."""
    def wrap(fn: Progress) -> Progress:
        _PROGRESS[kind] = fn
        return fn
    return wrap


_MISSING = object()


def _collector(table: dict, kind: str, default=_MISSING):
    """The reader ``kind`` registered; every engine's adapter loaded first when none has, so
    a Python caller that never loaded the tools collects its jobs as a tool does."""
    if kind not in table:
        from myrmidon.engines.registry import adapters

        adapters()  # each engine registers what collects its jobs as it loads
    return table[kind] if default is _MISSING else table.get(kind, default)


def kind_of(record: JobRecord) -> str:
    kind = record.meta.get("kind")
    if not isinstance(kind, str) or not kind:
        raise ValueError(f"job {record.job_id} has no kind")
    return kind


def collect_job(ctx: ToolContext, record: JobRecord, state: JobState,
                exit_code: int | None) -> Observation:
    """The outcome of a job that has ended: artifacts hashed, results parsed, or a
    diagnosis with the log tail, by the collector its kind registered. A simulated job's
    pace is kept out of the machine's cache."""
    collect = _collector(_COLLECTORS, kind_of(record))
    token = MEASURED_HERE.set(record.backend != SimulatedBackend.name)
    try:
        return collect(ctx, record, state, exit_code)
    finally:
        MEASURED_HERE.reset(token)


def attempt_started(record: JobRecord | None) -> int | None:
    """The node's input receipt time, or submission time when there is no receipt."""
    receipt = record.spec.receipt if record else None
    before = Path(receipt) / BEFORE if receipt else None
    if before and before.is_file():
        return before.stat().st_mtime_ns
    submitted = getattr(record, "submitted_at", None)
    if submitted:
        try:
            start = datetime.fromisoformat(submitted)
            ns = int(start.timestamp()) * 1_000_000_000 + start.microsecond * 1_000
            # A second-resolution booking gives only an upper bound on when it was made.
            return ns if "." in submitted else ns + 999_999_999
        except ValueError:
            return None
    return None


def output_issue(path: Path, cwd: Path, began: int | None) -> str | None:
    """A missing or empty output, or one without a write in this attempt's directory and time."""
    if path.is_symlink() or path.resolve().parent != cwd.resolve():
        return "outside the attempt directory or a symbolic link"
    if not path.is_file():
        return "missing"
    stat = path.stat()
    if began is None or stat.st_mtime_ns <= began:
        return "no write after the attempt started"
    if not stat.st_size:
        return "empty"
    return None


def run_progress(record: JobRecord) -> tuple[RunProgress | None, str]:
    """How far a running job has got, by its kind's reader; (None, "") when it has none."""
    reader = _collector(_PROGRESS, kind_of(record), None)
    return reader(record) if reader else (None, "")


def pending_lines(ctx: ToolContext) -> list[str]:
    """One sentence per job this study is still waiting on, each after one poll.

    The look a session opens with. The job store holds the last state anybody asked for,
    so a job that ended while nobody was watching is indistinguishable there from one
    still queueing: each is refreshed against the backend here. A job that has ended
    names the call that collects it; collecting is `job_status`, exactly once, with the
    artifacts, and never this look.
    """
    lines: list[str] = []
    deadline = time.monotonic() + 20.0
    store = open_jobstore(ctx.workspace)
    for record in store.list():
        if record.state.terminal and record.meta.get("collected"):
            continue
        remaining = deadline - time.monotonic()
        if remaining <= 0 and not record.state.terminal:
            store.set_meta(record.job_id, refresh_status='not_refreshed')
            lines.append(f'{record.job_id} last known {record.state.value}; '
                         'not refreshed: session refresh budget exhausted')
            continue
        record, state, _, _ = refresh(ctx, record.job_id, timeout=remaining)
        what = f" ({record.label})" if record.label else ""
        if state.terminal:
            lines.append(
                f"{record.job_id} {state.value}{what}, not yet collected — "
                f"call job_status job_id={record.job_id}"
            )
            continue
        bits = [f"{record.job_id} {state.value}{what}"]
        if record.meta.get('refresh_status') == 'failed':
            bits.append(f"last known; refresh failed: {record.meta.get('refresh_error')}")
        _, line = run_progress(record)
        if line:
            bits.append(line)
        est = record.meta.get("core_h_estimate")
        if est is not None:
            bits.append(f"{est} core-h booked")
        lines.append(", ".join(bits))
    return lines
