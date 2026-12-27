"""What a job shows while it runs and returns once it has ended: one reader per job kind,
registered by the module whose tool submits that kind."""

from __future__ import annotations

import hashlib
import math
import os
import time
from collections import OrderedDict
from collections.abc import Callable, Iterator
from contextlib import suppress
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from threading import Lock
from typing import BinaryIO

from myrmidon.config import backend_family
from myrmidon.core.observation import Observation, ProgressFact, RunProgress
from myrmidon.core.tool import ToolContext
from myrmidon.engines.registry import ProgressLog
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
_PROGRESS_SOURCE: dict[str, Callable[[JobRecord], tuple[str, ...]]] = {}


def collector(kind: str):
    """Register what ``job_status`` returns for a job of ``kind`` once it has ended."""
    def wrap(fn: Collector) -> Collector:
        _COLLECTORS[kind] = fn
        return fn
    return wrap


def progress(kind: str, *, sources: Callable[[JobRecord], tuple[str, ...]] | None = None):
    """Register the engine's own counter for a job of ``kind`` while it runs."""
    def wrap(fn: Progress) -> Progress:
        _PROGRESS[kind] = fn
        if sources is not None:
            _PROGRESS_SOURCE[kind] = sources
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
    pace is kept out of the machine's cache. A completed job whose evidence is incomplete
    is read again as the file server shows its files (``fresh_looks``)."""
    collect = _collector(_COLLECTORS, kind_of(record))
    token = MEASURED_HERE.set(record.backend != SimulatedBackend.name)
    try:
        obs = collect(ctx, record, state, exit_code)
        looks = fresh_looks(record, state, exit_code)
        while obs.collection_pending and next(looks, False):
            obs = collect(ctx, record, state, exit_code)
        return obs
    finally:
        MEASURED_HERE.reset(token)


#: how long after a job was first seen completed one collection keeps looking for its missing
#: files, in seconds: opening their directory asks a network file server for its present
#: listing, so files already written show at the first look; the rest is for a slow write
FRESH_LOOKS_S = 10.0


def fresh_looks(record: JobRecord, state: JobState, exit_code: int | None) -> Iterator[bool]:
    """Bring the job's files up to date and yield, for the caller to read them again: once at
    once, then with growing pauses until ``FRESH_LOOKS_S`` after the job was first seen to
    have ended. Nothing is yielded unless a batch scheduler, whose nodes write through
    another client of the file system, says that the job completed."""
    if (state is not JobState.COMPLETED or exit_code not in (0, None)
            or backend_family(record.backend) != "slurm"):
        return
    _reopen(record)
    yield True
    ended = datetime.fromisoformat(record.finished_at) if record.finished_at else None
    if ended is None:
        return
    since = (datetime.now(UTC) - (ended if ended.tzinfo else ended.replace(tzinfo=UTC)))
    left, pause = min(FRESH_LOOKS_S, FRESH_LOOKS_S - since.total_seconds()), 0.5
    while left > 0:
        time.sleep(min(pause, left))
        left, pause = left - pause, pause * 2
        _reopen(record)
        yield True


def _reopen(record: JobRecord) -> None:
    """Open the job's directories and the files in them. A network file system answers a
    lookup, a missing name's included, from attributes cached for up to a minute; an open
    makes it ask the server."""
    cwd = Path(record.spec.cwd)
    receipt = [Path(record.spec.receipt)] if record.spec.receipt else []
    for directory in (cwd, *(cwd / point for point in record.spec.points), *receipt):
        try:
            with os.scandir(directory) as entries:
                files = [entry.path for entry in entries if entry.is_file()]
        except OSError:
            continue
        for path in files:
            with suppress(OSError), open(path, "rb"):
                pass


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
    """A missing or empty output, or one without a write in this attempt's time. The output
    is named in the attempt directory or below it; a symbolic link is followed to its file."""
    if not Path(os.path.abspath(path)).is_relative_to(os.path.abspath(cwd)):
        return "outside the attempt directory"
    if not path.is_file():
        return "missing"
    stat = path.stat()
    if began is None or stat.st_mtime_ns <= began:
        return "no write after the attempt started"
    if not stat.st_size:
        return "empty"
    return None


def run_progress(record: JobRecord, *, for_watch: bool = False) -> tuple[RunProgress | None, str]:
    """How far a running job has got, by its kind's reader; (None, "") when it has none."""
    reader = _collector(_PROGRESS, kind_of(record), None)
    if reader is None:
        return None, ""
    token = _READ_FOR_WATCH.set(for_watch)
    try:
        return reader(record)
    finally:
        _READ_FOR_WATCH.reset(token)



# Bound one read, one record, all reads of one look, and the cursors this process holds.
_PROGRESS_BYTES = 64 * 1024
_CATCH_UP_BYTES = 8 * 1024 * 1024
_STREAMS: OrderedDict[tuple[str, str, str], _ProgressCursor] = OrderedDict()
_WATCH_STREAMS: OrderedDict[tuple[str, str, str], _ProgressCursor] = OrderedDict()
_READ_FOR_WATCH = ContextVar("read_progress_for_watch", default=False)
_STREAM_LOCK = Lock()


@dataclass
class _ProgressCursor:
    log: ProgressLog
    identity: str | None = None
    offset: int = 0
    anchor: str = ""
    drop_line: bool = False
    partial: bytes = b""
    prefix: bytes = b""
    source_stat: tuple[int, int] | None = None
    clock_sample: tuple[int, float] | None = None


def _source_path(record: JobRecord, source: str) -> Path:
    cwd = Path(record.spec.cwd).resolve()
    path = cwd / source
    if Path(source).is_absolute() or not path.resolve().is_relative_to(cwd) or path.is_symlink():
        raise OSError("the progress log is outside the run directory")
    return path


def _file_id(stat: os.stat_result) -> str:
    return f"{stat.st_dev}:{stat.st_ino}"


def _anchor(stream: BinaryIO, offset: int) -> tuple[str, bool]:
    """Recognize a rewritten prefix even when its inode and length are preserved."""
    stream.seek(max(0, offset - 128))
    data = stream.read(min(offset, 128))
    return (hashlib.blake2s(data, digest_size=12).hexdigest(),
            bool(data) and not data.endswith(b"\n"))


def progress_origin(record: JobRecord) -> dict | None:
    """Capture the log's pre-launch byte boundary, if this job has a progress reader."""
    sources = _collector(_PROGRESS_SOURCE, kind_of(record), None)
    if sources is None:
        return None
    primary, *others = dict.fromkeys(sources(record))
    origin = _capture_source(record, primary)
    if others:
        origin["supplementary"] = {name: _capture_source(record, name) for name in others}
    return origin


def live_frame_origins(record: JobRecord, names: tuple[str, ...]) -> dict:
    """The output boundaries before launch, including binary streams reused on continuation."""
    return {name: _capture_source(record, name) for name in names}


def _capture_source(record: JobRecord, source: str) -> dict:
    try:
        path = _source_path(record, source)
        with path.open("rb") as stream:
            stat = os.fstat(stream.fileno())
            anchor, partial = _anchor(stream, stat.st_size)
    except FileNotFoundError:
        return {"source": source, "offset": 0}
    except OSError:
        return {"source": source, "uncertain": True}
    return {"source": source, "identity": _file_id(stat), "offset": stat.st_size,
            "anchor": anchor, "partial": partial}



def progress_start_evidence(record: JobRecord, source: str) -> str:
    """A bounded prefix of an auxiliary startup stream, after the submitted boundary."""
    origin = (record.meta.get("progress_origin") or {}).get("supplementary", {}).get(source)
    if origin is None or origin.get("uncertain"):
        return ""
    offset = origin["offset"]
    try:
        with _source_path(record, source).open("rb") as stream:
            stat = os.fstat(stream.fileno())
            # A nonempty overwritten stream cannot be credited without a start boundary.
            if offset and (origin["identity"] != _file_id(stat) or offset > stat.st_size
                           or origin["anchor"] != _anchor(stream, offset)[0]):
                return ""
            stream.seek(offset)
            text = stream.read(4096)
    except OSError:
        return ""
    if origin.get("partial"):
        text = text.partition(b"\n")[2]
    return text.rpartition(b"\n")[0].decode(errors="replace")


def _clock(record: JobRecord, cursor: _ProgressCursor, advancing: bool) -> None:
    value = cursor.log.value
    value.projected_additional_steps = None
    clock = record.meta.get("progress_clock") or {}
    elapsed = clock.get("execution_s")
    if (getattr(record, "state", None) is not JobState.RUNNING
            or record.meta.get("refresh_status") != "observed"
            or clock.get("unavailable_reason") or elapsed is None or not math.isfinite(elapsed)
            or elapsed < 0 or value.availability != "measured" or value.step is None):
        return
    prior = cursor.clock_sample
    if prior and elapsed < prior[1]:
        cursor.clock_sample = None
        value.seconds_per_step = None
    if advancing:
        if cursor.clock_sample is None:
            cursor.clock_sample = value.step, elapsed
        elif value.step > prior[0] and elapsed > prior[1]:
            value.seconds_per_step = (elapsed - prior[1]) / (value.step - prior[0])
            cursor.clock_sample = value.step, elapsed
    limit = clock.get("effective_limit_s")
    if value.seconds_per_step and limit is not None and math.isfinite(limit) and limit > 0:
        estimate = max(0.0, limit - elapsed) / value.seconds_per_step
        if value.steps_remaining is not None:
            estimate = min(estimate, value.steps_remaining)
        if math.isfinite(estimate):
            value.projected_additional_steps = math.floor(estimate)


def _read_lines(stream: BinaryIO, limit: int, cursor: _ProgressCursor) -> list[tuple[int, str]]:
    """Consume only appended bytes, preserving an incomplete final line."""
    stream.seek(cursor.offset)
    new = stream.read(limit)
    offset = cursor.offset - len(cursor.partial)
    data = cursor.partial + new
    cursor.offset += len(new)
    end = data.rfind(b"\n") + 1
    cursor.partial = data[end:]
    if len(cursor.partial) >= _PROGRESS_BYTES:
        cursor.partial = b""
        cursor.drop_line = True
        cursor.log.reset()
        cursor.log.value.sample_gap = "overlong log record"
        return []
    lines = []
    if end:
        for line in data[:end - 1].split(b"\n"):
            if not cursor.drop_line:
                lines.append((offset, line.decode(errors="replace").rstrip("\r")))
            cursor.drop_line = False
            offset += len(line) + 1
    return lines


def _advance(record: JobRecord, source: str, cursor: _ProgressCursor, consume, now: str) -> None:
    log = cursor.log
    with _source_path(record, source).open("rb") as stream:
        stat = os.fstat(stream.fileno())
        identity = _file_id(stat)
        current = stat.st_mtime_ns, stat.st_size
        if (identity == cursor.identity and cursor.source_stat == current
                and cursor.offset >= stat.st_size):
            _clock(record, cursor, False)
            return
        if cursor.identity is None:
            cursor.identity = identity
        reset = (identity != cursor.identity or cursor.offset > stat.st_size
                 or cursor.anchor and cursor.anchor != _anchor(stream, cursor.offset)[0])
        if reset:
            log.reset()
            log.value.sample_gap = "log replaced, truncated or rewritten"
            # A shortened copy of the old prefix can still contain its old start banner.
            # Skip that prefix and wait for an engine start in subsequent bytes.
            stream.seek(0)
            prefix = stream.read(min(len(cursor.prefix), stat.st_size))
            ambiguous = (identity == cursor.identity
                         and (bool(prefix) and cursor.prefix.startswith(prefix)
                              or not cursor.prefix and cursor.offset > stat.st_size > 0))
            cursor.identity, cursor.offset = identity, stat.st_size if ambiguous else 0
            cursor.drop_line = ambiguous and _anchor(stream, cursor.offset)[1]
            cursor.partial = b""
        if reset or len(cursor.prefix) < 4096:
            stream.seek(0)
            cursor.prefix = stream.read(4096)

        prior = log.value
        step, segment = prior.step, (prior.segment, prior.start_offset)
        # Read every appended byte, a bounded chunk at a time: a long log is caught up over
        # a few looks, never skipped.
        budget = _CATCH_UP_BYTES
        while cursor.offset < stat.st_size and budget > 0:
            chunk = min(_PROGRESS_BYTES, budget, stat.st_size - cursor.offset)
            budget -= chunk
            if lines := _read_lines(stream, chunk, cursor):
                consume(log, lines)
        cursor.anchor = _anchor(stream, cursor.offset)[0]
        value = log.value
        value.segment = f"{identity}:{log.generation}"
        if value.availability == "unavailable":
            if log.needs_boundary:
                value.unavailable_reason = "no confirmed current log segment"
            elif not stat.st_size:
                value.unavailable_reason = "empty progress log"
            elif cursor.partial:
                value.unavailable_reason = "incomplete log record"
            else:
                value.unavailable_reason = "no complete progress record"
        if value is not prior or segment != (value.segment, value.start_offset):
            cursor.clock_sample = None
        advancing = value.step is not None and (value is not prior or step is None
                                                or value.step > step)
        if advancing:
            value.last_progress_change_at = now
        if cursor.source_stat != current or value.last_source_change_at is None:
            value.last_source_change_at = datetime.fromtimestamp(stat.st_mtime, UTC).isoformat()
        cursor.source_stat = current
        _clock(record, cursor, advancing)


def read_progress(record: JobRecord, source: str, consume, *, prepare=None) -> RunProgress:
    """Sample an engine's log incrementally on its attempt, every byte from its boundary."""
    now = datetime.now(UTC).isoformat()
    key = str(record.spec.cwd), record.job_id, source
    streams = _WATCH_STREAMS if _READ_FOR_WATCH.get() else _STREAMS
    with _STREAM_LOCK:
        cursor = streams.pop(key, None)
        if cursor is None:
            origin = record.meta.get("progress_origin") or {}
            verified = origin.get("source") == source and not origin.get("uncertain")
            value = RunProgress(attempt_id=record.job_id, source=source,
                                start_offset=origin.get("offset") if verified else None)
            cursor = _ProgressCursor(
                ProgressLog(value, inputs=prepare(record) if prepare else {},
                            needs_boundary=not verified or bool(origin.get("offset"))),
                identity=origin.get("identity") if verified else None,
                offset=origin.get("offset", 0) if verified else 0,
                anchor=origin.get("anchor", "") if verified else "",
                drop_line=origin.get("partial", False) if verified else False,
            )
        try:
            if getattr(record, "state", None) is JobState.QUEUED:
                raise OSError("the attempt is queued")
            if not record.meta.get("progress_origin") and output_issue(
                    _source_path(record, source), Path(record.spec.cwd), attempt_started(record)):
                raise OSError("no log write verified for this attempt")
            # A gap names what this look's samples omit; the next look starts clean.
            cursor.log.value.sample_gap = None
            _advance(record, source, cursor, consume, now)
        except OSError as exc:
            if cursor.source_stat is not None:
                cursor.log.reset()
                cursor.clock_sample = None
                cursor.source_stat = None
            cursor.log.value.unavailable_reason = (
                str(exc) if exc.errno is None else "progress log is missing or unreadable")
        value = cursor.log.value
        value.observed_at = now
        if value.availability == "unavailable" and not value.unavailable_reason:
            value.unavailable_reason = "no complete progress record"
        streams[key] = cursor
        if len(streams) > 128:
            streams.popitem(last=False)
        sample = value.model_copy(deep=True)
        # A record still being written at the end of the log is read once complete.
        if cursor.drop_line or cursor.source_stat and cursor.offset < cursor.source_stat[1]:
            sample.facts["unread_log_tail"] = ProgressFact(
                source=source, unavailable_reason="log bytes not yet read")
        return sample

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
