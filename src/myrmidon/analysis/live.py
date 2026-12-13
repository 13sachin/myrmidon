"""Bounded observations of the files written by one submitted attempt."""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import BinaryIO

from myrmidon.analysis.series import windowed
from myrmidon.core.observable import Series, Window

LOG_BYTES = 64 * 1024
HEADER_BYTES = 16 * 1024


class SourceUnavailable(ValueError):
    """The requested source or page does not have a verifiable boundary."""


def _read(stream: BinaryIO, start: int, end: int) -> bytes:
    stream.seek(start)
    data = stream.read(end - start)
    if len(data) != end - start:
        raise SourceUnavailable("the source was truncated during the read")
    return data


def _identity(stat: os.stat_result) -> str:
    return f"{stat.st_dev}:{stat.st_ino}"


def _complete(data: bytes) -> bytes:
    return data[:data.rfind(b"\n") + 1]


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _continuity_matches(stream: BinaryIO, coverage: dict | None, deadline: float) -> bool:
    """Recheck the bytes linking the clock header to the sample, including across reads."""
    if not coverage:
        return True
    position, end = coverage["start_byte"], coverage["end_byte"]
    digest = hashlib.sha256()
    while position < end:
        if time.monotonic() >= deadline:
            raise TimeoutError("log continuity verification timed out")
        chunk = _read(stream, position, min(position + 256 * 1024, end))
        digest.update(chunk)
        position += len(chunk)
    return digest.hexdigest() == coverage["sha256"]


@dataclass(frozen=True)
class LogWindow:
    path: Path
    identity: str
    size: int
    mtime_ns: int
    segment_start: int
    start: int
    data: bytes
    header_start: int
    header: bytes
    pending: bool
    origin: dict
    deadline: float
    continuity: dict | None = None

    @classmethod
    def pin(cls, path: Path, origin: dict, *, before_byte: int | None = None,
            previous: dict | None = None) -> LogWindow:
        if origin.get("uncertain") or "offset" not in origin:
            raise SourceUnavailable("no verified start boundary for this attempt's log")
        deadline = time.monotonic() + 10.0
        with path.open("rb") as stream:
            stat = os.fstat(stream.fileno())
            base = origin["offset"]
            identity = _identity(stat)
            if stat.st_size < base or origin.get("identity", identity) != identity:
                raise SourceUnavailable("the log was replaced or truncated after submission")
            if "anchor" in origin and hashlib.blake2s(
                _read(stream, max(0, base - 128), base), digest_size=12
            ).hexdigest() != origin["anchor"]:
                raise SourceUnavailable("the submitted log boundary changed")
            if previous:
                lo, hi = previous["start_byte"], previous["end_byte"]
                if (previous["identity"] != identity or stat.st_size < previous["size_bytes"]
                        or _digest(_read(stream, lo, hi)) != previous["sample_digest"]
                        or _digest(_read(stream, previous["header_start_byte"],
                                         previous["header_end_byte"]))
                        != previous["header_digest"]
                        or not _continuity_matches(stream, previous.get("continuity"), deadline)):
                    raise SourceUnavailable("the log changed since its recorded observation")
            end = stat.st_size if before_byte is None else before_byte
            if end < base or end > stat.st_size:
                raise SourceUnavailable("before_byte is outside this attempt's log")
            start = max(base, end - LOG_BYTES)
            data = _read(stream, start, end)
            has_partial = bool(data) and not data.endswith(b"\n")
            if ((start == base and origin.get("partial"))
                    or (start > base and _read(stream, start - 1, start) != b"\n")):
                split = data.find(b"\n")
                skip = len(data) if split < 0 else split + 1
                data, start = data[skip:], start + skip
            header = _read(stream, base, min(end, base + HEADER_BYTES))
            header_start = base
            if origin.get("partial"):
                split = header.find(b"\n")
                skip = len(header) if split < 0 else split + 1
                header, header_start = header[skip:], base + skip
            return cls(path, identity, stat.st_size, stat.st_mtime_ns, base, start,
                       _complete(data), header_start, _complete(header),
                       has_partial and before_byte is None, origin, deadline)

    def unchanged(self) -> bool:
        """Allow an append while requiring the consumed bytes and file identity to survive."""
        try:
            with self.path.open("rb") as stream:
                stat = os.fstat(stream.fileno())
                if (self.path.is_symlink() or _identity(stat) != self.identity
                        or stat.st_size < self.size):
                    return False
                if "anchor" in self.origin and hashlib.blake2s(
                    _read(stream, max(0, self.segment_start - 128), self.segment_start),
                    digest_size=12,
                ).hexdigest() != self.origin["anchor"]:
                    return False
                if (_read(stream, self.start, self.start + len(self.data)) != self.data
                        or _read(stream, self.header_start,
                                 self.header_start + len(self.header)) != self.header
                        or not _continuity_matches(stream, self.continuity, self.deadline)):
                    return False
                return _identity(self.path.stat()) == self.identity
        except (OSError, SourceUnavailable):
            return False

    def evidence(self, root: Path) -> dict:
        return {
            "role": "log", "path": self.path.relative_to(root).as_posix(),
            "identity": self.identity, "size_bytes": self.size,
            "segment_start_byte": self.segment_start, "start_byte": self.start,
            "end_byte": self.start + len(self.data), "sample_digest": _digest(self.data),
            "header_start_byte": self.header_start,
            "header_end_byte": self.header_start + len(self.header),
            "header_digest": _digest(self.header),
            **({"continuity": self.continuity} if self.continuity else {}),
            "last_source_change_at": datetime.fromtimestamp(self.mtime_ns / 1e9, UTC).isoformat(),
            "bound_bytes": LOG_BYTES, "header_bound_bytes": HEADER_BYTES,
            "pending": self.pending,
            "truncated": self.start > self.segment_start,
            "older_before_byte": (self.start if self.start > self.segment_start else None),
        }


def _coverage(steps: list, times: list, count: int, window: Window | None,
              *, truncated: bool = False, pending: bool = False) -> dict:
    return {
        "requested": window.model_dump(exclude_none=True) if window else {},
        "sample_count": count, "first_step": steps[0] if steps else None,
        "last_step": steps[-1] if steps else None,
        "first_time_ps": times[0] if times else None, "last_time_ps": times[-1] if times else None,
        "truncated": truncated, "pending": pending,
    }


def history_window(series: dict, window: Window | None, source: dict) -> dict:
    """Apply a time selector to a property on its own observed sample clock."""
    values, times, steps = (series.get(k) or [] for k in ("values", "times_ps", "steps"))
    if not values:
        return {**series, "available": False,
                "reason": series.get("reason") or "no complete samples in this page",
                "coverage": _coverage([], [], 0, window, truncated=source["truncated"],
                                      pending=source["pending"])}
    if len(times) == len(values) and all(t is not None for t in times):
        _, selected, _ = windowed(Series(time_ps=times, values=values), window)
        n = len(values) - len(selected)
    elif window is not None:
        return {"available": False, "reason": "the time axis is unavailable for this property",
                "unit": series.get("unit"), "coverage": _coverage([], [], 0, window)}
    else:
        n = 0
    values, times, steps = values[n:], times[n:], steps[n:]
    return {**series, "available": bool(values), "values": values, "times_ps": times,
            "steps": steps, **({} if values else {"reason": "no samples in the requested window"}),
            "coverage": _coverage(steps, times, len(values), window,
                                  truncated=source["truncated"], pending=source["pending"])}


def stage_selection(ctx, stage: str, *, tool: str, property_name: str = ""):
    """Require a choice when a stage's current job and its collected run differ."""
    from myrmidon.core.observation import JobState, failed
    from myrmidon.core.stage_run import StageRun, StageRunError, tracked_attempt
    from myrmidon.engines.registry import adapters

    adapters()  # load the registered stage execution capabilities
    attempt = tracked_attempt(ctx.workspace, stage=stage)
    if attempt is None or attempt.record.state not in (JobState.QUEUED, JobState.RUNNING):
        return None
    job_id = attempt.record.job_id
    try:
        collected = StageRun.of(ctx.workspace, stage)
    except StageRunError:
        collected = None
    run = collected.run_id if collected else None
    if collected and any(s.submission == attempt.submission for s in collected.segments):
        return None
    live_call = ({"job_id": job_id, "detail": "recent"} if tool == "stage_inspect" else
                 {"job_id": job_id, "property": property_name})
    alternatives = [{tool: live_call}]
    if run:
        historical = {"run": run}
        if property_name and tool == "observable_measure":
            historical["property"] = property_name
        alternatives.append({tool: historical})
    return failed("LIVE_ATTEMPT_SELECTION_REQUIRED",
                  f"stage {stage} has active job {job_id}" +
                  (f" and collected run {run}" if run else " and no collected run"),
                  "set job_id for live evidence or run for collected evidence",
                  stage=stage, active_job_id=job_id, collected_run=run, next_call=alternatives)


def _previous_sources(ws, job_id: str) -> dict:
    from myrmidon.core.observation import LiveEvidence

    sources = {}
    for event in ws.ledger.events():
        result = event.result
        if isinstance(result, LiveEvidence) and result.attempt_id == job_id:
            for source in result.sources:
                path = source["path"]
                # Paging backwards must not discard the newest pinned boundary.
                if path not in sources or source["end_byte"] >= sources[path]["end_byte"]:
                    sources[path] = source
    return sources


def _output(root: Path, cwd: Path, name: str) -> Path:
    source = Path(name)
    path = cwd / source
    if path != path.resolve() or path.parent != cwd or not path.is_relative_to(root):
        raise SourceUnavailable("the engine source is outside the attempt directory or linked")
    return path


def _check_output(path: Path, attempt, origin: dict):
    if origin.get("uncertain") or "offset" not in origin:
        raise SourceUnavailable("no submitted boundary for this source")
    stat = path.stat()
    if not path.is_file() or stat.st_mtime_ns <= attempt.started_ns:
        raise SourceUnavailable("no output has been written since this attempt started")
    return stat


def _log(ws, attempt, name: str, previous: dict, before_byte: int | None) -> tuple[dict, LogWindow]:
    from myrmidon.engines.registry import live_history

    path = _output(ws.root.resolve(), attempt.cwd, name)
    origin = attempt.record.meta.get("progress_origin") or {}
    if origin.get("source") != name:
        raise SourceUnavailable("the attempt has no submitted boundary for its engine log")
    stat = _check_output(path, attempt, origin)
    pinned = LogWindow.pin(path, origin, before_byte=before_byte,
                           previous=previous.get(ws.relpath(path)))
    if pinned.identity != _identity(stat) or pinned.size < stat.st_size:
        raise SourceUnavailable("the log changed before its complete records were pinned")
    history = live_history(attempt.record, log_text=pinned.data.decode(errors="replace"),
                           header=pinned.header.decode(errors="replace"), offset=pinned.start)
    if not pinned.unchanged():
        raise SourceUnavailable("the log changed while its complete records were read")
    if continuity := history.pop("continuity", None):
        if (continuity["identity"] != pinned.identity or continuity["end_byte"] != pinned.start
                or continuity["start_byte"] != pinned.header_start + len(pinned.header)):
            raise SourceUnavailable("the continuity interval does not match the pinned log")
        pinned = replace(pinned, continuity=continuity)
    return history, pinned


def _topology(ws, attempt, name: str) -> tuple[Path, object]:
    from myrmidon.core.artifacts import sha256_file

    supplied = attempt.cwd / Path(name)
    path = supplied.resolve(strict=True)
    if path != Path(os.path.abspath(supplied)) or not path.is_relative_to(ws.root.resolve()):
        raise SourceUnavailable("the submitted topology is linked or outside the study")
    relative = ws.relpath(path)
    submitted = next((a for a in attempt.inputs if a.path == relative), None)
    if submitted is None or not path.is_file() or sha256_file(path) != submitted.sha256:
        raise SourceUnavailable("the topology does not match the submitted input receipt")
    return path, submitted


def _pairs(ws, attempt, topology, submitted, requested: dict) -> tuple[dict, dict, str]:
    from myrmidon.analysis.selection import SelectionFinding, atom_words, resolve, structure_layout
    from myrmidon.core.artifacts import sha256_file
    from myrmidon.core.manifest import read_manifest

    # Follow the submission's compiled topology. A continuation can also name its
    # original input, whose manifest must still agree with the topology actually launched.
    submission = ws.ledger.get(attempt.submission)
    compiled = {(submitted.path, submitted.sha256)}
    if submission and submission.params.get("continue_run"):
        compiled.update((a.path, a.sha256) for a in submission.inputs
                        if a.role.split(".")[-1] == "tpr")
    for event_id in reversed(attempt.preparation):
        event = ws.ledger.get(event_id)
        inputs = {a.path + ".myrmidon.json" for a in event.outputs
                  if (a.path, a.sha256) in compiled}
        sidecar = next((a for a in event.outputs if a.path in inputs), None)
        if sidecar is None:
            continue
        path = ws.root / sidecar.path
        if path != path.resolve() or not path.is_relative_to(ws.root.resolve()):
            raise SourceUnavailable("the recorded topology provenance path is invalid")
        payload = path.read_bytes()
        if _digest(payload) != sidecar.sha256:
            raise SourceUnavailable("the submitted topology's compile record changed")
        compile_data = json.loads(payload)
        digest = compile_data.get("manifest", "")
        if compile_data.get("layout") == "verified" and len(digest) == 64 and all(
            ch in "0123456789abcdef" for ch in digest
        ):
            break
    else:
        raise SourceUnavailable("the submitted topology has no verified atom manifest")
    path = ws.root / "system" / f"{digest}.system.json"
    if path != path.resolve() or not path.is_relative_to(ws.root.resolve()):
        raise SourceUnavailable("the submitted atom manifest path is invalid")
    manifest = read_manifest(path)
    if not manifest or manifest.digest != digest or manifest.status != "resolved":
        raise SourceUnavailable("the submitted atom manifest is unavailable or changed")
    if reason := structure_layout(topology, manifest):
        raise SourceUnavailable(f"the submitted topology and manifest disagree: {reason}")
    if sha256_file(topology) != submitted.sha256:
        raise SourceUnavailable("the submitted topology changed during atom resolution")
    pairs, resolved = {}, {}
    for label, endpoints in requested.items():
        ordinals = []
        for endpoint in endpoints:
            selection = endpoint.selection() if hasattr(endpoint, "selection") else endpoint
            held = resolve(manifest, selection)
            if isinstance(held, SelectionFinding):
                raise SourceUnavailable(f"pair {label}: {held.message}")
            if len(held.spans) != 1 or held.spans[0][0] != held.spans[0][1]:
                raise SourceUnavailable(f"each endpoint of pair {label} must resolve to one atom")
            ordinals.append(held.spans[0][0])
        if ordinals[0] == ordinals[1]:
            raise SourceUnavailable(f"pair {label} names the same atom twice")
        pairs[label] = tuple(ordinals)
        resolved[label] = [{"ordinal": i, "atom": atom_words(manifest, i)} for i in ordinals]
    return pairs, resolved, digest


def _frame_source(path: Path, origin: dict, stat, previous: dict | None) -> None:
    """Verify submitted and previously observed binary boundaries before sampling again."""
    identity = _identity(stat)
    offset = origin["offset"]
    if stat.st_size < offset or origin.get("identity", identity) != identity:
        raise SourceUnavailable("the trajectory was replaced or truncated after submission")
    with path.open("rb") as stream:
        if path.is_symlink() or _identity(os.fstat(stream.fileno())) != identity:
            raise SourceUnavailable("the trajectory changed before its boundary was checked")
        if "anchor" in origin and hashlib.blake2s(
            _read(stream, max(0, offset - 128), offset), digest_size=12
        ).hexdigest() != origin["anchor"]:
            raise SourceUnavailable("the submitted trajectory boundary changed")
        if previous and (previous["identity"] != identity or stat.st_size < previous["size_bytes"]
                         or _digest(_read(stream, previous["start_byte"], previous["end_byte"]))
                         != previous["sample_digest"]):
            raise SourceUnavailable("the trajectory changed since its last recorded observation")


def _frames(ws, attempt, declared: dict, history: dict, requested: dict, window: Window | None,
            previous: dict, before_byte: int | None) -> dict:
    from myrmidon.analysis.trajectory import live_frame_window
    from myrmidon.core.artifacts import sha256_file

    clock = history.get("frame_clock")
    step_ps = history.get("step_ps") if clock == "ionic" else None
    if clock not in {"stored", "ionic"} or (clock == "ionic" and not step_ps):
        raise SourceUnavailable(history.get("clock_reason") or
                                "the engine's frame clock is unavailable")
    if not declared.get("topology"):
        raise SourceUnavailable("the submission does not identify a topology for its frames")
    topology, submitted = _topology(ws, attempt, declared["topology"])
    pairs, resolved, manifest = (_pairs(ws, attempt, topology, submitted, requested)
                                 if requested else ({}, {}, ""))
    origins = attempt.record.meta.get("live_frame_origins", {})
    omissions = {}
    candidates = declared.get("trajectories", ())
    if before_byte is not None:
        observed = {name: previous[rel] for name in candidates
                    if (rel := ws.relpath(attempt.cwd / name)) in previous}
        paged = tuple(name for name, source in observed.items()
                      if source.get("older_before_byte") == before_byte)
        if not paged and len(observed) > 1:
            raise SourceUnavailable("before_byte does not identify a recorded trajectory page")
        candidates = paged or tuple(observed) or candidates
    for name in candidates:
        path = _output(ws.root.resolve(), attempt.cwd, name)
        relative = ws.relpath(path)
        # Prefer the same stream for paging, and never substitute a second source for a
        # trajectory whose bytes changed. A missing stream has supplied no evidence.
        try:
            origin = origins.get(name, {})
            stat = _check_output(path, attempt, origin)
        except (OSError, SourceUnavailable) as exc:
            if relative in previous:
                raise SourceUnavailable(f"the observed trajectory is unavailable: {exc}") from exc
            omissions[relative] = str(exc)
            continue
        _frame_source(path, origin, stat, previous.get(relative))
        found = live_frame_window(path, topology=topology, pairs=pairs, window=window,
                                  step_ps=step_ps, start_offset=origin["offset"],
                                  before_byte=before_byte)
        if source := found.get("source"):
            if source["identity"] != _identity(stat) or source["size_bytes"] < stat.st_size:
                raise SourceUnavailable("the trajectory changed before its frames were read")
            _frame_source(path, origin, path.stat(), source)
            found["source"] = {**source, "role": "trajectory", "path": relative,
                               "older_before_byte": found.get("older_before_byte")}
        if sha256_file(topology) != submitted.sha256:
            raise SourceUnavailable("the topology changed while frames were measured")
        found["coverage"] = _coverage(found["steps"], found["times_ps"], found["count"], window,
                                      truncated=found["truncated"], pending=found["pending"])
        return {**found, "pairs": resolved, "manifest_digest": manifest,
                "topology": {"role": "topology", "path": submitted.path,
                             "sha256": submitted.sha256}, "omitted_sources": omissions}
    return {"available": False, "reason": "no trajectory has a verified attempt boundary",
            "omitted_sources": omissions, "coverage": _coverage([], [], 0, window)}


def live_observation(ctx, params, *, measurement: bool):
    """Read and record the complete samples available from an explicitly named attempt."""
    from myrmidon.core.observation import JobState, LiveEvidence, Observation, failed
    from myrmidon.core.provenance import CALL_EVENT, collection_event_id
    from myrmidon.core.stage_run import StageAttemptError, tracked_attempt
    from myrmidon.engines.registry import adapters, live_sources

    ws = ctx.workspace
    adapters()  # load the registered stage execution capabilities
    job_id = params.job_id
    name = params.property if measurement else None
    try:
        attempt = tracked_attempt(ws, job_id=job_id)
        if attempt is None:
            return failed("LIVE_JOB_NOT_FOUND", f"job_id {job_id!r} is absent from this study",
                          "use the job_id returned by this study's stage submission")
        if params.stage and params.stage != attempt.stage:
            return failed("LIVE_SELECTOR_CONFLICT", f"stage {params.stage!r} conflicts with "
                          f"job_id {job_id}, of stage {attempt.stage!r}",
                          "select the stage of that job or set job_id alone")
        if params.run and params.run not in (attempt.submission,
                                             f"{attempt.stage}@{attempt.submission}"):
            return failed("LIVE_SELECTOR_CONFLICT", f"run {params.run!r} conflicts with job_id "
                          f"{job_id}, submitted as {attempt.submission}", "set job_id alone")
        attempt = tracked_attempt(ws, job_id=job_id, verify=True)
    except StageAttemptError as exc:
        return failed(exc.code, str(exc), "check job_status for this study's attempt")
    record = attempt.record
    declared = live_sources(record)
    if not declared:
        return failed("LIVE_ENGINE_UNSUPPORTED", f"job_id {job_id} has no live engine reader",
                      "collect this attempt with job_status when it ends")
    properties = list(declared.get("properties", ()))
    if declared.get("trajectories") and declared.get("topology"):
        properties.append("pair_distance")
    if measurement and (name not in properties or (name != "pair_distance" and params.pairs)
                        or name == "pair_distance" and not params.pairs):
        return failed("LIVE_PROPERTY_UNSUPPORTED", f"property {name!r} or its pairs do not match "
                      f"the live measurements of {job_id}", "select an available property and "
                      "give pairs for pair_distance", available_properties=properties)
    collection = {"job_id": job_id, "expected_event": collection_event_id(job_id),
                  "event": attempt.collection_event or None,
                  "next_call": {"job_status": {"job_id": job_id, "wait_seconds": 0}}}
    at = datetime.now(UTC)
    engine = declared.get("engine") or record.meta["kind"]
    result = LiveEvidence(observation_id=CALL_EVENT.get(), observed_at=at.isoformat(),
                          attempt_id=job_id, stage=attempt.stage, segment=attempt.submission,
                          state=record.state.value, engine=engine,
                          property=name, available=False, collection=collection,
                          freshness={"scheduler_observed_at": record.meta.get("observed_at")},
                          preparation=list(attempt.preparation),
                          submitted_inputs=[a.model_dump(exclude={"size_bytes"})
                                            for a in attempt.inputs])
    next_call = [collection["next_call"]]
    if record.state.terminal:
        result.reason = ("the attempt ended and has a recorded collection"
                         if attempt.collection_event else "the attempt ended and can be collected")
    elif record.state is not JobState.RUNNING or attempt.started_ns is None:
        result.reason = "the attempt has no verified execution start receipt yet"
    else:
        result.available, result.reason = _read_attempt(
            ctx, params, result, attempt, declared, measurement=measurement, at=at)
        current = tracked_attempt(ws, job_id=job_id)
        if current and current.record.state.terminal:
            result.collection.update({"event": current.collection_event or None,
                                      "state_at_return": current.record.state.value})
    return Observation(ok=True, kind="observe", summary=(f"{job_id}, {attempt.stage}: " +
                       ("provisional live evidence" if result.available else result.reason)),
                       job_id=job_id, state=record.state.value, result=result,
                       available_properties=properties, next_call=next_call)


def _freshness(result, previous: dict, at: datetime) -> None:
    for source in result.sources:
        if source["end_byte"] <= source["start_byte"]:
            continue
        earlier = previous.get(source["path"], {})
        same = all(earlier.get(key) == source[key]
                   for key in ("identity", "start_byte", "end_byte", "sample_digest"))
        source["last_evidence_at"] = ((earlier.get("last_evidence_at") if same else None)
                                      or source["last_source_change_at"])
    changed_at = max(ref["last_source_change_at"] for ref in result.sources)
    result.freshness.update({"last_source_change_at": changed_at,
                             "source_age_s": max(0, (at - datetime.fromisoformat(changed_at))
                                                 .total_seconds())})
    seen = [source["last_evidence_at"] for source in result.sources if "last_evidence_at" in source]
    if seen:
        last = max(seen)
        result.freshness.update({"last_evidence_at": last,
                                 "evidence_age_s": max(0, (at - datetime.fromisoformat(last))
                                                       .total_seconds())})


def _read_attempt(ctx, params, result, attempt, declared, *, measurement: bool,
                  at: datetime) -> tuple[bool, str | None]:
    ws = ctx.workspace
    previous = _previous_sources(ws, attempt.record.job_id)
    name = result.property
    window = params.window
    wants_frames = not measurement or name == "pair_distance"
    log_page = params.before_byte if name != "pair_distance" else None
    try:
        history, pinned = _log(ws, attempt, declared["log"], previous, log_page)
    except (OSError, KeyError, SourceUnavailable) as exc:
        history, pinned = {"available": False, "reason": str(exc), "series": {},
                           "frame_clock": ("stored" if declared.get("frame_clock") == "stored"
                                           else None)}, None
    frame_page = params.before_byte if measurement else params.frame_before_byte
    frames = {}
    if wants_frames:
        try:
            frames = _frames(ws, attempt, declared, history, params.pairs if measurement else {},
                             window, previous, frame_page)
        except (OSError, ValueError) as exc:
            frames = {"available": False, "reason": str(exc),
                      "coverage": _coverage([], [], 0, window)}
    if pinned is not None and not pinned.unchanged():
        if history.get("frame_clock") == "ionic":
            frames = {"available": False, "reason": "the trajectory clock changed during the read",
                      "coverage": _coverage([], [], 0, window)}
        history, pinned = {"available": False, "series": {},
                           "reason": "the log changed during the live read"}, None
    source = pinned.evidence(ws.root.resolve()) if pinned else None
    if source:
        result.sources.append(source)
    if frames.get("source"):
        result.sources.append(frames["source"])
    if result.sources:
        _freshness(result, previous, at)
    series = {key: history_window(value, window, source)
              for key, value in history.get("series", {}).items()} if source else {}
    if measurement:
        measured = frames if wants_frames else series.get(name, {
            "available": False, "reason": (history.get("missing_series", {}).get(name)
                                           or history.get("reason")) or
            f"no complete samples of {name} in this log page",
            "coverage": _coverage([], [], 0, window,
                                  truncated=bool(source and source["truncated"]),
                                  pending=bool(source and source["pending"])),
        })
        result.evidence = measured
        return measured["available"], measured.get("reason")
    result.evidence = {**{k: v for k, v in history.items() if k != "series"},
                       "series": series, "frames": frames,
                       "last_completed_step": history.get("last_step"),
                       "last_complete_frame_step": frames.get("last_step")}
    return (bool(history.get("available") or frames.get("available")),
            None if history.get("available") or frames.get("available") else
            history.get("reason") or frames.get("reason"))
