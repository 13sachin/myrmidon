"""One file for a role of a stage's run, over every segment of it.

A run stopped at its walltime and continued, or a finished one extended, leaves each
segment's files in a directory of its own. :func:`joined` answers with one file for a role
(core/stage_run.py) over all of them, and says whether it joined: a trajectory through the
engine's joiner, an energy file as the series of its terms, a log by concatenation, each in
segment order. A file several segments wrote to, as a run appended to leaves it, is read
once; so are energy files that hold the same bytes.
A measurement that joins records the file and the segment files it came from in its own
event; ``trajectory_join`` is the step that joins a stage's run and records that alone.
"""

from __future__ import annotations

import hashlib
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from pydantic import BaseModel, Field

from myrmidon.analysis.energy import write_series_table
from myrmidon.core.access import SessionPolicy, require_unsealed
from myrmidon.core.artifacts import ArtifactRef, fresh_path, sha256_file
from myrmidon.core.contracts import Contract
from myrmidon.core.evidence import CoverageSpan, EvidenceAvailability
from myrmidon.core.lineage import JOINS, STAGE
from myrmidon.core.observation import Observation, failed
from myrmidon.core.stage_run import StageRun, StageRunError
from myrmidon.core.tool import Refused, ToolContext, recorded
from myrmidon.core.validation import Finding
from myrmidon.engines.registry import EngineAdapter, adapter_of_file, adapter_owning
from myrmidon.text import tail


@dataclass
class Joined:
    """A role of a stage's run as one file: ``path`` in the study, the segment files it
    holds (``parts``, oldest first), and, when several were joined, the file written
    (``artifact``). ``error`` says why there is none."""

    path: str = ""
    parts: list[ArtifactRef] = field(default_factory=list)
    artifact: ArtifactRef | None = None
    #: whether this call wrote the joined file; False for one an earlier call wrote
    fresh: bool = False
    #: how an event that records the join names the stage and each segment it joined
    refs: list[str] = field(default_factory=list)
    command: list[str] | None = None
    error: str = ""
    error_code: str = ""
    log_tail: str = ""

    @property
    def joined(self) -> bool:
        return self.artifact is not None


def joined(ctx: ToolContext, run: StageRun, role: str, terms: tuple[str, ...] = ()
           ) -> Joined:
    """The file of ``role`` over every segment of ``run``: the one file that holds them all
    where there is one, else a file joined from each segment's in order. An energy file is
    joined as the series of ``terms``."""
    parts = run.files(role)
    if role == "energy":  # the same bytes under two names are one series
        parts = list({a.sha256: a for a in reversed(parts)}.values())[::-1]
    if not parts:
        return Joined(error=f"no collected run of stage {run.stage} wrote a {role}")
    policy = SessionPolicy.of(ctx)
    try:
        for part in parts:
            require_unsealed(policy, ctx.workspace.resolve(part.path).resolve())
        parts = [run.verified(a) for a in parts]
    except Refused as exc:
        return Joined(parts=parts, error=str(exc), error_code=exc.findings[0].id)
    except StageRunError as exc:
        return Joined(parts=parts, error=str(exc))
    engine, _ = engine_reading(ctx, run.stage, Path(parts[-1].path), "frame_times")
    retimed = role in ("trajectory", "forces") and engine is not None
    if len(parts) == 1 and not retimed:
        return Joined(path=parts[0].path, parts=parts)
    refs = [f"{STAGE}{run.stage}", *(f"{JOINS}{s.submission}" for s in run.segments)]
    out = Joined(parts=parts, refs=refs)
    if role in ("trajectory", "forces"):
        return _trajectory(ctx, run, out)
    if role == "energy":
        return _energy(ctx, run, out, list(terms))
    return _text(ctx, run, out)


def engine_reading(ctx: ToolContext, stage: str, path: Path, hook: str
                   ) -> tuple[EngineAdapter | None, str]:
    """The engine whose ``hook`` reads ``path`` of ``stage``'s run: the engine that ran the
    stage, as the protocol names it; for a stage the protocol does not name, the engine whose
    files carry the path's suffix. (None, why) where that engine does not fill the hook,
    naming both: another engine's reader never stands in for it."""
    from myrmidon.core.simulation import read_protocol
    from myrmidon.knowledge.methods import running_adapter

    spec = read_protocol(ctx.workspace)
    named = next((s for s in (spec.stages if spec else []) if s.name == stage),
                 None)
    engine = running_adapter(named) if named is not None else adapter_owning(path)
    if engine is None:
        return None, f"no engine here reads {path.name} of stage {stage}"
    if getattr(engine, hook) is None:
        return None, (f"{engine.name}, the engine of stage {stage}, has no {hook} reader "
                      f"for {path.name}")
    return engine, ""


def _written(ctx: ToolContext, out: Joined, path: Path, role: str, fresh: bool = True
             ) -> Joined:
    out.artifact = ArtifactRef.from_path(path, role, root=ctx.workspace.root)
    out.path, out.fresh = out.artifact.path, fresh
    return out


def _trajectory(ctx: ToolContext, run: StageRun, out: Joined) -> Joined:
    """The segments' trajectories one after another, each re-timed to start where the one
    before ended; the file an earlier join of the same bytes wrote, while it holds them."""
    before = _joined_before(ctx, out)
    if before is not None:
        return _written(ctx, out, before, "trajectory", fresh=False)
    joiner, why = engine_reading(ctx, run.stage, Path(out.parts[-1].path), "join_trajectories")
    if joiner is None:
        out.error = why
        return out
    ws = ctx.workspace
    # named by the bytes it joins: a later call over the same segments reads this file
    digest = hashlib.sha256("".join(a.sha256 for a in out.parts).encode()).hexdigest()[:16]
    path = ws.stage(run.stage) / f"{run.stage}_joined_{digest}{Path(out.parts[-1].path).suffix}"
    if path.is_file():
        return _written(ctx, out, path, "trajectory", fresh=False)
    # Each writer owns its temporary output; only a finished join is published.
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=f".{path.stem}.writing-") as temp:
        writing = Path(temp) / path.name
        proc = joiner.join_trajectories(ctx, [ws.resolve(a.path) for a in out.parts], writing, True)
        out.command = list(proc.args)
        if proc.returncode != 0 or not writing.is_file():
            out.error = (f"joining stage {run.stage}'s {len(out.parts)} segments failed "
                         f"(exit {proc.returncode})")
            out.log_tail = (proc.stderr or "")[-2000:]
            return out
        writing.replace(path)
    return _written(ctx, out, path, "trajectory")


def _joined_before(ctx: ToolContext, out: Joined) -> Path | None:
    """The trajectory an earlier call joined from these same segments' bytes, while it holds
    what that call recorded; None when none did."""
    wanted = [a.sha256 for a in out.parts]
    for ev in reversed(list(ctx.workspace.ledger.events())):
        if not (ev.ok and ev.kind == "call" and set(out.refs) <= set(ev.knowledge_refs)):
            continue
        read = [i.sha256 for i in ev.inputs]
        written = next((o for o in ev.outputs if o.role == "trajectory"), None)
        if written is None or [s for s in read if s in wanted] != wanted:
            continue
        path = ctx.workspace.resolve(written.path)
        if path.is_file() and sha256_file(path) == written.sha256:
            return path
    return None


def merged_series(series: list[np.ndarray]) -> np.ndarray:
    """Time series of one run's segments as one, in the order given: where two segments both
    hold a time, as a segment stopped past its last restart point and its continuation do,
    the later segment's rows are kept and the earlier one's dropped."""
    out = series[0]
    for later in series[1:]:
        if later.size == 0:
            continue
        out = np.vstack([out[out[:, 0] < later[0, 0] - 1e-9], later]) if out.size else later
    return out


#: why segments of one series are kept apart: a later one starts no later than the one before
OFFSET_UNKNOWN = "SEGMENT_TIME_OFFSET_UNKNOWN"
#: why a joined series is partial: segments leave time between them unsampled
GAP = "SEGMENT_GAP"


@dataclass(frozen=True)
class Continuation:
    """One series over a run's segments: joined (``series``) where each segment's times
    continue the one before, else kept apart (``parts``, ``series`` None); where segments
    overlap, the time the later one displaced; the time left between them; where each
    began; and what that covers."""

    series: np.ndarray | None
    parts: tuple[np.ndarray, ...]
    starts_ps: tuple[float, ...]
    overlaps_ps: tuple[tuple[float, float], ...]
    gaps_ps: tuple[tuple[float, float], ...]
    availability: EvidenceAvailability


def continued(series: list[np.ndarray], sources: list[ArtifactRef]) -> Continuation:
    """The segments of one series (rows of time, values; oldest first), read from
    ``sources``, joined as :func:`merged_series` joins them when their times are the run's
    own, with what the join did. A segment that starts no later than the one before it does
    not carry the run's time, so the offset between them is unknown and they stay apart."""
    held = [s for s in series if s.size]
    starts = tuple(float(s[0, 0]) for s in held)
    if any(b <= a for a, b in zip(starts, starts[1:], strict=False)):
        return Continuation(None, tuple(held), starts, (), (), EvidenceAvailability(
            state="partial", reason_code=OFFSET_UNKNOWN, sources=sources,
            reason="a segment starts no later than the one before it: the time offset "
                   "between them is not recorded, so they are kept apart",
            coverage=CoverageSpan(segments=len(held), frames=sum(len(s) for s in held))))
    overlaps, gaps = [], []
    for before, later in zip(held, held[1:], strict=False):
        end, start = float(before[-1, 0]), float(later[0, 0])
        step = float(np.median(np.diff(before[:, 0]))) if len(before) > 1 else 0.0
        if start <= end:
            overlaps.append((start, end))
        elif step and start - end > 1.5 * step:
            gaps.append((end, start))
    joined = merged_series(held) if held else np.empty((0, 2))
    span = float(joined[-1, 0] - joined[0, 0]) if len(joined) else 0.0
    coverage = CoverageSpan(
        observed_start_ps=float(joined[0, 0]) if len(joined) else None,
        observed_end_ps=float(joined[-1, 0]) if len(joined) else None,
        unique_ps=span - sum(b - a for a, b in gaps), frames=len(joined), segments=len(held),
        omitted=[f"{a:g}-{b:g} ps of a segment its continuation repeats" for a, b in overlaps])
    availability = (EvidenceAvailability(state="available", sources=sources, coverage=coverage)
                    if not gaps else EvidenceAvailability(
                        state="partial", reason_code=GAP, sources=sources, coverage=coverage,
                        reason="no values between " + ", ".join(
                            f"{a:g} and {b:g} ps" for a, b in gaps)))
    return Continuation(joined, tuple(held), starts, tuple(overlaps), tuple(gaps),
                        availability)


def _energy(ctx: ToolContext, run: StageRun, out: Joined, terms: list[str]) -> Joined:
    """Each segment's energy file read into the series of ``terms`` by the engine that
    wrote it, and the series joined in one table."""
    reader, why = engine_reading(ctx, run.stage, Path(out.parts[-1].path), "energy_series")
    if reader is None:
        out.error = why
        return out
    ws = ctx.workspace
    series, names, units = [], None, set()
    with tempfile.TemporaryDirectory(dir=ws.stage("analysis")) as scratch:
        for n, part in enumerate(out.parts):
            where = Path(scratch) / str(n)
            where.mkdir()
            held = reader.energy_series(ctx, ws.resolve(part.path), terms, where)
            if held.path is None:
                out.command = list(held.proc.args)
                out.error = (f"{part.path}: its energy terms could not be read "
                             f"(exit {held.proc.returncode})")
                out.log_tail = tail((held.proc.stderr or "") + (held.proc.stdout or ""))
                return out
            if not held.series:  # a segment that wrote no frame of the terms
                continue
            if names is not None and list(held.series) != names:
                out.error = (f"{part.path} holds the terms {list(held.series)}, the segment "
                             f"before it {names}: they are no one series")
                return out
            names = list(held.series)
            units.add(held.unit)
            first = next(iter(held.series.values()))
            series.append(np.column_stack([first.time_ps, *(s.values for s in
                                                            held.series.values())]))
    held = [d for d in series if d.size]
    starts = [float(d[0, 0]) for d in held]
    if any(b <= a for a, b in zip(starts, starts[1:], strict=False)):
        out.error = (f"{OFFSET_UNKNOWN}: a segment's energy times start no later than the "
                     f"one before ({starts} ps), so they do not join into one series; "
                     "a script reads each segment's series (s.energy is refused the same way)")
        return out
    data = merged_series(series) if series else np.empty((0, 2))
    path = fresh_path(ws.stage("analysis") / f"{run.stage}_energy.json")
    write_series_table(path, [float(t) for t in data[:, 0]] if data.size else [],
                       {name: [float(v) for v in data[:, i]] if data.size else []
                        for i, name in enumerate(names or [], start=1)},
                       units.pop() if len(units) == 1 else "")
    return _written(ctx, out, path, "data")


def _text(ctx: ToolContext, run: StageRun, out: Joined) -> Joined:
    """The segments' logs one after another in a directory of their own, with the files the
    engine reads beside its log joined beside it."""
    ws = ctx.workspace
    logs = [ws.resolve(a.path) for a in out.parts]
    engine = adapter_of_file(logs[-1])
    where = fresh_path(ws.stage("analysis") / f"{run.stage}_segments")
    where.mkdir(parents=True)
    path = where / logs[-1].name
    path.write_text("".join(log.read_text(errors="replace") for log in logs))
    for name in (engine.log_companions if engine is not None else ()):
        beside = [log.parent / name for log in logs if (log.parent / name).is_file()]
        if beside:
            (where / name).write_text("".join(f.read_text(errors="replace") for f in beside))
    return _written(ctx, out, path, out.parts[-1].role)


class TrajectoryJoinRequest(BaseModel):
    """A stage's run as one trajectory."""

    stage: str = Field(description="the stage whose latest run is joined, every segment of it "
                       "from its fresh start through each continuation")
    trajectories: list[str] = Field(default_factory=list, description="filled from the ledger: "
                                    "each segment's trajectory, oldest first")
    segments: list[str] = Field(default_factory=list, description="filled from the ledger: the "
                                "submission of each segment")

    def sized(self, ctx: ToolContext) -> TrajectoryJoinRequest:
        """The call with the segments the ledger holds named, so it records each as an input."""
        try:
            run = StageRun.of(ctx.workspace, self.stage)
        except StageRunError:
            return self
        found = [(s.submission, s.file("trajectory")) for s in run.segments]
        found = [(sub, held.path) for sub, held in found if held is not None]
        return self.model_copy(update={"segments": [s for s, _ in found],
                                       "trajectories": [p for _, p in found]})


@recorded("trajectory_join", contract=Contract(consumes={"trajectories": "trajectory"}))
def join_trajectory(ctx: ToolContext, params: TrajectoryJoinRequest) -> Observation:
    """A stage's latest run as one trajectory: a continued run's segments one after another,
    every frame each wrote kept, each re-timed to start where the one before ended."""
    try:
        found = joined(ctx, StageRun.of(ctx.workspace, params.stage), "trajectory")
    except StageRunError as exc:
        return failed("STAGE_RUN_NOT_COLLECTED", str(exc),
                      "stage: one whose run job_status has collected")
    if found.error:  # the engine that joins them ran and failed, or the segments are unread
        code = "TRAJECTORY_JOIN_FAILED" if found.command else "TRAJECTORY_SEGMENTS_UNREAD"
        return failed(found.error_code or code,
                      found.error, command=found.command, log_tail=found.log_tail or None)
    if not found.joined:  # a run appended to one file holds every segment in it
        return Observation(ok=True, summary=f"{found.path} holds every segment of stage "
                           f"{params.stage}", trajectory=found.path,
                           segments=len(params.segments))
    count = len(found.parts)
    said = [Finding(
        id="TRAJECTORY_SEGMENTS_JOINED",
        message=f"stage {params.stage}'s {count} segments are joined in order, each "
        "re-timed to start where the one before ended; a segment stopped at its walltime wrote "
        "frames past its last restart point, which the next one runs again, so those are in "
        "the joined file twice")]
    return Observation(
        ok=True, summary=f"stage {params.stage}: {count} segments joined into {found.path}",
        command=found.command, trajectory=found.path, segments=count, refs=found.refs,
        findings=said, artifacts=[found.artifact])
