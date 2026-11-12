"""One file for a role of a stage's run, over every segment of it.

A run stopped at its walltime and continued, or a finished one extended, leaves each
segment's files in a directory of its own. :func:`joined` answers with one file for a role
(core/stage_run.py) over all of them, and says whether it joined: a trajectory through the
engine's joiner, an energy file as the series of its terms, a log by concatenation, each in
segment order. A file several segments wrote to, as a run appended to leaves it, is read
once; so are energy files that hold the same bytes.
Nothing is recorded here: the tool that asked records the file and the segment files it came
from in its own event.
"""

from __future__ import annotations

import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from myrmidon.analysis.energy import parse_xvg
from myrmidon.core.artifacts import ArtifactRef, fresh_path, sha256_file
from myrmidon.core.lineage import JOINS, STAGE
from myrmidon.core.stage_run import StageRun, StageRunError
from myrmidon.core.tool import ToolContext
from myrmidon.engines.registry import adapter_of_file, adapter_with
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
    try:
        parts = [run.verified(a) for a in parts]
    except StageRunError as exc:
        return Joined(parts=parts, error=str(exc))
    if len(parts) == 1:
        return Joined(path=parts[0].path, parts=parts)
    refs = [f"{STAGE}{run.stage}", *(f"{JOINS}{s.submission}" for s in run.segments)]
    out = Joined(parts=parts, refs=refs)
    if role in ("trajectory", "forces"):
        return _trajectory(ctx, run, out)
    if role == "energy":
        return _energy(ctx, run, out, list(terms))
    return _text(ctx, run, out)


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
    joiner = adapter_with("join_trajectories")
    if joiner is None:
        out.error = "no engine here joins trajectories"
        return out
    ws = ctx.workspace
    path = fresh_path(ws.stage(run.stage) / f"{run.stage}_joined{Path(out.parts[-1].path).suffix}")
    proc = joiner.join_trajectories(ctx, [ws.resolve(a.path) for a in out.parts], path,
                                    continuous=True)
    out.command = list(proc.args)
    if proc.returncode != 0 or not path.is_file():
        out.error = (f"joining stage {run.stage}'s {len(out.parts)} segments failed "
                     f"(exit {proc.returncode})")
        out.log_tail = (proc.stderr or "")[-2000:]
        return out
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


def _energy(ctx: ToolContext, run: StageRun, out: Joined, terms: list[str]) -> Joined:
    """Each segment's energy file read into the series of ``terms`` by the engine that
    wrote it, and the series joined in one file."""
    reader = adapter_with("energy_series")
    if reader is None:
        out.error = "no engine here reads an energy file's series"
        return out
    ws = ctx.workspace
    series, legends = [], None
    with tempfile.TemporaryDirectory(dir=ws.stage("analysis")) as scratch:
        for n, part in enumerate(out.parts):
            where = Path(scratch) / str(n)
            where.mkdir()
            xvg, proc = reader.energy_series(ctx, ws.resolve(part.path), terms, where)
            if proc.returncode != 0 or not xvg.is_file():
                out.command = list(proc.args)
                out.error = (f"{part.path}: its energy terms could not be read "
                             f"(exit {proc.returncode})")
                out.log_tail = tail((proc.stderr or "") + (proc.stdout or ""))
                return out
            data, named = parse_xvg(xvg.read_text())
            if legends is not None and named != legends:
                out.error = (f"{part.path} holds the terms {named}, the segment before it "
                             f"{legends}: they are no one series")
                return out
            series, legends = [*series, data], named
    data = merged_series(series)
    lines = [*(f'@ s{i} legend "{name}"' for i, name in enumerate(legends or terms)),
             *("  ".join(f"{v:.6f}" for v in row) for row in data)]
    path = fresh_path(ws.stage("analysis") / f"{run.stage}_energy.xvg")
    path.write_text("\n".join(lines) + "\n")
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
