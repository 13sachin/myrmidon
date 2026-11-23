"""What a stage's run left, read as a researcher reads it after the run: its engine's log in
typed facts (how far it got, the parameters it ran with, the warnings it wrote), and the
files it left, each trajectory's frames and time span, the terms its energy file holds and
the series its log states, so the next call names what exists."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field

from myrmidon.analysis.snapshots import trajectory_span
from myrmidon.core.artifacts import ArtifactRef
from myrmidon.core.contracts import Contract
from myrmidon.core.lineage import COLLECTS, named_stage
from myrmidon.core.observation import Observation, failed
from myrmidon.core.stage_run import StageRun, StageRunError
from myrmidon.core.tool import REGISTRY, FileReader, ToolContext, books, tool
from myrmidon.engines.facts import is_run_log
from myrmidon.engines.inputs import resolve_in_ws
from myrmidon.engines.registry import adapter_of_file, adapter_with, adapters
from myrmidon.errors import UnknownToolError

#: at most this many files of a stage's directory are listed when its run left no record
LISTED_FILES = 40


class StageInspectParams(BaseModel):
    stage: str = Field(default="", description="a stage: its latest run, as the ledger knows it, "
                       "else the latest log under its directory")
    log: str = Field(default="", description="a run's log to read, in place of a stage's")


def _located(ctx: ToolContext, params: StageInspectParams) -> tuple[Path | None, str]:
    """(the log to read, how it was found); (None, why) when there is none."""
    if params.log:
        return resolve_in_ws(ctx, params.log), ""
    try:  # the latest run's, however it ended
        log = StageRun.left(ctx.workspace, params.stage).file("log")
    except StageRunError:
        log = None
    if log is not None:
        return ctx.workspace.resolve(log.path), ""
    where = ctx.workspace.stage(params.stage or "qmmm")
    logs = sorted((p for p in where.rglob("*") if p.suffix in (".out", ".log")
                   and (is_run_log(p) or any(p.name in a.log_names for a in adapters()))),
                  key=lambda p: p.stat().st_mtime)
    if not logs:
        return None, f"no engine log under {ctx.workspace.relpath(where)}"
    # a coupled run's directory holds both engines' logs: its account is its main program's
    beside = [p for p in logs if p.parent == logs[-1].parent]
    chosen = next((p for engine in adapters() for p in beside
                   if p.name in engine.log_names or (engine.is_log and engine.is_log(p))),
                  logs[-1])
    return chosen, (f"{ctx.workspace.relpath(chosen)}, the latest of {len(logs)} log(s) in "
                    f"{ctx.workspace.relpath(where)}. ")


def _uncollected(ctx: ToolContext, stage: str):
    """The latest submission of ``stage`` when no collection of it is on the ledger yet: its
    job is running, or ended and is not read; None when its latest run is collected."""
    calls = [ev for ev in ctx.workspace.ledger.events() if ev.kind == "call"]
    # a run that failed, was cancelled or stopped at its walltime is collected all the same
    collected = {ref[len(COLLECTS):] for ev in calls for ref in ev.knowledge_refs
                 if ref.startswith(COLLECTS)}
    submissions = [ev for ev in calls
                   if ev.ok and named_stage(ev) == stage and _submits(ev.tool)]
    latest = submissions[-1] if submissions else None
    return latest if latest is not None and latest.event_id not in collected else None


def _submits(name: str) -> bool:
    """Whether a call of the tool ``name`` books a job."""
    try:
        return books(REGISTRY.get(name))
    except UnknownToolError:
        return False


@tool(
    "stage_inspect",
    report_params=('stage', 'log'),
    description="Inspect a stage's ended run: its log as facts (finished, steps, time step, "
    "thermostat and barostat targets, warnings, drift), the files it left with each "
    "trajectory's frames and span, its energy terms and log series. ok=False when it did not "
    "finish, with the log's last lines.",
    tags={"analysis"},
    contract=Contract(consumes={"log": "log"}),
    reads=(FileReader("log", is_run_log, "a run's log"),),
)
def stage_inspect(ctx: ToolContext, params: StageInspectParams) -> Observation:
    if params.stage and not params.log:
        pending = _uncollected(ctx, params.stage)
        if pending is not None:
            return failed("INSPECT_RUN_NOT_COLLECTED", f"the latest run of stage "
                          f"{params.stage}, submitted {pending.timestamp:%Y-%m-%d %H:%M} UTC, "
                          "is not collected: its job is running, or ended unread",
                          "job_status on its job collects it; then stage_inspect")
    path, said = _located(ctx, params)
    if path is None:
        return failed("INSPECT_NO_LOG", said, "set log to the run's log")
    if not path.is_file():
        return failed("INSPECT_LOG_NOT_FOUND", f"no log at {ctx.workspace.relpath(path)}",
                      "set log to a file the run wrote")
    engine = adapter_of_file(path)
    if engine is None or engine.diagnose is None:
        return failed("INSPECT_NOT_A_RUN_LOG", f"{ctx.workspace.relpath(path)} is no log an "
                      "engine here wrote: nothing could be read from it",
                      "set log to the log an engine's run wrote")
    obs = engine.diagnose(ctx, path)
    obs.summary = said + obs.summary
    if engine.log_series is not None:
        obs.available_log_series = list(engine.log_series(path))
    if params.stage and not params.log:
        _over_segments(ctx, params.stage, obs)
        _stage_files(ctx, params.stage, obs)
    obs.headline = headline(obs, engine)
    return obs


def headline(obs: Observation, engine) -> str:
    """The run in a few words: whether it finished, how far it got, and each warning count
    that is not zero."""
    facts = obs.model_extra or {}
    far = next(((facts[k], unit) for unit in ("ps", "steps")
                for k in (engine.progress or {}).get(unit, ()) if facts.get(k) is not None),
               None)
    warned = [f"{v} {k.removesuffix('_warnings').replace('_', ' ')} warnings"
              for k, v in facts.items() if k.endswith("_warnings") and v]
    return ", ".join(["finished" if obs.ok else "not finished",
                      *([f"{far[0]:g} {far[1]}"] if far else []), *warned])


def _stage_files(ctx: ToolContext, stage: str, obs: Observation) -> None:
    """The files the stage's run left: each the ledger recorded, by role, with its size, a
    trajectory's frames and time span and an energy file's terms; or, where no run of it is
    recorded, what its directory holds, said to be uncollected."""
    try:
        run = StageRun.of(ctx.workspace, stage)
    except StageRunError:
        try:
            run = StageRun.left(ctx.workspace, stage)
        except StageRunError:
            run = None
    if run is None:
        where = ctx.workspace.stage(stage)
        found = sorted(p for p in where.rglob("*") if p.is_file()
                       and not p.name.endswith(".myrmidon.json"))
        obs.stage_files = [{"path": ctx.workspace.relpath(p), "size_bytes": p.stat().st_size,
                            "collected": False} for p in found[:LISTED_FILES]]
        if len(found) > LISTED_FILES:
            obs.stage_files_not_listed = len(found) - LISTED_FILES
        return
    held: dict[str, ArtifactRef] = {}
    for segment in run.segments:
        held |= {a.path: a for a in segment.outputs}
    files, notes = [], []
    for artifact in held.values():
        path = ctx.workspace.resolve(artifact.path)
        entry: dict = {"role": artifact.role, "path": artifact.path,
                       "size_bytes": path.stat().st_size if path.is_file() else None}
        if artifact.role == "trajectory" and path.is_file():
            span = trajectory_span(path)
            notes += span.findings(artifact.path)
            entry |= span.value or {}
        if artifact.role == "energy" and path.is_file():
            reader = adapter_with("energy_terms")
            if reader is not None:
                terms = reader.energy_terms(ctx, path)
                notes += terms.findings(artifact.path)
                obs.available_energy_terms = terms.value
        files.append(entry)
    obs.stage_files = files
    obs.findings = [*obs.findings, *notes]


def _over_segments(ctx: ToolContext, stage: str, obs: Observation) -> None:
    """A continued stage's run as a whole: the MD steps its segments' logs state, summed over
    the logs each wrote in a directory of its own (a log a continuation appends to holds all
    of them already). A segment stopped after its last restart point is counted for every step
    it ran, which the next one runs again."""
    try:
        logs = [a.path for a in StageRun.of(ctx.workspace, stage).files("log")]
    except StageRunError:
        return
    if len(logs) < 2:
        return
    steps = 0
    for log in logs:
        path = ctx.workspace.resolve(log)
        engine = adapter_of_file(path) if path.is_file() else None
        if engine is None or engine.run_facts is None:
            return
        reading = engine.run_facts(path.read_text(errors="replace"))
        obs.findings += reading.findings(str(path))
        steps += reading.value.get("md_steps_completed") or 0
    obs.segments = len(logs)
    obs.stage_md_steps = steps
    obs.summary += f"; stage {stage}: {steps} MD steps over its {len(logs)} segments"
