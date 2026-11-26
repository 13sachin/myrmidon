"""What a stage's run left, read as a researcher reads it after the run, bound to one run.

The brief is what is said unasked: the engine's log in typed facts (how far it got, the
parameters it ran with, the warnings it wrote, and which warning streams it could not read),
which run it is, what it covers against what was asked, what its system is and how it was
made, the settings that differ from the stage it continues, the measurements made of it, and
the streams it left with the call that reads each. It reads the run's records and its logs
only: no trajectory is read for it. The full view adds every file with each trajectory's
frames and span, every energy term, the whole system view and every setting. Each call
writes what it read beside the stage as ``<stage>.inspect.json`` (a brief call's holds every
energy term and file, without the trajectories' spans).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from myrmidon.analysis.segments import engine_reading
from myrmidon.analysis.snapshots import trajectory_span
from myrmidon.analysis.system_view import run_input_record, system_view
from myrmidon.core.artifacts import ArtifactRef
from myrmidon.core.evidence import CoverageSpan, EvidenceAvailability
from myrmidon.core.lineage import COLLECTS, named_stage
from myrmidon.core.mandate import read_mandate
from myrmidon.core.observable import MeasurementContext, measurement_records
from myrmidon.core.observation import Observation, failed
from myrmidon.core.stage_run import StageRun, StageRunError
from myrmidon.core.tool import REGISTRY, ToolContext, books
from myrmidon.core.validation import Finding
from myrmidon.engines.facts import is_run_log
from myrmidon.engines.inputs import resolve_in_ws
from myrmidon.engines.registry import adapter_of_file, adapters
from myrmidon.errors import UnknownToolError

#: at most this many files of a stage's directory are listed when its run left no record
LISTED_FILES = 40
#: the most characters a brief is delivered in: the size, on a production stage, of the
#: result it replaced
BRIEF_MAX_CHARS = 3500
#: what the envelope of a delivered result (its study, its freshness) takes of the ceiling
ENVELOPE_CHARS = 1300
#: why a warning stream the engine reads is not counted: the run left no such file
WARNING_STREAM_ABSENT = "WARNING_STREAM_ABSENT"


def inspect_run(ctx: ToolContext, stage: str = "", run: str = "", log: str = "",
                detail: str = "brief") -> Observation:
    """The brief of a stage's run (``run`` names one, else the latest however it ended), or
    of the log ``log``; with ``detail="full"``, the full view. What the call read is written
    as the stage's ``<stage>.inspect.json`` and returned as an artifact."""
    if stage and not log and not run:
        pending = _uncollected(ctx, stage)
        if pending is not None:
            return failed("INSPECT_RUN_NOT_COLLECTED", f"the latest run of stage "
                          f"{stage}, submitted {pending.timestamp:%Y-%m-%d %H:%M} UTC, "
                          "is not collected: its job is running, or ended unread",
                          "job_status on its job collects it; then stage_inspect")
    chosen = _run_of(ctx, stage) if stage and not log and not run else None
    if run:
        try:
            chosen = StageRun.resolve(ctx.workspace, stage=stage, run=run)
        except StageRunError as exc:
            return failed("INSPECT_RUN_UNKNOWN", str(exc), "set run to one of the runs named")
        stage = chosen.stage
    path, said = _located(ctx, stage, log, chosen)
    if path is None:
        return failed("INSPECT_NO_LOG", said, "set log to the log file it wrote")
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
    series = list(engine.log_series(path)) if engine.log_series is not None else []
    streams = _warning_streams(obs, path, ctx)
    obs.warnings_unread = None
    unread = [f"{k}: {v['reason_code']}" for k, v in streams.items() if v["state"] != "available"]
    if unread:
        obs.warnings_not_inspected = unread
    if stage and not log:
        _over_segments(ctx, chosen, obs)
        full = detail == "full"
        _stage_files(ctx, stage, chosen, obs, spans=full)
        if chosen is not None:
            _bound(ctx, chosen, obs, full)
        terms = list(getattr(obs, "available_energy_terms", None) or [])
        view = ctx.workspace.stage(stage) / f"{stage}.inspect.json"
        _write_view(ctx, obs, view, series, terms, streams)
        if full:
            obs.available_log_series = series
            obs.warning_streams = streams
        else:
            obs.available_energy_terms = None
            obs.streams = {k: n for k, n in (("energy_terms", len(terms)),
                                             ("log_series", len(series))) if n}
            roles = [f.get("role") for f in obs.stage_files]
            obs.stage_files = ({f["role"]: f["path"] for f in obs.stage_files}
                               if None not in roles and len(set(roles)) == len(roles) else
                               [{k: v for k, v in f.items() if k != "size_bytes"}
                                for f in obs.stage_files])
            if chosen is not None:
                ways: dict[str, dict[str, int]] = {}
                for m in obs.measurements:  # by provenance: each quantity, and how often
                    way = m["provenance"] + (f" against {m['reference']}"
                                             if m.get("reference") else "")
                    held = ways.setdefault(way, {})
                    held[m["measured"]] = held.get(m["measured"], 0) + 1
                obs.measurements = {way: [f"{n} x{k}" if k > 1 else n for n, k in held.items()]
                                    for way, held in ways.items()}
        if not full:
            _held_to_ceiling(obs)
        obs.next_call = [{"stage_inspect": {"stage": stage, "detail": "full",
                                            **({"run": run} if run else {})}},
                         {"observable_measure": {"stage": stage}},
                         {"script_run": {"code": "import myrmidon_study"}}]
    elif series:
        obs.available_log_series = series
    obs.headline = headline(obs, engine)
    return obs


def _run_of(ctx: ToolContext, stage: str) -> StageRun | None:
    """The stage's latest run however it ended, every segment of it; where no submission
    names the stage, what its latest collection left; None when nothing was collected."""
    runs = StageRun.all(ctx.workspace, stage, include_failed=True)
    if runs:
        return runs[-1]
    try:
        return StageRun.left(ctx.workspace, stage)
    except StageRunError:
        return None


def _warning_streams(obs: Observation, path: Path, ctx: ToolContext) -> dict:
    """Each warning count the engine's reader stated, available from the log it read, and
    each it says it could not count (``warnings_unread``: the key and why), not inspected."""
    facts = obs.model_extra or {}
    log = ArtifactRef.from_path(path, "log", root=ctx.workspace.root)
    out = {key: EvidenceAvailability(state="available", sources=[log])
           for key, value in facts.items() if key.endswith("_warnings") and value is not None}
    for key, why in (facts.get("warnings_unread") or {}).items():
        out[key] = EvidenceAvailability(state="not_inspected",
                                        reason_code=WARNING_STREAM_ABSENT, reason=why)
    return {k: v.model_dump(mode="json", exclude_defaults=True) for k, v in out.items()}


def _bound(ctx: ToolContext, run: StageRun, obs: Observation, full: bool) -> None:
    """What the brief says of one run: which it is, what it covers against what was asked,
    its system, the settings that differ from the stage it continues, the measurements made
    of it; the full view, all of the system and every setting."""
    ws = ctx.workspace
    facts = obs.model_extra or {}
    record = run_input_record(ws, run.segments[0].file("run_input")).get("run_input") or {}
    try:  # the run input's steps are the run's only where its step is the one the log states
        asked = (float(record["nsteps"]) * float(record["dt"])
                 if facts.get("dt_ps") is not None
                 and math.isclose(float(record["dt"]), facts["dt_ps"]) else None)
    except (KeyError, ValueError, TypeError):
        asked = None
    steps = getattr(obs, "stage_md_steps", None) or facts.get("md_steps_completed")
    obs.run_id = run.run_id
    one = len(run.segments) == 1  # the log's own facts state one segment's end and steps
    obs.coverage = CoverageSpan(
        requested_ps=asked, segments=len(run.segments),
        executed_steps=None if one and not full else steps,
        # a continuation's log may count its time afresh: the end is stated of one segment
        observed_end_ps=facts.get("md_time_ps") if one and full else None,
    ).model_dump(mode="json", exclude_none=True)
    view = system_view(ws, run)
    unchecked = sorted({d for p in view.preparation for d in p["unchecked_domains"]})
    states = [{k: s[k] for k in ("choice_id", "chosen", "by")} for s in view.intended_states]
    brief = {**({"states": states} if states else {}),
             **({"unchecked": unchecked} if unchecked else {})}
    obs.system = view.model_dump(mode="json") if full else (brief or None)
    obs.settings_delta = _delta(ws, run, view)
    obs.measurements = _measured(ws, run)


def _held_to_ceiling(obs: Observation) -> None:
    """A brief past what it may take of BRIEF_MAX_CHARS states its measurements as counts
    and its changed settings by key; the full view holds both whole."""
    if len(json.dumps(obs.model_extra or {}, default=str)) <= BRIEF_MAX_CHARS - ENVELOPE_CHARS:
        return
    if isinstance(getattr(obs, "measurements", None), dict):
        obs.measurements = {way: len(names) for way, names in obs.measurements.items()}
    if getattr(obs, "settings_delta", None):
        obs.settings_delta = sorted(obs.settings_delta)


def _delta(ws, run: StageRun, view) -> dict[str, list]:
    """Each engine key the run rendered other than the stage it continues did: [that
    stage's value, this run's]; empty where it continues none or either rendered none."""
    mandate = read_mandate(ws)
    before = mandate.method.starts_from(run.stage) if mandate is not None else None
    if before is None:
        return {}
    try:
        previous = system_view(ws, StageRun.of(ws, before.name))
    except StageRunError:
        return {}
    return settings_changed(
        {k: v["rendered"] for k, v in previous.settings.items() if v["rendered"] is not None},
        {k: v["rendered"] for k, v in view.settings.items() if v["rendered"] is not None})


def _section(key: str) -> str:
    """The section of the input a key is in: ``&CPMD`` for ``&CPMD/MAXSTEP``, "" for a key
    of a flat input (an mdp's)."""
    return key.split("/", 1)[0] if key.startswith("&") and "/" in key else ""


def _is_setting(key: str) -> bool:
    """Whether a rendered key names a setting: a keyword, not a row of data read as one
    (a line of coordinates, a directory)."""
    name = key.split("/", 1)[1] if _section(key) else key
    return any(c.isalpha() for c in name) and not name.startswith("/")


def settings_changed(before: dict[str, str], after: dict[str, str]) -> dict[str, list]:
    """Each setting the later stage renders otherwise than the one it continues, as [that
    stage's, this one's], None where one renders it not at all (the engine's default then
    applies, or, for a keyword, its absence is the setting), over the input sections both
    render: another engine's input is not compared key by key."""
    shared = {_section(k) for k in before} & {_section(k) for k in after}
    keys = sorted(k for k in {*before, *after} if _section(k) in shared and _is_setting(k))
    return {k: [before.get(k), after.get(k)] for k in keys if before.get(k) != after.get(k)}


def _measured(ws, run: StageRun) -> list[dict]:
    """The measurements the ledger holds of this run: each its question, the reference and
    window it was taken with, and its provenance; one made before contexts were kept, of
    the run's stage, as legacy_unverified."""
    out = []
    try:
        latest = StageRun.of(ws, run.stage).run_id
    except StageRunError:
        latest = ""
    for ev, held in ((e, m) for e in ws.ledger.events() if e.ok
                     for m in measurement_records(e.measured or {})):
        if held.get("stage") != run.stage:
            continue
        context = MeasurementContext.of_measured(held)
        if context.run_id and context.run_id != run.run_id:
            continue
        if not context.run_id and run.run_id != latest:  # of no run: the latest collected
            continue
        out.append({"event": ev.event_id, "measured": held.get("deliverable")
                    or held.get("property"), "provenance": context.provenance,
                    **({"reference": context.reference_artifact.path}
                       if context.reference_artifact else {}),
                    **({"window_ps": [context.coverage.observed_start_ps,
                                      context.coverage.observed_end_ps]}
                       if context.coverage and context.coverage.observed_end_ps is not None
                       else {})})
    return out


def _write_view(ctx: ToolContext, obs: Observation, view: Path, series: list[str],
                terms: list[str], streams: dict) -> None:
    """The full view, as the brief's facts and every file, term, series and warning stream
    the run left, written beside the stage and returned as an artifact of the call (a
    trajectory's frames and span where the call asked for the full view)."""
    held = dict(obs.model_extra or {})
    held |= {"available_energy_terms": terms, "available_log_series": series,
             "warning_streams": streams}
    view.write_text(json.dumps(held, indent=1, default=str))
    obs.artifacts = [*obs.artifacts, ArtifactRef.from_path(view, "inspection",
                                                            root=ctx.workspace.root)]


def _located(ctx: ToolContext, stage: str, log_named: str, run: StageRun | None
             ) -> tuple[Path | None, str]:
    """(the log to read, how it was found); (None, why) when there is none."""
    if log_named:
        return resolve_in_ws(ctx, log_named), ""
    log = run.file("log") if run is not None else None  # the run's, however it ended
    if log is not None:
        return ctx.workspace.resolve(log.path), ""
    where = ctx.workspace.stage(stage or "qmmm")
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


def _stage_files(ctx: ToolContext, stage: str, run: StageRun | None, obs: Observation,
                 spans: bool) -> None:
    """The files the stage's run left: each the ledger recorded, by role, with its size, an
    energy file's terms, and with ``spans`` a trajectory's frames and time span; or, where no
    run of it is recorded, what its directory holds, said to be uncollected."""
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
        clock, _ = engine_reading(ctx, stage, path, "frame_times")
        if spans and artifact.role == "trajectory" and path.is_file() and clock is not None:
            times = clock.frame_times(path)
            notes += times.findings(artifact.path)
            entry |= ({"frames": len(times.value), "time_span_ps": [times.value[0],
                                                                   times.value[-1]]}
                      if times.value else {})
        elif spans and artifact.role == "trajectory" and path.is_file():
            span = trajectory_span(path)
            notes += span.findings(artifact.path)
            entry |= span.value or {}
        if artifact.role == "energy" and path.is_file():
            reader, why = engine_reading(ctx, stage, path, "energy_terms")
            if reader is None:
                notes.append(Finding(id="ENERGY_TERMS_UNREAD", message=why,
                                     details={"file": artifact.path}))
            else:
                terms = reader.energy_terms(ctx, path)
                notes += terms.findings(artifact.path)
                obs.available_energy_terms = terms.value
        files.append(entry)
    obs.stage_files = files
    obs.findings = [*obs.findings, *notes]


def _over_segments(ctx: ToolContext, run: StageRun | None, obs: Observation) -> None:
    """A continued stage's run as a whole: the MD steps its segments' logs state, summed over
    the logs each wrote in a directory of its own (a log a continuation appends to holds all
    of them already). A segment stopped after its last restart point is counted for every step
    it ran, which the next one runs again."""
    logs = [a.path for a in run.files("log")] if run is not None else []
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
    obs.summary += f"; stage {run.stage}: {steps} MD steps over its {len(logs)} segments"
