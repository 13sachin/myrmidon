"""The study as a session meets it: a study created or opened, the machine's doctor, the
catalog of what this machine offers, and the session summary.

The summary makes the harness visible.

Counted from the workspace ledger and job store over a time window — what
went through the tools, what was refused, what it cost, what it produced.
Anything that bypassed the tools is absent by construction; the summary says
so, because that absence is the point.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
from collections import Counter
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from myrmidon.client_entries import find_client_entries
from myrmidon.core.contracts import parameter_kinds
from myrmidon.core.mandate import APPROVE_EVENT
from myrmidon.core.observation import (
    InputSetHit,
    InputSetSource,
    JobTally,
    Observation,
    ProtocolHit,
    ToolTally,
    failed,
    parse_inputset_ref,
)
from myrmidon.core.provenance import ProvenanceEvent
from myrmidon.core.studies import (
    SCRATCH_DIRNAME,
    active_workspace,
    free_name,
    mark_active,
    other_project,
    project_dir,
    project_studies,
    resolve_study_path,
    studies_dir,
    study_dir,
    study_lines,
    workspace_strays,
)
from myrmidon.core.tool import REGISTRY, ToolContext, recorded
from myrmidon.core.workspace import META_FILENAME, Workspace
from myrmidon.engines.facts import engine_environment
from myrmidon.errors import WorkspaceError
from myrmidon.execution.accounting import spec_core_h
from myrmidon.execution.collect import pending_lines
from myrmidon.execution.jobs import billed_core_h, existing_jobstore
from myrmidon.orchestration.ledger_view import LedgerView

_DURATION = re.compile(r"^(\d+(?:\.\d+)?)\s*([mhd])$")


def _param_files() -> dict[str, str]:
    """Tools that hand a parameter file to an engine, and the parameter naming it, by their
    contracts. The summary asks the same question the gate asked: does anything record
    where those values came from?"""
    from myrmidon.core.tool import REGISTRY

    return {spec.name: param for spec in REGISTRY.specs() if spec.contract is not None
            for param in spec.contract.consumes
            if set(spec.contract.accepts(param)) & parameter_kinds()}


def window_start(since: str | None, events: list[ProvenanceEvent]) -> datetime:
    """'session' (default) = the last workspace open/create event; '6h', '90m',
    '2d' = that long ago; anything else = ISO-8601 timestamp."""
    now = datetime.now(UTC)
    if not since or since == "session":
        for ev in reversed(events):
            if any(spec.name == ev.tool and spec.session_opener for spec in REGISTRY.specs()):
                return ev.timestamp
        return events[0].timestamp if events else now
    if since == "all":
        return events[0].timestamp if events else now
    m = _DURATION.match(since.strip())
    if m:
        amount, unit = float(m.group(1)), m.group(2)
        delta = {"m": timedelta(minutes=amount), "h": timedelta(hours=amount),
                 "d": timedelta(days=amount)}[unit]
        return now - delta
    stamp = datetime.fromisoformat(since)
    return stamp if stamp.tzinfo else stamp.replace(tzinfo=UTC)


def summarize(
    ws: Workspace, since: str | None = "session", backend=None, compute=None,
    poll_usage: bool = True, view: LedgerView | None = None,
) -> Observation:
    events = (view or LedgerView.read(ws)).events
    start = window_start(since, events)
    end = datetime.now(UTC)
    window = [ev for ev in events if ev.timestamp >= start]

    calls: Counter[str] = Counter()
    failed: Counter[str] = Counter()
    refusals = 0
    observations = 0
    approvals = 0
    accepted: list[str] = []
    attached: list[str] = []
    roles: Counter[str] = Counter()
    hashes: set[str] = set()
    for ev in window:
        # a poll is a look at something already running, not a call the study made:
        # counted, but never as one of the actions
        if ev.kind == "observe":
            observations += 1
            continue
        calls[ev.tool] += 1
        if ev.tool == APPROVE_EVENT:
            approvals += 1  # the researcher's approval of a mandate
        if ev.kind == "gate_refused":
            refusals += 1
        elif not ev.ok and ev.kind != "waiting":  # a wait on the researcher is no failure
            failed[ev.tool] += 1
        accepted += [w for w in ev.warnings_acknowledged if w not in accepted]
        attached += [ref for ref in ev.knowledge_refs if ref not in attached]
        for art in ev.outputs:
            if art.sha256 not in hashes:
                hashes.add(art.sha256)
                roles[art.role] += 1

    protocols_used: list[str] = []
    runs_sourced: list[str] = []
    runs_unsourced: list[str] = []
    param_files = _param_files()
    for ev in window:
        if ev.ok:
            for ref in ev.knowledge_refs:
                named = parse_inputset_ref(ref)
                if named is None:
                    continue
                name, version, _ = named
                stage = ev.params.get("stage")
                label = f"{name}@v{version}" + (f" stage {stage}" if stage else "")
                if label not in protocols_used:
                    protocols_used.append(label)
        key = param_files.get(ev.tool)
        if key and ev.kind == "call" and ev.params.get(key):
            from myrmidon.core.sourcing import parameter_source

            origin = parameter_source(ws, ev.params[key])
            line = f"{ev.tool} {origin.line}"
            (runs_sourced if origin.sourced else runs_unsourced).append(line)

    jobs: list[JobTally] = []
    core_h_est = 0.0
    core_h_actual = 0.0
    any_actual = False
    scripts: list[str] = []
    store = existing_jobstore(ws)
    if store is not None:
        for rec in store.list():
            submitted = datetime.fromisoformat(rec.submitted_at)
            if submitted.tzinfo is None:
                submitted = submitted.replace(tzinfo=UTC)
            if submitted < start.replace(microsecond=0):  # submitted_at has 1 s resolution
                continue
            est = rec.meta.get("core_h_estimate")
            if est is None and compute is not None:
                est = spec_core_h(rec.spec, compute)
            actual = (billed_core_h(store, rec, backend if poll_usage else None, compute)
                      if compute is not None else None)
            if actual is not None:
                core_h_actual += actual
                any_actual = True
            if est is not None:
                core_h_est += est
            jobs.append(JobTally(
                job_id=rec.job_id, label=rec.label, state=rec.state.value,
                submitted_at=rec.submitted_at, core_h_estimate=est, core_h_actual=actual,
            ))
            if rec.meta.get("kind") == "script":
                commit = rec.meta.get("git_commit")
                dirty = "+dirty" if rec.meta.get("git_dirty") else ""
                tag = f" @ {commit}{dirty}" if commit else ""
                entry = f"{rec.meta.get('script')}{tag}"
                if entry not in scripts:
                    scripts.append(entry)

    n_tools = sum(calls.values())
    summary = Observation(
        ok=True,
        summary=(
            f"{n_tools} tool call(s) across {len(calls)} tool(s) since "
            f"{start.isoformat(timespec='minutes')}; "
            + (f"{observations} job observation(s); " if observations else "")
            + f"{refusals} gate refusal(s); "
            f"{len(jobs)} job(s), {round(core_h_est, 1)} core-h booked"
            + (f", {round(core_h_actual, 1)} consumed" if any_actual else "")
            + f"; {len(hashes)} artifact(s). Work done outside these tools is not here."
        ),
        workspace=str(ws.root),
        window_start=start.isoformat(timespec="seconds"),
        window_end=end.isoformat(timespec="seconds"),
        n_events=len(window),
        tools=[ToolTally(tool=t, calls=n, failed=failed[t]) for t, n in calls.most_common()],
        observations=observations,
        gate_refusals=refusals,
        approvals=approvals,
        warnings_acknowledged=accepted,
        knowledge_refs=attached,
        jobs=jobs,
        core_h_submitted=round(core_h_est, 3),
        core_h_consumed=round(core_h_actual, 3) if any_actual else None,
        n_artifacts=len(hashes),
        artifacts_by_role=dict(roles),
        scripts=scripts,
        protocols_used=protocols_used,
        runs_sourced=runs_sourced,
        runs_unsourced=runs_unsourced,
    )
    summary.record = False  # reading the ledger is not an event in it
    return summary


def render(s: Observation) -> str:
    """Plain-text report for the terminal."""
    lines = [
        f"myrmidon session summary — {s.workspace}",
        f"window: {s.window_start} → {s.window_end}",
        "",
        f"tool calls: {s.n_events - s.observations}"
        + (f" ({s.gate_refusals} refused by gates)" if s.gate_refusals else "")
        + (f", plus {s.observations} job observation(s)" if s.observations else ""),
    ]
    for t in s.tools:
        flag = f"  ({t.failed} failed)" if t.failed else ""
        lines.append(f"  {t.calls:4d}  {t.tool}{flag}")
    if s.approvals:
        lines.append(f"study approvals by the user: {s.approvals}")
    if s.warnings_acknowledged:
        lines.append(f"findings accepted by a person: {', '.join(s.warnings_acknowledged)}")
    if s.knowledge_refs:
        lines.append(f"findings surfaced: {', '.join(s.knowledge_refs)}")
    lines.append("")
    if s.jobs:
        consumed = f", {s.core_h_consumed} consumed" if s.core_h_consumed is not None else ""
        lines.append(f"jobs: {len(s.jobs)} — {s.core_h_submitted} core-h booked{consumed}")
        for j in s.jobs:
            est = f"{j.core_h_estimate} core-h" if j.core_h_estimate is not None else "?"
            act = f" (used {j.core_h_actual})" if j.core_h_actual is not None else ""
            lines.append(f"  {j.job_id}  {j.state:<10} {est}{act}  {j.label or ''}")
    else:
        lines.append("jobs: none")
    if s.scripts:
        lines.append("scripts run through the harness:")
        lines += [f"  {sc}" for sc in s.scripts]
    if s.protocols_used:
        lines.append("inputsets applied: " + ", ".join(s.protocols_used))
    if s.runs_sourced or s.runs_unsourced:
        lines.append(
            f"engine inputs: {len(s.runs_sourced)} with a recorded source, "
            f"{len(s.runs_unsourced)} without"
        )
        for line in s.runs_unsourced:
            lines.append(f"  no source: {line}")
    roles = ", ".join(f"{n} {r}" for r, n in sorted(s.artifacts_by_role.items()))
    lines.append(f"artifacts: {s.n_artifacts}" + (f" ({roles})" if roles else ""))
    lines.append("")
    lines.append("Anything run outside these tools is not in the ledger and not above.")
    return "\n".join(lines)


def statusline(ws: Workspace) -> str:
    """One cheap line for a terminal status bar: the job states as of the last look.

    It never polls the backend — it is redrawn every few seconds, and a status bar that
    queried the scheduler each time would be a scheduler load, not a status bar. A job
    that ended is therefore still shown running here until something asks: opening the
    workspace does (`study_open` refreshes every pending job), and so does
    `job_status`, which is also what collects it.
    """
    name = ws.meta.get("name", ws.root.name)
    events = LedgerView.read(ws).events
    parts = [f"myrmidon {name}", f"{len(events)} ev"]
    store = existing_jobstore(ws)
    if store is not None:
        records = store.list()
        states = Counter(r.state.value for r in records)
        live = {k: v for k, v in states.items() if k in ("QUEUED", "RUNNING")}
        if live:
            parts.append(" ".join(f"{v} {k.lower()}" for k, v in live.items()))
        booked = sum(
            (r.meta.get("core_h_estimate") or 0.0) for r in records if not r.state.terminal
        )
        if booked:
            parts.append(f"{round(booked, 1)} core-h in flight")
    if events:
        last = events[-1]
        parts.append(f"last: {last.tool}{'' if last.ok else ' ✗'}")
    return " · ".join(parts)


def render_status(ws: Workspace, *, view=None, environment=None, environment_findings=(),
                  compute=None) -> str:
    """Render the study's recorded evidence without polling jobs or reading this view."""
    from myrmidon.core.mandate import approvals, read_mandate
    from myrmidon.core.simulation import read_protocol
    from myrmidon.execution.jobs import spent_under_mandates
    from myrmidon.orchestration.position import position, position_details

    ledger = LedgerView.read(ws)
    view = view if view is not None else position(ws, ledger)
    details = position_details(view)
    events = ledger.events
    mandate = read_mandate(ws)
    freshness = view.freshness
    last = freshness.last_event
    lines = [f"# {ws.meta.get('name', ws.root.name)}", "", view.study, "",
             f"Generated: {freshness.generated_at}",
             f"Last ledger event: {last.event_id} at {last.timestamp}" if last
             else "Last ledger event: none", "",
             "This file is a derived view of recorded evidence.", "",
             "## Request and ceiling", "",
             mandate.question if mandate else ws.meta.get('description', 'Request not recorded.')]
    if mandate is not None:
        spent = spent_under_mandates(ws, {a.digest for a in approvals(ws)}, None, compute)
        ceiling = mandate.ceiling_core_h
        lines += [f"Ceiling: {ceiling:g} core-h", f"Used: {spent.used:g} core-h",
                  f"In flight: {spent.in_flight:g} core-h",
                  f"Left: {ceiling - spent.total:g} core-h",
                  "Used includes bookings for ended jobs whose billing is unknown."]
    else:
        lines.append("Ceiling: unavailable; mandate absent or unreadable.")

    def evidence(value):
        return ['```json', json.dumps(value, indent=2, ensure_ascii=False, default=str), '```']

    lines += ['', '## Engine environment', '']
    lines += (evidence(environment) if environment is not None
              else ['Environment has not been supplied to this view.'])
    for finding in environment_findings:
        lines += evidence(finding.model_dump(mode='json'))
    lines += ['', '## Preparation and stages', '']
    for subject in view.subjects:
        lines.append(f"- {subject.subject}: {subject.state}")
    system = view.preparation.system
    if system.n_atoms is not None:
        lines.append(f"System: {system.n_atoms} atoms")
    lines += evidence({'preparation': details['preparation'], 'stages': details['stages']})
    lines += ['', '## Jobs', '']
    if not freshness.jobs:
        lines.append('No recorded jobs.')
    for job in freshness.jobs:
        lines += [f"- {job.job_id}: {job.state}",
                  f"  Observed: {job.observed_at or 'unknown'}",
                  f"  Last refresh attempt: {job.last_refresh_attempt_at or 'unknown'}",
                  f"  Refresh: {job.refresh_status}"]
        if job.refresh_error:
            lines.append(f"  Refresh error: {job.refresh_error}")
    lines += ['', '## Deliverables', '']
    spec = read_protocol(ws)
    if spec is None or not spec.observables:
        lines.append('No deliverables specified in a readable protocol.')
    else:
        for name in spec.observables:
            measured = any(m.deliverable == name and m.status == 'measured'
                           for m in view.measurements)
            lines.append(f"- {name}: {'measured' if measured else 'missing'}")
    if details['measurements']:
        lines += evidence(details['measurements'])
    lines += ['', '## Recent failed calls', '']
    failures = [ev for ev in events if not ev.ok and ev.kind != 'waiting'][-3:]
    if not failures:
        lines.append('None recorded.')
    for ev in failures:
        error = (f"{ev.error.code}: {ev.error.message}" if ev.error
                 else 'Error detail not recorded.')
        lines.append(f"- {ev.event_id} {ev.tool}: {error}")
    lines += ['', '## Reader findings', '']
    findings = [(ev, f) for ev in events for f in ev.findings if f.id == 'READER_DATA_UNREAD']
    if not findings:
        lines.append('None recorded; older events may not retain structured findings.')
    for ev, finding in findings:
        lines.append(f"- {ev.event_id} {ev.tool}: {finding.message}")
        lines += evidence(finding.model_dump(mode='json'))
    lines += ['', '## Session summary', '', render(summarize(
        ws, since='all', compute=compute, poll_usage=False, view=ledger)), '']
    return '\n'.join(lines)


def write_status(ws: Workspace, **kwargs) -> None:
    """Replace the derived view atomically, leaving the old view intact on failure."""
    text = render_status(ws, **kwargs)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=ws.root,
                                         prefix='.STATUS-', delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(text)
        os.replace(temporary, ws.root / 'STATUS.md')
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


# --- a study created or opened, and the harness itself ----------------------------------


def _stage_names(ws) -> list[str]:
    """The stage directories, with the ones that hold nothing marked.

    A call the gate refused and a job that crashed both leave a numbered directory
    behind, and a later session cannot tell those from a stage that produced the file
    it is looking for. They are not removed: their paths are in the ledger, and `report`
    reads them.
    """
    out = []
    for name in ws.stages():
        empty = not any((ws.root / name).iterdir())
        out.append(f"{name} (empty)" if empty else name)
    return out


def _since(events: list) -> str:
    """", last call 3 days ago" — how long this workspace has been quiet, or "" when the
    ledger says nothing useful."""
    from datetime import datetime

    if not events:
        return ""
    last = getattr(events[-1], "timestamp", None)
    if isinstance(last, str):  # a ledger read back from JSON
        try:
            last = datetime.fromisoformat(last)
        except ValueError:
            return ""
    if not isinstance(last, datetime):
        return ""
    if last.tzinfo is None:
        last = last.replace(tzinfo=UTC)
    seconds = (datetime.now(UTC) - last).total_seconds()
    if seconds < 90:
        return ", last call just now"
    for size, unit in ((86400, "day"), (3600, "hour"), (60, "minute")):
        if seconds >= size:
            n = int(seconds // size)
            return f", last call {n} {unit}{'s' if n > 1 else ''} ago"
    return ""


def _ws_observation(ctx: ToolContext, summary: str) -> Observation:
    ws = ctx.workspace
    events = list(ws.ledger.events())
    # what this study was asking. A session that comes back to a directory of files has
    # to reconstruct the question from them; the study recorded it at the start.
    try:
        question = str(ws.meta.get("description", "")).strip()
    except (OSError, ValueError):
        question = ""
    if question and not summary.startswith("Study created"):
        summary += '\n  question: "' + question + '"'
    pending: list[str] = []
    jobs: list[str] = []
    ended: list[str] = []
    store = existing_jobstore(ws)
    if store is not None:
        jobs = pending_lines(ctx)  # polls the backend, so the states below are current
        records = store.list()
        pending = [r.job_id for r in records if not r.state.terminal]
        ended = [r.job_id for r in records
                 if r.state.terminal and not r.meta.get("collected")]
        done = len(records) - len(pending) - len(ended)
    if ended:
        summary += f" — {len(ended)} job(s) ended and are not collected yet"
    elif pending:
        summary += f" — {len(pending)} job(s) still running"
    elif store is not None and done:
        # A study whose jobs have all finished and been collected is not the thing to
        # continue by default; the pointer outlives the work, so the summary says so.
        summary += (f" — nothing running, {done} job(s) done and collected"
                    f"{_since(events)}. Continue here, or study_create a new study?")
    n_artifacts = len({a.sha256 for ev in events for a in ev.outputs})
    environment = engine_environment(ctx.engines)
    return Observation(
        ok=True,
        summary=summary,
        workspace=str(ws.root),
        engine_environment=environment.value,
        findings=environment.findings("engine environment"),
        stages=_stage_names(ws),
        n_artifacts=n_artifacts,
        n_events=len(events),
        jobs=jobs,
    )


class StudyCreateRequest(BaseModel):
    name: str = Field(description="short study name (becomes the directory name)")
    description: str = Field(description="the question this study answers, in the "
                             "researcher's own words")


@recorded("study_create", needs_workspace=False, counts_as_work=False)
def create_study(ctx: ToolContext, params: StudyCreateRequest) -> Observation:
    """A study for one question made and made active: its directory and ledger, the files of
    the project it was made from listed by the paths that read them in place."""
    root = study_dir(ctx, params.name)
    if (root / META_FILENAME).is_file():
        return _name_is_taken(ctx, root, params.name)
    previous = ctx.workspace
    ws = Workspace.create(root, params.name, params.description, origin=project_dir())
    ctx.workspace = ws
    mark_active(ctx, ws)
    obs = _ws_observation(ctx, f"Study created and active: {ws.root}" + _left_behind(previous))
    obs.project_files = project_files(ctx)
    if obs.project_files:
        obs.summary += ("\n  the project's files, read in place by these paths (nothing needs "
                        "copying):\n  " + "\n  ".join(f"{f['path']} ({f['kind']})"
                                                         for f in obs.project_files))
    return obs


#: how many of the project's files a new study lists
PROJECT_FILES_SHOWN = 40


def project_files(ctx: ToolContext) -> list[dict]:
    """The project directory's files a session may read, two levels deep, each
    ``{path, kind}``: the relative path that reaches it from the study and the kind a tool
    reads it as (``file`` when no engine reads it by its suffix)."""
    from myrmidon.core.access import SessionPolicy, authorize
    from myrmidon.engines.registry import kind_of_input
    from myrmidon.errors import MyrmidonError

    ws = ctx.workspace
    if not ws.origin:
        return []
    project, policy = Path(ws.origin), SessionPolicy.of(ctx)
    out: list[dict] = []
    for path in sorted([*project.glob("*"), *project.glob("*/*")]):
        if len(out) >= PROJECT_FILES_SHOWN:
            break
        if not path.is_file() or path.resolve().is_relative_to(ws.root.parent):
            continue
        try:
            authorize(policy, path, "read")
        except MyrmidonError:
            continue
        out.append({"path": str(path.relative_to(project)),
                    "kind": kind_of_input(path) or "file"})
    return out


def _left_behind(previous: Workspace | None) -> str:
    """What the study that was active holds, said when a new one replaces it. A study
    created while the one holding the inputs is active makes every later relative path
    resolve in the empty new one, so the caller is told where the files stayed."""
    if previous is None:
        return ""
    held = []
    for entry in sorted(previous.root.iterdir()):
        if entry.is_dir() and not entry.name.startswith("."):
            files = sorted(f.name for f in entry.iterdir() if not f.name.startswith("."))
            if files:
                more = f", +{len(files) - 4} more" if len(files) > 4 else ""
                held.append(f"{entry.name}/ ({', '.join(files[:4])}{more})")
    if not held:
        return ""
    return (f". The previously active study {previous.root} is unchanged and holds "
            f"{'; '.join(held)} — none of it is in this new study, and relative paths now "
            f"resolve here. To work on those files, study_open {previous.root}")


def _name_is_taken(ctx: ToolContext, root: Path, name: str) -> Observation:
    """The answer when the study name is already a directory under studies_root.

    For another project's study a bare path is an invitation: a model told to "pass a
    path" and handed one with its own task's name on it opens it and makes it this
    project's active study. So the free name comes first, and whose study it is comes
    before where it is.
    """
    try:
        origin = Workspace.open(root).origin
    except WorkspaceError:
        origin = ""
    free = free_name(studies_dir(ctx), name)
    theirs = other_project(origin)
    if theirs:
        whose = (f"It belongs to another project ({theirs}), not this one; open it only "
                 f"if you meant that project's study ({root}).")
    elif origin:
        whose = (f"It is this project's own earlier study ({root}) — study_open that "
                 f"path to continue it.")
    else:
        whose = (f"Nothing records which project made it ({root}), so it may be another "
                 f"project's; open it only if you recognise it.")
    return failed("STUDY_NAME_TAKEN", f"the name '{name}' is taken under {studies_dir(ctx)}",
                  f"name='{free}' for a new study here",
                  summary=f"the name '{name}' is taken under {studies_dir(ctx)}. For a new "
                  f"study here, study_create name='{free}'. {whose}")


class StudyOpenRequest(BaseModel):
    path: str = Field(default="", description="an existing study: its path, or its name "
                      "under the studies root; empty: re-read the active one (its stages, "
                      "artifact and event counts, pending jobs)")


@recorded("study_open", needs_workspace=False, counts_as_work=False)
def open_study(ctx: ToolContext, params: StudyOpenRequest) -> Observation:
    """An existing study opened and made active, or with no path the active one read again:
    its question, stages, artifact and event counts, pending jobs and its position."""
    if not params.path:
        if ctx.workspace is None:
            # A server process starts with no workspace — the MCP server builds its
            # context before anyone has said which study this is — but the workspace the
            # last session worked in is named on disk. Without this, the second session
            # of every study would begin by being told there is nothing.
            active, note = active_workspace(studies_dir(ctx), Path.cwd())
            if active is None:
                obs = _no_study(ctx)
                if note:
                    obs.summary = f"{note}. {obs.summary}"
                return obs
            ctx.workspace = active
            return _positioned(_with_studies(ctx, _ws_observation(
                ctx, f"Active study: {ctx.workspace.root}{_whose(ctx.workspace)}")))
        return _positioned(_with_studies(ctx, _ws_observation(ctx, "Study status")))
    ws = Workspace.open(resolve_study_path(studies_dir(ctx), params.path))
    ctx.workspace = ws
    mark_active(ctx, ws)
    return _positioned(_ws_observation(ctx, f"Study active: {ws.root}{_whose(ws)}"))


def _positioned(obs: Observation) -> Observation:
    """The observation asking for the study's whole position: opening a study is the one
    call that reads where it stands; every other result states what it changed."""
    obs.include_position = True
    return obs


def _with_studies(ctx: ToolContext, obs: Observation) -> Observation:
    """The observation with what this project's other studies asked and wrote, each output by
    the ``<study>/<path>`` this study reads it by."""
    ws = ctx.workspace
    studies = project_studies(ws.root.parent, ws.origin, exclude=ws.root.name)
    obs.studies = studies
    lines = study_lines(studies)
    if lines:
        obs.summary += ("\n  this project's other studies, each output named as this study "
                        "reads it:\n  " + "\n  ".join(lines))
    return obs


def _no_study(ctx: ToolContext) -> Observation:
    """No study is open: what this project already has, and that a new one reads the
    project's files. A bare "no active study: pass a path" leaves a model believing the
    researcher's files live in some workspace only the researcher can name; it stops, or
    guesses paths."""
    project = project_dir()
    earlier = project_studies(studies_dir(ctx), str(project))
    summary = (f"No study is open. A new one reads this project's files: a relative path "
               f"resolves in the study, then in the project directory {project}, then as "
               "<study>/<path> in this project's other studies. study_create starts one for "
               "this question.")
    if earlier:
        summary += (" This project's earlier studies, under " + str(studies_dir(ctx))
                    + " (study_open with a name continues one):\n  "
                    + "\n  ".join(study_lines(earlier)))
    # a look at where the session is, never a failure
    environment = engine_environment(ctx.engines)
    return Observation(ok=True, kind="observe", summary=summary, studies=earlier,
                       engine_environment=environment.value,
                       findings=environment.findings("engine environment"))


def _whose(ws: Workspace) -> str:
    """" (created from ..., which is not this project)" — or "" when it is this
    project's, or carries no origin. Opening a study by path says where it came from, so
    a session cannot work in another project's study without being told."""
    theirs = other_project(ws.origin)
    return f" (created from {theirs}, which is not this project)" if theirs else ""


class SessionSummaryRequest(BaseModel):
    since: str = Field(
        default="session",
        description="'session' (since the workspace was last opened), 'all', a duration "
        "('6h', '90m', '2d'), or an ISO-8601 timestamp",
    )


@recorded("session_summary", navigation=True)
def summarize_session(ctx: ToolContext, params: SessionSummaryRequest) -> Observation:
    """What went through the harness in a time window, counted from the ledger and the job
    store (``summarize``)."""
    return summarize(ctx.workspace, params.since, backend=ctx.backend,
                     compute=ctx.config.compute)


class DoctorRequest(BaseModel):
    pass


@recorded("doctor", navigation=True, needs_workspace=False)
def check_doctor(ctx: ToolContext, params: DoctorRequest) -> Observation:
    """The engines this machine has, their versions and locations, what is unavailable and
    how to fix it, the execution backend, the agent clients wired and the strays under the
    studies root."""
    environment = engine_environment(ctx.engines)
    engines = {}
    missing = {}
    for name, info in ctx.engines.items():
        if info.available:
            engines[name] = info.version
        else:
            missing[name] = info.hint
    backend = ctx.backend.name if ctx.backend is not None else "none"
    strays = workspace_strays(studies_dir(ctx))
    env_status = dict(ctx.env_script or {})
    clients = find_client_entries()
    env_note = ""
    if env_status.get("state") in ("missing", "failed"):
        env_note = (f"; env_script {env_status.get('path')} {env_status['state'].upper()}"
                    + (f" ({env_status.get('error')})" if env_status.get("error") else ""))
    broken = [c for c in clients if not c["command_found"]]
    client_note = (
        f"; {len(clients)} agent client entr{'y' if len(clients) == 1 else 'ies'}"
        + (f", {len(broken)} pointing at a missing command" if broken else "")
        if clients else "; no agent client wired at user scope (a project is wired when "
        "`myrmidon` starts there)"
    )
    return Observation(
        ok=True,
        summary=f"{len(engines)} engine(s) available ({', '.join(engines) or 'none'}), "
        f"backend: {backend}{env_note}{client_note}"
        + (
            f"; {len(strays)} stray entr{'y' if len(strays) == 1 else 'ies'} under "
            f"studies_root (not workspaces, not {SCRATCH_DIRNAME}/): {strays}"
            if strays else ""
        ),
        engines=engines,
        engine_environment=environment.value,
        findings=environment.findings("engine environment"),
        missing=missing,
        backend=backend,
        workspace_strays=strays,
        env_script=env_status,
        clients=clients,
    )


# --- the lab's catalog, looked up in one call ------------------------------------------


#: how many tools a tool lookup names
TOOL_HITS = 6


class CatalogLookupRequest(BaseModel):
    kind: Literal["tool", "protocol", "inputset", "method", "observable"] = Field(
        default="inputset",
        description="what to look up: a tool for a job, a published protocol, a stage "
        "template or input set, a method's sourced values, an observable's engine terms")
    query: str = Field(
        default="",
        description="words to match, or an id (`<id>@v<N>` for an exact version). Empty "
        "lists the kind's whole catalog; a tool lookup needs the job in your own words")


def _tools(ctx: ToolContext, query: str, shown_tools: set[str] | None) -> Observation:
    """Keyword overlap against the name, description and tags of every tool the profile
    shows, whether or not its engines are here: a tool whose engine this machine lacks is
    not in the model's list, and this names it rather than leave a script to reimplement it.
    A tool the profile does not show (``shown_tools``, None for every tool) is never named,
    since the model cannot call it."""
    specs = [s for s in REGISTRY.specs() if shown_tools is None or s.name in shown_tools]
    up = {name for name, info in ctx.engines.items() if getattr(info, "available", False)}
    missing = {s.name: sorted(s.requires - up) for s in specs if not s.requires <= up}
    words = {w for w in re.split(r"[^a-z0-9]+", query.lower()) if len(w) > 2}

    def score(spec) -> int:
        blob = f"{spec.name} {spec.description} {' '.join(sorted(spec.tags))}".lower()
        return sum(1 for w in words if w in blob)

    ranked = sorted(((score(s), s) for s in specs), key=lambda p: -p[0])
    hits = [s for n, s in ranked if n][:TOOL_HITS]
    shown = [s.name for s in hits if s.name not in missing]
    hidden = [s.name for s in hits if s.name in missing]

    def gist(spec) -> str:
        text = " ".join(spec.description.split())
        return text if len(text) <= 110 else text[:110].rsplit(" ", 1)[0] + "..."

    def tag(spec) -> str:
        needs = missing.get(spec.name)
        return f" [NOT AVAILABLE HERE: needs {', '.join(needs)}]" if needs else ""

    lines = [f"{s.name}{tag(s)}: {gist(s)}" for s in hits]
    summary = (f"{len(specs) - len(missing)} of {len(specs)} tools are available on this "
               "machine. "
               + ("\n".join(lines) if lines else f"no tool matches {query!r}"))
    if hidden:
        summary += (f"\n{len(hidden)} of these need an engine this machine does not have "
                    f"({', '.join(missing[hidden[0]])} for {hidden[0]}). Do not reimplement "
                    "one: name it and stop, so the user can install the engine or move to a "
                    "machine that has it.")
    return Observation(ok=bool(hits), summary=summary, shown=shown, hidden=hidden)


def _protocol_hit(ctx: ToolContext, w, *, full: bool = False) -> ProtocolHit:
    from myrmidon.execution.pace import price_protocol, read_paces

    prices = price_protocol(w, ctx.config.compute, read_paces(ctx.config.studies_root))
    return ProtocolHit(
        id=w.id,
        title=w.title,
        applicability=w.applicability,
        system_class=w.system_class,
        scope=w.scope,
        layer=w.layer,
        version=w.version,
        given=w.given,
        stages=[{**s.model_dump(mode="json", exclude_none=True, exclude_defaults=not full),
                 **({"core_h": prices[s.name].core_h} if prices[s.name].core_h else {})}
                for s in w.stages],
        deliverables=list(w.deliverables) if full else [],
        hamiltonian=(w.hamiltonian.model_dump(mode="json", exclude_none=True, exclude={"mm"})
                     if w.hamiltonian is not None else None),
        total_core_h=round(sum(p.core_h or 0.0 for p in prices.values()), 3),
        unpriced=[f"{name} ({p.basis})" for name, p in prices.items() if p.core_h is None],
        citations=[s.text for s in w.sources] if full else [],
        pitfalls=w.pitfalls,
        notes=w.notes if full else "",
    )


def _adjustable(inputset) -> tuple[dict, dict]:
    """(rationale, derivable) — why each value is what it is, and how to obtain the ones
    the input set refuses to supply.

    There is no third map of pre-approved "tunable" keys: an input set's author, who has
    never seen the study, cannot know which parameter the researcher came to vary, so a
    value set otherwise is said each time, with the why.
    """
    rationale, derivable = {}, {}
    for key, spec in inputset.parameters.items():
        if spec.rationale:
            rationale[key] = spec.rationale
        if spec.derivable:
            derivable[key] = spec.derivable
    return rationale, derivable


def _inputset_hit(inputset, *, full: bool = False, values: bool = False) -> InputSetHit:
    """Project an InputSet onto the wire shape.

    A listing returns the compact summary a mandate needs (`required_from_user`, `derivable`,
    `pitfalls`) so the result stays well within the client's output cap; several sets named
    by id add their parameter maps (``values``); one set by id returns its full parameter
    map, rationale and sources.
    """
    rationale, derivable = _adjustable(inputset)
    required = {
        key: spec.derivable or "ask the user"
        for key, spec in inputset.unsupplied().items()
    }
    if not full:
        # a listing names what each set leaves open in a clause; one set by id says why
        def clause(text: str) -> str:
            first = text.split(". ")[0].split("; ")[0]
            return first if len(first) <= 90 else first[:89] + "…"

        return InputSetHit(
            id=inputset.id,
            title=inputset.title,
            applicability="",
            system_class=inputset.system_class,
            scope=inputset.scope,
            layer=inputset.layer,
            version=inputset.version,
            renders=inputset.renders,
            required_from_user={k: clause(v) for k, v in required.items()},
            derivable={k: clause(v) for k, v in derivable.items()},
            parameters=inputset.values() if values else {},
        )
    return InputSetHit(
        id=inputset.id,
        title=inputset.title,
        applicability=inputset.applicability,
        system_class=inputset.system_class,
        scope=inputset.scope,
        layer=inputset.layer,
        version=inputset.version,
        renders=inputset.renders,
        parameters=inputset.values(),
        required_from_user=required,
        rationale=rationale,
        derivable=derivable,
        sources=[InputSetSource(**s.model_dump()) for s in inputset.sources],
        citations=inputset.citations,
        pitfalls=inputset.pitfalls,
        validated_by=inputset.validated_by,
        notes=inputset.notes,
    )


#: where a key read from the run before comes from, in words
FROM_RUN_WORDS = ("the final ionic temperature of the collected run the stage starts from, "
                  "read from its log at render, unless temperature_k.start_k is stated")


def _said(form, reads: str):
    """Where a template's key takes its value from, in words: its source, then what shapes
    it — the states it is written in, a default, its unit, the numbers beside it, how often
    it repeats."""
    from myrmidon.knowledge.methods import FROM_RUN

    if form.value is not None and not (form.when or form.repeat):
        return form.value
    if form.value is not None:
        out = f"{form.value}"
    elif form.from_stage in FROM_RUN:
        out = FROM_RUN_WORDS
    elif form.from_stage:
        out = f"the stage's {form.from_stage}"
    elif form.from_method:
        out = f"the {form.of or reads} method's {form.from_method}"
    elif form.from_system:
        out = f"read from the system ({form.from_system})"
    else:
        out = f"by the stage's {form.by_stage}: " + ", ".join(
            f"{k} -> {v}" for k, v in form.map.items())
    if form.with_:
        out += " then " + " ".join(str(v) for v in form.with_)
    if form.unit:
        out += f", in {form.unit}"
    if form.default is not None:
        out += f", else {form.default}"
    if form.repeat:
        out += f", once per {form.repeat.replace('_', ' ')}"
    if form.when:
        out += "; when " + ", ".join(f"{k} is {v}" for k, v in form.when.items())
    return out


def _template_hit(template, store, *, full: bool = False, values: bool = False) -> InputSetHit:
    """A stage template on the wire, as an input set is: what a stage of its kinds renders,
    each key with where its value comes from."""
    from myrmidon.knowledge.methods import FROM_RUN, flattened, with_inherited

    template = with_inherited(template, store)
    forms, sources = flattened(template, store)
    return InputSetHit(
        id=template.id, title=template.title,
        applicability=template.applicability if full else "",
        system_class=f"{', '.join(template.kinds)} stages, {', '.join(template.regimes)}",
        scope=template.scope, layer=template.layer, version=template.version,
        renders=template.renders,
        parameters={k: _said(f, template.reads) for k, f in forms.items()}
        if full or values else {},
        # what the stage must state for the file to be written; what the render reads from
        # the run before (a ramp's start) is derivable, not the researcher's
        required_from_user={k: f"the stage's {f.from_stage}" for k, f in forms.items()
                            if f.required and f.from_stage and f.from_stage not in FROM_RUN},
        derivable={k: FROM_RUN_WORDS for k, f in forms.items() if f.from_stage in FROM_RUN},
        rationale={k: f.rationale for k, f in forms.items() if f.rationale} if full else {},
        sources=[InputSetSource(**x.model_dump()) for x in sources] if full else [],
        pitfalls=template.pitfalls,
    )


def _protocols(ctx: ToolContext, q: str) -> Observation:
    from myrmidon.knowledge.methods import ProtocolStore

    store = ctx.protocols or ProtocolStore.default()
    if q:
        try:
            exact, _ = store.get_versioned(q)
            return Observation(
                ok=True,
                summary=f"1 published pipeline matched: {exact.id}@v{exact.version}. "
                f"To price its stages for the mandate: protocol_preview "
                f"protocol={exact.id}.",
                protocols=[_protocol_hit(ctx, exact, full=True)],
            )
        except KeyError:
            pass
    found = store.search(q) if q else sorted(store.all(), key=lambda w: w.id)
    full = len(found) == 1
    hits = [_protocol_hit(ctx, w, full=full) for w in found]
    what = f"matching {q!r}" if q else "the whole store"
    first = hits[0].id if hits else "<id>"
    return Observation(
        ok=True,
        summary=f"{len(hits)} published pipeline(s), {what}. To price one for the "
        f"mandate: protocol_preview protocol={first}. Each is a starting point — adapt "
        "it, or carry out stages of your own and cite none.",
        protocols=hits,
    )


def _methods(q: str) -> Observation:
    """One method by id, at the version named when ``@v<N>`` is given, or those matching."""
    from myrmidon.knowledge.methods import MethodStore, method_context

    store = MethodStore.default()
    try:
        method, wanted = store.get_versioned(q)
    except KeyError:
        found = store.search(q) if q else sorted(store.all(), key=lambda m: m.id)
    else:
        if wanted is not None and str(method.version) != wanted:
            return failed("METHOD_OTHER_VERSION", f"{method.id} is loaded at v{method.version}",
                          f"query: {method.ref}")
        found = [method]
    if not found:
        return Observation(ok=True, summary=f"no method matches {q!r}; an empty query lists "
                           "them all")
    card = method_context(found)
    return Observation(ok=True, summary=card.compact(),
                       method_context=card.model_dump(mode="json"))


def _observables(ctx: ToolContext, named: str) -> Observation:
    """What each property offered reports (``observable_contracts``), or the one named;
    with a study's protocol, which of them each stage's engine states."""
    from myrmidon.analysis.observables import OBSERVABLES, observable_contracts
    from myrmidon.analysis.resolve import reader_of
    from myrmidon.core.simulation import read_protocol

    contracts = observable_contracts([named] if named else None)
    if not contracts:
        return failed("OBSERVABLE_UNKNOWN", f"no property {named!r} is offered here",
                      "an empty query lists every property")
    spec = read_protocol(ctx.workspace) if ctx.workspace is not None else None
    stages = {s.name: [c["name"] for c in contracts
                       if OBSERVABLES[c["name"]].stated_by == "extractor"
                       or reader_of(c["name"], s) is not None]
              for s in (spec.stages if spec else [])}
    return Observation(ok=True, summary="; ".join(
        f"{c['name']}: {c['meaning']} ("
        + ", ".join(f"{e['engine']}: {e['term']}, {e['unit']}" for e in c["stated_by"]) + ")"
        for c in contracts), observables=contracts, **({"by_stage": stages} if stages else {}))


def _inputsets(ctx: ToolContext, q: str) -> Observation:
    from myrmidon.knowledge.inputsets import InputSetStore
    from myrmidon.knowledge.methods import Template, TemplateStore

    store = ctx.inputsets if ctx.inputsets is not None else InputSetStore.default()
    templates = TemplateStore.default()
    # the sets and templates the query names by id: one alone in full, several with values
    sets = store.all()
    chosen = [t for t in templates.all() if t.kinds]  # the ones a stage is told with
    by_name = {**{t.id: t for t in chosen},
               **{a: s for s in sets for a in getattr(s, "aliases", ())},
               **{s.id: s for s in sets}}  # an id before any alias
    named = []
    for word in q.replace(",", " ").split():
        name = word.strip(".;:()[]'\"").removeprefix("inputset:").partition("@")[0]
        found = by_name.get(name)
        if found is not None and found not in named:
            named.append(found)

    def hit(item, *, full: bool = False, values: bool = False) -> InputSetHit:
        if isinstance(item, Template):
            return _template_hit(item, templates, full=full, values=values)
        return _inputset_hit(item, full=full, values=values)

    if named:
        alone = len(named) == 1
        return Observation(
            ok=True,
            summary=f"{len(named)} named: " + ", ".join(
                f"{p.id}@v{p.version} ({p.layer})" for p in named)
            + ("" if alone else "; each with its values — name one alone for its rationale "
               "and sources"),
            inputsets=[hit(p, full=alone, values=True) for p in named],
        )
    listing = not q
    leaves = {t.id for t in chosen}
    hits = (sorted([*sets, *chosen], key=lambda p: p.id) if listing else
            [*store.search(q), *(t for t in templates.search(q) if t.id in leaves)])
    full = len(hits) == 1
    if listing:
        summary = (f"{len(chosen)} stage template(s) and {len(sets)} input set(s); pass "
                   "query='<id>' for one's keys, where each value comes from, and sources")
    else:
        summary = f"{len(hits)} matched" + (
            f"; best: {hits[0].id}@v{hits[0].version} ({hits[0].layer})" if hits else
            " — an empty query lists them all")
    return Observation(ok=True, summary=summary, inputsets=[hit(p, full=full) for p in hits])


@recorded("catalog_lookup", navigation=True, needs_workspace=False)
def lookup_catalog(ctx: ToolContext, params: CatalogLookupRequest, *,
                   shown_tools: set[str] | None = None) -> Observation:
    """The lab's catalog by kind: the tools for a job among ``shown_tools`` (None: every
    registered tool), the published protocols priced on this machine, the stage templates
    and input sets key by key, a method's sourced values, each observable's engine terms."""
    q = params.query.strip()
    if params.kind == "tool":
        return _tools(ctx, q, shown_tools)
    if params.kind == "protocol":
        return _protocols(ctx, q)
    if params.kind == "method" or q.startswith("method:"):  # a cited method, by its citation
        return _methods(q)
    if params.kind == "observable":
        return _observables(ctx, q.removeprefix("observable:"))
    return _inputsets(ctx, q)
