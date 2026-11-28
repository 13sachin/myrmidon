"""Session summary: make the harness visible.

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

from myrmidon.core.contracts import parameter_kinds
from myrmidon.core.mandate import APPROVE_EVENT
from myrmidon.core.observation import JobTally, Observation, ToolTally, parse_inputset_ref
from myrmidon.core.provenance import ProvenanceEvent
from myrmidon.core.tool import REGISTRY
from myrmidon.core.workspace import Workspace
from myrmidon.execution.accounting import spec_core_h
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
