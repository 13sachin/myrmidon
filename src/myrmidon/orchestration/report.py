"""A study report from the ledger alone: what ran, with what, under which
findings, producing which artifacts, at what cost. Nothing here comes
from a transcript or a model — every line is a ledger event or a job record."""

from __future__ import annotations

import re
from datetime import UTC, datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from myrmidon.core.contracts import Contract, Produces
from myrmidon.core.lineage import JOINS, collection_chains, named_stage
from myrmidon.core.observable import Measurement, measurement_records
from myrmidon.core.observation import JobState, LiveEvidence, Observation
from myrmidon.core.provenance import ProvenanceEvent, collection_event_id
from myrmidon.core.simulation import CriteriaSet, SimulationSpec, file_hash, read_protocol
from myrmidon.core.stage_run import StageRun
from myrmidon.core.tool import REGISTRY, ToolContext, precheck, recorded
from myrmidon.core.validation import Finding, Precondition
from myrmidon.core.workspace import Workspace
from myrmidon.engines.facts import companion_values, engine_log, is_run_log, run_values
from myrmidon.engines.reading import Reading
from myrmidon.errors import UnknownToolError
from myrmidon.execution import jobs
from myrmidon.execution.files import PAGE_CHARS
from myrmidon.execution.simulated import SimulatedBackend
from myrmidon.orchestration.chemical_state import harvest_chemical_state
from myrmidon.orchestration.position import (
    LedgerView,
    deliverable_measurement,
    measured_of,
    measures,
    run_positions,
)
from myrmidon.orchestration.protocol import resolved_design
from myrmidon.orchestration.spec import length_origins, pinned_spec
from myrmidon.orchestration.study import summarize

#: the backend of a run nothing ran (``--mock``)
SIMULATED = SimulatedBackend.name

def bookkeeping(tool: str) -> bool:
    """A call the study report does not count as work."""
    # Legacy journal names have no registered tool declaration.
    if tool in {"lesson_record", "lesson_search"}:
        return True
    try:
        spec = REGISTRY.get(tool)
        return spec.navigation or not spec.counts_as_work
    except UnknownToolError:
        return False


def _params_line(ev: ProvenanceEvent) -> str:
    try:
        keys = REGISTRY.get(ev.tool).report_params
    except UnknownToolError:
        keys = ()
    items = (
        [(k, ev.params[k]) for k in keys if k in ev.params and ev.params[k] not in (None, [], "")]
        if keys else [(k, v) for k, v in ev.params.items()
                      if v not in (None, [], "")][:4]
    )
    return ", ".join(f"{k}={v}" for k, v in items)


def render_report(ws: Workspace, compute=None, backend=None) -> str:
    view = LedgerView.read(ws)
    events, refusals, versions = view.events, view.refusals, view.engine_versions
    meta = ws.meta
    calls = [e for e in view.calls if not bookkeeping(e.tool)]
    ok_calls = [e for e in calls if e.ok]
    lines = [
        f"# {meta.get('name', ws.root.name)} — study report from the ledger",
        "",
        f"workspace: {ws.root}",
        f"created: {meta.get('created', '?')}",
        f"question: {meta.get('description', '')}",
        f"ledger: {len(events)} events — {len(ok_calls)} successful tool calls, "
        f"{len(calls) - len(ok_calls)} failed, {len(refusals)} gate refusals",
        "engines: " + ", ".join(f"{k} {v}" for k, v in sorted(versions.items()) if v != "unknown"),
        "",
        "## Steps (successful tool calls, in order)",
        "",
    ]
    for i, e in enumerate(ok_calls, 1):
        stamp = e.timestamp.isoformat(timespec="seconds")
        acks = (
            f"  [acknowledged: {', '.join(e.warnings_acknowledged)}]"
            if e.warnings_acknowledged else ""
        )
        outs = ", ".join(f"{a.path} ({a.sha256[:8]})" for a in e.outputs[:4])
        if len(e.outputs) > 4:
            outs += f", +{len(e.outputs) - 4}"
        lines.append(f"{i:3d}. {stamp}  {e.tool}  {_params_line(e)}{acks}")
        if outs:
            lines.append(f"       -> {outs}")
        if e.knowledge_refs:
            lines.append(f"       findings: {', '.join(e.knowledge_refs)}")
    if refusals:
        lines += ["", "## Gate refusals (what the harness would not do silently)", ""]
        for e in refusals:
            att = f"  findings: {', '.join(e.knowledge_refs)}" if e.knowledge_refs else ""
            lines.append(
                f"- {e.timestamp.isoformat(timespec='seconds')}  {e.tool}  {_params_line(e)}{att}"
            )
    s = summarize(ws, "all", backend=backend, compute=compute, poll_usage=backend is not None,
                  view=view)
    lines += ["", "## Jobs and compute", ""]
    if s.jobs:
        for j in s.jobs:
            est = (
                f"{j.core_h_estimate:g} core-h booked" if j.core_h_estimate is not None
                else "unpriced"
            )
            consumed = j.core_h_actual
            used = f", {consumed:g} used" if consumed is not None else ""
            lines.append(f"- {j.job_id}  {j.label or ''}  {j.state}  {est}{used}")
        total_used = f", {s.core_h_consumed:g} consumed" if s.core_h_consumed is not None else ""
        lines.append(f"total: {s.core_h_submitted:g} core-h booked{total_used}")
    else:
        lines.append("no jobs")
    sections = {"results": [], "deviations": []}
    study_watch_evidence(ws, events, sections, {})
    lines += sections["deviations"] + sections["results"]
    lines += ["", f"## Artifacts: {s.n_artifacts} — "
              + ", ".join(f"{k} {v}" for k, v in sorted(s.artifacts_by_role.items()))]
    if s.knowledge_refs:
        lines += ["", "findings surfaced during the study: " + ", ".join(s.knowledge_refs)]
    return "\n".join(lines)


# --- the report: question → answer → figures → results → stages → methods → record ------

#: the fixed sections of a study's report, in order; prose under any other key follows them
SECTIONS = ("question", "answer", "figures", "results", "stages", "methods", "decisions",
            "deviations", "record")
#: the sections a report has only where the study gives them something to state
_WHERE_STATED = ("answer", "figures")
_TITLES = {
    "question": "Question", "answer": "Answer", "figures": "Figures", "results": "Results",
    "stages": "Stages and checks",
    "methods": "System and methods", "decisions": "Decisions", "deviations": "Deviations",
    "record": "Record",
}
#: other names a narrative key may give a fixed section
_ALIASES = {"ran": "stages", "what ran": "stages", "checks": "stages"}


def _fmt(value) -> str:
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.4g}"
    return str(value)


def trace_lines(events, limit: int | None = None) -> list[str]:
    """The study's calls, from its ledger events, oldest first (the last ``limit``): the
    tool, its outcome, the files it made and the job it submitted or collected."""
    calls = [e for e in events if e.kind == "call"]
    out = []
    for event in calls[-limit:] if limit else calls:
        made = ", ".join(a.path for a in event.outputs[:3])
        out.append(f"- {event.tool} {'ok' if event.ok else 'failed'}"
                   + (f" -> {made}" if made else "")
                   + (f" ({event.params['job_id']})" if "job_id" in event.params else ""))
    return out


def collection_outputs(events, job_id: str) -> list:
    """The artifacts the call that collected ``job_id`` recorded: the run's own files, as
    distinct from the other runs' in the same directory. The collecting call is the
    successful one whose parameters name the job."""
    for ev in events:
        if ev.kind == "call" and ev.ok and ev.params.get("job_id") == job_id and ev.outputs:
            return list(ev.outputs)
    return []


def run_values_of(ws, label: str, rec, event_id: str) -> Reading[list]:
    """What one completed run's engine log states, as report values: its facts, and what its
    engine reads from the files beside the log."""
    from myrmidon.core.observation import ReportValue

    out = engine_log(rec)
    if not is_run_log(out):
        return Reading([])
    rel = ws.relpath(out)
    log_read = run_values(out.read_text(errors="replace"), source=str(out))
    found = [(name, value, unit, rel) for name, value, unit in log_read.value]
    beside, read = companion_values(out)
    found += [(name, value, unit, ws.relpath(read)) for name, value, unit in beside.value]
    return Reading([ReportValue(step=label, label=name, value=value, unit=unit, event=event_id,
                                file=file) for name, value, unit, file in found],
                   [*log_read.unread, *beside.unread])


def mandate_report(ctx, mandate, data_file: str = "report.json"
                   ) -> tuple[dict[str, list[str]], list, dict]:
    """(section -> the harness's lines, the parsed values, the record ``data_file`` states)
    for this study's mandate, read from the trace: the deliverables as their measurements
    read them, a row per stage with how far its latest completed run got and its engine's
    headline facts, the system and method, what departed from the approved mandate and how
    the protocol moved since the approval the study is held to (``approval_changes``), and the
    record; a measurement made under the mandate that stands for no deliverable follows the
    deliverables. Every run's log facts are values in the record, not lines."""
    from myrmidon.core import mandate as mandates
    from myrmidon.core.lineage import lineage, stage_segments
    from myrmidon.core.observation import ReportValue
    from myrmidon.execution.jobs import existing_jobstore, spent_under_mandates
    from myrmidon.orchestration.protocol import compiled

    ws = ctx.workspace
    view = LedgerView.read(ws)
    events = view.events
    signed = mandates.approvals(ws)
    digests = {a.digest for a in signed}
    since = min((a.timestamp for a in signed if a.timestamp), default=None)
    held = next((a for a in reversed(signed) if a.digest == mandate.digest), None)
    spec = read_protocol(ws) or SimulationSpec()
    s: dict[str, list[str]] = {key: [] for key in SECTIONS}

    s["question"] = [mandate.question]
    store = existing_jobstore(ws)
    runs = [rec for rec in (store.list() if store else []) if rec.meta.get("mandate") in digests]
    by_id = view.by_id
    lin = lineage(ws)
    order = [stage.name for stage in spec.stages]

    def submission(rec):
        return by_id.get(rec.meta.get("event_id", ""))

    def stage_of(rec) -> str:  # the first, in the method's order, its submission ran
        ran = lin.stages_of(ev) if (ev := submission(rec)) is not None else set()
        return next((name for name in order if name in ran), min(ran, default=""))

    staged = [(stage_of(rec), rec) for rec in runs]
    by_event = {rec.meta.get("event_id", ""): rec for rec in runs}
    # each stage's latest run as the ledger chains it: a fresh start and its continuations,
    # a segment stopped at its walltime included
    segments = {stage.name: [by_event[sub.event_id] for sub, _, _ in
                             stage_segments(ws, stage.name) if sub.event_id in by_event]
                for stage in spec.stages}
    run_readings = [run_values_of(ws, rec.label or rec.job_id, rec,
                                  rec.meta.get("event_id", ""))
                    for _, rec in staged if rec.state is JobState.COMPLETED]
    values = [v for reading in run_readings for v in reading.value]
    reader_findings = [f for reading in run_readings for f in reading.findings("run log")]

    table, found, delivered = deliverable_rows(spec, events, digests, since)
    s["results"] = table if spec.observables else ["(the protocol names no deliverables)"]
    s["figures"], figures = figure_rows(view.calls)
    fitted, fit_record = force_matching_rows(ws, spec, events, since)
    s["results"] += fitted
    screened, pose_record, kind = workflow_rows(ws, spec, events, digests, since)
    s["results"] += screened
    values += found
    # what a script or a call naming no deliverable measured, its numbers not stated above:
    # one of a deliverable's own definition is that deliverable's, the latest or an earlier
    stated = {row["event"] for row in delivered.values() if row["quantities"]}
    extra = [ev for ev in recorded_measurements(events, digests, since)
             if ev.event_id not in stated and not measured_of(ev).get("deliverable")
             and not any(d.property and measures(measured_of(ev), n, d)
                         for n, d in spec.observables.items())]
    table, found = measurement_rows(extra)
    if found:
        s["results"] += ["", "### Additional measurements", "", *table]
        values += found
    pinned = pinned_spec(ws)
    s["stages"], stages = stage_rows(spec, staged, segments, length_origins(
        pinned[1], [stage.name for stage in spec.stages]) if pinned else {})
    s["methods"] = ["```", *method_lines(mandate, spec), "```", *criteria_lines(spec.criteria)]
    s["decisions"], decided = decision_rows(events)
    review = mandates.proposal_review(ws, mandate)
    if review is not None and review["accepted"] is not None:
        accepted = review["accepted"]
        s["decisions"] += [f"- what the proposal's critic asked, accepted by the researcher "
                           f"{accepted['approver']} (event {accepted['event']}): "
                           f"{accepted['reason']}",
                           *(f"  - {finding}" for finding in review["findings"])]
        s["decisions"] += [f"- a later review of the proposal, not accepted: "
                           f"{later['decision']} (event {later['event']})"
                           + "".join(f"\n  - {finding}" for finding in later["findings"])
                           for later in review["later"]]

    deviations, raw = departures(mandate, spec, events, staged, signed, since, held,
                                 ran={name for ev in events if ev.event_id in lin.completed
                                      for name in lin.stages_of(ev)})
    moved = mandates.approval_deviations(ws)
    priced = (compiled(ctx, spec, mandate.locks).estimate_core_h if moved["stage_lengths"]
              else 0.0)
    deviations += approval_changes(moved, priced > mandate.ceiling_core_h)
    deviations += other_envelopes(events, ctx.config.session)
    s["deviations"] = ([deviation_line(d) for d in deviations]
                       or ["none: every stage ran as approved"])
    values += [ReportValue(step=f"stage:{d['stage']}", label="never ran", value=True,
                           event="", file="") for d in deviations if d["kind"] == "never_ran"]
    booked = round(sum(float(rec.meta.get("core_h_estimate") or 0.0) for rec in runs), 3)
    spent = spent_under_mandates(ws, digests, None, ctx.config.compute)
    s["record"] = [
        f"- revision {mandate.revision}, digest {mandate.digest[:12]}, "
        + (f"approved by {held.approver} (event {held.event_id})" if held else "NOT approved"),
        f"- core-hours: {_fmt(booked)} booked; {_fmt(spent.used)} used, "
        f"{_fmt(spent.in_flight)} in flight, of the ceiling's "
        f"{_fmt(mandate.ceiling_core_h)}",
        *(f"- {stage} wrote: " + ", ".join(f"{role} `{path}`" for role, path in files.items())
          for stage, files in key_outputs(events, staged).items()),
        f"- every call, its command, inputs and outputs by hash: "
        f"`{ws.root}/myrmidon.ledger.jsonl`",
        f"- this report's data: `{data_file}`",
        *(f"- {f.message}" for f in reader_findings)]
    record = {"question": mandate.question, "mandate_digest": mandate.digest,
              "reader_findings": [f.model_dump(mode="json") for f in reader_findings],
              "revision": mandate.revision,
              "approval_event": held.event_id if held is not None else "",
              "core_h_booked": booked, "core_h_used": spent.used,
              "core_h_in_flight": spent.in_flight,
              "core_h_ceiling": mandate.ceiling_core_h,
              "synthetic": any(rec.backend == SIMULATED for rec in runs),
              "deliverables": delivered, "figures": figures,
              "additional_measurements": [{"event": ev.event_id, **m} for ev in extra
                                          for m in measurement_records(measured_of(ev))],
              "stages": stages, "decisions": decided,
              "refused_or_failed_calls": raw, "deviations": deviations,
              **({"force_matching": fit_record} if fit_record else {}),
              **({kind: pose_record} if pose_record else {}),
              **({"criteria": spec.criteria.model_dump(mode="json")} if spec.criteria else {})}
    if spec.comparisons:
        record["claim_evidence"] = comparison_evidence(ws, spec, view, *_counted(ws))
    study_watch_evidence(ws, view.events, s, record)
    return s, values, record


def ledger_report(ctx, data_file: str = "report.json"
                  ) -> tuple[dict[str, list[str]], list, dict]:
    """(section -> the harness's lines, the parsed values, the record ``data_file`` states)
    for a study no mandate bounds — a structure curated, a trajectory analysed, a crash
    diagnosed, studies compared: its question, what each measuring call stated and each
    figure made, its decisions, and the calls it made, all read from the ledger."""
    ws = ctx.workspace
    view = LedgerView.read(ws)
    s: dict[str, list[str]] = {key: [] for key in SECTIONS}
    question = ws.meta.get("description", "")
    s["question"] = [question or "(the study states no question)"]
    s["results"], values = measurement_rows(view.calls)
    s["figures"], figures = figure_rows(view.calls)
    spec = read_protocol(ws) or SimulationSpec()
    fitted, fit_record = force_matching_rows(ws, spec, view.events)
    s["results"] += fitted
    s["decisions"], decided = decision_rows(view.events)
    steps = [e for e in view.calls if e.ok and not bookkeeping(e.tool)]
    s["record"] = [*trace_lines(steps),
                   f"- every call, its command, inputs and outputs by hash: "
                   f"`{ws.root}/myrmidon.ledger.jsonl`",
                   f"- this report's data: `{data_file}`"]
    record = {"question": question, "mandate_digest": "", "decisions": decided,
              "figures": figures, "steps": [e.event_id for e in steps],
              "synthetic": any(e.synthetic for e in steps),
              **({"force_matching": fit_record} if fit_record else {})}
    if spec.comparisons:
        record["claim_evidence"] = comparison_evidence(ws, spec, view, *_counted(ws))
    study_watch_evidence(ws, view.events, s, record)
    return s, values, record


def study_watch_evidence(ws, events, sections: dict, record: dict) -> None:
    """Include the persisted watch history and its independently recorded live evidence."""
    records = jobs.watch_records(ws)
    if records:
        sections["deviations"] += ["", "### Running-job watch", "", *watch_lines(records)]
        record["watch_events"] = records
    provisional_evidence(events, sections, record)


def watch_lines(records: list[dict]) -> list[str]:
    """Render the common watch record and its recorded outcomes."""
    lines = []
    for row in records:
        lines.append(f"- `{row['event_id']}` ({row['job_id']}, {row['stage']}) — {row['summary']}")
        lines.append(f"  Watch {row['state']}. Last recorded job state {row['job_state']}.")
        if decision := row["decision"]:
            lines.append(f"  Lead decision to {decision['action']}. {decision['reason']}")
            if evidence := decision.get("observations"):
                refs = ", ".join(f"`{ref}`" for ref in evidence)
                lines.append(f"  Decision evidence {refs}.")
        if cancellation := row["cancellation"]:
            detail = f"  Cancellation {cancellation['status']}. {cancellation['message']}"
            if hint := cancellation.get("hint"):
                detail += f" {hint}"
            lines.append(detail)
        charge = row["charge"]
        amount = charge["core_h"]
        lines.append(f"  Charge {charge['status']}"
                     + (f" at {amount:g} core-h." if amount is not None else "."))
        if collection := row["incident"].get("collection"):
            lines.append(f"  Terminal collection `{collection}`.")
    return lines


def provisional_evidence(events, sections: dict, record: dict) -> None:
    """Cite immutable live observations from the ledger alongside the report's results."""
    indexed = {event.event_id: n for n, event in enumerate(events)}
    chains = {}
    evidence = []
    lines = []
    for event in events:
        live = event.result
        if not isinstance(live, LiveEvidence):
            continue
        row = {"event": event.event_id, **live.model_dump(mode="json", exclude_none=True)}
        if live.stage not in chains:
            chains[live.stage] = collection_chains(events, live.stage)
        chain = next((c for c in chains[live.stage] if live.segment in c), {})
        collected = chain[live.segment][1] if chain else None
        collection = (collected.event_id if collected else
                      live.collection.get("event") or collection_event_id(live.attempt_id))
        if collection in indexed:
            row["terminal_collection_event"] = collection
        evidence.append(row)
        subject = live.property or "stage inspection"
        status = "available" if live.available else live.reason or "unavailable"
        unit = live.evidence.get("unit")
        if unit and live.available:
            status += f", {unit}"
        lines.append(f"- {live.stage}, {live.attempt_id}, {subject} ({status}). "
                     f"Observation `{live.observation_id}` at {live.observed_at}.")
        if live.property:
            final = None
            if live.available and collected and collected.ok:
                segments = list(chain)
                at = segments.index(live.segment)
                later = segments[at + 1:]
                end = indexed[chain[later[0]][1].event_id] if later else len(events)
                # Appended segments can share a path and leave only one combined input.
                prior = {a.path for segment in segments[:at] for a in chain[segment][1].outputs}
                final = _final_watch_measurement(
                    events[indexed[collection] + 1:end], live, event.params,
                    outputs=[a for a in collected.outputs if a.path not in prior],
                    run_id=f"{live.stage}@{segments[0]}")
            row["final_measurement"] = final
            lines.append(f"  Final measurement `{final['event']}`." if final else
                         "  No matching final measurement recorded for this attempt.")
    if evidence:
        sections["results"] += ["", "### Provisional observations", "", *lines]
        record["provisional_observations"] = evidence


def _final_watch_measurement(events, live: LiveEvidence, params: dict, *,
                             outputs: list, run_id: str) -> dict | None:
    """Pair only a verified series over the same segment, selectors and sampled window."""
    coverage = live.evidence.get("coverage") or {}
    span = (coverage.get("first_time_ps"), coverage.get("last_time_ps"),
            coverage.get("sample_count"))
    if None in span or not span[2] or coverage.get("requested") != (params.get("window") or {}):
        return None
    definition = {"property": live.property, "over": live.stage}
    if coverage["requested"]:
        definition["window"] = coverage["requested"]
    ordinals = {}
    if live.property == "pair_distance":
        definition["pairs"] = params.get("pairs")
        ordinals = {name: [atom.get("ordinal") for atom in atoms]
                    for name, atoms in live.evidence.get("pairs", {}).items()}
        if not ordinals:
            return None
    for event in reversed(events):
        result = event.result
        if not event.ok or event.kind != "call" or not isinstance(result, Measurement):
            continue
        context = result.context
        if (not context or context.provenance != "tool_verified" or context.run_id != run_id
                or (context.coverage and context.coverage.segments != 1)
                or event.params.get("run") not in (None, "", run_id, run_id.rpartition("@")[2])
                or any(ref.startswith(JOINS) and ref != JOINS + live.segment
                       for ref in event.knowledge_refs)):
            continue
        # A run ID spans continuations. The measured inputs name each segment actually read.
        sources = [a for a in result.inputs if a.role not in {"analysis_topology", "run_input"}]
        if len(sources) != 1 or sources[0] not in outputs or sources[0] not in event.inputs:
            continue
        observable = result.observable.model_dump(mode="json", exclude_defaults=True,
                                                  exclude={"statistics"})
        if observable != definition or not result.quantities:
            continue
        if ordinals and (sources[0].role != "trajectory" or event.params.get("pairs") != ordinals
                         or {q.name for q in result.quantities} != ordinals.keys()):
            continue
        if all(q.unit == live.evidence.get("unit") and q.progress
               and (q.progress.start_ps, q.progress.end_ps, q.progress.points) == span
               for q in result.quantities):
            return {"event": event.event_id, **result.measured()}
    return None


def figure_rows(calls) -> tuple[list[str], list[dict]]:
    """(the Figures lines, each figure as report.json states it): every figure a successful
    call saved, as an image link to its path in the study, which the report lies in, with
    the event that saved it, its SHA-256 and the evidence that call kept for it (its
    ``.myrmidon.json`` sidecar) where it kept one. A path saved again is the latest call's."""
    found: dict[str, dict] = {}
    for ev in calls:
        if not ev.ok:
            continue
        kept = {a.path for a in ev.outputs if a.role == "figure_evidence"}
        for a in ev.outputs:
            if a.role == "figure":
                side = a.path + ".myrmidon.json"
                found.pop(a.path, None)
                found[a.path] = {"path": a.path, "event": ev.event_id, "sha256": a.sha256,
                                 "evidence": side if side in kept else ""}
    return ([f"- ![{f['path'].rpartition('/')[2]}](<{f['path']}>)"
             + (f" — evidence `{f['evidence']}`" if f["evidence"] else "")
             for f in found.values()], list(found.values()))


def decision_rows(events) -> tuple[list[str], list[dict]]:
    """(the study's decisions as the report states them, each as report.json does): every
    decision the ledger records and each molecular form a call prepared, in order, with who
    made it, in the researcher's own words where theirs, and the basis it rests on; one a
    later decision of the same category and subject replaced stays, marked ``superseded``."""
    from myrmidon.core.evidence import study_decisions
    from myrmidon.core.mandate import superseded

    lines, rows = [], []
    found = list(study_decisions(events))
    for (event, d), old in zip(found, superseded([d for _, d in found]), strict=True):
        who = f'researcher: "{d.said}"' if d.by == "researcher" else d.by
        cites = ", ".join(f"{r.kind} {r.ref}" for r in d.basis.references)
        lines.append(f"- {d.category}, {d.subject}: {d.choice} ({who})"
                     + (f" — {d.basis.says}" if d.basis.says else " — no basis stated")
                     + (f" [{cites}]" if cites else "")
                     + (" — superseded by a later decision" if old else ""))
        rows.append({"event": event, **d.model_dump(mode="json", exclude={"result_type"}),
                     **({"superseded": True} if old else {})})
    return lines, rows


def quantity_rows(name: str, over: str, stated: dict, event: str, step: str
                  ) -> tuple[list[str], list]:
    """The table rows and report values of each quantity a measurement ``stated`` (as ledger
    event ``event`` records it), under ``name`` (the quantity's own beside it where there are
    several)."""
    from myrmidon.core.observation import ReportValue

    quantities = stated.get("quantities", [])
    lines, values = [], []
    for q in quantities:
        label = name if len(quantities) == 1 else f"{name}: {q['name']}"
        units = q.get("units") or {}
        said = ", ".join(f"{k} {_fmt(v)}" + (f" {units[k]}" if k in units else "")
                         for k, v in q["statistics"].items())
        lines.append(f"| {label} | {over} | {said} | {q['unit']} |")
        values += [ReportValue(step=step, label=k, value=v, unit=units.get(k, q["unit"]),
                               quantity=q["name"], event=event,
                               file=stated.get("file", ""))
                   for k, v in q["statistics"].items()]
    return lines, values


def _relative(errors) -> str:
    return f"{errors.relative_force_rmse:.3f}" if errors is not None else "—"


def _num(value) -> str:
    return "—" if value is None else _fmt(value)


def force_matching_rows(ws, spec, events, since=None) -> tuple[list[str], dict]:
    """(the Results lines, the record) of a study's force matching, read from the typed
    results its ledger holds: each reference dataset with its split, what its checks said
    and the parent force field's errors on it; each candidate revision with the revision it
    was fitted from, its force closure, its training and held-out errors and whether it was
    kept; and each classical arm's comparison with the reference ensemble. Each of the
    three is a table only where the study has a row of it, and a study with none has no
    force-matching lines at all. Under a calibration design the selection evidence, the
    sealed final force evaluation and the paired ensemble validation follow, each its own
    section and record, then the criteria table and the decision recorded on the candidate
    (``calibration_evidence``)."""
    from myrmidon.analysis.comparison import PARENT, comparisons
    from myrmidon.core.fitting import DatasetSummary, FitSummary
    from myrmidon.core.lineage import fit_chain
    from myrmidon.core.observable import Measurement

    datasets = [ev for ev in events if ev.ok and isinstance(ev.result, DatasetSummary)]
    fits = [ev for ev in events if isinstance(ev.result, FitSummary)]
    measured = [(ev.result, stage) for ev in events
                if ev.ok and isinstance(ev.result, Measurement)
                and (since is None or ev.timestamp >= since)
                and (stage := spec.stage(ev.result.observable.over)) is not None]
    compared = comparisons(measured)
    for row in compared:  # a fitted arm by the revision that wrote its topology
        chain = fit_chain(ws, row["arm"]) if row["arm"] != PARENT else []
        row["revision"] = chain[0].fit if chain and isinstance(chain[0], FitSummary) else ""
    if not (datasets or fits or compared):
        return [], {}
    # with no dataset and no revision, the one table is of ensembles, not of a fit
    lines = ["", "### Force matching" if datasets or fits
             else "### Reference and classical ensembles compared"]
    if datasets:
        lines += ["", "| Dataset | Training / held-out frames | Parent force error, training "
                  "/ held out (relative) | Potential / field error | Findings |",
                  "|---|---|---|---|---|"]
    for ev in datasets:
        d = ev.result
        lines.append(f"| {d.name} | {len(d.training_frames)} / {len(d.held_out_frames)} | "
                     f"{_relative(d.training)} / {_relative(d.held_out)} | "
                     f"{_num(d.esp_relative_error)} / {_num(d.field_relative_error)} | "
                     f"{', '.join(f.id for f in ev.findings) or 'none'} |")
    if fits:
        lines += ["", "| Revision | Stage | From | Force closure | Training / held out "
                  "(relative) | Potential error | Kept |", "|---|---|---|---|---|---|---|"]
    for ev in fits:
        f = ev.result
        closure = f"{f.force_closure_error:.2%}" if f.force_closure_error is not None else "—"
        lines.append(f"| {f.fit} | {f.stage} | {f.parent_fit or 'parent'} | {closure} | "
                     f"{_relative(f.training)} / {_relative(f.held_out)} | "
                     f"{_num(f.esp_relative_error)} | "
                     f"{'yes' if ev.ok else ev.error.code if ev.error else 'no'} |")
    if compared:
        lines += ["", "| Observable | Quantity | Arm | Reference mean ± sd | Classical mean ± sd "
                  "| Mean deviation | Fluctuation ratio | Retention difference |",
                  "|---|---|---|---|---|---|---|---|"]
        for row in compared:
            ref, arm = row["reference"], row["classical"]
            label = (f"fitted ({row['revision']})" if row["revision"] else row["arm"])
            lines.append(
                f"| {row['observable']} | {row['quantity']} | {label} | "
                f"{_num(ref['mean'])} ± {_num(ref['sd'])} ({ref['replicas']}) | "
                f"{_num(arm['mean'])} ± {_num(arm['sd'])} ({arm['replicas']}) | "
                f"{_num(row['mean_deviation'])} | {_num(row['fluctuation_ratio'])} | "
                f"{_num(row['retention_difference'])} |")
    record = {"datasets": [{**ev.result.shown()["dataset"], "event": ev.event_id,
                            "findings": [f.id for f in ev.findings]} for ev in datasets],
              "revisions": [{**ev.result.shown()["fit"], "event": ev.event_id, "kept": ev.ok,
                             "error": ev.error.code if ev.error else ""} for ev in fits],
              "ensemble_comparison": compared}
    scored = calibration_evidence(ws, spec, events, since)
    if scored is not None:
        lines += calibration_lines(scored)
        record |= scored
    return lines, record


#: the figures a guided calibration's report rests on: the parameters the candidate moved
#: from the parent's, the parent's and the candidate's force errors on the sealed final
#: groups, and a non-regression observable over the reference, parent and fitted runs
CALIBRATION_FIGURE_ROLES = ("parameter_shifts", "final_force_residuals", "ensemble_retention")


def workflow_rows(ws, spec, events, digests=frozenset(), since=None
                  ) -> tuple[list[str], dict, str]:
    """(the Results lines, the record, the kind) of the workflow the pinned spec's kind
    names, as its own evidence check reads the ledger (``report_rows`` of the record
    ``core/study_spec.py::workflow`` loads); nothing where the kind names none."""
    from myrmidon.core.study_spec import workflow

    pinned = pinned_spec(ws)
    kind = getattr(pinned[1].design, "kind", "") if pinned else ""
    held = workflow(kind) if kind else None
    if held is None or held.report_rows is None:
        return [], {}, ""
    lines, record = held.report_rows(ws, pinned[1], spec, events, digests, since)
    return lines, record, kind if record else ""


def design_source(spec: SimulationSpec) -> str:
    """The name the protocol's design goes by beside a calibration's, in a figure's roles
    and a requirement's details: the field a protocol with no schema states that workflow's
    design under (``LEGACY_DESIGNS``), else its workflow's kind; "" without a design."""
    from myrmidon.core.simulation import LEGACY_DESIGNS
    from myrmidon.core.study_spec import workflow

    held = spec.workflow
    if held is None:
        return ""
    return next((name for name, (kind, _) in LEGACY_DESIGNS.items()
                 if workflow(kind) is workflow(held.kind)), held.kind)


def workflow_figure_roles(ws, spec) -> list[str]:
    """The figure roles the workflow of the protocol's design owes (``figure_roles``), read
    of the pinned spec where that workflow's kind is the one it states; none where the
    protocol states no design or its workflow names no roles."""
    from myrmidon.core.study_spec import workflow

    held = workflow(spec.workflow.kind) if spec.workflow is not None else None
    if held is None or held.figure_roles is None:
        return []
    pinned = pinned_spec(ws)
    stated = pinned is not None and workflow(getattr(pinned[1].design, "kind", "")) is held
    return held.figure_roles(pinned[1] if stated else None)


#: the decision a calibration's recommendation is recorded as (``decision_record``): its
#: category and subject
RECOMMENDATION_DECISION = ("method", "calibrated force field")


def _criterion(criterion: str, subject: str, value, bound, source: str, formula: str,
               inputs: dict, *, unit: str = "", kind: str = "", uncertainty=None,
               uncertainty_of: str = "not estimated", missing: str = "") -> dict:
    """One row of a calibration's criteria table: a measured ``value`` with its
    ``uncertainty`` (and what that is of), the ``bound`` it is read beside, whether the
    bound is a least or a greatest value (``bound_kind``), where the bound comes from
    (``bound_source``), ``value_minus_bound``, the formula and its inputs, and why a value
    is ``missing``. A row states no conclusion."""
    return {"criterion": criterion, "subject": subject, "value": value, "unit": unit,
            "uncertainty": uncertainty, "uncertainty_of": uncertainty_of, "bound": bound,
            "bound_kind": kind if bound is not None else "", "bound_source": source,
            "value_minus_bound": value - bound if None not in (value, bound) else None,
            "formula": formula, "inputs": inputs, "missing": missing}


def _method_bound(name: str) -> tuple[float | None, str]:
    """(a bound of the force matcher's method, where it comes from): the method value
    ``name`` and the source the method cites for it; no bound where the method cites none
    for the value, which is then no limit of the method."""
    from myrmidon.engines.registry import force_matcher
    from myrmidon.knowledge.methods import MethodStore

    engine = force_matcher()
    method = MethodStore.builtin().get(engine.method) if engine is not None else None
    held = method.parameters.get(name) if method is not None else None
    if held is None or held.source is None:
        return None, "not declared"
    cited = method.sources[held.source]
    return float(held.value), f"method limit: {method.id} {name} ({cited.locator})"


def calibration_evidence(ws, spec, events, since=None) -> dict | None:
    """The evidence of a guided calibration (``spec.force_matching``), its measurements
    beside the bounds they are read against, and the decision recorded on it; None without
    a design. Nothing here concludes: the recommendation is the decision the lead records.

    - ``selection_evidence``: the parent's and each candidate revision's error on the
      selection groups, by the design's endpoint (its metric over its atoms), and each one's
      reduction of the parent's.
    - ``final_force_evaluation``: the latest frozen candidate scored on its dataset's sealed
      final groups: the endpoint for the parent and the candidate over all final frames, the
      reduction, each final group's, the largest rise of a group's error, the revisions the
      candidate was fitted through, the stages left unassessed and the bundle files that are
      not the bytes frozen (``bundle_changed``); empty where none is scored.
    - ``ensemble_validation``: each non-regression bound's observable over paired classical
      runs of the parent and the frozen candidate's bundled topology
      (``analysis/comparison.py::paired_changes``), one row per quantity.
    - ``criteria``: one row per criterion (``_criterion``): the endpoint's reduction on the
      selection groups (the selected revision), where the design declares its
      ``required_improvement``, and on the sealed final groups beside the same number;
      each bonded revision's force closure beside the
      method's limit; each Lennard-Jones revision's condition number, which has no declared
      bound; each non-regression quantity's mean paired change, taken in its bound's
      direction, with its standard error across starts, beside the design's ``max_change``;
      and, for a shell the reference holds fixed, the share of its coordinators the fitted
      arm keeps minus the parent's, at the start where that is lowest, which has no declared
      bound. A row whose value cannot be given says why (``missing``).
    - ``decision``: the latest decision of ``RECOMMENDATION_DECISION`` recorded after the
      evaluation that scored this candidate, as ``decision_rows`` states it; None where
      none is, as for one recorded before it or for an earlier candidate."""
    design = spec.force_matching
    if design is None:
        return None
    from myrmidon.analysis.comparison import FITTED, PARENT, paired_changes
    from myrmidon.core.artifacts import sha256_file
    from myrmidon.core.fitting import DatasetSummary, FitSummary, FrozenEvaluationSummary
    from myrmidon.core.observable import Measurement

    endpoint = design.endpoint
    scope = f"{endpoint.metric} over {endpoint.atoms}"
    declared = "design: endpoint.required_improvement, declared on the selection groups"
    carried = f"{declared}; shown beside the final groups' reduction"
    reduced = "(parent - candidate) / parent"

    def value(errors) -> float | None:
        if errors is not None and endpoint.atoms == "target_heavy":
            errors = next((g for g in errors.groups if g.group == "target_heavy"), None)
        return getattr(errors, endpoint.metric) if errors is not None else None

    def reduction(parent, candidate) -> float | None:
        return (parent - candidate) / parent if parent and candidate is not None else None

    ok = [ev for ev in events if ev.ok]
    evaluated = next((ev for ev in reversed(ok) if isinstance(ev.result, FrozenEvaluationSummary)
                      and ev.result.final), None)
    frozen = evaluated.result if evaluated is not None else None
    datasets = {ev.result.name: ev.result for ev in ok if isinstance(ev.result, DatasetSummary)}
    data = (datasets.get(frozen.dataset) if frozen is not None
            else next(reversed(datasets.values()), None))
    parent = value(data.held_out) if data is not None else None
    fits = {f.fit: f for ev in events if isinstance(f := ev.result, FitSummary)
            and data is not None and f.dataset == data.name}
    selection = {
        "dataset": data.name if data is not None else "", "parent": parent,
        "selected_fit": frozen.selected_fit if frozen is not None else "",
        "candidates": [{"fit": f.fit, "stage": f.stage, "kept": ev.ok,
                        "selection": value(f.held_out),
                        "reduction": reduction(parent, value(f.held_out))}
                       for ev in events if isinstance(f := ev.result, FitSummary)
                       and f.fit in fits]}
    final: dict = {}
    ensemble: list[dict] = []
    criteria: list[dict] = []
    if frozen is None:
        criteria.append(_criterion(
            "endpoint_reduction", f"sealed final groups, {scope}", None,
            endpoint.required_improvement, carried, reduced, {}, unit="fraction",
            kind="at least", missing="no frozen candidate is scored on sealed final groups"))
    else:
        overall = next(c for c in frozen.final if c.group == "all")
        found = reduction(value(overall.parent), value(overall.candidate))
        changed = [path for path, sha in frozen.bundle_files.items()
                   if not (held := ws.root / frozen.bundle / path).is_file()
                   or sha256_file(held) != sha]
        # a record written with a label per revision names its revisions by those labels
        chain = frozen.revisions or list(frozen.verification)
        final = {"evaluation": evaluated.event_id, "selected_fit": frozen.selected_fit,
                 "endpoint": endpoint.model_dump(mode="json"),
                 "unit": frozen.unit if endpoint.metric == "force_rmse" else "",
                 "final_frames": frozen.final_frames, "parent": value(overall.parent),
                 "candidate": value(overall.candidate), "reduction": found,
                 "groups": [{"group": c.group, "parent": value(c.parent),
                             "candidate": value(c.candidate)} for c in frozen.final],
                 "worst_group": frozen.worst_group, "worst_regression": frozen.worst_regression,
                 "revisions": chain, "unassessed": frozen.unassessed,
                 "prior_access": frozen.prior_access, "topology": frozen.topology,
                 "bundle": frozen.bundle, "bundle_manifest_sha256":
                 frozen.bundle_manifest_sha256, "bundle_changed": changed}
        selected = fits.get(frozen.selected_fit)
        on_selection = value(selected.held_out) if selected is not None else None
        criteria += [
            _criterion("endpoint_reduction", f"selection groups, {scope}",
                       reduction(parent, on_selection), endpoint.required_improvement,
                       declared, reduced, {"parent": parent, "candidate": on_selection,
                                           "revision": frozen.selected_fit},
                       unit="fraction", kind="at least",
                       uncertainty_of="not estimated: one value over the selection frames"),
            _criterion("endpoint_reduction", f"sealed final groups, {scope}", found,
                       endpoint.required_improvement, carried, reduced,
                       {"parent": final["parent"], "candidate": final["candidate"],
                        "frames": frozen.final_frames, "evaluation": evaluated.event_id},
                       unit="fraction", kind="at least",
                       uncertainty_of="not estimated: one value over the final frames")]
        closure = _method_bound("max_force_closure_error")
        for fit in (fits[name] for name in chain if name in fits):
            if fit.stage == "bonded":
                criteria.append(_criterion(
                    "force_closure", fit.fit, fit.force_closure_error, *closure,
                    "RMS(dF_engine - dF_model) / RMS(dF_model)", {"revision": fit.fit},
                    unit="fraction", kind="at most",
                    missing="" if fit.force_closure_error is not None
                    else "the fit stated no force closure"))
            if fit.identifiability is not None:
                held = fit.identifiability
                criteria.append(_criterion(
                    "condition_number", fit.fit, held.condition_number, None, "not declared",
                    "largest / smallest singular value of the weighted Jacobian",
                    {"revision": fit.fit, "parameters": held.parameters,
                     "singular_values": held.singular_values}))
        measured = [(ev.result, stage) for ev in ok if isinstance(ev.result, Measurement)
                    and (since is None or ev.timestamp >= since)
                    and (stage := spec.stage(ev.result.observable.over)) is not None]
        fitted = next((s.parameters_from for s in spec.stages if s.parameters_from
                       and ws.relpath(ws.resolve(s.parameters_from)) == frozen.topology),
                      frozen.topology)
        for n, bound in enumerate(design.non_regression):
            source = f"design: non_regression[{n}].max_change"
            mean = "mean over paired starts of (fitted - parent)"
            change = {"loss": f"-({mean})", "gain": mean,
                      "either": f"abs({mean})"}[bound.direction]
            rows = paired_changes(measured, spec.observables[bound.observable].digest(),
                                  fitted, bound)
            ensemble += [{"observable": bound.observable, **row} for row in rows]
            if not rows:
                criteria.append(_criterion(
                    "paired_change", bound.observable, None, bound.max_change, source,
                    change, {}, unit=bound.unit,
                    kind="at most", missing="no paired run of the observable is measured"))
            for row in rows:
                subject = (bound.observable if row["quantity"] in ("", bound.observable)
                           else f"{bound.observable}: {row['quantity']}")
                moved = (row["change_minus_bound"] + bound.max_change
                         if row["change_minus_bound"] is not None else None)
                criteria.append(_criterion(
                    "paired_change", subject, moved, bound.max_change, source,
                    change,
                    {"mean_change": row["mean_change"], "starts": row["n_starts"],
                     "unpaired": row["unpaired"], "between_start_sd": row["between_start_sd"]},
                    unit=bound.unit, kind="at most", uncertainty=row["standard_error"],
                    uncertainty_of=(f"standard error across {row['n_starts']} paired starts"
                                    if row["standard_error"] is not None else
                                    "unavailable below two paired starts"),
                    missing="" if moved is not None else "no start holds both arms"))
                kept = [r["retention"] for r in row["starts"] if "retention" in r]
                if kept:
                    least = min(kept, key=lambda r: r[FITTED] - r[PARENT])
                    criteria.append(_criterion(
                        "fixed_shell_retention", subject, least[FITTED] - least[PARENT],
                        None, "not declared",
                        "fitted minus parent share of the reference's fixed coordinators "
                        "kept, at the start where it is lowest",
                        {"fixed_shell": row["fixed_shell"],
                         "starts": [{"start": r["start"], **r["retention"]}
                                    for r in row["starts"] if "retention" in r]},
                        unit="fraction"))
    # a decision is this candidate's only where it was recorded after the evaluation scored
    since_scored = (events[events.index(evaluated) + 1:] if evaluated is not None else [])
    decided = [row for row in decision_rows(since_scored)[1] if not row.get("superseded")
               and (row["category"], row["subject"]) == RECOMMENDATION_DECISION]
    return {"candidate": {"topology": frozen.topology if frozen is not None else ""},
            "selection_evidence": selection, "final_force_evaluation": final,
            "ensemble_validation": ensemble, "criteria": criteria,
            "decision": decided[-1] if decided else None}


def _pct(value) -> str:
    return "—" if value is None else f"{value:.1%}"


def calibration_lines(scored: dict) -> list[str]:
    """The Results lines of a guided calibration's evidence (``calibration_evidence``):
    the selection evidence, the sealed final force evaluation, the paired ensemble
    validation and the criteria table, each its own section, then the decision recorded on
    the candidate, or that none is."""
    sel, final = scored["selection_evidence"], scored["final_force_evaluation"]
    lines = ["", "### Selection evidence", "",
             f"Parent on the selection groups of {sel['dataset'] or '—'}: {_num(sel['parent'])}",
             "", "| Revision | Stage | Selection error | Reduction | Kept | Selected |",
             "|---|---|---|---|---|---|"]
    lines += [f"| {c['fit']} | {c['stage']} | {_num(c['selection'])} | {_pct(c['reduction'])} "
              f"| {_fmt(c['kept'])} | {_fmt(c['fit'] == sel['selected_fit'])} |"
              for c in sel["candidates"]]
    lines += ["", "### Final force evaluation (sealed final groups)", ""]
    if final:
        e, unit = final["endpoint"], f" {final['unit']}" if final["unit"] else ""
        lines += [
            f"- {final['selected_fit']}: {e['metric']} over {e['atoms']} on "
            f"{final['final_frames']} sealed frames, parent {_num(final['parent'])}{unit}, "
            f"candidate {_num(final['candidate'])}{unit}: reduction {_pct(final['reduction'])}",
            *(f"- group {g['group']}: parent {_num(g['parent'])}, candidate "
              f"{_num(g['candidate'])}" for g in final["groups"] if g["group"] != "all"),
            f"- largest rise of a group's force error (candidate − parent): "
            f"{final['worst_group'] or '—'} {_num(final['worst_regression'])} kJ/mol/nm",
            "- fitted through: " + (", ".join(final["revisions"]) or "none")
            + "; unassessed stages: " + (", ".join(final["unassessed"]) or "none"),
            f"- bundle `{final['bundle']}` (manifest {final['bundle_manifest_sha256'][:12]}): "
            + ("changed since frozen: " + ", ".join(final["bundle_changed"])
               if final["bundle_changed"] else "as frozen")]
    else:
        lines.append("- no frozen candidate is scored on sealed final groups")
    lines += ["", "### Ensemble validation (paired classical runs)", "",
              "| Observable | Quantity | Starts paired | Unpaired | Mean change "
              "(fitted − parent) | Between-start sd | Standard error |",
              "|---|---|---|---|---|---|---|"]
    for row in scored["ensemble_validation"]:
        lines.append(f"| {row['observable']} | {row['quantity'] or '—'} | {row['n_starts']} | "
                     f"{', '.join(row['unpaired']) or 'none'} | {_num(row['mean_change'])} | "
                     f"{_num(row['between_start_sd'])} | {_num(row['standard_error'])} |")
    lines += ["", "### Criteria", "",
              "Each value is computed as its formula states: a paired change is taken in "
              "its bound's direction, so its sign can differ from the fitted − parent mean "
              "of the table above.", "",
              "| Criterion | Of | Formula | Value | Uncertainty | Bound | Source of the bound "
              "| Value − bound |", "|---|---|---|---|---|---|---|---|"]
    for row in scored["criteria"]:
        unit = f" {row['unit']}" if row["unit"] and row["unit"] != "fraction" else ""
        lines.append(
            f"| {row['criterion']} | {row['subject']} | {row['formula']} | "
            + (f"{_num(row['value'])}{unit}" if not row["missing"] else row["missing"])
            + f" | {_num(row['uncertainty']) if row['uncertainty'] is not None else ''}"
            f"{' ' if row['uncertainty'] is not None else ''}({row['uncertainty_of']}) | "
            + (f"{row['bound_kind']} {_num(row['bound'])}{unit}" if row["bound"] is not None
               else "none") + f" | {row['bound_source']} | {_num(row['value_minus_bound'])} |")
    decision = scored["decision"]
    category, subject = RECOMMENDATION_DECISION
    lines += ["", "### Recommendation", "",
              f"- candidate `{scored['candidate']['topology'] or '—'}`: "
              + (f"{decision['choice']} ({decision['by']})"
                 + (f" — {decision['basis']['says']}" if decision["basis"].get("says") else "")
                 if decision else
                 f"pending: no decision of category {category} on \"{subject}\" is recorded")]
    return lines


def measurement_rows(calls) -> tuple[list[str], list]:
    """(the Measurements Table, its values): each quantity a successful measuring call stated,
    as its ledger event states it, in order; nothing is recomputed."""
    lines = ["| Measurement | Stage | Result | Unit |", "|---|---|---|---|"]
    values: list = []
    for ev in calls:
        if not ev.ok:
            continue
        for m in measurement_records(measured_of(ev)):
            name = m.get("property") or ev.tool
            found = quantity_rows(name, m.get("stage") or "—", m, ev.event_id,
                                  f"measurement:{name}")
            lines += found[0]
            values += found[1]
    return (lines if values else ["(nothing was measured)"]), values


def recorded_measurements(events, digests, since) -> list[ProvenanceEvent]:
    """The successful calls whose measurements the study counts, in order: one made under
    a mandate counts under an approved revision (``digests``), one made under none from the
    first approval on (``since``; from the study's start where nothing is approved)."""
    return [ev for ev in events if ev.ok and ev.kind == "call" and measured_of(ev)
            and (ev.mandate in digests if ev.mandate
                 else since is None or ev.timestamp >= since)]


def method_lines(mandate, spec) -> list[str]:
    """What the approval signed and what was simulated, as the approval renders them: the
    pinned system and the researcher's locks in their words, and the protocol's system,
    Hamiltonian and stages."""
    from myrmidon.core import mandate as mandates

    rendered = mandates.render(mandate, spec).split("\n")
    start = next(i for i, line in enumerate(rendered) if line.startswith("GUARDRAILS"))
    end = next(i for i, line in enumerate(rendered) if line.strip().startswith("deliverables:"))
    return [line for line in rendered[start:end] if not line.startswith("GUARDRAILS")]


def criterion_value(value) -> str:
    """A criterion's value as the report and the approval state it."""
    import json

    return "undecided" if value is None else (
        value if isinstance(value, str) else json.dumps(value, separators=(", ", ": ")))


def criteria_lines(criteria: CriteriaSet | None) -> list[str]:
    """The Methods lines of the criteria set the claims are judged against, as approved: its
    name, version and digest, then every criterion's value, whether the study set it, what
    it means and what it governs."""
    if criteria is None:
        return []
    return ["", f"Criteria the claims are judged against: {criteria.title or criteria.name} "
            f"({criteria.name}@{criteria.version}, digest {criteria.digest[:12]})", "", *(
                f"- {name} = {criterion_value(c.value)}"
                + (" (valued for this study)" if c.origin == "researcher" else "")
                + f": {' '.join(c.means.split())}; governs {c.governs.words()}"
                for name, c in criteria.criteria.items())]


def stage_rows(spec, staged, segments: dict[str, list], origins: dict[str, str]
               ) -> tuple[list[str], list[dict]]:
    """(the Stage Table, its rows as report.json states them): each protocol stage's kind,
    its target, marked with where its length came from (``origins``: stated in the study's
    spec or the protocol's default), against how far its latest run got over the jobs of its
    ``segments``, the
    facts its engine states first of such a run, and the core-hours its jobs booked; and,
    where the coupled stages anneal, how many annealing cycles ran: each NVE check of an
    annealing that completed is one, its row numbering it (``cycle``)."""
    from myrmidon.engines.facts import headline_values, run_reached

    lines = ["| Stage | Kind / ensemble | Target → reached | Key check | core-h |",
             "|---|---|---|---|---|"]
    rows: list[dict] = []
    cycles = 0
    for stage in spec.stages:
        jobs = [rec for name, rec in staged if name == stage.name]
        done = [rec for rec in jobs if rec.state is JobState.COMPLETED]
        how = stage.ensemble or ("annealing" if stage.annealing_factor is not None else "")
        kind = " ".join(x for x in (stage.kind, how,
                                    f"({stage.regime})" if stage.regime != "mm" else "") if x)
        unit = "ps" if stage.duration_ps is not None else "steps"
        target = (f"{stage.duration_ps:g} ps" if stage.duration_ps is not None
                  else f"{stage.steps} steps" if stage.steps is not None else "")
        reached, checks = (jobs[-1].state.value.lower() if jobs else "not run"), []
        reader_findings = []
        if done and segments.get(stage.name):
            logs = dict.fromkeys(engine_log(rec) for rec in segments[stage.name])
            logs = [log for log in logs if is_run_log(log)]
            texts = [log.read_text(errors="replace") for log in logs]
            progress_read = run_reached(texts, unit, sources=[str(log) for log in logs])
            reader_findings += progress_read.findings("run log")
            got = progress_read.value
            reached = f"{got:g} {unit}" if got is not None else "completed"
            check_read = (headline_values(texts[-1], stage.kind, how, source=str(logs[-1]),
                                          log=logs[-1]) if texts else Reading([]))
            checks = check_read.value
            reader_findings += [f for f in check_read.findings("run log")
                                if f not in reader_findings]
        core_h = sum(rec.meta.get("core_h_estimate") or 0.0 for rec in jobs)
        said = "; ".join(f"{label} {_fmt(v)}{' ' + unit if unit else ''}"
                         for label, v, unit in checks)
        said = "; ".join([said, *(f.message for f in reader_findings)]).strip("; ")
        shown = f"{target} ({origins[stage.name]})" if target and stage.name in origins \
            else target or "—"
        lines.append(f"| {stage.name} | {kind} | {shown} → {reached} | {said or '—'} "
                     f"| {_fmt(core_h)} |")
        rows.append({"stage": stage.name, "kind": kind, "target": target,
                     "length": origins.get(stage.name), "reached": reached,
                     "checks": [{"label": label, "value": v, "unit": unit}
                                for label, v, unit in checks],
                     "reader_findings": [f.model_dump(mode="json") for f in reader_findings],
                     "jobs": len(jobs), "core_h_booked": core_h,
                     # read from runs nothing ran: every number of them is invented
                     "synthetic": any(rec.backend == SIMULATED for rec in done)})
        if done and spec.checks_annealing(stage) is not None:
            cycles += 1
            rows[-1]["cycle"] = cycles
    if any(stage.annealing_factor is not None for stage in spec.stages):
        lines += ["", f"Annealing cycles run (an annealing and its NVE check): {cycles}"]
    return lines, rows


def _stage_ref(ev) -> str:
    """The protocol stage a call was made for: the one its refs name, else its parameter."""
    from myrmidon.core.lineage import named_stage

    return named_stage(ev) or str(ev.params.get("stage") or "")


def departures(mandate, spec, events, staged, signed, since, held, ran: set[str]
               ) -> tuple[list[dict], int]:
    """(what departed from the approved mandate, each as a record of its kind; how many calls
    were refused or failed under it): the revision on disk not approved (``unapproved``); a
    stage the researcher's decisions lock that never ran (``never_ran``); a job that failed
    or timed out with no later completed run of its stage (``failed_job``); a refused or
    failed call no later successful call of the same tool for the same stage made good
    (``refused``, ``failed_call``); each revision approved after the first (``revision``)."""
    from myrmidon.core.simulation import field_value, locks_on

    out: list[dict] = []
    if held is None:
        out.append({"kind": "unapproved", "revision": mandate.revision})
    for stage in spec.stages:
        locked = [said for field, _, said in locks_on(spec, mandate.locks,
                                                       stage.name)
                  if stage.name not in ran and field_value(stage, field) is not None]
        if locked:
            out.append({"kind": "never_ran", "stage": stage.name,
                        "locked_by": list(dict.fromkeys(locked))})
    for at, (name, rec) in enumerate(staged):
        if rec.state not in (JobState.FAILED, JobState.TIMEOUT):
            continue
        key = name or rec.label
        if not any((later or other.label) == key and other.state is JobState.COMPLETED
                   for later, other in staged[at + 1:]):
            out.append({"kind": "failed_job", "stage": name, "job": rec.label or rec.job_id,
                        "state": rec.state.value, "exit_code": rec.exit_code})
    digests = {a.digest for a in signed}
    flagged = [at for at, ev in enumerate(events)
               if since is not None and ev.timestamp >= since
               and (ev.kind == "gate_refused"
                    or (ev.kind == "call" and not ev.ok and ev.mandate in digests))]
    for at in flagged:
        ev = events[at]
        if any(later.ok and later.kind == "call" and later.tool == ev.tool
               and _stage_ref(later) == _stage_ref(ev) for later in events[at + 1:]):
            continue
        refused = ev.kind == "gate_refused"
        out.append({"kind": "refused" if refused else "failed_call", "tool": ev.tool,
                    "stage": _stage_ref(ev), "event": ev.event_id,
                    # a refusal's stopping finding is its first
                    "finding": ev.knowledge_refs[0] if refused and ev.knowledge_refs else ""})
    out += [{"kind": "revision", "approver": a.approver, "event": a.event_id}
            for a in signed[1:]]
    return out, len(flagged)


def approval_changes(moved: dict, over_ceiling: bool) -> list[dict]:
    """How the protocol moved since the approval the study is held to (``moved``, of
    ``core/mandate.py::approval_deviations``), each as a departure: an approval that kept
    no protocol to compare with (``baseline_not_recorded``: what was approved is not
    rebuilt from the file as it stands); a guided design other than the one approved
    (``design_changed``); and each stage whose planned length differs from the approved
    one (``stage_length``), its ``adjustment`` ``outside_locks`` where the stage breaks a
    researcher's lock, ``ceiling_breach`` where the protocol as it stands is priced above
    the ceiling (``over_ceiling``), else ``permitted``."""
    if moved["baseline"] == "not_recorded":
        return [{"kind": "baseline_not_recorded", "event": moved["approval"]}]
    return [*([{"kind": "design_changed", "event": moved["approval"]}]
              if moved["design_changed"] else []),
            *({"kind": "stage_length", "stage": row["stage"], "approved": row["approved"],
               "current": row["current"], "event": moved["approval"],
               "adjustment": "outside_locks" if not row["within_locks"] else
               "ceiling_breach" if over_ceiling else "permitted"}
              for row in moved["stage_lengths"])]


def other_envelopes(events, envelope) -> list[dict]:
    """Calls that ran in the session under another envelope than this machine's config
    states (``envelope``, its ``ref``): a limit raised for one call is said, never
    invisible."""
    mine = envelope.ref()
    prefix = mine.split(":", 1)[0] + ":"
    return [{"kind": "envelope", "tool": ev.tool, "envelope": ref[len(prefix):],
             "machine": mine[len(prefix):]}
            for ev in events if ev.kind == "call"
            for ref in ev.knowledge_refs if ref.startswith(prefix) and ref != mine]


def deviation_line(d: dict) -> str:
    """A departure as the report states it: in words, with no event id."""
    stage = f" for stage {d['stage']}" if d.get("stage") else ""

    def length(planned: dict | None) -> str:
        planned = planned or {}
        return (f"{planned['duration_ps']:g} ps" if planned.get("duration_ps") is not None
                else f"{planned['steps']} steps" if planned.get("steps") is not None
                else "no stage of that name")

    return "- " + {
        "unapproved": lambda: f"mandate revision {d['revision']} on disk is not approved: "
                              "nothing has run under it",
        "never_ran": lambda: f"stage {d['stage']}, which the researcher's decisions lock ("
                             + "; ".join(f'"{w}"' for w in d["locked_by"]) + "), never ran",
        "failed_job": lambda: (f"stage {d['stage']}" if d["stage"] else d["job"])
                              + f": its job {d['state'].lower()} (exit code {d['exit_code']}) "
                              "and no later run of it completed",
        "refused": lambda: f"{d['tool']}{stage} refused"
                           + (f": {d['finding']}" if d["finding"] else "")
                           + ", and was not made good",
        "failed_call": lambda: f"{d['tool']}{stage} failed, and was not made good",
        "revision": lambda: f"revision approved by {d['approver']}",
        "baseline_not_recorded": lambda: "the approval the study is held to kept no record "
                                         "of the protocol approved: what moved since, the "
                                         "design and the stage lengths, cannot be listed",
        "design_changed": lambda: "the guided design is not the one approved",
        "stage_length": lambda: f"stage {d['stage']}: {length(d['approved'])} approved, "
                                f"{length(d['current'])} as the protocol stands — "
                                + {"permitted": "an adjustment the locks and the ceiling "
                                                "allow",
                                   "outside_locks": "outside a lock of the researcher's",
                                   "ceiling_breach": "the protocol as it stands is priced "
                                                     "above the ceiling"}[d["adjustment"]],
        "envelope": lambda: f"{d['tool']} ran in the session under {d['envelope']} "
                            f"(cores x minutes), where this machine's config states "
                            f"{d['machine']}",
    }[d["kind"]]()


def key_outputs(events, staged) -> dict[str, dict[str, str]]:
    """Stage -> one file of each role its latest completed run's collection recorded."""
    out: dict[str, dict[str, str]] = {}
    for name, rec in staged:
        if rec.state is JobState.COMPLETED:
            files: dict[str, str] = {}
            for art in collection_outputs(events, rec.job_id):
                files.setdefault(art.role, art.path)
            out[name or rec.label or rec.job_id] = files
    return out


def parameter_source(spec, d) -> str:
    """The parameter set the stage a deliverable is measured over runs on, as the protocol
    names it; "" for the system's."""
    stage = spec.stage(d.over)
    return stage.parameters_from if stage is not None else ""


def sampled_window(stated: dict) -> dict | None:
    """The time a measurement covers, as its record states it (``stated``): its first and
    last sampled time and the duration between them, in ps; None where it states none."""
    cover = (stated.get("context") or {}).get("coverage") or {}
    start, end = cover.get("observed_start_ps"), cover.get("observed_end_ps")
    if start is None or end is None:
        return None
    return {"start_ps": start, "end_ps": end, "sampled_ps": round(end - start, 9)}


def deliverable_record(d, ev, parameters_from: str = "") -> dict:
    """A deliverable as report.json states it: its property, its stage and the parameter set
    that stage runs on, what measured it — the quantities, the digest of the Observable they
    are of, the frames they are over and the time those frames sample (``window``) — and
    the atoms each side named resolved to: the selection file's SHA-256 under ``of``, the
    manifest they were resolved in."""
    stated = measured_of(ev) if ev is not None else {}
    selections = stated.get("selections", {})
    return {"property": d.property, "stage": d.over, "parameters_from": parameters_from,
            "measured": ev is not None,
            "synthetic": ev is not None and ev.synthetic,
            "event": ev.event_id if ev is not None else "",
            "file": stated.get("file", "") if ev is not None else "",
            "quantities": stated.get("quantities", []) if ev is not None else [],
            # the definition measured and the frames it is over, where the event states them
            **({k: stated[k] for k in ("observable_digest", "frames")
                if k in stated} if ev is not None else {}),
            **({"window": window} if (window := sampled_window(stated)) else {}),
            **({"of": {name: s["sha256"] for name, s in selections.items()},
                "manifest": next(iter(selections.values()))["manifest"]} if selections else {})}


def deliverable_rows(spec, events, digests, since) -> tuple[list[str], list, dict]:
    """(the Deliverables Table, its values, each deliverable as report.json states it): each
    deliverable's quantities with the statistics the measurement that read them stated, from
    its ledger event, and beside its stage the duration that measurement sampled; NOT
    measured where no event under an approved revision did. A deliverable stated as a call
    of its own states no single number: its row says the call was made. Nothing is
    recomputed here."""
    from myrmidon.core.observation import ReportValue

    lines = ["| Deliverable | Stage | Result | Unit |", "|---|---|---|---|"]
    values: list[ReportValue] = []
    record: dict = {}
    for name, d in spec.observables.items():
        ev = deliverable_measurement(name, d, events, digests, since)
        source = parameter_source(spec, d)
        record[name] = deliverable_record(d, ev, source)
        window = record[name].get("window")
        over = ((d.over or "—") + (f", parameters from {source}" if source else "")
                + (f", {window['sampled_ps']:g} ps sampled" if window else ""))
        rows = (quantity_rows(name, over, measured_of(ev), ev.event_id,
                              f"deliverable:{name}") if ev is not None else ([], []))
        if not rows[0]:
            lines.append(f"| {name} | {over} | "
                         f"{'NOT measured' if ev is None else 'made by its own call'} | |")
        lines += rows[0]
        values += rows[1]
    return lines, values, record


def narrative_sections(narrative: dict[str, str]) -> tuple[dict[str, str], dict[str, str]]:
    """(the prose of each fixed section, the model's own sections by title): a key read as
    a section's name or its heading, whatever its case and spacing (``Results``, ``What
    ran``); any other key a section of its own, titled by its words; no prose dropped."""
    def norm(text: str) -> str:
        return " ".join(text.replace("_", " ").split()).lower()

    known = ({norm(k): k for k in SECTIONS} | {norm(t): k for k, t in _TITLES.items()}
             | {norm(k): v for k, v in _ALIASES.items()})
    fixed: dict[str, list[str]] = {}
    own: dict[str, tuple[str, list[str]]] = {}  # by the title's words, its first spelling
    for key, text in narrative.items():
        if not text.strip():
            continue
        words = " ".join(key.replace("_", " ").split()).lstrip("# ").strip()
        if norm(words) in known:
            fixed.setdefault(known[norm(words)], []).append(text.strip())
        else:
            title = (words[:1].upper() + words[1:]) or "Notes"
            own.setdefault(norm(title), (title, []))[1].append(text.strip())
    return ({k: "\n\n".join(v) for k, v in fixed.items()},
            {title: "\n\n".join(v) for title, v in own.values()})


def render_sections(sections: dict[str, list[str]], narrative: dict[str, str]) -> str:
    """The report: each section's values with the prose given for it; prose under a name
    the report does not have is a section of its own after them, never dropped."""
    fixed, own = narrative_sections(narrative)
    lines = ["# Study report", ""]
    for key in SECTIONS:
        if key in _WHERE_STATED and not sections[key] and key not in fixed:
            continue
        lines += [f"## {_TITLES[key]}", "", *(sections[key] or ["none"]), ""]
        if key in fixed:
            lines += [fixed[key], ""]
    for title, text in own.items():
        lines += [f"## {title}", "", text, ""]
    return "\n".join(lines)


# --- the report written: the product of a study ---------------------------------------


class ObservedState(BaseModel):
    """Evidence of one state by itself: the deliverable (or recorded measurement) read over
    one stage that samples the state, and the quantity read of it where it states several.
    Its run, window, frames, unit, estimate and uncertainty are the measurement's."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["within_state"]
    state: str = Field(min_length=1, description="the state observed, as the protocol's "
                       "design or comparison arm labels it")
    stage: str = Field(min_length=1, description="the production stage that samples it")
    deliverable: str = Field(min_length=1, description="the protocol deliverable, or the "
                             "recorded measurement, read over that stage")
    quantity: str = Field(default="", description="the quantity read of it, where it "
                          "states several")


class DeclaredContrast(BaseModel):
    """Evidence of a signed effect between two arms: the comparison the protocol declares,
    read by the measurements its design binds at each matched start."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["contrast"]
    comparison: str = Field(min_length=1, description="the protocol comparison, by name")
    reading: Literal["conformers", "start_spread"] = Field(
        default="conformers", exclude_if=lambda v: v == "conformers",
        description="what the claim takes the matched starts to show: conformers, the "
        "variation between independently prepared configurations, which starts from one "
        "configuration with their own velocities do not sample; or start_spread, only the "
        "spread across the starts as the comparison states how they were made")


class ClaimVerdict(BaseModel):
    """One conclusion the study draws, how far its evidence carries it, and what it rests on."""

    model_config = ConfigDict(extra="forbid")

    claim: str = Field(min_length=1, description="one falsifiable scientific conclusion "
                       "answering part of the study question")
    status: Literal["supported", "inconclusive", "refuted", "under_sampled"]
    deliverables: list[str] = Field(default_factory=list, description="names of the "
                                    "protocol deliverables this claim rests on, or of "
                                    "measurements the study recorded: a script's by its "
                                    "name or stage:name, any by its event id")
    caveats: list[str] = Field(default_factory=list, description="physical or statistical "
                               "qualifications on this claim")
    kind: Literal["primary", "exploratory"] = Field(
        default="primary", exclude_if=lambda v: v == "primary", description="primary: the "
        "claim a comparison was designed to test; exploratory: an observation made along "
        "the way, held to the comparison's starts all the same")
    comparison: str = Field(default="", exclude_if=lambda v: not v, description="the protocol "
                            "comparison this claim draws, by its name: the claim then "
                            "rests on that comparison's per-start measurements")
    evidence: Annotated[ObservedState | DeclaredContrast, Field(discriminator="kind")] | None = (
        Field(default=None, exclude_if=lambda v: v is None, description="the evidence this "
              "claim is of, which the harness states the result of: within_state, one "
              "state's measurement over one production stage, described over the interval "
              "sampled; or contrast, the signed difference a declared comparison measures"))
    scope: str = Field(default="", exclude_if=lambda v: not v, description="what the claim holds "
                       "for: the starts, conformers and conditions sampled")
    competing_explanation: str = Field(default="", exclude_if=lambda v: not v, description="the "
                                       "explanation that would give the same result, and "
                                       "whether the evidence tells them apart")
    next_test: str = Field(default="", exclude_if=lambda v: not v, description="the measurement "
                           "or run that would settle what this claim leaves open")


class StudyReportRequest(BaseModel):
    narrative: dict[str, str] = Field(
        default_factory=dict,
        description="prose for each section, keyed question, answer, figures, results, "
        "stages, methods, decisions, deviations, record — placed after what the harness "
        "writes there; prose under another name is a section of its own after them")
    output: str = Field(default="report.md",
                        description="a file name in the study's directory")
    claims: list[ClaimVerdict] = Field(
        default_factory=list,
        description="the study's conclusions, each with its verdict and the deliverables "
        "it rests on")


def _stage_of_inspection(e) -> str:
    """The stage an inspection event names: its ``stage`` parameter, else its run's stage."""
    return e.params.get("stage") or str(e.params.get("run", "")).partition("@")[0]


def _has_inspection(view: LedgerView, stage: str) -> bool:
    """Whether the ledger holds an inspection of ``stage``'s runs."""
    return any(any(a.role == "inspection" for a in e.outputs)
               and _stage_of_inspection(e) == stage for e in view.calls)


def open_findings(view: LedgerView, spec: SimulationSpec,
                  stage: str) -> list[tuple[str, Finding]]:
    """The findings that no person has accepted on the runs ``stage`` descends from, each
    with the stage that raised it: the warn and block findings the latest collection and the
    latest inspection of each stage left. The walk goes back
    through the stages each one starts from and stops after the nearest inspected stage
    before ``stage`` that holds a constant temperature in the same regime as ``stage``,
    which supersedes the thermal state of any stage before it: ``stage``'s own thermostat
    does not end the walk, since its run begins in the state the stage before it left, and
    neither does a stage never inspected or one of another regime. A finding is accepted by a later
    call made under it (``warnings_acknowledged``), or by a researcher's decision citing the
    event that raised it."""
    at = spec.stage(stage)
    if at is None:
        return [(stage, f) for f in _stage_findings(view, stage)]
    root = at
    found: list[tuple[str, Finding]] = []
    seen: set[str] = set()
    while at is not None and at.name not in seen:
        seen.add(at.name)
        found += [(at.name, f) for f in _stage_findings(view, at.name)]
        if (at.name != stage and at.holds_temperature and at.regime == root.regime
                and _has_inspection(view, at.name)):
            break
        at = spec.starts_from(at)
    return found


def _stage_events(view: LedgerView, stage: str) -> tuple[list, list]:
    """The calls that collected ``stage``'s runs and the calls that inspected them."""
    submitted = {e.event_id for e in view.calls if named_stage(e) == stage}
    collected = [c for sub, c in view.collections.items() if sub in submitted]
    inspected = [e for e in view.calls if any(a.role == "inspection" for a in e.outputs)
                 and _stage_of_inspection(e) == stage]
    return collected, inspected


def _stage_findings(view: LedgerView, stage: str) -> list[Finding]:
    """The unaccepted findings of the latest collection and the latest inspection of
    ``stage``'s runs, as :func:`open_findings` reads them."""
    from myrmidon.core.evidence import study_decisions

    collected, inspected = _stage_events(view, stage)
    cited = {r.ref for _, d in study_decisions(view.events, forms=False)
             if d.by == "researcher" for r in d.basis.references if r.kind == "event"}
    found = []
    for group in (collected, inspected):
        if not group:
            continue
        latest = max(group, key=lambda e: view.order[e.event_id])
        if latest.event_id in cited:
            continue
        later = {w for e in view.events[view.order[latest.event_id] + 1:]
                 for w in e.warnings_acknowledged}
        found += [f for f in latest.findings
                  if f.severity in ("warn", "block") and f.id not in later]
    return found


def finding_rows(view: LedgerView, spec: SimulationSpec) -> list[dict]:
    """Every warn or block finding that a collection or an inspection of a stage recorded:
    its stage, ``event`` and ``message``, and whether it is ``open`` (:func:`open_findings`
    states it) or ``resolved`` (accepted, acknowledged by a later call, or left by a
    collection that a later one replaced)."""
    still = {(source, f.id, f.message) for stage in spec.stages
             for source, f in open_findings(view, spec, stage.name)}
    latest, rows = {}, []
    for stage in spec.stages:
        for event in sorted((e for group in _stage_events(view, stage.name) for e in group),
                            key=lambda e: view.order[e.event_id]):
            for f in event.findings:
                if f.severity in ("warn", "block"):
                    latest[stage.name, f.id, f.message] = event.event_id
                    rows.append({"stage": stage.name, "id": f.id, "severity": f.severity,
                                 "message": f.message, "event": event.event_id})
    return [{**row, "status": "open" if (key := (row["stage"], row["id"], row["message"])) in still
             and latest[key] == row["event"] else "resolved"} for row in rows]


def _ledger_measurement(name: str, events, digests, since) -> list[dict]:
    """The records of the latest counted measuring call that states a measurement cited as
    ``name``: its property (a script's measurement by its own name), that after its stage
    (``stage:property``), or the call's event id. Empty when the ledger records none."""
    for ev in reversed(recorded_measurements(events, digests, since)):
        cited = [m for m in measurement_records(measured_of(ev))
                 if name in (ev.event_id, m.get("property"),
                             f"{m.get('stage')}:{m.get('property')}")]
        if cited:
            return cited
    return []


def _counted(ws) -> tuple[set[str], datetime | None]:
    """(the mandate digests, the time) a study's measurements count under and from
    (``recorded_measurements``): its approved revisions and its first approval; with no
    approval, a measurement made under no mandate counts from the study's start."""
    from myrmidon.core.mandate import approvals

    signed = approvals(ws)
    return ({a.digest for a in signed} or {""},
            min((a.timestamp for a in signed if a.timestamp), default=None) if signed
            else datetime.min.replace(tzinfo=UTC))


def off_run(run: StageRun | None, stated: dict, event: str, order: dict[str, int]) -> bool:
    """Whether a measurement (``stated`` at ``event``) names the run it read
    (``context.run_id``) and does not read ``run``, its stage's latest collected run, as it
    stands (``StageRun.read_by``: another run, or that run before its last segment was
    collected). False where no run is collected or the measurement names none."""
    measured_on = (stated.get("context") or {}).get("run_id") or ""
    return bool(run and measured_on and not run.read_by(measured_on, event, order))


def bound_measurement(spec: SimulationSpec, view: LedgerView, counted, digests, since,
                      name: str, stage: str, quantity: str = "",
                      run: StageRun | None = None) -> dict:
    """One measurement an evidence reference binds, as the ledger records it: the latest
    counted measurement of the protocol's deliverable ``name`` over ``stage``, else of a
    recorded measurement of that name that states that stage. Its ``event`` and ``run``;
    the one ``quantity`` read of it (the one it states, where none is named) with its
    ``unit``, ``estimate`` (its ``mean``, else its ``value``), ``uncertainty`` (its
    ``standard_error``; None where the measurement estimated none), ``effective_samples``,
    the ``window`` it covers (``sampled_window``), its ``frames`` and the ``definition``
    digest it was measured under. ``reason`` says why it
    gives no estimate: ``unmeasured``; ``other_definition_or_run`` for one of another definition
    than the protocol states of that deliverable, or that does not read the stage's latest
    collected run (``run``) as it stands (``StageRun.read_by``: another run, or that run
    before its last segment was collected); ``quantity_unbound`` where it states no one such
    number. No other stage is read and nothing is recomputed."""
    d = spec.observables.get(name)
    ev, stated, stale = None, {}, False
    if d is not None and d.property:
        ev = (deliverable_measurement(name, d, view.events, digests, since)
              if d.over == stage else None)
        stated = measured_of(ev) if ev is not None else {}
        stale = stated.get("observable_digest", d.digest()) != d.digest()
    else:
        ev, stated = next(((e, m) for e in reversed(counted)
                           for m in measurement_records(measured_of(e))
                           if m.get("property") == name and m.get("stage") == stage),
                          (None, {}))
    measured_on = (stated.get("context") or {}).get("run_id") or ""
    stale = stale or off_run(run, stated, ev.event_id if ev is not None else "", view.order)
    # a script's record states one quantity, under the measurement's own name
    named = quantity if d is not None and d.property else ""
    valued = [(q, s) for q in stated.get("quantities", [])
              if not named or q["name"] == named
              for s in [q.get("statistics", {})]
              if s.get("mean", s.get("value")) is not None]
    q, s = valued[0] if len(valued) == 1 else ({}, {})
    reason = ("unmeasured" if ev is None else "other_definition_or_run" if stale
              else "quantity_unbound" if not q else "")
    read = "mean" if "mean" in s else "value"
    return {"deliverable": name, "stage": stage, "quantity": quantity or q.get("name", ""),
            "event": ev.event_id if ev is not None else "", "run": measured_on,
            "definition": stated.get("observable_digest", ""),
            "unit": (q.get("units") or {}).get(read, q.get("unit") or ""),
            "estimate": None if reason else s.get(read),
            "uncertainty": None if reason else s.get("standard_error"),
            "effective_samples": s.get("effective_samples"),
            "window": sampled_window(stated),
            "frames": stated.get("frames", ((stated.get("context") or {}).get("coverage")
                                            or {}).get("frames")),
            "reason": reason}


def arms_of(spec: SimulationSpec, stage: str) -> set[tuple[str, str]]:
    """The (comparison, arm) pairs a stage's run samples: those whose matched starts run
    an arm on it; else those of the nearest stage it continues from (``starts_from``) that
    an arm runs on, so a stage continued from an arm's stage is read as that arm. Empty for
    a stage no arm leads to."""
    held: dict[str, set[tuple[str, str]]] = {}
    for cid, comp in spec.comparisons.items():
        for start in comp.matched_starts:
            for arm, on in start.stages.items():
                held.setdefault(on, set()).add((cid, arm))
    at, seen = spec.stage(stage), set()
    while at is not None and at.name not in seen:
        if at.name in held:
            return held[at.name]
        seen.add(at.name)
        at = spec.starts_from(at)
    return set()


def run_continued(earlier: list[StageRun], run: StageRun | None, view: LedgerView,
                  writers: dict[str, list]) -> tuple[StageRun | None, str]:
    """(the run of ``earlier``, one stage's collected runs oldest first, that ``run``
    continued from, how it was found). ``input_hashes``: a run whose submission wrote bytes
    ``run``'s submission read (``writers``, ``core/lineage.py::Lineage.writers``), the
    latest such; ``inferred_by_time``, where no file ``run`` read was written by one of
    them: the latest whose first segment was collected before ``run`` was submitted.
    (None, "") where ``run`` is None or names no submission, or none is found either way."""
    if run is None:
        return None, ""
    submitted = view.by_id.get(run.root_submission)
    wrote = {ev.event_id for inp in (submitted.inputs if submitted else ())
             for ev in writers.get(inp.sha256, ())}
    by_files = [r for r in earlier if any(s.submission in wrote for s in r.segments)]
    if by_files:
        return by_files[-1], "input_hashes"
    when = view.order.get(run.root_submission, -1)
    by_time = next((r for r in reversed(earlier)
                    if -1 < view.order.get(r.segments[0].collection, -1) < when), None)
    return by_time, "inferred_by_time" if by_time is not None else ""


def _inspections(ws, view: LedgerView, stage: str, run: StageRun):
    """Each inspection of ``stage`` made after ``run`` was collected, latest first: its
    event and what its record states; None for a record whose bytes are not those the
    ledger holds."""
    import json

    from myrmidon.core.artifacts import sha256_file

    after = view.order.get(run.segments[-1].collection, -1)
    seen = [(e, a) for e in view.calls if e.ok and _stage_of_inspection(e) == stage
            and view.order[e.event_id] > after for a in e.outputs if a.role == "inspection"]
    for event, record in reversed(seen):
        path = ws.root / record.path
        intact = path.is_file() and sha256_file(path) == record.sha256
        yield event, json.loads(path.read_text()) if intact else None


def inspected_over_window(ws, view: LedgerView, stage: str, run: StageRun | None) -> dict:
    """What an inspection of ``stage`` after ``run`` was collected measured of that run over
    the window a criterion asks (``analysis/inspection.py::over_requested_window``, as the
    inspection's record states it): the latest one whose record states that run, its
    ``inspection`` event and each ``measured`` quantity; where none does, the latest
    inspection and the ``reason`` none is stated: ``not_run``; ``not_inspected``;
    ``inspection_changed``, its record not the bytes the ledger holds;
    ``inspection_of_other_run``; ``not_measured``, the record states no such quantity.
    Each run's inspection keeps a record of its own, so a later run inspected leaves an
    earlier run's record as it was."""
    if run is None:
        return {"inspection": "", "measured": [], "reason": "not_run"}
    latest = {"inspection": "", "measured": [], "reason": "not_inspected"}
    for n, (event, held) in enumerate(_inspections(ws, view, stage, run)):
        if held is None:
            found = {"inspection": event.event_id, "measured": [],
                     "reason": "inspection_changed"}
        else:
            stated = held.get("over_requested_window") or []
            measured = [{k: v for k, v in m.items() if k != "run"} for m in stated
                        if m.get("run") == run.run_id]
            found = {"inspection": event.event_id, "measured": measured, "reason": ""
                     if measured else "inspection_of_other_run" if stated else "not_measured"}
        if found["measured"]:
            return found
        if n == 0:
            latest = found
    return latest


def stage_end(ws, view: LedgerView, stage, run: StageRun | None) -> dict:
    """What the latest inspection of ``run``, the stage's run that stands, states of how it
    ended: ``values``, the facts the engine that runs the stage names first of a run of its
    kind and ensemble, each with its label and unit; ``window``, each quantity measured
    over the window a criterion asks (``inspected_over_window``); the ``inspection`` event;
    and the ``reason`` neither is stated: ``not_run``, ``not_inspected``,
    ``inspection_changed``, ``inspection_of_other_run`` or ``not_measured``. Read from the
    inspection's record alone."""
    from myrmidon.knowledge.methods import running_adapter

    if run is None:
        return {"inspection": "", "values": [], "window": [], "reason": "not_run"}
    engine = running_adapter(stage)
    how = stage.ensemble or ("annealing" if stage.annealing_factor is not None else "")
    headline = (engine.headline if engine is not None else None) or {}
    keys = headline.get(f"{stage.kind} {how}".strip()) or headline.get(stage.kind, ())
    labels = (engine.fact_labels if engine is not None else None) or {}
    reason, at = "not_inspected", ""
    for event, held in _inspections(ws, view, stage.name, run):
        if held is None or held.get("run_id", run.run_id) != run.run_id:
            if not at:
                reason = "inspection_changed" if held is None else "inspection_of_other_run"
                at = event.event_id
            continue
        values = [{"label": labels.get(key, (key, ""))[0], "value": held[key],
                   "unit": labels.get(key, (key, ""))[1]}
                  for key in keys if held.get(key) is not None]
        window = [{k: v for k, v in m.items() if k != "run"}
                  for m in held.get("over_requested_window") or []
                  if m.get("run") == run.run_id]
        return {"inspection": event.event_id, "values": values, "window": window,
                "reason": "" if values or window else "not_measured"}
    return {"inspection": at, "values": [], "window": [], "reason": reason}


def lineage_controls(ws, spec: SimulationSpec, view: LedgerView,
                     runs: dict[str, list[StageRun]], stage: str, shared: dict) -> dict:
    """What a measurement over ``stage`` rests on upstream, back along the stages each one
    continues from (``starts_from``), each run the one the run after it continued from
    (``run_continued``; ``stage``'s own is its latest collected run). ``followed``: each
    stage walked, ``stage`` first, with its regime, its run ("" where none is traced) and
    the approved criteria that govern that stage (``criteria``: value and origin); each run
    but ``stage``'s own states how it was found (``traced_by``, ``run_continued``).
    ``control``: the nearest earlier stage in ``stage``'s regime that holds a temperature,
    with its run, criteria and what an inspection of that run measured
    (``inspected_over_window``); None where the walk reached none. ``stopped_at``: the stage
    of another regime the walk stopped at, with its regime, so that ``followed`` names
    every run the walk read; "" where it did not stop there. No stage outside this one
    chain and no run but the one continued from is read. ``shared``, one per report, keeps
    what every arm's walk reads alike: the ledger's writers and each control's inspection."""
    from myrmidon.core.lineage import lineage

    root, out = spec.stage(stage), {"followed": [], "control": None, "stopped_at": ""}
    at, run, seen, traced = root, (runs.get(stage) or [None])[-1], set(), ""
    while at is not None and at.name not in seen:
        seen.add(at.name)
        if at.regime != root.regime:
            out["stopped_at"] = {"stage": at.name, "regime": at.regime}
            break
        criteria = {name: {"value": c.value, "origin": c.origin} for name, c in
                    (spec.criteria.governing(at).items() if spec.criteria else ())}
        held = {"stage": at.name, "run": run.run_id if run is not None else "",
                "criteria": criteria, **({"traced_by": traced} if at is not root else {})}
        if at is not root and at.holds_temperature:
            key = ("inspected", at.name, run.run_id if run is not None else "")
            if key not in shared:
                shared[key] = inspected_over_window(ws, view, at.name, run)
            out["control"] = {**held, **shared[key]}
            break
        out["followed"].append({**held, "regime": at.regime})
        at = spec.starts_from(at)
        if at is None:
            break
        if "writers" not in shared:
            shared["writers"] = lineage(ws).writers
        run, traced = run_continued(runs.get(at.name, []), run, view, shared["writers"])
    return out


def control_words(controls: dict) -> str:
    """One arm's or state's upstream evidence (``lineage_controls``) as a phrase."""
    followed = ", ".join(f["stage"] + (f" ({f['run']})" if f["run"] else " (no run traced)")
                         for f in controls["followed"])
    control, stop = controls["control"], controls["stopped_at"]
    if control is None:
        return f"followed {followed}" + (
            f"; stopped at {stop['stage']}, where the regime changes to {stop['regime']}"
            if stop else "; no earlier stage holds a temperature")
    measured = "; ".join(
        f"{m['quantity']} " + (f"{m['mean']:.4g} {m.get('units', {}).get('mean', '')}".rstrip()
                               + f" over {m['from_ps']:g} to {m['to_ps']:g} ps"
                               if m.get("mean") is not None else
                               f"not measured ({m.get('not_measured', '')})")
        for m in control["measured"])
    return (f"followed {followed}; nearest earlier stage of its regime at a held temperature "
            f"{control['stage']}"
            + (f" ({control['run']}" + (", the run before it inferred by time order"
                                        if control.get("traced_by") == "inferred_by_time"
                                        else "") + ")"
               if control["run"] else " (no run traced)") + ": "
            + (f"inspected at {control['inspection']}, {measured}" if measured
               else f"no measurement over the requested window ({control['reason']})"))


def comparison_evidence(ws, spec: SimulationSpec, view: LedgerView, digests: set[str],
                        since) -> dict[str, dict]:
    """Each of the protocol's comparisons as the ledger bears it out, by name. Its arms
    are read by the design that binds them (``orchestration/protocol.py::resolved_design``):
    the guided design's explicit bindings, else, for a comparison stated without one, the
    measurement named for each arm over the stage that arm runs on; what keeps a binding
    from resolving is ``unresolved``, and no other stage is read in its place.

    ``arms`` states what each number rests on: per start and arm, its stage, how that
    stage's latest run stands (``not run``, ``completed``, ``failed``, or the state of a run
    not yet collected), the measurement bound (``bound_measurement``: its event, the run it
    read, its definition digest, value, unit, uncertainty, effective samples, window and
    frames), the ``reason`` it gives no value, the start's independence and the arm's own
    upstream evidence (``controls``, ``lineage_controls`` from that arm's stage). An arm
    whose stage no run was submitted of or whose latest run failed, or that nothing current
    measured as one number, has no value, so its start is incomplete; the
    stages whose latest run failed are ``failed_runs``. ``unit`` is the one unit every
    valued contrasted arm states, "" where they state several.

    The contrast is taken between the two contrasted arms at every matched start whose
    arms both have a value in one unit (``myrmidon_study.metrics.paired_contrasts``): each
    completed start's two values, their signed difference and its unit (``per_start``),
    their mean (``mean_contrast``), how many starts are independent conformers, how many
    differences are positive, negative and zero, and the interval across the independent
    starts where two or more give one. Each completed start also states the standard error
    of its difference within its two runs (``within_run_standard_error``: each arm's
    recorded standard error, combined in quadrature), None where an arm's measurement
    states none (``without_standard_error``). A start whose arms state different units has no
    difference and is incomplete (``mixed_unit_starts``); ``unavailable`` names, per
    incomplete start, each contrasted arm without a value and its reason, or
    ``mixed_units``. Where the completed differences state several units there is no mean,
    spread or interval, and an arm's values in several units have no spread
    (``arm_spread``). ``window_ratio`` states, per
    start whose two arms both state a sampled window, the shorter sampled duration over the
    longer. ``measured_sign`` is the sign of the mean beside the design's
    ``expected_sign``, and ``exceeds_meaningful_effect``
    whether its size reaches the smallest effect that matters, None where none is stated.
    ``statement`` says all of it in one sentence. Every difference is of two recorded
    values; nothing is recomputed from a run's files."""
    from myrmidon.execution.jobs import existing_jobstore
    from myrmidon_study.metrics import paired_contrasts, start_spread

    store = existing_jobstore(ws)
    standing = {"collected, failed": "failed", "collected, unmeasured": "completed"}
    runs = {run.stage: standing.get(run.state, run.state)
            for run in run_positions(view, store.list() if store else [])}
    collected = StageRun.all(ws)
    current = {run.stage: run for run in collected}
    ran_of: dict[str, list[StageRun]] = {}
    for done in collected:
        ran_of.setdefault(done.stage, []).append(done)
    counted = recorded_measurements(view.events, digests, since)
    named = [(m.get("property") or "", m["stage"]) for ev in counted
             for m in measurement_records(measured_of(ev)) if m.get("stage")]
    out: dict[str, dict] = {}
    shared: dict = {}  # what every arm's upstream walk reads alike (``lineage_controls``)
    for cid, comp in spec.comparisons.items():
        design = resolved_design(spec, cid, named)
        bound = {(row["start"], row["arm"]): row for row in design["bindings"]}
        rows, arms = [], []
        for start in comp.matched_starts:
            row = {"start": start.id, "independence": start.independence,
                   "standard_error": {}}
            for arm in comp.arms:
                stage = start.stages[arm]
                run = runs.get(stage, "not run")
                at = bound.get((start.id, arm))
                cell = (bound_measurement(spec, view, counted, digests, since,
                                          at["deliverable"], stage, at["quantity"],
                                          current.get(stage))
                        if at is not None else {"reason": "unbound"})
                ran = run not in ("failed", "not run")
                row[arm] = cell.get("estimate") if ran else None
                row["standard_error"][arm] = cell.get("uncertainty") if ran else None
                arms.append({"start": start.id, "independence": start.independence,
                             "arm": arm, "stage": stage, "run": run,
                             "run_id": cell.get("run", ""),
                             "deliverable": cell.get("deliverable", ""),
                             "event": cell.get("event", ""),
                             "definition": cell.get("definition", ""), "value": row[arm],
                             "unit": cell.get("unit", "") if row[arm] is not None else "",
                             "uncertainty": cell.get("uncertainty") if ran else None,
                             "effective_samples": (cell.get("effective_samples")
                                                   if row[arm] is not None else None),
                             "window": cell.get("window"), "frames": cell.get("frames"),
                             "reason": cell["reason"] or ("" if ran else "run_" + run.replace(
                                 " ", "_")),
                             "controls": lineage_controls(ws, spec, view, ran_of, stage,
                                                          shared)})
            rows.append(row)
        pair = comp.contrast_arms()
        units = {a["unit"] for a in arms if a["value"] is not None and a["arm"] in pair}
        cells = {(a["start"], a["arm"]): a for a in arms}
        both = [row["start"] for row in rows if None not in (row[pair[0]], row[pair[1]])]
        mixed = [s for s in both if cells[s, pair[0]]["unit"] != cells[s, pair[1]]["unit"]]
        spans = {s: [w["sampled_ps"] for arm in pair if (w := cells[s, arm]["window"])]
                 for s in both if s not in mixed}
        ratio = {s: min(ps) / max(ps) for s, ps in spans.items() if len(ps) == 2 and max(ps) > 0}
        paired = paired_contrasts(
            [{**row, pair[0]: None} if row["start"] in mixed else row for row in rows], *pair)
        for p in paired["per_start"]:
            p["unit"] = cells[p["start"], pair[0]]["unit"]
        if len({p["unit"] for p in paired["per_start"]}) > 1:
            # differences in several units are no one population: each start's stands alone
            paired.update(mean_contrast=None, across_start_interval=None,
                          start_spread=start_spread([]))
        unavailable = {row["start"]: (
            [{"arm": "", "reason": "mixed_units"}] if row["start"] in mixed else
            [{"arm": arm, "reason": cells[row["start"], arm]["reason"] or "no_value"}
             for arm in pair if row[arm] is None]) for row in rows
            if row["start"] in paired["incomplete_starts"]}
        mean, effect = paired["mean_contrast"], design["meaningful_effect"]
        out[cid] = {
            **paired, "arms": arms, "contrast_arms": list(pair),
            "unit": units.pop() if len(units) == 1 else "",
            "failed_runs": sorted({a["stage"] for a in arms if a["run"] == "failed"}),
            "mixed_unit_starts": mixed, "unavailable": unavailable, "window_ratio": ratio,
            # where each start's arms part, and what one ran that the other did not
            "lineage": {start.id: start_lineage(spec, [start.stages[arm] for arm in comp.arms],
                                                comp.arms) for start in comp.matched_starts},
            "design": design["kind"], "guided": design["guided"],
            "unresolved": design["unresolved"],
            "starts_made": starts_made(spec, comp, comp.matched_starts),
            "arm_spread": {arm: start_spread(
                [a["value"] for a in arms if a["arm"] == arm]
                if len({a["unit"] for a in arms if a["arm"] == arm and a["value"] is not None})
                < 2 else []) for arm in comp.arms},
            "observable": comp.observable,
            "competing_explanation": comp.competing_explanation,
            "expected_sign": design["expected_sign"],
            "measured_sign": (None if mean is None else "positive" if mean > 0
                              else "negative" if mean < 0 else "zero"),
            "meaningful_effect": effect,
            "exceeds_meaningful_effect": (abs(mean) >= effect
                                          if None not in (mean, effect) else None)}
        out[cid]["statement"] = _contrast_words(out[cid])
    return out


def _contrast_words(drawn: dict) -> str:
    """The sentence of a comparison's evidence (``comparison_evidence``): the signed
    difference at each completed start with its standard error within its two runs or the
    arms that state none, the starts their mean is over and the interval
    across the independent ones or why there is none, how many differences are positive,
    negative and zero, the sign beside the one expected, the size beside the smallest
    effect that matters, and each start without a difference with the reason; the recorded
    arm values alone where no difference is taken."""
    unit = f" {drawn['unit']}" if drawn["unit"] else ""
    first, second = drawn["contrast_arms"]
    head = f"{first} minus {second} of {drawn['observable']}"
    if not drawn["per_start"]:
        return f"{head}: difference unavailable at every start; recorded: " + "; ".join(
            f"{a['start']} {a['arm']} "
            + (f"{a['value']:.4g}" + (f" {a['unit']}" if a["unit"] else "")
               if a["value"] is not None else f"no value ({a['reason']})")
            for a in drawn["arms"] if a["arm"] in (first, second))
    independent, interval = drawn["independent_starts"], drawn["across_start_interval"]
    per_start, first_second = drawn["per_start"], [first, second]
    differenced = {p.get("unit", "") for p in per_start}
    unit = f" {differenced.pop()}" if len(differenced) == 1 and "" not in differenced else unit
    said = [f"{head}: " + ", ".join(
                f"{p['contrast']:+.4g}" + (f" {p['unit']}" if p.get("unit") else "")
                + f" at {p['start']}" for p in per_start),
            "standard error of each difference within its two runs (from the statistical "
            "inefficiency of each arm's series, arms combined in quadrature; each run's own "
            "fluctuation over the window measured): " + ", ".join(
                (f"{p['within_run_standard_error']:.4g}"
                 + (f" {p['unit']}" if p.get("unit") else "")
                 if p.get("within_run_standard_error") is not None else
                 "none (" + " and ".join(p.get("without_standard_error") or first_second)
                 + " state no standard error)") + f" at {p['start']}" for p in per_start),
            f"{drawn['completed_starts']} of {drawn['attempted_starts']} start(s) complete: "
            f"{drawn['positive_starts']} positive, {drawn['negative_starts']} negative, "
            f"{drawn['zero_starts']} zero"]
    if drawn["mean_contrast"] is None:
        said.append("no mean, spread or interval: the differences state different units")
    else:
        meaned = [p["start"] for p in per_start
                  if not independent or p["independence"] == "independent_conformer"]
        said += [f"mean {drawn['mean_contrast']:+.4g}{unit} over {', '.join(meaned)} "
                 + (f"({independent} independent conformer(s))" if independent else
                    "(none an independent conformer)"),
                 f"95 % interval across the independent conformers {interval[0]:+.4g} to "
                 f"{interval[1]:+.4g}{unit}" if interval
                 else f"no interval: {independent} independent start(s)"]
    if drawn["start_spread"]["n"] > 1:
        said.append(f"spread across the starts ({drawn['starts_made']}): "
                    + spread_words(drawn["start_spread"], unit))
    if drawn["expected_sign"]:
        said.append(f"expected {drawn['expected_sign']}, measured "
                    f"{drawn['measured_sign'] or 'no mean'}")
    if drawn["meaningful_effect"] is not None and drawn["mean_contrast"] is not None:
        said.append(f"smallest effect that matters {drawn['meaningful_effect']:g}{unit}, "
                    + ("reached" if drawn["exceeds_meaningful_effect"] else "not reached"))
    if any(r != 1 for r in drawn["window_ratio"].values()):
        said.append("shorter over longer sampled window: " + ", ".join(
            f"{r:.3g} at {s}" for s, r in drawn["window_ratio"].items()))
    for start, missing in drawn.get("unavailable", {}).items():
        said.append(f"difference unavailable at {start}: " + ", ".join(
            "its arms state different units" if m["reason"] == "mixed_units"
            else f"{m['arm']} has no value ({m['reason']})" for m in missing))
    return "; ".join(said)


def observation_evidence(ws, spec: SimulationSpec, view: LedgerView, digests: set[str],
                         since, ref: ObservedState) -> dict:
    """One state's observation as the ledger bears it out: the measurement ``ref`` binds
    (``bound_measurement``) with its state, the findings its stage's provenance left
    unaccepted (``open_findings``) and those its measuring call raised, and a ``statement``
    of the estimate over the interval sampled. ``reason`` says why it states no result: the
    measurement's own; ``state_unbound`` where the state is not the one the stage samples
    (the guided design's state, or the arm of a comparison the stage's run belongs to,
    ``arms_of``); ``not_production`` where a guided design's production does not include
    the stage, so conditioning is no evidence of the state. With no design and no
    comparison the state is the claim's own label."""
    counted = recorded_measurements(view.events, digests, since)
    current = {run.stage: run for run in StageRun.all(ws)}
    cell = bound_measurement(spec, view, counted, digests, since, ref.deliverable,
                             ref.stage, ref.quantity, current.get(ref.stage))
    design = spec.design_of("qmmm")
    arms = {arm for _, arm in arms_of(spec, ref.stage)}
    if design is not None and design.kind == "single_state":
        unbound = ("state_unbound" if ref.state != design.state else
                   "not_production" if ref.stage not in design.production else "")
    else:
        unbound = ("state_unbound" if arms and ref.state not in arms else
                   "not_production" if design is not None and not arms else "")
    measuring = view.by_id.get(cell["event"])
    out = {"kind": "within_state", "state": ref.state, **cell,
           **({"estimate": None, "uncertainty": None} if unbound else {}),
           "reason": unbound or cell["reason"],
           "findings": [
               *({"id": f.id, "stage": stage, "source": "provenance"}
                 for stage, f in open_findings(view, spec, ref.stage)),
               *({"id": f.id, "stage": ref.stage, "source": "measurement"}
                 for f in (measuring.findings if measuring is not None else [])
                 if f.severity in ("warn", "block"))]}
    unit = f" {out['unit']}" if out["unit"] else ""
    window = out["window"]
    of = (out["deliverable"] + (f" ({out['quantity']})" if out["quantity"]
                                and out["quantity"] != out["deliverable"] else "")
          + f" of state {ref.state} over stage {ref.stage}")
    out["statement"] = (f"{of}: no result is stated ({out['reason']})" if out["reason"] else (
        f"{of}: {out['estimate']:.4g}{unit}"
        + (f" ± {out['uncertainty']:.4g}{unit} (standard error)"
           if out["uncertainty"] is not None else ", its uncertainty not estimated")
        + (f", over the {window['start_ps']:g} to {window['end_ps']:g} ps sampled"
           if window else ", over a window its measurement does not state")
        + (f" in {out['frames']} frames" if out["frames"] else "")
        + (f" of run {out['run']}" if out["run"] else "")
        + "; it describes that interval of that state alone"
        + ("; unaccepted: " + ", ".join(f"{f['stage']}:{f['id']}" for f in out["findings"])
           if out["findings"] else "")))
    return out


#: the most characters of a claim's text a finding about it cites, after its number
CLAIM_WORDS = 80


def claim_findings(ws, claims: list[ClaimVerdict]) -> list[Precondition]:
    """Each claim held to the evidence the study records for it: a deliverable it cites
    that neither the protocol names nor the ledger records as a measurement, a comparison
    the protocol does not state or that its two references name differently, or an
    observation whose state is not the one its stage samples; and, for a claim called
    supported or refuted, one resting on no deliverable, comparison or observation, on a
    deliverable not measured (under an approved mandate, where one is) or measured as
    another definition than the protocol states or not over its stage's latest collected
    run as it stands (``off_run``), or on a stage whose run left a finding no person
    accepted. A recorded measurement the protocol does not name is held
    to the same two rules as a deliverable, the second over the stage it states, or over
    every stage of the protocol where it states none; so is each arm's measurement of a
    comparison the claim draws, and the measurement an observation binds
    (``observation_evidence``).

    A claim that draws no comparison and rests on measurements of two arms of one
    (``arms_of``, each cited name, ``stage:name`` and event id read as the stage it was
    measured over) compares them unbound, and is not called supported or refuted.

    A claim on a comparison is called supported or refuted only while its design binds
    every arm of every matched start and every start it attempted is complete
    (``comparison_evidence``), whatever kind the claim calls itself. Under a guided design
    a primary claim so called draws the design's own comparison, and one state's design
    resolves. How many samples, independent starts, matched windows or agreeing signs a
    claim needs is no rule here: the approved criteria state it, beside the measurements,
    in ``claim_results``.

    A finding cites its claim by number and its first ``CLAIM_WORDS`` characters; one of an
    observation whose measurement gives no one number states the quantity the evidence
    names and those the measurement states (``quantity``, ``quantities``)."""
    spec = read_protocol(ws) or SimulationSpec()
    view = LedgerView.read(ws)
    digests, since = _counted(ws)
    drawn_by = [c.comparison or getattr(c.evidence, "comparison", "") for c in claims]
    evidence = comparison_evidence(ws, spec, view, digests, since) if any(drawn_by) else {}
    guided = resolved_design(spec)
    current = {run.stage: run for run in StageRun.all(ws)}
    out: list[Precondition] = []

    def brief(at: int, c: ClaimVerdict) -> str:
        words = c.claim if len(c.claim) <= CLAIM_WORDS else (
            c.claim[:CLAIM_WORDS].rsplit(" ", 1)[0] + " …")
        return f"claim {at + 1} ({words!r})"

    def unknown(at: int, c: ClaimVerdict, name: str, reason: str, why: str, suggestion: str,
                **stated):
        out.append(Precondition(
            id="CLAIM_UNKNOWN_DELIVERABLE", needs=["claims"],
            message=f"{brief(at, c)} {why}", suggestion=suggestion,
            details={"claim": at, "deliverable": name, "reason": reason, **stated}))

    def incomplete(at: int, c: ClaimVerdict, deliverable: str, reason: str, why: str,
                   stage: str = "", comparison: str = "", **stated):
        out.append(Precondition(
            id="CLAIM_EVIDENCE_INCOMPLETE", needs=["claims"],
            message=f"{brief(at, c)} is stated as {c.status}; "
                    + (f"deliverable {deliverable!r} {why}" if deliverable else why),
            suggestion='skill_lookup(topic="study-review") says how a claim is read against '
                       "the approved criteria",
            details={"claim": at, "deliverable": deliverable, "reason": reason,
                     **({"stage": stage} if stage else {}),
                     **({"comparison": comparison} if comparison else {}), **stated}))

    def unbound(at: int, c: ClaimVerdict, observed: dict):
        """The observation's measurement gives no one number: the quantity the claim's
        evidence names beside those the measurement states with a value."""
        ev = view.by_id.get(observed["event"])
        name, named = observed["deliverable"], c.evidence.quantity
        own = getattr(spec.observables.get(name), "property", "")
        states = list(dict.fromkeys(
            q["name"] for m in measurement_records(measured_of(ev) if ev is not None else {})
            if own or (m.get("property"), m.get("stage")) == (name, observed["stage"])
            for q in m.get("quantities", [])
            if (q.get("statistics") or {}).get("mean", (q.get("statistics") or {}).get(
                "value")) is not None))
        incomplete(at, c, name, "quantity_unbound", "states "
                   + (f"the quantit{'y' if len(states) == 1 else 'ies'} {', '.join(states)}"
                      if states else "no quantity")
                   + f" over stage {observed['stage']}, and the claim's evidence names "
                   + (f"quantity {named!r}" if named else "none of them"),
                   stage=observed["stage"], quantity=named, quantities=states)

    def held(at: int, c: ClaimVerdict, name: str, over: str):
        # a measurement that states no stage may rest on any: every stage's findings hold it
        left = (open_findings(view, spec, over) if over else
                [(s.name, f) for s in spec.stages for f in _stage_findings(view, s.name)])
        if left:
            incomplete(at, c, name, "open_finding", (
                f"is measured over stage {over}, whose provenance" if over
                else "states no stage, and the study's stages") + " left " + ", ".join(
                           f"{st}:{f.id}" if st != over else f.id for st, f in left)
                       + " unaccepted", stage=left[0][0])

    for at, (c, cid) in enumerate(zip(claims, drawn_by, strict=True)):
        recorded = {name: _ledger_measurement(name, view.events, digests, since)
                    for name in c.deliverables if name not in spec.observables}
        for name, cited in recorded.items():
            if not cited:
                unknown(at, c, name, "unknown", f"cites {name!r}, which the protocol does "
                        "not name as a deliverable and the ledger does not record as a "
                        "measurement", "cite deliverables by their protocol names: "
                        + (", ".join(spec.observables) or "the protocol names none")
                        + "; a recorded measurement by its name, stage:name or event id")
        stated = "name a comparison the protocol states: " + (
            ", ".join(spec.comparisons) or "it states none")
        if cid and cid not in spec.comparisons:
            unknown(at, c, cid, "unknown_comparison", f"draws comparison {cid!r}, which "
                    "the protocol does not state", stated)
        if c.comparison and getattr(c.evidence, "comparison", c.comparison) != c.comparison:
            unknown(at, c, c.comparison, "comparison_mismatch", f"names comparison "
                    f"{c.comparison!r} and rests on the contrast of "
                    f"{c.evidence.comparison!r}", stated)
        observed = (observation_evidence(ws, spec, view, digests, since, c.evidence)
                    if getattr(c.evidence, "kind", "") == "within_state" else None)
        if observed and observed["reason"] in ("state_unbound", "not_production"):
            unknown(at, c, observed["deliverable"], observed["reason"],
                    f"observes state {observed['state']!r} over stage {observed['stage']}, "
                    + ("which samples another state" if observed["reason"] == "state_unbound"
                       else "which is none of the design's production stages"),
                    "bind the observation to the state and the production stage the "
                    "protocol's design or comparison names for it",
                    state=observed["state"], stage=observed["stage"])
        if c.status not in ("supported", "refuted"):
            continue
        drawn = evidence.get(cid)
        if not c.deliverables and drawn is None and observed is None:
            incomplete(at, c, "", "no_deliverable", "it rests on no deliverable")
        stages = {observed["stage"]} if observed else set()
        for name in c.deliverables:
            if name in recorded:
                for m in recorded[name]:
                    held(at, c, name, m.get("stage") or "")
                stages |= {m.get("stage") or "" for m in recorded[name]}
                continue
            d = spec.observables[name]
            stages.add(d.over)
            ev = deliverable_measurement(name, d, view.events, digests, since)
            if ev is None:
                incomplete(at, c, name, "unmeasured", "was not measured")
                continue
            stated_by = measured_of(ev)
            if d.property and (stated_by.get("observable_digest", d.digest()) != d.digest()
                               or off_run(current.get(d.over), stated_by, ev.event_id,
                                          view.order)):
                incomplete(at, c, name, "other_definition_or_run", "was measured as another "
                           "definition, or on another run of its stage, than the ones that "
                           "stand")
            held(at, c, name, d.over)
        if observed and observed["reason"] == "quantity_unbound":
            unbound(at, c, observed)
        elif observed and observed["reason"] in ("unmeasured", "other_definition_or_run"):
            incomplete(at, c, observed["deliverable"], observed["reason"], {
                "unmeasured": "was not measured over stage " + observed["stage"],
                "other_definition_or_run": "was measured as another definition, or on another "
                "run of its stage, than the ones that stand"}[
                    observed["reason"]], stage=observed["stage"])
        elif observed and not observed["reason"]:
            held(at, c, observed["deliverable"], observed["stage"])
        if guided is not None and c.kind == "primary" and guided["unresolved"] and (
                observed is not None or (drawn is not None
                                         and guided["comparison"] not in ("", cid))):
            incomplete(at, c, "", "unresolved_design", "the protocol's guided design does "
                       "not resolve (" + ", ".join(dict.fromkeys(
                           u["reason"] for u in guided["unresolved"])) + ")")
        if drawn is None:
            arms: dict[str, set[str]] = {}
            for stage in stages - {""}:
                for of, arm in arms_of(spec, stage):
                    arms.setdefault(of, set()).add(arm)
            for of, cited in arms.items():
                if len(cited) > 1:
                    incomplete(at, c, "", "unbound_cross_arm", "it rests on measurements "
                               f"of arms {', '.join(sorted(cited))} of comparison {of!r} "
                               "and draws no comparison between them", comparison=of)
            continue
        if guided is not None and c.kind == "primary" and guided["comparison"] not in (
                "", cid):
            incomplete(at, c, "", "comparison_mismatch", f"it draws comparison {cid!r}, "
                       f"and the guided design measures {guided['comparison']!r}",
                       comparison=cid)
        spec_of = spec.comparisons[cid]
        for arm in drawn["arms"]:
            if arm["value"] is not None and arm["arm"] in spec_of.contrast_arms():
                held(at, c, arm["deliverable"], arm["stage"])
        of = (f"comparison {cid!r} has {drawn['completed_starts']} of its "
              f"{drawn['attempted_starts']} matched start(s) complete")
        if drawn["unresolved"]:
            incomplete(at, c, "", "unresolved_design", f"comparison {cid!r} binds no one "
                       "measurement to each arm of each matched start ("
                       + ", ".join(dict.fromkeys(u["reason"] for u in drawn["unresolved"]))
                       + ")", comparison=cid)
        if drawn["incomplete_starts"] or not drawn["completed_starts"]:
            incomplete(at, c, "", "incomplete_comparison", of + ": "
                       + ", ".join(drawn["incomplete_starts"]) + " lack an arm"
                       + (" (" + ", ".join(drawn["mixed_unit_starts"]) + " state their arms "
                          "in different units)" if drawn["mixed_unit_starts"] else ""),
                       comparison=cid)
    return out


def figure_references(ws, spec: SimulationSpec, view: LedgerView, digests: set[str],
                      since) -> list[dict]:
    """Every figure a successful call saved (``figure_rows``), as the artifact it is on
    disk: its ``path`` in the study, media ``type``, the SHA-256 of its bytes as they stand
    and the event that saved it; the recorded measurements it ``shows`` (each deliverable
    its evidence verifiably plots, ``execution/scripts.py::figure_evidence``, over the
    measurements that count under the study's approvals, and each other recorded
    measurement its evidence names); and the ``reason`` it is no evidence: its file is gone
    (``figure_missing``) or is not the bytes its call saved (``figure_changed``), or what
    its evidence fails (that finding's reason). Each figure that stands takes one of the
    roles the workflow of the protocol's design names (``workflow_figure_roles``), under
    that design's name (``design_source``): where the design binds measurements
    (``resolved_design``), in the order saved, the first role by the first figure that
    shows a measurement the design binds and the others by the figures that show any
    measurement; else the role its ``plot`` states. Under a calibration design a figure
    takes one of ``CALIBRATION_FIGURE_ROLES``, the first of each: the calibration plot its
    evidence verifiably draws of the frozen candidate's evaluation
    (``study_context.measured_calibration``), or ``ensemble_retention`` where it shows a
    deliverable of a non-regression observable's definition."""
    import mimetypes

    from myrmidon.execution.scripts import figure_evidence
    from myrmidon.execution.study_context import (
        measured_calibration,
        measured_deliverables,
        workflow_context,
    )

    counted = {ev.event_id for ev in recorded_measurements(view.events, digests, since)}
    measured = {name: entry if entry.get("event", "") in counted or not entry["available"]
                else {**entry, "available": False,
                      "reason": f"{name} is measured under no approved mandate"}
                for name, entry in measured_deliverables(ws, spec).items()}
    design, source = resolved_design(spec), design_source(spec)
    primary = {row["deliverable"] for row in design["bindings"]} if design else set()
    fm = spec.force_matching
    calibration = measured_calibration(ws) if fm is not None else None
    bounded = {spec.observables[b.observable].digest() for b in fm.non_regression} if fm else ()
    retained = {name for name, d in spec.observables.items() if d.digest() in bounded}
    open_roles = workflow_figure_roles(ws, spec)
    first = open_roles[0] if open_roles else ""
    calibration_roles = list(CALIBRATION_FIGURE_ROLES)
    stated = workflow_context(ws, spec)[0]
    out = []
    for figure in figure_rows(view.calls)[1]:
        found = figure_evidence(ws.root, figure["path"], measured, calibration, stated)
        shows = sorted({*found.counted, *(
            name for name in found.cited.get("measurements") or [] if name not in measured
            and _ledger_measurement(name, view.events, digests, since))})
        reason = ("figure_missing" if not found.sha256 else
                  "figure_changed" if found.sha256 != figure["sha256"] else
                  found.findings[0].details["reason"] if found.findings else "")
        roles = {}
        if design:
            role = "" if reason or not shows else (
                first if first in open_roles and primary & set(shows) else
                next((r for r in open_roles if r != first), ""))
        else:
            role = found.plot if not reason and found.plot in open_roles else ""
        if role:
            roles[source] = role
            open_roles.remove(role)
        if not reason and fm:
            role = found.calibration or ("ensemble_retention" if retained & set(shows) else "")
            if role in calibration_roles:
                roles["force_matching"] = role
                calibration_roles.remove(role)
        out.append({"path": figure["path"], "type": mimetypes.guess_type(figure["path"])[0]
                    or "", "sha256": found.sha256, "event": figure["event"],
                    "plot": found.plot, "shows": shows, "role": next(iter(roles.values()), ""),
                    "roles_by_design": roles, "reason": reason})
    return out


def workflow_requirements(ws, claims: list[ClaimVerdict]) -> list[Precondition]:
    """What a study with a guided design owes before its report stands; nothing for a
    protocol that states none, whatever comparisons it holds.
    Under a design that binds measurements (``resolved_design``), a primary claim whose
    typed evidence is the design's own: an observation of the design's state by a
    measurement it binds as primary, or the contrast of the comparison it references
    (``WORKFLOW_PRIMARY_CLAIM_MISSING``). And a figure of each role the design's workflow
    names (``workflow_figure_roles``, ``figure_references``), the first of them, under such
    a design, the primary state trace or occupancy of one state, or the primary contrast
    (``WORKFLOW_FIGURES_MISSING``, naming the roles ``missing`` and each figure refused with
    its reason). A calibration design (``SimulationSpec.force_matching``) owes a figure of
    each of ``CALIBRATION_FIGURE_ROLES``."""
    spec = read_protocol(ws)
    if spec is None or (spec.workflow is None and spec.force_matching is None):
        return []
    out = []
    design, named = resolved_design(spec), design_source(spec)
    bound = {(row["stage"], row["deliverable"]) for row in design["bindings"]} if design else ()
    primary = [c for c in claims if c.kind == "primary"]
    of_design = [c for c in primary if design is not None and c.evidence is not None and (
        c.evidence.comparison == design["comparison"] if c.evidence.kind == "contrast"
        else design["kind"] == "single_state" and c.evidence.state == design["state"]
        and (c.evidence.stage, c.evidence.deliverable) in bound)]
    if design is not None and not of_design:
        out.append(Precondition(
            id="WORKFLOW_PRIMARY_CLAIM_MISSING", needs=["claims"],
            message="the protocol's design is " + design["kind"].replace("_", " ")
            + ", and no primary claim rests on it"
            + (": none of the primary claims' evidence is the design's" if primary else ""),
            suggestion="state the primary claim with evidence of kind "
            + ("within_state, on the design's state and one of its primary deliverables"
               if design["kind"] == "single_state" else
               f"contrast, on comparison {design['comparison']}"),
            details={"source_design": named, "design": design["kind"],
                     "reason": "primary_claim_unbound" if primary else "no_primary_claim"}))
    view = LedgerView.read(ws)
    figures = figure_references(ws, spec, view, *_counted(ws))
    obligations = ((named, spec.workflow, workflow_figure_roles(ws, spec)),
                   ("force_matching", spec.force_matching, CALIBRATION_FIGURE_ROLES))
    for source, declared, roles in obligations:
        if declared is None:
            continue
        missing = [r for r in roles if not any(f["roles_by_design"].get(source) == r
                                               for f in figures)]
        if not missing:
            continue
        out.append(Precondition(
            id="WORKFLOW_FIGURES_MISSING", needs=["figures"],
            message="the report of a guided design rests on a figure of each of "
            + ", ".join(roles) + ", and none stands as " + ", ".join(missing)
            + "".join(f"; {f['path']} is no evidence ({f['reason']})"
                      for f in figures if f["reason"]),
            suggestion="save each figure from a script with the study view, with evidence "
            "naming the measurements it shows, their run, frames and sources: "
            "plot_deliverable for a measured deliverable's trace, save_figure with "
            "evidence for any other; "
            + (f"the {roles[0]} figure shows one of " + ", ".join(sorted({n for _, n in bound}))
               if source == named and design else "plot_calibration for the parameter shifts "
               "and the final force residuals, and the retention figure shows a non-regression "
               "observable's deliverable" if source == "force_matching" else
               "save_figure with evidence whose plot is the role, naming every candidate "
               "under candidates and the map it reads among its sources"),
            details={"source_design": source, "missing": missing,
                     "refused": [{"figure": f["path"], "reason": f["reason"]}
                                 for f in figures if f["reason"]]}))
    return out


#: how report.json marks a report the harness wrote with no interpretation (``draft_report``)
INTERPRETATION_MISSING = "missing"
INTERPRETATION_MISSING_TEXT = (
    "Interpretation missing: the harness wrote this report's facts from the ledger, and no "
    "claim, interpretation or limit of the study has been written for them.")
#: the program that draws a guided design's figures: each (deliverable, quantity)'s
#: standard trace, one figure each
_DESIGN_FIGURES = """\
import myrmidon_study

study = myrmidon_study.open()
for name, quantity in {plots!r}:
    try:
        study.plot_deliverable(name, quantity, filename=name + ".png")
    except myrmidon_study.StudyError as refused:
        print(name, refused)
"""


def design_figures(ctx: ToolContext) -> Observation | None:
    """The figures a guided design's report rests on (``workflow_figure_roles``), drawn by the
    harness from the measured series where they do not all stand: the standard trace
    (``plot_deliverable``) of the design's primary measurements first, then of the
    protocol's other measured time series, as many as there are roles, in one recorded
    script. A series of several quantities, none bound, is drawn of its first. None where
    the figures stand, the protocol states no such design, or nothing measured is a time
    series."""
    from myrmidon.execution.scripts import ScriptRequest, run_script
    from myrmidon.execution.study_context import measured_deliverables

    ws = ctx.workspace
    spec = read_protocol(ws)
    design = resolved_design(spec) if spec is not None else None
    if design is None:
        return None
    roles, named = workflow_figure_roles(ws, spec), design_source(spec)
    figures = figure_references(ws, spec, LedgerView.read(ws), *_counted(ws))
    if all(any(f["roles_by_design"].get(named) == role for f in figures) for role in roles):
        return None
    series = {name: sorted(entry["quantities"])
              for name, entry in measured_deliverables(ws, spec).items()
              if entry["available"] and entry.get("quantities")
              and entry.get("axis") == {"key": "time_ps", "unit": "ps"}}
    bound = [row["deliverable"] for row in design["bindings"]]
    quantity = {row["deliverable"]: row["quantity"] for row in design["bindings"]}
    names = [*dict.fromkeys(n for n in [*bound, *series] if n in series)][:len(roles)]
    if not names:
        return None
    plots = [(n, quantity.get(n) or (None if len(series[n]) == 1 else series[n][0]))
             for n in names]
    return run_script(ctx, ScriptRequest(code=_DESIGN_FIGURES.format(plots=plots),
                                         walltime_min=2, stage="figures"))


#: the sections of a report that restate the study's record and take no part of what the
#: report call writes: a request names them by offset
RECORD_SECTIONS = ("stages", "methods", "decisions", "record")


def report_for_request(text: str, limit: int) -> tuple[str, list[dict]]:
    """A report's text as a request to the lead carries it: (the text shown, the sections
    not shown whole, each as ``report_sections`` gives it). Shown are the report's head and
    every section but those that restate the record (``RECORD_SECTIONS``); where that
    passes ``limit`` characters, the report's first page alone, with every section."""
    sections = report_sections(text)
    titles = {f"## {_TITLES[key]}" for key in RECORD_SECTIONS}
    aside = [s for s in sections if s["heading"] in titles]
    shown, at = "", 0
    for s in aside:
        shown += text[at:s["offset"]]
        at = s["offset"] + s["chars"]
    shown += text[at:]
    if len(shown) > limit:
        return text[:PAGE_CHARS], sections
    return shown, aside


def standing_request(ws, output: str) -> dict | None:
    """The ``claims`` and ``narrative`` of the report at ``output`` as the latest report call
    that wrote it gave them, each claim with its evidence, in the form the call takes: sent
    back with corrections they are that call's parameters. None where no call wrote the
    report or the one that did gave neither (the harness's draft)."""
    wrote = next((ev for ev in reversed(list(ws.ledger.events()))
                  if ev.ok and ev.tool == write_study_report.step.name
                  and any(a.role == "report" and a.path == output for a in ev.outputs)),
                 None)
    if wrote is None:
        return None
    given = StudyReportRequest(**wrote.params)
    if not given.claims and not given.narrative:
        return None
    return given.model_dump(mode="json", include={"claims", "narrative"})


def report_sections(text: str) -> list[dict]:
    """Each section of a report's ``text`` by its ``heading``, the ``offset`` its heading
    starts at and its ``chars``, so that reading a file page from an offset starts at the
    section it names."""
    starts = [m.start() for m in re.finditer(r"^## .*$", text, re.M)]
    return [{"heading": text[start:text.index("\n", start)].strip(), "offset": start,
             "chars": end - start}
            for start, end in zip(starts, [*starts[1:], len(text)], strict=True)]


def draft_report(ctx: ToolContext) -> Observation:
    """The report the harness writes once the study's deliverables are measured, before
    the lead interprets them: the design's figures drawn from the measured series
    (``design_figures``), then every fact the ledger states (the stages and their lengths,
    the measurements and contrasts, the annealing and NVE check figures, what the
    researcher accepted of the proposal's critique, where the arms part), its
    interpretation marked missing."""
    design_figures(ctx)
    return write_study_report(ctx, StudyReportRequest(), drafted=True)


def study_report_gate(ctx: ToolContext, params: StudyReportRequest):
    from pathlib import PurePosixPath

    checked = ["inside_the_study", "claims_within_evidence", "guided_design_complete"]
    if PurePosixPath(params.output).name != params.output or not params.output.endswith(".md"):
        return [Precondition(
            id="REPORT_OUTPUT_NOT_IN_STUDY",
            message=f"{params.output!r}: the report is a .md file in the study's own directory",
            suggestion="give a file name such as report.md")], checked
    held = claim_findings(ctx.workspace, params.claims) if params.claims else []
    return [*held, *workflow_requirements(ctx.workspace, params.claims),
            *unmeasured_deliverables(ctx.workspace)], checked


def unmeasured_deliverables(ws) -> list[Finding]:
    """A note for each deliverable of the protocol, under an approved mandate, that
    no call has measured as it stands though its stage has a collected run: a report written
    then would state the study without it. A property measured as another definition, or
    not over the stage's latest collected run as it stands (``off_run``), is still owed. A
    measurement tried and failed since that run's last collection is on the record for the
    report to state, and a deliverable over a stage never run is left to the report's own
    account of what the study did not reach."""
    from myrmidon.core.mandate import approvals
    from myrmidon.core.stage_run import StageRunError

    signed = approvals(ws)
    spec = read_protocol(ws)
    if not signed or spec is None:
        return []
    view = LedgerView.read(ws)
    digests = {a.digest for a in signed}
    since = min((a.timestamp for a in signed if a.timestamp), default=None)
    out = []
    for name, d in spec.observables.items():
        try:
            run = StageRun.of(ws, d.over) if d.over else None
        except StageRunError:
            run = None
        if run is None or run.status != "collected":
            continue
        ev = deliverable_measurement(name, d, view.events, digests, since)
        stated = measured_of(ev) if ev is not None else {}
        if ev is not None and not (d.property and (
                stated.get("observable_digest", d.digest()) != d.digest()
                or off_run(run, stated, ev.event_id, view.order))):
            continue
        collected = view.order.get(run.segments[-1].collection, -1)
        if any(not e.ok and e.kind == "call" and not e.params.get("job_id")
               and view.order[e.event_id] > collected and (
                e.params.get("deliverable") == name and e.mandate in digests if d.property
                else e.tool == d.tool and since is not None and e.timestamp >= since)
               for e in view.events):
            continue
        out.append(Finding(
            id="DELIVERABLE_UNMEASURED",
            message=f"deliverable {name!r} is over stage {d.over}, which ran, and nothing "
            "measured its run as it stands under the approved mandate",
            suggestion=f"measure deliverable {name!r} with "
            f"observable_measure(deliverable={name!r}) before writing the report"))
    return out


def _chain(spec: SimulationSpec, name: str) -> list[str]:
    """The stages a stage continues from, nearest first."""
    out, at = [], spec.starts_from(name)
    while at is not None and at.name not in out:
        out.append(at.name)
        at = spec.starts_from(at)
    return out


def starts_made(spec: SimulationSpec, comp, starts: list) -> str:
    """How a comparison's starts were made, in words: from one prepared configuration each
    with its own velocities, or each its own conformer; and for each start the classical
    dynamics only it ran (a stage no other start's chain holds), which is the separate
    equilibration its velocities were given."""
    kinds = {s.independence for s in starts}
    n = len(starts)
    if kinds == {"independent_conformer"}:
        return f"{n} starts, each an independent conformer"
    if "independent_conformer" in kinds:
        return (f"{n} starts, {sum(s.independence == 'independent_conformer' for s in starts)}"
                " of them independent conformers and the others from a shared configuration")
    arm = comp.arms[0]
    chains = {s.id: {s.stages[arm], *_chain(spec, s.stages[arm])} for s in starts}
    apart = {sid: sum(spec.stage(name).duration_ps or 0 for name in held
                      if all(name not in other for oid, other in chains.items() if oid != sid)
                      and spec.stage(name).regime == "mm"
                      and spec.stage(name).kind == "molecular_dynamics")
             for sid, held in chains.items()}
    made = (f"{n} starts from one prepared configuration, each with its own velocities"
            if kinds == {"velocity_seed"} else f"{n} starts that share one configuration")
    return made + (" and separate classical dynamics of " + ", ".join(
        f"{ps:g} ps at {sid}" for sid, ps in apart.items() if ps) if any(apart.values())
                   else "")


def spread_words(spread: dict, unit: str = "") -> str:
    """One spread (``metrics.start_spread``) as a phrase: mean, standard deviation, range, n."""
    if not spread["n"]:
        return "no value"
    std = f"{spread['std']:.4g}" if spread["std"] is not None else "n/a"
    return (f"mean {spread['mean']:.4g}{unit}, sd {std}, range {spread['min']:.4g} to "
            f"{spread['max']:.4g}, n={spread['n']}")


def start_lineage(spec: SimulationSpec, stages: list[str], arms: list[str]) -> dict:
    """Where the arms of one start part, as the protocol's ``starts_from`` chains state it:
    ``branches_from``, the latest stage every arm continues from ("" where none is shared),
    and ``conditioning``, by arm, the stages it alone ran after that one and before the
    stage it is measured on."""
    chains = [_chain(spec, stage) for stage in stages]
    branch = next((name for name in chains[0] if all(name in c for c in chains[1:])), "")
    return {"branches_from": branch, "conditioning": {
        arm: list(reversed(c[:c.index(branch)] if branch else c))
        for arm, c in zip(arms, chains, strict=True)}}


def comparison_rows(cid: str, drawn: dict) -> tuple[list[str], list]:
    """(the lines, their values) of one comparison as its evidence bears it out
    (``drawn``, of ``comparison_evidence``): its sentence; each completed start's two arm
    values, each with the window its measurement sampled; the starts attempted, completed
    and incomplete, and the stages whose run failed. An arm's value is one a measurement
    recorded, in the unit it states: its ``quantity`` is its start, its label its arm and
    its event the one that measured it. A start's signed difference and their mean are
    values of step ``contrast:<comparison>``, of no single event."""
    from myrmidon.core.observation import ReportValue

    unit = drawn["unit"]
    cells = {(a["start"], a["arm"]): a for a in drawn["arms"]}
    values: list = []

    def said(arm: str, value: float, start: str) -> str:
        values.append(ReportValue(step=f"comparison:{cid}", label=arm, value=value, unit=unit,
                                  quantity=start, event=cells[start, arm]["event"], file=""))
        window = cells[start, arm]["window"]
        return f"{value:.4g}" + (f" over {window['start_ps']:g} to {window['end_ps']:g} ps"
                                 if window else "")

    starts = []
    for p in drawn["per_start"]:
        kind = p["independence"].replace("_", " ")
        starts.append(f"{p['start']}" + (f" ({kind})" if kind != "independent conformer" else "")
                      + " " + ", ".join(f"{arm} {said(arm, p[arm], p['start'])}"
                                        for arm in drawn["contrast_arms"]))
        values.append(ReportValue(step=f"contrast:{cid}", label="contrast",
                                  unit=p.get("unit", unit),
                                  value=p["contrast"], quantity=p["start"], event="", file=""))
    if drawn["mean_contrast"] is not None:
        values.append(ReportValue(step=f"contrast:{cid}", label="mean_contrast", unit=unit,
                                  value=drawn["mean_contrast"], event="", file=""))
    parted = [f"{start} from {p['branches_from'] or 'no shared stage'}" + "".join(
        f", {arm} alone after it ran {', '.join(ran)}" for arm, ran in p["conditioning"].items()
        if ran) for start, p in drawn.get("lineage", {}).items()]
    return [f"- comparison `{cid}`: {drawn['statement']}",
            *(["- per start: " + "; ".join(starts)] if starts else []),
            *(["- where the arms part: " + "; ".join(parted)] if parted else []),
            *([f"- spread of each arm across its starts ({drawn['starts_made']}): " + "; ".join(
                f"{arm} {spread_words(spread, ' ' + unit if unit else '')}"
                for arm, spread in drawn["arm_spread"].items())]
              if any(sp["n"] > 1 for sp in drawn["arm_spread"].values()) else []),
            f"- starts: {drawn['attempted_starts']} attempted, {drawn['completed_starts']} "
            f"completed; incomplete: {', '.join(drawn['incomplete_starts']) or 'none'}; "
            f"failed runs: {', '.join(drawn['failed_runs']) or 'none'}"
            + ("; arms in different units, so no contrast: "
               + ", ".join(drawn["mixed_unit_starts"]) if drawn["mixed_unit_starts"]
               else "")], values


def claim_results(ws, claims: list[ClaimVerdict], evidence: dict[str, dict]) -> list[dict]:
    """What the harness states of each claim's typed evidence, in the claims' order, for
    the report and its record alike: an observation as its measurement bears it out
    (``observation_evidence``), a contrast by its comparison's sentence (``evidence``, of
    ``comparison_evidence``), each beside the approved criteria that govern its evidence
    kind and stage (``criteria``, by name) and the measured facts those criteria are read
    against (``measured``): an observation's effective samples; a contrast's completed and
    independent starts, how many of its completed contrasts are positive, negative and
    zero and how many starts are incomplete, whether they share one strict sign, each start's
    shorter over longer sampled window and each contrasted arm's effective samples. The
    claim-wide criteria stand at claim level; ``controls`` states, per start and contrasted
    arm (``start/arm``) or for the observed state, the upstream evidence of its own stage's
    lineage (``lineage_controls``): the stage criteria of each stage it followed and the
    nearest earlier stage of its regime that holds a temperature, with what was measured
    there, or where the walk stopped at another regime. A claim
    with neither states nothing. The words a model wrote of the claim are no part of it,
    and nothing here says whether a fact meets a criterion."""
    spec = read_protocol(ws) or SimulationSpec()
    view = LedgerView.read(ws)
    digests, since = _counted(ws)
    runs: dict[str, list[StageRun]] = {}
    for done in StageRun.all(ws):
        runs.setdefault(done.stage, []).append(done)
    out, shared = [], {}  # ``shared``: what each claim's upstream walk reads alike
    for at, c in enumerate(claims):
        cid = c.comparison or getattr(c.evidence, "comparison", "")
        kind = getattr(c.evidence, "kind", "")
        stage = getattr(c.evidence, "stage", None)
        governing = spec.criteria.governing(spec.stage(stage),
                                            kind or "contrast") if spec.criteria else {}
        criteria = {name: held.value for name, held in governing.items()}
        if kind == "within_state":
            observed = observation_evidence(ws, spec, view, digests, since, c.evidence)
            out.append({"claim": at, **observed, "criteria": criteria,
                        "measured": {"effective_samples": observed["effective_samples"]},
                        "controls": {c.evidence.state: lineage_controls(
                            ws, spec, view, runs, stage, shared)}})
        elif cid in evidence:
            drawn = evidence[cid]
            out.append({"claim": at, "kind": "contrast", "comparison": cid,
                        "statement": drawn["statement"],
                        "reading": getattr(c.evidence, "reading", "conformers"),
                        "criteria": criteria, "measured": {
                            **{k: drawn[k] for k in ("completed_starts", "independent_starts",
                                                     "positive_starts", "negative_starts",
                                                     "zero_starts", "consistent_direction",
                                                     "window_ratio")},
                            "incomplete_starts": len(drawn["incomplete_starts"]),
                            "effective_samples": {
                                f"{a['start']}/{a['arm']}": a["effective_samples"]
                                for a in drawn["arms"] if a["arm"] in drawn["contrast_arms"]
                                and a["value"] is not None}},
                        "controls": {f"{a['start']}/{a['arm']}": a["controls"]
                                     for a in drawn["arms"]
                                     if a["arm"] in drawn["contrast_arms"]}})
    return out


def answer_rows(claims: list[ClaimVerdict], evidence: dict[str, dict],
                results: list[dict] = ()) -> tuple[list[str], list]:
    """(the Answer lines, their values): each claim as a block of a few lines, the primary
    ones first — the claim and its status, what its comparison's evidence bears out
    (``comparison_rows``; a comparison's rows, values and upstream evidence are stated once,
    under the first claim that cites it, which each later one names) or its observation's
    sentence (``results``, of ``claim_results``), the approved criteria that govern its
    evidence and the measured facts beside them, each arm's or state's upstream evidence
    (``control_words``), the deliverables it rests on, then its
    scope, competing explanation, next test and caveats where given."""
    lines, values, seen = [], [], {}
    observed = {r["claim"]: r["statement"] for r in results if r["kind"] == "within_state"}
    judged = {r["claim"]: "; ".join(f"{name} = {criterion_value(value)}" for name, value in
                                    r["criteria"].items()) or "no approved criterion"
              for r in results}

    def fact(value) -> str:
        if isinstance(value, dict):
            return ", ".join(f"{key} {fact(v)}" for key, v in value.items()) or "none"
        if isinstance(value, float):
            return f"{value:.3g}"
        return "not estimated" if value is None else criterion_value(value)

    measured = {r["claim"]: "; ".join(f"{name} = {fact(value)}"
                                      for name, value in r["measured"].items())
                for r in results}
    upstream = {r["claim"]: "; ".join(f"{held}: {control_words(controls)}"
                                      for held, controls in r.get("controls", {}).items())
                for r in results}
    for at, c in sorted(enumerate(claims), key=lambda found: found[1].kind != "primary"):
        lines.append(f"**{' '.join(c.claim.split())}** — {c.status}"
                     + (f" ({c.kind})" if c.kind != "primary" else ""))
        cid = c.comparison or getattr(c.evidence, "comparison", "")
        first = seen.get(cid)
        if first is not None:
            lines.append(f"- evidence: as stated under \"{' '.join(first.claim.split())}\"")
        elif cid in evidence:
            rows, stated = comparison_rows(cid, evidence[cid])
            lines += rows
            values += stated
            seen[cid] = c
        lines += [f"- {label}: {' '.join(text.split())}" for label, text in (
            ("observed", observed.get(at, "")), ("approved criteria", judged.get(at, "")),
            ("measured", measured.get(at, "")),
            ("upstream", "" if first is not None else upstream.get(at, "")),
            ("reading", "the spread across the starts as they were made, not a variation "
             "between conformers" if getattr(c.evidence, "reading", "") == "start_spread"
             else ""),
            ("rests on", ", ".join(c.deliverables)), ("scope", c.scope),
            ("competing explanation", c.competing_explanation), ("next test", c.next_test),
            ("caveats", "; ".join(c.caveats))) if text]
        lines.append("")
    return lines[:-1], values


CALIBRATION_GUIDE = 'skill_lookup(skill="force-matching")'


def execution_digest(ctx: ToolContext, operator_events=(), *, compact=True) -> dict:
    """The report's measured quantities, plus the outstanding work and its sources."""
    from myrmidon.core.mandate import read_mandate

    ws = ctx.workspace
    mandate = read_mandate(ws)
    if mandate is None:
        return {}
    spec = read_protocol(ws) or SimulationSpec()
    record = mandate_report(ctx, mandate)[2]
    view = LedgerView.read(ws)
    record["runs"] = [
        {"run_id": run.run_id, "stage": run.stage, "status": run.status,
         "segments": [{"submission": seg.submission, "collection": seg.collection}
                      for seg in run.segments]} for run in StageRun.all(ws, include_failed=True)]
    record["scripted_deliverables_owed"] = [
        name for name, d in spec.observables.items() if not d.property
        and not record["deliverables"].get(name, {}).get("event")]
    record["open_findings"] = [
        {"stage": stage.name, "source_stage": source, **finding.model_dump(mode="json")}
        for stage in spec.stages for source, finding in open_findings(view, spec, stage.name)]
    record["operator_events"] = [eid for eid in operator_events if eid in view.by_id]
    record["figures"] = figure_references(ws, spec, view, *_counted(ws))
    # Keep the identities and exceptional arms when a comparison spans many starts.
    # The full standard report is reproducible from the referenced ledger events.
    for comparison in record.get("claim_evidence", {}).values():
        rows = comparison["arms"]
        if compact and len(rows) > 24:
            comparison["arm_events"] = {r["stage"]: r["event"] for r in rows}
            comparison["arms"] = [r for r in rows if r["reason"] or r["value"] is None
                                  or comparison["window_ratio"].get(r["start"], 1) != 1
                                  or (r["controls"]["control"] or {}).get("reason")
                                  or r["controls"]["stopped_at"]]
            comparison["detail_source"] = "myrmidon.ledger.jsonl"
    return record


#: the most characters the execution digest takes in brief (``digest_summary``), as JSON
DIGEST_SUMMARY_CHARS = 20_000
#: the most characters of one text the brief keeps
BRIEF_TEXT = 200
#: the most rows of a section the brief starts from (its stages, deliverables, comparisons),
#: and the most of a list within a row (a comparison's arms, a deliverable's quantities)
BRIEF_ROWS, BRIEF_NESTED = 40, 4
#: the levels of a section the brief starts from: a section of rows whose fields hold lists
#: of mappings (a deliverable's quantities and their statistics)
BRIEF_DEPTH = 5
#: the characters of a SHA-256 digest as the digest states one
SHA256_HEX = "0123456789abcdef"


def _brief(value, depth: int, rows: int, head: bool = True):
    """``value`` kept down to ``depth`` levels: a text cut at ``BRIEF_TEXT`` characters, a
    SHA-256 digest left out of a mapping, the first ``rows`` rows of a section (``head``: a
    list, or a mapping by name) and the first ``BRIEF_NESTED`` of a list within it, with
    the count of the rest; below ``depth`` a mapping or a list is its count."""
    if isinstance(value, str):
        return value if len(value) <= BRIEF_TEXT else value[:BRIEF_TEXT - 1] + "…"
    if not isinstance(value, dict | list):
        return value
    if depth <= 0:
        return f"{len(value)} {'entries' if isinstance(value, dict) else 'rows'}"
    if isinstance(value, list):
        kept = [_brief(item, depth - 1, BRIEF_NESTED, False) for item in value[:rows]]
        return kept + ([f"{len(value) - rows} more rows"] if len(value) > rows else [])
    entries = [(key, item) for key, item in value.items()
               if not (isinstance(item, str) and len(item) == 64
                       and not item.strip(SHA256_HEX))]
    shown = entries[:rows] if head else entries
    kept = {key: _brief(item, depth - 1, BRIEF_NESTED, False) for key, item in shown}
    if len(shown) < len(entries):
        kept["more"] = f"{len(entries) - rows} more entries"
    return kept


#: the sections of the execution digest a report's own text states row by row (its stages
#: and checks, its results): a request that holds the report whole leaves them out of the
#: digest in brief
REPORT_STATES = ("stages", "deliverables")


def digest_summary(record: dict, stated: tuple[str, ...] = ()) -> dict:
    """The execution digest (``execution_digest``) in brief, at most about
    ``DIGEST_SUMMARY_CHARS`` characters as JSON: every section by its name, kept as far as
    the bound allows (``_brief``), the largest shortened first, by its rows and then by its
    levels; and ``section_chars``, the characters each section takes whole, which
    ``study_ledger`` (what="digest") returns. A section named in ``stated`` is given by its
    size alone: the text it is sent with states it."""
    import json

    kept = {name: [BRIEF_DEPTH, BRIEF_ROWS] for name in record if name not in stated}
    while True:
        brief = {name: _brief(record[name], *kept[name]) for name in kept}
        sizes = {name: len(json.dumps(value, default=str)) for name, value in brief.items()}
        shorter = [name for name in kept if kept[name][0] > 0]
        if sum(sizes.values()) <= DIGEST_SUMMARY_CHARS or not shorter:
            break
        largest = kept[max(shorter, key=sizes.get)]
        if largest[1] > BRIEF_NESTED:
            largest[1] //= 2
        else:
            largest[0] -= 1
    brief["section_chars"] = {name: len(json.dumps(value, default=str))
                              for name, value in record.items()}
    return brief


def review_snapshot(ctx: ToolContext, checkpoint: Literal["pre_spend", "post_analysis"]
                    ) -> dict:
    """What an independent review of the study at ``checkpoint`` is a review of, read and
    never written:

    - ``digest``: the SHA-256 of ``evidence``, which is the protocol file's hash, the
      mandate's digest and the guided design as stated (before an approval too); and for
      ``post_analysis`` also every run of a stage, every measuring event that counts, each
      figure's bytes and the report files' bytes. A measurement made, a report written
      again or a figure replaced gives another digest; a call that reads the study, or
      records what a review said, gives the same.
    - ``guided``, ``design``: whether the protocol states a guided design, an active-site
      or a calibration one (``SimulationSpec.guided_design``), or was built from a spec
      and runs no stage (a study whose workflow stopped before any stage), and the active-site
      design as it resolves (``resolved_design``), None without one.
    - ``report``: the latest report a call wrote, with its ``path``, its ``files`` by
      their bytes as they stand, and its ``status``: ``absent``; ``changed`` where a file
      is not the bytes that call wrote; ``stale`` where a run was collected, a measurement
      made or a figure saved after it, or its design is not the protocol's; ``draft``
      where the harness wrote it with its interpretation missing (``draft_report``);
      ``held`` where its claims are refused by the gate that report writing passes
      (``study_report_gate``, the refusals' ids in ``findings``); else ``current``.
    - ``figures``: each figure that stands as an artifact (``figure_references`` with no
      ``reason``): its ``path`` in the study, ``type``, ``sha256``, ``role`` and what it
      ``shows``.
    - ``criteria``: the criteria set the claims are judged against, as the protocol holds
      it (``SimulationSpec.criteria``), None without one; the digest binds it where the
      protocol states one, and a study without one has the digest it had before criteria
      existed.
    - ``calibration``: under a calibration design, its evidence as it stands
      (``calibration_evidence``: the measurements, the criteria table and the decision
      recorded on the candidate), None without one; for ``post_analysis`` the digest also
      binds every dataset, revision and frozen evaluation the ledger records, the frozen
      bundle's manifest and the files of it that changed; the decision is bound with the
      study's decisions.
    - ``workflow_findings``: the record of the workflow of the design's kind
      (``workflow_rows``), None without one; for ``post_analysis`` the digest binds it
      whole, so the referee reviews the measurements and references the report states."""
    import hashlib
    import json

    from myrmidon.core.artifacts import sha256_file
    from myrmidon.core.mandate import read_mandate
    from myrmidon.core.study_spec import workflow
    from myrmidon.core.workspace import PROTOCOL_FILE

    ws = ctx.workspace
    spec = read_protocol(ws) or SimulationSpec()
    view = LedgerView.read(ws)
    digests, since = _counted(ws)
    mandate = read_mandate(ws)
    design = resolved_design(spec)
    figures = figure_references(ws, spec, view, digests, since)
    measuring = recorded_measurements(view.events, digests, since)
    written = next((ev for ev in reversed(view.calls)
                    if ev.ok and ev.tool == write_study_report.step.name), None)
    report = {"status": "absent", "path": "", "files": {}, "findings": []}
    if written is not None:
        wrote = {a.path: a.sha256 for a in written.outputs if a.role == "report"}
        files = {path: sha256_file(ws.root / path) if (ws.root / path).is_file() else ""
                 for path in wrote}
        name = next((path for path in wrote if path.endswith(".md")), "")
        report |= {"path": name, "files": files}
        try:
            record = json.loads((ws.root / name).with_suffix(".json").read_text())
        except (OSError, ValueError):
            record = {}
        later = view.events[view.order[written.event_id] + 1:]
        evidence_ids = ({ev.event_id for ev in measuring}
                        | {ev.event_id for ev in view.collections.values()}
                        | {f["event"] for f in figures})
        if files != wrote or not name:
            report["status"] = "changed"
        elif (any(ev.event_id in evidence_ids for ev in later)
              or record.get("design") != design):
            report["status"] = "stale"
        elif record.get("interpretation") == INTERPRETATION_MISSING:
            report["status"] = "draft"
        else:
            refused = [f for f in study_report_gate(ctx, StudyReportRequest(
                claims=record.get("claims", []), output=name))[0] if f.severity == "block"]
            report |= {"status": "held" if refused else "current",
                       "findings": [f.id for f in refused]}
    evidence = {"checkpoint": checkpoint, "protocol_sha256": file_hash(ws, PROTOCOL_FILE) or "",
                "mandate_digest": mandate.digest if mandate is not None else "",
                "design": spec.guided_design()}
    if spec.criteria:  # bound only where stated, so a study without one keeps its digest
        evidence["criteria"] = spec.criteria.model_dump(mode="json")
    scored = calibration_evidence(ws, spec, view.events, since)
    if checkpoint == "post_analysis":
        evidence |= {"runs": [run.run_id for run in StageRun.all(ws, include_failed=True)],
                     "collections": [e.event_id for e in view.collections.values()],
                     "decisions": [r["event"] for r in decision_rows(view.events)[1]],
                     "measurements": [ev.event_id for ev in measuring],
                     "figures": {f["path"]: f["sha256"] for f in figures},
                     "report": report["files"]}
    if checkpoint == "post_analysis" and scored is not None:
        from myrmidon.core.fitting import DatasetSummary, FitSummary, FrozenEvaluationSummary

        final = scored["final_force_evaluation"]
        evidence["calibration"] = {
            "results": [ev.event_id for ev in view.events if isinstance(
                ev.result, DatasetSummary | FitSummary | FrozenEvaluationSummary)],
            "bundle_manifest_sha256": final.get("bundle_manifest_sha256", ""),
            "bundle_changed": final.get("bundle_changed", [])}
    from myrmidon.core.mandate import approved_protocol, holding, why_not_holding
    from myrmidon.execution.jobs import collection_recorded, existing_jobstore
    from myrmidon.orchestration.protocol import workflow_design_blocker

    held = holding(ws)
    blocker = (workflow_design_blocker(spec, approved_protocol(ws, held)) if held
               else why_not_holding(ws))
    store = existing_jobstore(ws)
    jobs = store.list() if store else []
    latest = {r.stage: r for r in run_positions(view, jobs)}
    pending = [j.job_id for j in jobs if not j.meta.get("rejected") and (
        not j.state.terminal or j.meta.get("event_id") not in view.collections
        and not collection_recorded(ws, j))]
    outstanding = (bool(pending)
                   or any(s.name not in latest or latest[s.name].state != "collected, unmeasured"
                          for s in spec.stages) or bool(unmeasured_deliverables(ws))
                   or bool(scored and not scored["final_force_evaluation"]))
    if checkpoint == "post_analysis":
        evidence["outstanding_jobs"] = pending
    answers = workflow(spec.workflow.kind) if spec.workflow is not None else None
    guides = [guide for guide in (answers.guide if answers is not None else "",
                                  CALIBRATION_GUIDE if spec.force_matching is not None else "")
              if guide]
    funded = [(j.submitted_at, j.meta["mandate"]) for j in jobs
              if j.meta.get("mandate") in digests - {""}]
    funded += [(ev.timestamp.isoformat(), ev.mandate) for ev in view.events
               if ev.mandate in digests - {""} and ev.event_id in view.collections]
    original = min(funded, default=("", ""))[1]
    begun = bool(original) or bool(digests - {""} and any(
        since and ev.timestamp >= since for ev in view.collections.values()))
    if checkpoint == "post_analysis" and design is not None and spec.force_matching:
        evidence["figure_roles"] = {f["event"]: f["roles_by_design"] for f in figures}
    _, screened, kind = workflow_rows(ws, spec, view.events, digests, since)
    if checkpoint == "post_analysis" and screened:  # the whole record the referee reads
        evidence[kind] = screened
    return {"checkpoint": checkpoint, "guides": guides,
            "approval": held.digest if held and not blocker else "", "execution_begun": begun,
            "work_outstanding": outstanding,
            "execution_approval": original,
            "approval_blocker": blocker,
            "live_job_ids": [j.job_id for j in store.list(pending_only=True)] if store else [],
            "digest": hashlib.sha256(json.dumps(evidence, sort_keys=True).encode()).hexdigest(),
            # a study its spec built that runs no stage has nothing a design would guide
            "guided": evidence["design"] is not None or (
                not spec.stages and pinned_spec(ws) is not None),
            "design": design, "report": report,
            "figures": [{k: f[k] for k in ("path", "type", "sha256", "role",
                                           "roles_by_design", "shows")}
                        for f in figures if not f["reason"]],
            "calibration": scored, "workflow_findings": screened or None,
            "criteria": evidence.get("criteria"), "evidence": evidence}


def review_digests(snapshot: dict) -> tuple[str, ...]:
    """The digests a review of the study as ``snapshot`` states it may carry: its own, and
    where its protocol states no criteria set, the digest of the same evidence with the
    criteria bound as null, as a study without one was digested for a while."""
    import hashlib
    import json

    if "criteria" in snapshot["evidence"]:
        return (snapshot["digest"],)
    null = json.dumps(snapshot["evidence"] | {"criteria": None}, sort_keys=True)
    return snapshot["digest"], hashlib.sha256(null.encode()).hexdigest()


@recorded("study_report", contract=Contract(produces=(Produces("report"),)))
def write_study_report(ctx: ToolContext, params: StudyReportRequest, *,
                       drafted: bool = False) -> Observation:
    """The study's report written from its trace, with its data as report.json beside it:
    every value the harness's, read from the ledger, the caller's prose per section after
    it; what the harness states of each claim's evidence (``claim_results``) in the Answer
    and the record alike; under a guided design, that design as it resolves and each
    figure's role, and under a calibration design each figure's role. ``drafted``: the
    harness's own draft (``draft_report``), its facts alone, written whatever the claims'
    gate holds, its interpretation stated missing in the Answer and the record."""
    if drafted:
        params = StudyReportRequest(output=params.output,
                                    narrative={"answer": INTERPRETATION_MISSING_TEXT})
    else:
        precheck(ctx, study_report_gate(ctx, params)[0])
    import json

    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.mandate import read_mandate
    ws = ctx.workspace
    mandate = read_mandate(ws)
    path = ws.root / params.output
    sidecar = path.with_suffix(".json")
    sections, values, record = (mandate_report(ctx, mandate, sidecar.name)
                                if mandate is not None else ledger_report(ctx, sidecar.name))
    drawn = record.get("claim_evidence", {})
    results = claim_results(ws, params.claims, drawn)
    sections["answer"], answered = answer_rows(params.claims, drawn, results)
    values += answered
    spec = read_protocol(ws)
    if spec is not None and (spec.workflow or spec.force_matching) is not None:
        roles = {f["path"]: f["role"] for f in figure_references(
            ws, spec, LedgerView.read(ws), *_counted(ws))}
        design = resolved_design(spec)
        if design is not None:
            record["design"] = design
        record["figures"] = [{**f, "role": roles.get(f["path"], "")}
                             for f in record["figures"]]
    chemistry = harvest_chemical_state(ws)
    if not chemistry.is_empty():
        sections["methods"] += chemistry.markdown_lines()
        record["chemical_state"] = chemistry.model_dump(exclude_defaults=True)
    text = render_sections(sections, params.narrative)
    path.write_text(text)
    sidecar.write_text(json.dumps(
        {**record, "claims": [c.model_dump() for c in params.claims],
         **({"claim_results": results} if results else {}),
         **({"interpretation": INTERPRETATION_MISSING} if drafted else {}),
         "values": [v.model_dump() for v in values]},
        indent=1, sort_keys=True, default=str) + "\n")
    own = list(narrative_sections(params.narrative)[1])
    report, data = ws.relpath(path), ws.relpath(sidecar)
    return Observation(
        ok=True,
        summary=f"report written to {report}, its data to {data}: {len(values)} parsed "
        "value(s)" + (f"; your section(s) {', '.join(own)} follow the report's" if own else ""),
        path=report, data_path=data,
        artifacts=[ArtifactRef.from_path(path, "report", ws.root),
                   ArtifactRef.from_path(sidecar, "report", ws.root)],
        values=values,
        quiet={"values"},  # every value is in the report written
    )
