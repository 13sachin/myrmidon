"""A study report from the ledger alone: what ran, with what, under which
findings, producing which artifacts, at what cost. Nothing here comes
from a transcript or a model — every line is a ledger event or a job record."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from myrmidon.core.contracts import Contract, Produces
from myrmidon.core.lineage import named_stage
from myrmidon.core.observable import measurement_records
from myrmidon.core.observation import JobState, Observation
from myrmidon.core.provenance import ProvenanceEvent
from myrmidon.core.simulation import SimulationSpec, read_protocol
from myrmidon.core.tool import REGISTRY, ToolContext, precheck, recorded
from myrmidon.core.validation import Finding, Precondition
from myrmidon.core.workspace import Workspace
from myrmidon.engines.facts import companion_values, engine_log, is_run_log, run_values
from myrmidon.engines.reading import Reading
from myrmidon.errors import UnknownToolError
from myrmidon.execution.simulated import SimulatedBackend
from myrmidon.orchestration.chemical_state import harvest_chemical_state
from myrmidon.orchestration.position import (
    LedgerView,
    deliverable_measurement,
    measured_of,
    measures,
    run_positions,
)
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
    headline facts, the system and method, what departed from the approved mandate, and the
    record; a measurement made under the mandate that stands for no deliverable follows the
    deliverables. Every run's log facts are values in the record, not lines."""
    from myrmidon.core import mandate as mandates
    from myrmidon.core.lineage import lineage, stage_segments
    from myrmidon.core.observation import ReportValue
    from myrmidon.execution.jobs import existing_jobstore, spent_under_mandates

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
    s["stages"], stages = stage_rows(spec, staged, segments)
    s["methods"] = ["```", *method_lines(mandate, spec), "```"]
    s["decisions"], decided = decision_rows(events)

    deviations, raw = departures(mandate, spec, events, staged, signed, since, held,
                                 ran={name for ev in events if ev.event_id in lin.completed
                                      for name in lin.stages_of(ev)})
    deviations += other_envelopes(events, ctx.config.session)
    s["deviations"] = ([deviation_line(d) for d in deviations]
                       or ["none: every stage ran as approved"])
    values += [ReportValue(step=f"stage:{d['stage']}", label="never ran", value=True,
                           event="", file="") for d in deviations if d["kind"] == "never_ran"]
    booked = round(sum(float(rec.meta.get("core_h_estimate") or 0.0) for rec in runs), 3)
    spent = spent_under_mandates(ws, digests, ctx.backend, ctx.config.compute)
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
              "measurements": [{"event": ev.event_id, **m} for ev in extra
                               for m in measurement_records(measured_of(ev))],
              "stages": stages, "decisions": decided,
              "refused_or_failed_calls": raw, "deviations": deviations,
              **({"force_matching": fit_record} if fit_record else {})}
    if spec.comparisons:
        record["claim_evidence"] = comparison_evidence(ws, spec, view, *_counted(ws))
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
    return s, values, record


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
    made it, in the researcher's own words where theirs, and the basis it rests on."""
    from myrmidon.core.evidence import study_decisions

    lines, rows = [], []
    for event, d in study_decisions(events):
        who = f'researcher: "{d.said}"' if d.by == "researcher" else d.by
        cites = ", ".join(f"{r.kind} {r.ref}" for r in d.basis.references)
        lines.append(f"- {d.category}, {d.subject}: {d.choice} ({who})"
                     + (f" — {d.basis.says}" if d.basis.says else " — no basis stated")
                     + (f" [{cites}]" if cites else ""))
        rows.append({"event": event, **d.model_dump(mode="json", exclude={"result_type"})})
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
    force-matching lines at all."""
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
    return lines, record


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


def stage_rows(spec, staged, segments: dict[str, list]) -> tuple[list[str], list[dict]]:
    """(the Stage Table, its rows as report.json states them): each protocol stage's kind,
    its target against how far its latest run got over the jobs of its ``segments``, the
    facts its engine states first of such a run, and the core-hours its jobs booked."""
    from myrmidon.engines.facts import headline_values, run_reached

    lines = ["| Stage | Kind / ensemble | Target → reached | Key check | core-h |",
             "|---|---|---|---|---|"]
    rows: list[dict] = []
    for stage in spec.stages:
        jobs = [rec for name, rec in staged if name == stage.name]
        done = [rec for rec in jobs if rec.state is JobState.COMPLETED]
        kind = " ".join(x for x in (stage.kind, stage.ensemble or "",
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
            check_read = (headline_values(texts[-1], stage.kind, stage.ensemble or "",
                                          source=str(logs[-1])) if texts else Reading([]))
            checks = check_read.value
            reader_findings += [f for f in check_read.findings("run log")
                                if f not in reader_findings]
        core_h = sum(rec.meta.get("core_h_estimate") or 0.0 for rec in jobs)
        said = "; ".join(f"{label} {_fmt(v)}{' ' + unit if unit else ''}"
                         for label, v, unit in checks)
        said = "; ".join([said, *(f.message for f in reader_findings)]).strip("; ")
        lines.append(f"| {stage.name} | {kind} | {target or '—'} → {reached} | {said or '—'} "
                     f"| {_fmt(core_h)} |")
        rows.append({"stage": stage.name, "kind": kind, "target": target, "reached": reached,
                     "checks": [{"label": label, "value": v, "unit": unit}
                                for label, v, unit in checks],
                     "reader_findings": [f.model_dump(mode="json") for f in reader_findings],
                     "jobs": len(jobs), "core_h_booked": core_h,
                     # read from runs nothing ran: every number of them is invented
                     "synthetic": any(rec.backend == SIMULATED for rec in done)})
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


def deliverable_record(d, ev, parameters_from: str = "") -> dict:
    """A deliverable as report.json states it: its property, its stage and the parameter set
    that stage runs on, what measured it — the quantities, the digest of the Observable they
    are of and the frames they are over — and the atoms each side named resolved to: the
    selection file's SHA-256 under ``of``, the manifest they were resolved in."""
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
            **({"of": {name: s["sha256"] for name, s in selections.items()},
                "manifest": next(iter(selections.values()))["manifest"]} if selections else {})}


def deliverable_rows(spec, events, digests, since) -> tuple[list[str], list, dict]:
    """(the Deliverables Table, its values, each deliverable as report.json states it): each
    deliverable's quantities with the statistics the measurement that read them stated, from
    its ledger event; NOT measured where no event under an approved revision did. A
    deliverable stated as a call of its own states no single number: its row says the call
    was made. Nothing is recomputed here."""
    from myrmidon.core.observation import ReportValue

    lines = ["| Deliverable | Stage | Result | Unit |", "|---|---|---|---|"]
    values: list[ReportValue] = []
    record: dict = {}
    for name, d in spec.observables.items():
        ev = deliverable_measurement(name, d, events, digests, since)
        source = parameter_source(spec, d)
        record[name] = deliverable_record(d, ev, source)
        over = (d.over or "—") + (f", parameters from {source}" if source else "")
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


#: the fewest uncorrelated samples a mean rests on for a claim to call it supported or
#: refuted: below it the statistical inefficiency itself is too poorly estimated to trust
FEWEST_EFFECTIVE_SAMPLES = 10.0
#: the fewest independent-conformer starts a primary claim on a comparison rests on to be
#: called supported or refuted: one start cannot tell the arms' effect from its conformer's
FEWEST_INDEPENDENT_STARTS = 2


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
        "the way, which the comparison's starts are not held to")
    comparison: str = Field(default="", exclude_if=lambda v: not v, description="the protocol "
                            "comparison this claim draws, by its name: the claim then "
                            "rests on that comparison's per-start measurements")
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
    with the stage that raised it: the warn and block findings, and those that hold claims,
    the latest collection and the latest inspection of each stage left. The walk goes back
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


def _stage_findings(view: LedgerView, stage: str) -> list[Finding]:
    """The unaccepted findings of the latest collection and the latest inspection of
    ``stage``'s runs, as :func:`open_findings` reads them."""
    from myrmidon.core.evidence import study_decisions

    submitted = {e.event_id for e in view.calls if named_stage(e) == stage}
    collected = [c for sub, c in view.collections.items() if sub in submitted]
    inspected = [e for e in view.calls if any(a.role == "inspection" for a in e.outputs)
                 and _stage_of_inspection(e) == stage]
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
                  if (f.severity in ("warn", "block") or f.holds_claims)
                  and f.id not in later]
    return found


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


def _arm_measurement(spec: SimulationSpec, events, counted, digests, since, observable: str,
                     arm: str, start: str, stage: str) -> tuple[str, list[dict]] | None:
    """(the event, its quantities) of the latest counted measurement of one arm of one
    matched start, over ``stage``: of the protocol deliverable over that stage named
    ``<observable>_<arm>_<start>`` or ``<observable>``; else of a recorded measurement
    named ``<observable>_<arm>_<start>`` that states that stage or none, or named
    ``<observable>`` over that stage. None when nothing measured it."""
    named = f"{observable}_{arm}_{start}"
    for name in (named, observable):
        d = spec.observables.get(name)
        if d is not None and d.over == stage and (ev := deliverable_measurement(
                name, d, events, digests, since)) is not None:
            return ev.event_id, measured_of(ev).get("quantities", [])
    for ev in reversed(counted):
        for m in measurement_records(measured_of(ev)):
            over = m.get("stage") or ""
            if ((m.get("property") == named and over in ("", stage))
                    or (m.get("property") == observable and over == stage)):
                return ev.event_id, m.get("quantities", [])
    return None


def comparison_evidence(ws, spec: SimulationSpec, view: LedgerView, digests: set[str],
                        since) -> dict[str, dict]:
    """Each of the protocol's comparisons as the ledger bears it out, by name: the contrast
    between its two arms at every matched start (``myrmidon_study.metrics.paired_contrasts``:
    the starts attempted, completed and incomplete, each completed start's two recorded
    values and their difference, how many are independent conformers, whether the contrasts
    agree in sign, and why no interval across starts is stated), with the comparison's
    observable, competing explanation and smallest effect that matters. No statistic over
    the starts is stated: a mean contrast or an interval is a measurement a script records.
    ``arms`` states what each number rests on: per start and arm, its stage, how
    that stage's latest run stands (``not run``, ``completed``, ``failed``, or the state of
    a run not yet collected), the measuring event, its value (the one quantity's ``mean``,
    else ``value``) in the unit that measurement states, and effective samples; ``unit`` is
    the one unit every valued arm states, "" where they state several. An arm whose
    stage's latest run failed, or that nothing measured as one such number, has no value,
    so its start is incomplete; the stages whose latest run failed are ``failed_runs``. A
    start whose two contrasted arms state different units has no contrast and is
    incomplete too (``mixed_unit_starts``): unlike quantities are not differenced.
    Nothing is recomputed from a run's files."""
    from myrmidon.execution.jobs import existing_jobstore
    from myrmidon_study.metrics import paired_contrasts

    store = existing_jobstore(ws)
    standing = {"collected, failed": "failed", "collected, unmeasured": "completed"}
    runs = {run.stage: standing.get(run.state, run.state)
            for run in run_positions(view, store.list() if store else [])}
    counted = recorded_measurements(view.events, digests, since)
    out: dict[str, dict] = {}
    for cid, comp in spec.comparisons.items():
        rows, arms = [], []
        for start in comp.matched_starts:
            row = {"start": start.id, "independence": start.independence}
            for arm in comp.arms:
                stage = start.stages[arm]
                run = runs.get(stage, "not run")
                found = _arm_measurement(spec, view.events, counted, digests, since,
                                         comp.observable, arm, start.id, stage)
                stated = [(v, s.get("effective_samples"), (q.get("units") or {}).get(
                    "mean" if "mean" in s else "value", q.get("unit") or ""))
                          for q in (found[1] if found else [])
                          for s in [q.get("statistics", {})]
                          if (v := s.get("mean", s.get("value"))) is not None]
                value, samples, unit = (stated[0] if len(stated) == 1 and run != "failed"
                                        else (None, None, ""))
                row[arm] = value
                arms.append({"start": start.id, "arm": arm, "stage": stage, "run": run,
                             "event": found[0] if found else "", "value": value,
                             "unit": unit, "effective_samples": samples})
            rows.append(row)
        units = {a["unit"] for a in arms if a["value"] is not None}
        pair = comp.contrast_arms()
        stated_in = {(a["start"], a["arm"]): a["unit"] for a in arms}
        mixed = [row["start"] for row in rows
                 if None not in (row[pair[0]], row[pair[1]])
                 and stated_in[row["start"], pair[0]] != stated_in[row["start"], pair[1]]]
        paired = paired_contrasts(
            [{**row, pair[0]: None} if row["start"] in mixed else row for row in rows], *pair)
        out[cid] = {
            **{k: v for k, v in paired.items()
               if k not in ("mean_contrast", "across_start_interval")}, "arms": arms,
            "unit": units.pop() if len(units) == 1 else "",
            "failed_runs": sorted({a["stage"] for a in arms if a["run"] == "failed"}),
            "mixed_unit_starts": mixed,
            "observable": comp.observable,
            "competing_explanation": comp.competing_explanation,
            "meaningful_effect": comp.meaningful_effect}
    return out


def claim_findings(ws, claims: list[ClaimVerdict]) -> list[Precondition]:
    """Each claim held to the evidence the study records for it: a deliverable it cites
    that neither the protocol names nor the ledger records as a measurement, or a
    comparison the protocol does not state; and, for a claim called supported or refuted,
    one resting on no deliverable and no comparison, on a deliverable not measured (under
    an approved mandate, where one is), on a quantity measured from fewer than
    ``FEWEST_EFFECTIVE_SAMPLES`` uncorrelated samples, or on a stage whose run left a
    finding no person accepted. A recorded measurement the protocol does not name is held
    to the same two rules as a deliverable, the second over the stage it states, or over
    every stage of the protocol where it states none; so is each arm's measurement of a
    comparison the claim draws.

    A claim on a comparison is called supported or refuted only as far as its matched
    starts carry it (``comparison_evidence``): never while a start it attempted is
    incomplete or none is complete; and, for a primary claim, not on fewer than
    ``FEWEST_INDEPENDENT_STARTS`` independent-conformer starts, and not where the completed
    starts disagree in sign."""
    spec = read_protocol(ws) or SimulationSpec()
    view = LedgerView.read(ws)
    digests, since = _counted(ws)
    evidence = (comparison_evidence(ws, spec, view, digests, since)
                if any(c.comparison for c in claims) else {})
    out: list[Precondition] = []

    def overstates(at: int, c: ClaimVerdict, deliverable: str, reason: str, why: str,
                   stage: str = "", comparison: str = ""):
        out.append(Precondition(
            id="CLAIM_OVERSTATES_EVIDENCE", needs=["claims"],
            message=f"claim {at + 1} ({c.claim!r}) is {c.status}, but "
                    + (f"deliverable {deliverable!r} {why}" if deliverable else why),
            suggestion="downgrade status to 'under_sampled' or 'inconclusive' and state the "
            "limitation in caveats, or extend the run until the deliverable is thermalised "
            "and adequately sampled" if not comparison else
            "downgrade status to 'under_sampled' or 'inconclusive', state what the starts "
            "sampled in scope and what would settle it in next_test, or complete the "
            "comparison's matched starts",
            details={"claim": at, "deliverable": deliverable, "reason": reason,
                     **({"stage": stage} if stage else {}),
                     **({"comparison": comparison} if comparison else {})}))

    def held(at: int, c: ClaimVerdict, name: str, quantities: list[dict], over: str):
        thin = [(q["name"], n) for q in quantities
                if (n := q.get("statistics", {}).get("effective_samples")) is not None
                and n < FEWEST_EFFECTIVE_SAMPLES]
        if thin:
            overstates(at, c, name, "under_sampled", "rests on " + ", ".join(
                f"{q} from {n:.3g} uncorrelated samples" for q, n in thin)
                + f" (fewer than {FEWEST_EFFECTIVE_SAMPLES:g})")
        # a measurement that states no stage may rest on any: every stage's findings hold it
        left = (open_findings(view, spec, over) if over else
                [(s.name, f) for s in spec.stages for f in _stage_findings(view, s.name)])
        if left:
            overstates(at, c, name, "open_finding", (
                f"is measured over stage {over}, whose provenance" if over
                else "states no stage, and the study's stages") + " left " + ", ".join(
                           f"{st}:{f.id}" if st != over else f.id for st, f in left)
                       + " unaccepted", stage=left[0][0])

    for at, c in enumerate(claims):
        recorded = {name: _ledger_measurement(name, view.events, digests, since)
                    for name in c.deliverables if name not in spec.observables}
        out += [Precondition(
            id="CLAIM_UNKNOWN_DELIVERABLE", needs=["claims"],
            message=f"claim {at + 1} ({c.claim!r}) cites {name!r}, which the protocol does "
            "not name as a deliverable and the ledger does not record as a measurement",
            suggestion="cite deliverables by their protocol names: "
            + (", ".join(spec.observables) or "the protocol names none")
            + "; a recorded measurement by its name, stage:name or event id",
            details={"claim": at, "deliverable": name, "reason": "unknown"})
            for name, cited in recorded.items() if not cited]
        if c.comparison and c.comparison not in spec.comparisons:
            out.append(Precondition(
                id="CLAIM_UNKNOWN_DELIVERABLE", needs=["claims"],
                message=f"claim {at + 1} ({c.claim!r}) draws comparison {c.comparison!r}, "
                "which the protocol does not state",
                suggestion="name a comparison the protocol states: "
                + (", ".join(spec.comparisons) or "it states none"),
                details={"claim": at, "deliverable": c.comparison,
                         "reason": "unknown_comparison"}))
        if c.status not in ("supported", "refuted"):
            continue
        drawn = evidence.get(c.comparison)
        if not c.deliverables and drawn is None:
            overstates(at, c, "", "no_deliverable", "it rests on no deliverable")
        for name in c.deliverables:
            if name in recorded:
                for m in recorded[name]:
                    held(at, c, name, m.get("quantities", []), m.get("stage") or "")
                continue
            d = spec.observables[name]
            ev = deliverable_measurement(name, d, view.events, digests, since)
            if ev is None:
                overstates(at, c, name, "unmeasured", "was not measured")
                continue
            held(at, c, name, measured_of(ev).get("quantities", []), d.over)
        if drawn is None:
            continue
        cid, spec_of = c.comparison, spec.comparisons[c.comparison]
        for arm in drawn["arms"]:
            if arm["value"] is not None and arm["arm"] in spec_of.contrast_arms():
                held(at, c, f"{drawn['observable']}_{arm['arm']}_{arm['start']}",
                     [{"name": drawn["observable"],
                       "statistics": {"effective_samples": arm["effective_samples"]}}],
                     arm["stage"])
        of = (f"comparison {cid!r} has {drawn['completed_starts']} of its "
              f"{drawn['attempted_starts']} matched start(s) complete")
        if drawn["incomplete_starts"] or not drawn["completed_starts"]:
            overstates(at, c, "", "incomplete_comparison", of + ": "
                       + ", ".join(drawn["incomplete_starts"]) + " lack an arm"
                       + (" (" + ", ".join(drawn["mixed_unit_starts"]) + " state their arms "
                          "in different units)" if drawn["mixed_unit_starts"] else "")
                       + ", and every start attempted counts", comparison=cid)
        if c.kind != "primary" or not drawn["completed_starts"]:
            continue
        if drawn["independent_starts"] < FEWEST_INDEPENDENT_STARTS:
            overstates(at, c, "", drawn["interval_reason"], of
                       + f", {drawn['independent_starts']} of them an independent conformer: "
                       "the variation between conformers is not sampled", comparison=cid)
        if not drawn["consistent_direction"]:
            overstates(at, c, "", "start_dependent_direction", of + ", and their "
                       "contrasts differ in sign: the effect depends on the start",
                       comparison=cid)
    return out


def study_report_gate(ctx: ToolContext, params: StudyReportRequest):
    from pathlib import PurePosixPath

    checked = ["inside_the_study", "claims_within_evidence"]
    if PurePosixPath(params.output).name != params.output or not params.output.endswith(".md"):
        return [Precondition(
            id="REPORT_OUTPUT_NOT_IN_STUDY",
            message=f"{params.output!r}: the report is a .md file in the study's own directory",
            suggestion="give a file name such as report.md")], checked
    held = claim_findings(ctx.workspace, params.claims) if params.claims else []
    return [*held, *unmeasured_deliverables(ctx.workspace)], checked


def unmeasured_deliverables(ws) -> list[Finding]:
    """A note for each deliverable of the protocol, under an approved mandate, that
    no call has tried to measure though its stage has a collected run: a report written then
    would state the study without it. A measurement tried and failed is on the record for
    the report to state, and a deliverable over a stage never run is left to the report's
    own account of what the study did not reach."""
    from myrmidon.core.mandate import approvals
    from myrmidon.core.stage_run import StageRun, StageRunError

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
            ran = bool(d.over) and StageRun.of(ws, d.over).status == "collected"
        except StageRunError:
            ran = False
        tried = any(not ev.ok and ev.kind == "call" and (
            ev.params.get("deliverable") == name and ev.mandate in digests if d.property
            else ev.tool == d.tool and since is not None and ev.timestamp >= since)
            for ev in view.events)
        if ran and not tried and deliverable_measurement(
                name, d, view.events, digests, since) is None:
            out.append(Finding(
                id="DELIVERABLE_UNMEASURED",
                message=f"deliverable {name!r} is over stage {d.over}, which ran, and nothing "
                "measured it under the approved mandate",
                suggestion=f"measure deliverable {name!r} with "
                f"observable_measure(deliverable={name!r}) before writing the report"))
    return out


def comparison_rows(cid: str, drawn: dict) -> tuple[list[str], list]:
    """(the lines, their values) of one comparison as its evidence bears it out
    (``drawn``, of ``comparison_evidence``): the contrast taken, whether the completed
    starts agree in its sign, how many of them are independent conformers and why no
    interval across starts is stated; each completed start's two arm values and their
    difference; the starts attempted, completed and incomplete, and the stages whose run
    failed. No mean or interval over the starts is stated. Every number is the evidence's, in the
    unit its measurements state; a value's ``quantity`` is its start, and an arm value's
    event the one that measured it."""
    from myrmidon.core.observation import ReportValue

    unit = drawn.get("unit", "")
    measured = {(a["start"], a["arm"]): a["event"] for a in drawn["arms"]}
    values: list = []

    def said(label: str, value: float, start: str = "", sign: str = "") -> str:
        values.append(ReportValue(step=f"comparison:{cid}", label=label, value=value, unit=unit,
                                  quantity=start, event=measured.get((start, label), ""),
                                  file=""))
        return f"{value:{sign}.4g}"

    starts = []
    for p in drawn["per_start"]:
        kind = p["independence"].replace("_", " ")
        arms = [k for k in p if k not in ("start", "independence", "contrast")]
        starts.append(f"{p['start']}" + (f" ({kind})" if kind != "independent conformer" else "")
                      + " " + ", ".join(f"{arm} {said(arm, p[arm], p['start'])}" for arm in arms)
                      + f", contrast {said('contrast', p['contrast'], p['start'], '+')}")
    of = " ".join(x for x in (drawn["observable"], f"[{unit}]" if unit else "") if x)
    head = f"- comparison `{cid}`: {of}, {drawn['contrast'].replace('_minus_', ' minus ')}"
    if not drawn["completed_starts"]:
        head += "; no start completed both arms"
    else:
        head += ("; same sign at every start" if drawn["consistent_direction"]
                 else "; the sign differs between starts") + (
            f" ({drawn['independent_starts']} independent of {drawn['completed_starts']} "
            "completed start(s))")
        if drawn["interval_reason"]:
            head += ("; no interval across starts is stated ("
                     + drawn["interval_reason"].replace("_", " ") + ")")
    if drawn.get("meaningful_effect") is not None:
        head += f"; smallest effect that matters {_fmt(drawn['meaningful_effect'])}"
    return [head, *(["- per start: " + "; ".join(starts)] if starts else []),
            f"- starts: {drawn['attempted_starts']} attempted, {drawn['completed_starts']} "
            f"completed; incomplete: {', '.join(drawn['incomplete_starts']) or 'none'}; "
            f"failed runs: {', '.join(drawn['failed_runs']) or 'none'}"
            + ("; arms in different units, so no contrast: "
               + ", ".join(drawn["mixed_unit_starts"]) if drawn.get("mixed_unit_starts")
               else "")], values


def answer_rows(claims: list[ClaimVerdict], evidence: dict[str, dict]
                ) -> tuple[list[str], list]:
    """(the Answer lines, their values): each claim as a block of a few lines, the primary
    ones first — the claim and its status, what its comparison's evidence bears out
    (``comparison_rows``, the values of a comparison stated once) or the deliverables it
    rests on, then its scope, competing explanation, next test and caveats where given."""
    lines, values, seen = [], [], set()
    for c in sorted(claims, key=lambda c: c.kind != "primary"):
        lines.append(f"**{' '.join(c.claim.split())}** — {c.status}"
                     + (f" ({c.kind})" if c.kind != "primary" else ""))
        if c.comparison in evidence:
            rows, stated = comparison_rows(c.comparison, evidence[c.comparison])
            lines += rows
            values += stated if c.comparison not in seen else []
            seen.add(c.comparison)
        lines += [f"- {label}: {' '.join(text.split())}" for label, text in (
            ("rests on", ", ".join(c.deliverables)), ("scope", c.scope),
            ("competing explanation", c.competing_explanation), ("next test", c.next_test),
            ("caveats", "; ".join(c.caveats))) if text]
        lines.append("")
    return lines[:-1], values


@recorded("study_report", contract=Contract(produces=(Produces("report"),)))
def write_study_report(ctx: ToolContext, params: StudyReportRequest) -> Observation:
    """The study's report written from its trace, with its data as report.json beside it:
    every value the harness's, read from the ledger, the caller's prose per section after
    it."""
    precheck(ctx, study_report_gate(ctx, params)[0])
    import json

    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.mandate import read_mandate
    mandate = read_mandate(ctx.workspace)
    path = ctx.workspace.root / params.output
    sidecar = path.with_suffix(".json")
    sections, values, record = (mandate_report(ctx, mandate, sidecar.name)
                                if mandate is not None else ledger_report(ctx, sidecar.name))
    sections["answer"], answered = answer_rows(params.claims, record.get("claim_evidence", {}))
    values += answered
    chemistry = harvest_chemical_state(ctx.workspace)
    if not chemistry.is_empty():
        sections["methods"] += chemistry.markdown_lines()
        record["chemical_state"] = chemistry.model_dump(exclude_defaults=True)
    text = render_sections(sections, params.narrative)
    path.write_text(text)
    sidecar.write_text(json.dumps(
        {**record, "claims": [c.model_dump() for c in params.claims],
         "values": [v.model_dump() for v in values]},
        indent=1, sort_keys=True, default=str) + "\n")
    own = list(narrative_sections(params.narrative)[1])
    report, data = ctx.workspace.relpath(path), ctx.workspace.relpath(sidecar)
    return Observation(
        ok=True,
        summary=f"report written to {report}, its data to {data}: {len(values)} parsed "
        "value(s)" + (f"; your section(s) {', '.join(own)} follow the report's" if own else ""),
        path=report, data_path=data,
        artifacts=[ArtifactRef.from_path(path, "report", ctx.workspace.root),
                   ArtifactRef.from_path(sidecar, "report", ctx.workspace.root)],
        values=values,
        quiet={"values"},  # every value is in the report written
    )

