"""The measurements, figures and review record of a force-field calibration."""

from pathlib import Path, PurePosixPath

from myrmidon.core.artifacts import ArtifactRef, sha256_file
from myrmidon.core.fitting import DatasetSummary, FitSummary, FrozenEvaluationSummary
from myrmidon.core.lineage import fit_chain
from myrmidon.core.observable import Measurement
from myrmidon.orchestration.spec import pinned_spec
from myrmidon.workflows.force_matching.spec import criteria as calibration_criteria

GUIDE = 'skill_lookup(skill="force-matching")\nskill_lookup(topic="force-matching-study")'
PLOTS = ("parameter_shifts", "final_force_residuals")
FIGURE_ROLES = (*PLOTS, "ensemble_retention")


def figure_roles(spec, protocol) -> list[str]:
    """The two evaluation plots and one trace of a bounded observable."""
    return list(FIGURE_ROLES)


def figure_role(protocol, plot: str, shows: list[str]) -> str:
    """A trace of any arm counts when it measures the same observable as a bound."""
    if plot in PLOTS:
        return plot
    bounded = {protocol.observables[b.observable].digest()
               for b in calibration_criteria(protocol.criteria).non_regression}
    if any(protocol.observables[name].digest() in bounded for name in shows
           if name in protocol.observables):
        return "ensemble_retention"
    return ""


def _relative(errors) -> str:
    return f"{errors.relative_force_rmse:.3f}" if errors is not None else "—"


def ensemble_rows(ws, spec, events, since=None) -> tuple[list[str], list[dict]]:
    """Compare measured reference and classical ensembles, naming any fitted revision."""
    from myrmidon.analysis.comparison import PARENT, comparisons
    from myrmidon.orchestration.report import report_number as _num

    measured = [(ev.result, stage) for ev in events
                if ev.ok and isinstance(ev.result, Measurement)
                and (since is None or ev.timestamp >= since)
                and (stage := spec.stage(ev.result.observable.over)) is not None]
    compared = comparisons(measured)
    for row in compared:  # a fitted arm by the revision that wrote its topology
        chain = fit_chain(ws, row["arm"]) if row["arm"] != PARENT else []
        row["revision"] = chain[0].fit if chain and isinstance(chain[0], FitSummary) else ""

    lines = []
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
                f"{_num(row['mean_deviation'])} | "
                f"{_num(row['fluctuation_ratio'])} | "
                f"{_num(row['retention_difference'])} |")
    return lines, compared


def report_rows(ws, spec, protocol, events, digests=frozenset(), since=None
                ) -> tuple[list[str], dict]:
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
    from myrmidon.orchestration.report import report_number as _num

    # Alongside a separate design only the independent ensemble measurements belong here.
    independent = spec is None and (protocol.workflow is not None or pinned_spec(ws) is not None)
    datasets = [] if independent else [
        ev for ev in events if ev.ok and isinstance(ev.result, DatasetSummary)]
    fits = [] if independent else [ev for ev in events if isinstance(ev.result, FitSummary)]
    table, compared = ensemble_rows(ws, protocol, events, since)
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
    lines += table
    record = {"datasets": [{**ev.result.shown()["dataset"], "event": ev.event_id,
                            "findings": [f.id for f in ev.findings]} for ev in datasets],
              "revisions": [{**ev.result.shown()["fit"], "event": ev.event_id, "kept": ev.ok,
                             "error": ev.error.code if ev.error else ""} for ev in fits],
              "ensemble_comparison": compared}
    scored = None if independent else calibration_evidence(ws, protocol, events, since)
    if scored is not None:
        lines += calibration_lines(scored)
        record |= scored
    return lines, record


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
    operator = {"at least": ">=", "at most": "<="}[kind] if bound is not None else ""
    holds = (None if value is None or bound is None else
             value >= bound if operator == ">=" else value <= bound)
    return {"inequality": operator, "holds": holds, "criterion": criterion, "subject": subject,
            "value": value, "unit": unit,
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


def _force_error(endpoint, errors) -> float | None:
    if errors is not None and endpoint.atoms == "target_heavy":
        errors = next((g for g in errors.groups if g.group == "target_heavy"), None)
    return getattr(errors, endpoint.metric) if errors is not None else None


def _bundle_changes(ws, frozen: FrozenEvaluationSummary) -> list[str]:
    return [path for path, sha in frozen.bundle_files.items()
            if not (held := ws.root / frozen.bundle / path).is_file()
            or sha256_file(held) != sha]


def calibration_evidence(ws, spec, events, since=None) -> dict | None:
    """The evidence of a guided calibration, its measurements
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
      selection groups (the selected revision), where the study declares its
      ``required_improvement``, and on the sealed final groups beside the same number;
      each bonded revision's force closure beside the
      method's limit; each Lennard-Jones revision's condition number, which has no declared
      bound; each non-regression quantity's mean paired change, taken in its bound's
      direction, with its standard error across starts, beside the study's ``max_change``;
      and, for a shell the reference holds fixed, the share of its coordinators the fitted
      arm keeps minus the parent's, at the start where that is lowest, which has no declared
      bound. A row whose value cannot be given says why (``missing``).
    - ``decision``: the latest decision of ``RECOMMENDATION_DECISION`` recorded after the
      evaluation that scored this candidate, as ``decision_rows`` states it; None where
      none is, as for one recorded before it or for an earlier candidate."""
    design = spec.design_of("force_matching")
    if design is None:
        return None
    from myrmidon.analysis.comparison import FITTED, PARENT, paired_changes

    endpoint = design.endpoint
    scope = f"{endpoint.metric} over {endpoint.atoms}"
    values = calibration_criteria(spec.criteria)

    def source(name: str) -> str:
        held = spec.criteria
        return (f"{held.name}@{held.version} {name} "
                f"({held.criteria[name].origin}, judgement)")

    declared = source("required_improvement") + ", declared on the selection groups"
    carried = f"{declared}; shown beside the final groups' reduction"
    reduced = "(parent - candidate) / parent"

    def value(errors) -> float | None:
        return _force_error(endpoint, errors)

    def reduction(parent, candidate) -> float | None:
        return (parent - candidate) / parent if parent and candidate is not None else None

    def endpoint_row(subject, before, after, origin, **inputs):
        measured = reduction(before, after)
        return _criterion(
            "endpoint_reduction", f"{subject}, {scope}", measured,
            values.required_improvement, origin, reduced,
            {"parent": before, "candidate": after, **inputs}, unit="fraction", kind="at least",
            uncertainty_of="not estimated: one value over these frames",
            missing=("parent force error is zero" if before == 0 else
                     "endpoint not measured on both topologies" if measured is None else ""))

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
            values.required_improvement, carried, reduced, {}, unit="fraction",
            kind="at least", missing="no frozen candidate is scored on sealed final groups"))
    else:
        overall = next(c for c in frozen.final if c.group == "all")
        found = reduction(value(overall.parent), value(overall.candidate))
        changed = _bundle_changes(ws, frozen)
        # a record written with a label per revision names its revisions by those labels
        chain = frozen.revisions or list(frozen.verification)
        final = {"evaluation": evaluated.event_id, "selected_fit": frozen.selected_fit,
                 "endpoint": endpoint.model_dump(mode="json"),
                 "unit": frozen.unit if endpoint.metric == "force_rmse" else "",
                 "final_frames": frozen.final_frames, "parent": value(overall.parent),
                 "candidate": value(overall.candidate), "reduction": found,
                 "groups": [{"group": c.group, "frames": c.parent.frames,
                             "parent": value(c.parent), "candidate": value(c.candidate),
                             "reduction": reduction(value(c.parent), value(c.candidate))}
                            for c in frozen.final],
                 "worst_group": frozen.worst_group, "worst_regression": frozen.worst_regression,
                 "revisions": chain, "unassessed": frozen.unassessed,
                 "prior_access": frozen.prior_access, "topology": frozen.topology,
                 "bundle": frozen.bundle, "bundle_manifest_sha256":
                 frozen.bundle_manifest_sha256, "bundle_changed": changed}
        selected = fits.get(frozen.selected_fit)
        on_selection = value(selected.held_out) if selected is not None else None
        criteria.append(endpoint_row(
            "selection groups", parent, on_selection, declared, revision=frozen.selected_fit,
            frames=len(data.held_out_frames) if data else None))
        for group in final["groups"]:
            label = "sealed final groups" if group["group"] == "all" else (
                f"sealed final group {group['group']}")
            criteria.append(endpoint_row(
                label, group["parent"], group["candidate"], carried, evaluation=evaluated.event_id,
                frames=group["frames"], group=group["group"]))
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
        for n, bound in enumerate(values.non_regression):
            origin = f"{source('non_regression')}[{n}].max_change"
            mean = "mean over paired starts of (fitted - parent)"
            change = {"loss": f"-({mean})", "gain": mean,
                      "either": f"abs({mean})"}[bound.direction]
            rows = paired_changes(measured, spec.observables[bound.observable].digest(),
                                  fitted, bound.model_dump(mode="json"))
            ensemble += [{"observable": bound.observable, **row} for row in rows]
            if not rows:
                criteria.append(_criterion(
                    "paired_change", bound.observable, None, bound.max_change, origin,
                    change, {}, unit=bound.unit,
                    kind="at most", missing="no paired run of the observable is measured"))
            for row in rows:
                subject = (bound.observable if row["quantity"] in ("", bound.observable)
                           else f"{bound.observable}: {row['quantity']}")
                criteria.append(_criterion(
                    "paired_change", subject, row["directed_change"], bound.max_change, origin,
                    change,
                    {"mean_change": row["mean_change"], "starts": row["n_starts"],
                     "unpaired": row["unpaired"], "between_start_sd": row["between_start_sd"]},
                    unit=bound.unit, kind="at most", uncertainty=row["standard_error"],
                    uncertainty_of=(f"standard error across {row['n_starts']} paired starts"
                                    if row["standard_error"] is not None else
                                    "unavailable below two paired starts"),
                    missing="" if row["directed_change"] is not None else
                    "no start holds both arms"))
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
    from myrmidon.orchestration.report import decision_rows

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
    from myrmidon.orchestration.report import report_number as _num

    sel, final = scored["selection_evidence"], scored["final_force_evaluation"]
    lines = ["", "### Selection evidence", "",
             f"Parent on the selection groups of {sel['dataset'] or '—'}: {_num(sel['parent'])}",
             "", "| Revision | Stage | Selection error | Reduction | Kept | Selected |",
             "|---|---|---|---|---|---|"]
    lines += [f"| {c['fit']} | {c['stage']} | {_num(c['selection'])} | {_pct(c['reduction'])} "
              f"| {_num(c['kept'])} | {_num(c['fit'] == sel['selected_fit'])} |"
              for c in sel["candidates"]]
    lines += ["", "### Final force evaluation (sealed final groups)", ""]
    if final:
        e, unit = final["endpoint"], f" {final['unit']}" if final["unit"] else ""
        lines += [
            f"- {final['selected_fit']}: {e['metric']} over {e['atoms']} on "
            f"{final['final_frames']} sealed frames, parent {_num(final['parent'])}{unit}, "
            f"candidate {_num(final['candidate'])}{unit}: reduction {_pct(final['reduction'])}",
            *(f"- group {g['group']} ({g['frames']} frames): parent {_num(g['parent'])}, "
              f"candidate {_num(g['candidate'])}, reduction {_pct(g['reduction'])}"
              for g in final["groups"] if g["group"] != "all"),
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
              "| Criterion | Of | Formula | Inputs | Value | Uncertainty | Bound | Holds | "
              "Source of the bound | Value − bound |", "|---|---|---|---|---|---|---|---|---|---|"]
    for row in scored["criteria"]:
        unit = f" {row['unit']}" if row["unit"] and row["unit"] != "fraction" else ""
        inputs = ", ".join(f"{key}={_num(value) if isinstance(value, float) else value}"
                           for key, value in row["inputs"].items())
        lines.append(
            f"| {row['criterion']} | {row['subject']} | {row['formula']} | {inputs} | "
            + (f"{_num(row['value'])}{unit}" if not row["missing"] else row["missing"])
            + f" | {_num(row['uncertainty']) if row['uncertainty'] is not None else ''}"
            f"{' ' if row['uncertainty'] is not None else ''}({row['uncertainty_of']}) | "
            + (f"{row['inequality']} {_num(row['bound'])}{unit}" if row["bound"] is not None
               else "none") + f" | {_num(row['holds'])} | {row['bound_source']} | "
            f"{_num(row['value_minus_bound'])} |")
    decision = scored["decision"]
    category, subject = RECOMMENDATION_DECISION
    lines += ["", "### Recommendation", "",
              f"- candidate `{scored['candidate']['topology'] or '—'}`: "
              + (f"{decision['choice']} ({decision['by']})"
                 + (f" — {decision['basis']['says']}" if decision["basis"].get("says") else "")
                 if decision else
                 f"pending: no decision of category {category} on \"{subject}\" is recorded")]
    return lines


def _progress(results, endpoint, frozen, changed) -> dict:
    """Keep the last two datasets and four attempts, counting earlier ones. Event ids
    lead back to the full split, residuals and bundle in the ledger."""
    from myrmidon.orchestration.lab import one_line

    datasets = [ev for ev in results if ev.ok and isinstance(ev.result, DatasetSummary)]
    fits = [ev for ev in results if isinstance(ev.result, FitSummary)]
    record = {"event": results[-1].event_id, "datasets": [], "revisions": [],
              "endpoint": {"metric": endpoint.metric, "atoms": endpoint.atoms,
                           "unit": endpoint.unit if endpoint.metric == "force_rmse" else ""}}
    for ev in datasets[-2:]:
        data = ev.result
        record["datasets"].append({
            "event": ev.event_id, "name": one_line(data.name, 64),
            "training_frames": len(data.training_frames),
            "held_out_frames": len(data.held_out_frames), "final_frames": data.final_frames,
            "independence": data.independence,
            "groups": [{"group": one_line(g.group, 64), "role": g.role, "frames": len(g.frames)}
                       for g in data.groups[:4]], "more_groups": max(0, len(data.groups) - 4),
            "findings": [one_line(f.id, 64) for f in ev.findings[:4]],
            "more_findings": max(0, len(ev.findings) - 4)})
    for ev in fits[-4:]:
        fit = ev.result
        record["revisions"].append({
            "event": ev.event_id, "dataset": one_line(fit.dataset, 64), "fit": fit.fit,
            "parent_fit": fit.parent_fit, "stage": fit.stage, "kept": ev.ok,
            "training": _force_error(endpoint, fit.training),
            "held_out": _force_error(endpoint, fit.held_out),
            "force_closure_error": fit.force_closure_error,
            "error": ev.error.code if ev.error else ""})
    record["earlier_datasets"] = len(datasets) - len(record["datasets"])
    record["earlier_revisions"] = len(fits) - len(record["revisions"])
    if frozen:
        candidate = frozen.result
        record["frozen"] = {
            "event": frozen.event_id, "dataset": one_line(candidate.dataset, 64),
            "selected_fit": candidate.selected_fit, "scored": bool(frozen.ok and candidate.final),
            "bundle_manifest_sha256": candidate.bundle_manifest_sha256,
            "bundle_changed": [one_line(path, 100) for path in changed[:4]],
            "more_changed": max(0, len(changed) - 4)}
    return record


def review_evidence(ws, protocol, events, since) -> tuple[dict, dict, bool]:
    """Share progress with the next session. Bind every attempt and bundle change after analysis."""
    scored = calibration_evidence(ws, protocol, events, since)
    final = scored["final_force_evaluation"]
    results = [ev for ev in events if isinstance(
        ev.result, DatasetSummary | FitSummary | FrozenEvaluationSummary)]
    frozen = next((ev for ev in reversed(results)
                   if isinstance(ev.result, FrozenEvaluationSummary)), None)
    changed = final.get("bundle_changed", [])
    if frozen and frozen.event_id != final.get("evaluation"):
        changed = _bundle_changes(ws, frozen.result)
    evidence = {
        "results": [ev.event_id for ev in results],
        "bundle_manifest_sha256": frozen.result.bundle_manifest_sha256 if frozen else "",
        "bundle_changed": changed}
    findings = {"calibration": scored}
    if results:
        findings["workflow_record"] = _progress(results, protocol.workflow.design.endpoint,
                                                frozen, changed)
    return findings, {"calibration": evidence}, not final


def measured_calibration(ws, found) -> dict | None:
    """The latest evaluation of a frozen candidate scored on its final groups, as a figure
    draws it: its ``event``, the revision frozen, its bundled ``topology`` and that file's
    SHA-256 as frozen, and per plot of ``PLOTS`` its arrays by name, each a
    ``label`` per row: ``parameter_shifts``, each parameter the revisions it was fitted
    through moved, its ``parent`` value and its ``fitted`` one (the first revision's parent,
    the last's fitted); ``final_force_residuals``, each final group's force error over all
    QM atoms and each QM atom group, the ``parent``'s and the ``candidate``'s, in
    kJ mol^-1 nm^-1. None before a candidate is scored."""
    if found is None:
        return None
    frozen = found.result
    moved: dict[tuple, list[float]] = {}
    for fit in reversed([f for f in fit_chain(ws, frozen.topology)
                         if isinstance(f, FitSummary)]):
        for shift in fit.shifts:
            key = (shift.term, "-".join(shift.atoms), shift.quantity)
            moved.setdefault(key, [shift.parent, shift.fitted])[1] = shift.fitted
    residuals = [(f"{c.group}/{name}", p.force_rmse, q.force_rmse) for c in frozen.final
                 for name, p, q in [("all", c.parent, c.candidate), *(
                     (p.group, p, q) for p, q in zip(c.parent.groups, c.candidate.groups,
                                                     strict=True))]]
    inside = str(PurePosixPath(frozen.topology).relative_to(frozen.bundle))
    return {"event": found.event_id, "selected_fit": frozen.selected_fit,
            "topology": frozen.topology, "sha256": frozen.bundle_files.get(inside, ""),
            "unit": frozen.unit, "arrays": {
                "parameter_shifts": {"label": [" ".join(k) for k in moved],
                                     "parent": [v[0] for v in moved.values()],
                                     "fitted": [v[1] for v in moved.values()]},
                "final_force_residuals": {"label": [r[0] for r in residuals],
                                          "parent": [r[1] for r in residuals],
                                          "candidate": [r[2] for r in residuals]}}}


def study_context(ws, protocol) -> tuple[dict, list[ArtifactRef]]:
    """Keep each dataset's files sealed until its score is on record. A freeze or a
    booking carries the candidate but no score."""
    events = [ev for ev in ws.ledger.events() if ev.ok]
    evaluations = [ev for ev in events if isinstance(ev.result, FrozenEvaluationSummary)
                   and ev.result.final]
    opened = {ev.result.dataset for ev in evaluations}
    sealed = [path for ev in events if isinstance(ev.result, DatasetSummary)
              and ev.result.name not in opened
              for path in (*ev.result.sealed, *ev.result.sealed_sources)]
    scored = measured_calibration(ws, evaluations[-1] if evaluations else None)
    files = []
    if scored and (top := ws.root / scored["topology"]).is_file():
        files.append(ArtifactRef.from_path(top, "topology", ws.root))
    return {"calibration": scored, "sealed_files": sealed}, files


def plots(cited: dict, context: dict) -> tuple[str, str] | None:
    """Check the cited evaluation, frozen topology and each plotted array."""
    import myrmidon_study as study_sdk

    if cited.get("plot") not in PLOTS:
        return None
    calibration = context.get("calibration")
    if calibration is None:
        return "calibration", "the study holds no frozen candidate scored on its final groups"
    if cited.get("calibration") != calibration["event"]:
        return "calibration", (f"it cites evaluation {cited.get('calibration')!r}, and the one "
                               f"that stands is {calibration['event']}")
    root = Path(context["root"])
    top = calibration["topology"]
    if (top not in cited.get("sources", []) or not (root / top).is_file()
            or sha256_file(root / top) != calibration["sha256"]):
        return "source", f"it does not cite {top} as it was frozen"
    arrays = calibration["arrays"][cited["plot"]]
    axes = cited.get("axes") if isinstance(cited.get("axes"), dict) else {}
    drawn = [(side, stated) for side, stated in axes.items() if isinstance(stated, dict)
             and stated.get("quantity") in arrays]
    for side, stated in drawn:
        if stated.get("sha256") != study_sdk.array_sha256(arrays[stated["quantity"]]):
            return "axes", f"the array drawn on {side} is not the evaluation's {stated['quantity']}"
    return ("", "") if drawn else ("axes", "no axis it declares is an array of its plot")
