"""Matched starts, signed effects and the evidence a claim draws from them."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, ConfigDict, Field

from myrmidon.core.observable import measurement_records
from myrmidon.core.simulation import SimulationSpec
from myrmidon.core.stage_run import StageRun
from myrmidon.core.study_spec import ClaimReference
from myrmidon.core.validation import Precondition
from myrmidon.orchestration.position import LedgerView, measured_of, run_positions
from myrmidon.workflows.qmmm.evidence import LISTED, design_record, resolved
from myrmidon.workflows.qmmm.spec import ComparisonSpec, NamedComparisons

if TYPE_CHECKING:
    from myrmidon.orchestration.report import ClaimVerdict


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


REFERENCE = ClaimReference(
    model=DeclaredContrast, name="comparison", label="a declared contrast",
    description="the protocol comparison this claim draws, by its name: the claim then "
                "rests on that comparison's per-start measurements",
    state_label="comparison arm", draft_result="contrast", draft_detail="where the arms part",
    kind_description="primary: the claim a comparison was designed to test; exploratory: an "
                     "observation made along the way, held to the comparison's starts all the same")


class ComparisonRow(BaseModel):
    """A comparison as the report's record states it: each arm of each matched start, the
    arms with no value and why, and each start's shorter over longer sampled window."""

    name: str
    arms: list[dict] = Field(default_factory=list)
    missing: list[str] = Field(default_factory=list)
    window_ratio: dict[str, float] = Field(default_factory=dict)

    @classmethod
    def from_evidence(cls, evidence: dict) -> list[ComparisonRow]:
        """The compact record of each comparison, including starts with missing arms."""
        return [cls._row(name, rec) for name, rec in evidence.items() if "arms" in rec]

    @classmethod
    def _row(cls, name: str, rec: dict) -> ComparisonRow:
        keep = ("start", "arm", "stage", "run", "value", "unit", "uncertainty", "window",
                "reason", "event")
        arms = [{k: a.get(k) for k in keep} for a in rec.get("arms", [])]
        return cls(
            name=name, arms=arms,
            missing=[f"{a['start']}/{a['arm']} ({a['stage']}): {a['reason'] or 'no value'}"
                     for a in arms if a["value"] is None],
            window_ratio=dict(rec.get("window_ratio", {})))

    def render(self) -> str:
        """One comparison on the study board."""
        return (f"  comparison {self.name}: {len(self.arms)} arm(s)"
                + (f"; missing {', '.join(self.missing)}" if self.missing else "")
                + ("; shorter over longer window " + ", ".join(
                    f"{s} {r:.3g}" for s, r in self.window_ratio.items())
                   if any(r != 1 for r in self.window_ratio.values()) else ""))


def arms_of(spec: SimulationSpec, stage: str) -> set[tuple[str, str]]:
    """The (comparison, arm) pairs a stage's run samples: those whose matched starts run
    an arm on it; else those of the nearest stage it continues from (``starts_from``) that
    an arm runs on, so a stage continued from an arm's stage is read as that arm. Empty for
    a stage no arm leads to."""
    held: dict[str, set[tuple[str, str]]] = {}
    for cid, comp in getattr(spec.workflow.design, "comparisons", {}).items():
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


def observation_problem(spec: SimulationSpec, state: str, stage: str) -> str:
    """Why the stage does not sample the stated state under the guided design."""
    design = spec.workflow.design
    if design.kind == "single_state":
        if state != design.state:
            return "state_unbound"
        return "" if stage in design.production else "not_production"
    arms = {arm for _, arm in arms_of(spec, stage)}
    if not arms:
        return "" if isinstance(design, NamedComparisons) else "not_production"
    return "" if state in arms else "state_unbound"


def _named_rows(spec: SimulationSpec, cid: str, comp: ComparisonSpec,
                measured: Sequence[tuple[str, str]], unresolved: list[dict]) -> list[dict]:
    """The rows of a comparison stated without a design, by the names its measurements
    were given: per matched start and arm, the deliverable declared, or the measurement
    recorded (``measured``: name and stage), over the stage that start runs the arm on, as
    ``<observable>_<arm>_<start>``, else ``<observable>_<arm>``, else ``<observable>``. No
    other stage is read; a start and arm nothing names stays unresolved."""
    rows = []
    for start in comp.matched_starts:
        for arm in comp.arms:
            stage = start.stages[arm]
            on_stage = {name for name, o in spec.observables.items() if o.over == stage} | {
                name for name, over in measured if over == stage}
            found = next((name for name in (f"{comp.observable}_{arm}_{start.id}",
                                            f"{comp.observable}_{arm}", comp.observable)
                          if name in on_stage), None)
            if found is None:
                listed = any(mark in comp.observable for mark in LISTED)
                unresolved.append({
                    "reason": "prose_list" if listed else "binding_missing",
                    "start": start.id, "arm": arm, "stage": stage,
                    "message": f"comparison {cid}: nothing measured over {stage} is named "
                    f"for arm {arm} of matched start {start.id} by {comp.observable!r}"})
                continue
            rows.append({"start": start.id, "arm": arm, "stage": stage, "deliverable": found,
                         "quantity": "", "unit": ""})
    return rows


def comparison_design(spec: SimulationSpec, cid: str,
                      measured: Sequence[tuple[str, str]] = ()) -> dict:
    """Resolve the guided contrast, or bind a declared comparison by measurement names."""
    guided = resolved(spec, cid)
    if guided is not None:
        return guided
    unresolved: list[dict] = []
    compared = getattr(spec.workflow.design, "comparisons", {})[cid]
    rows = _named_rows(spec, cid, compared, measured, unresolved)
    return design_record(rows, unresolved, compared, kind="legacy_comparison", guided=False,
                         comparison=cid)


def comparison_evidence(ws, spec: SimulationSpec, view: LedgerView, digests: set[str],
                        since) -> dict[str, dict]:
    """Each of the protocol's comparisons as the ledger bears it out, by name. Its arms
    are read by the design that binds them (``comparison_design``):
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
    from myrmidon.orchestration.report import (
        bound_measurement,
        lineage_controls,
        recorded_measurements,
    )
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
    for cid, comp in getattr(spec.workflow.design, "comparisons", {}).items():
        design = comparison_design(spec, cid, named)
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


def claim_checks(spec: SimulationSpec, at: int, c: ClaimVerdict, drawn: dict | None,
                 stages: set[str], view: LedgerView) -> list[Precondition]:
    """Check the cited state or comparison, then the coverage of a claimed effect."""
    from myrmidon.orchestration.report import (
        ObservedState,
        check_provenance,
        incomplete_claim,
        unknown_claim,
    )

    out: list[Precondition] = []
    cid = c.evidence_id
    observed = c.evidence if isinstance(c.evidence, ObservedState) else None
    if observed and (reason := observation_problem(spec, observed.state, observed.stage)):
        unknown_claim(out, at, c, observed.deliverable, reason,
                      f"observes state {observed.state!r} over stage {observed.stage}, "
                      + ("which samples another state" if reason == "state_unbound"
                         else "which is none of the design's production stages"),
                      "bind the observation to the state and production stage named for it",
                      state=observed.state, stage=observed.stage)
    stated = "name a comparison the protocol states: " + (
        ", ".join(getattr(spec.workflow.design, "comparisons", {})) or "it states none")
    if cid and drawn is None:
        unknown_claim(out, at, c, cid, "unknown_comparison", f"draws comparison {cid!r}, which "
                "the protocol does not state", stated)
    cited = c.evidence if isinstance(c.evidence, str) else getattr(c.evidence, "comparison", "")
    if c.comparison and cited and cited != c.comparison:
        unknown_claim(out, at, c, c.comparison, "comparison_mismatch",
                      f"names comparison {c.comparison!r} and rests on the contrast of "
                      f"{cited!r}", stated)

    if c.status not in ("supported", "refuted"):
        return out
    guided = resolved(spec)
    if guided is not None and c.kind == "primary" and guided["unresolved"] and (
            observed is not None or (drawn is not None
                                     and guided["comparison"] not in ("", cid))):
        incomplete_claim(out, at, c, "", "unresolved_design", "the protocol's guided design does "
                   "not resolve (" + ", ".join(dict.fromkeys(
                       u["reason"] for u in guided["unresolved"])) + ")")
    if drawn is None:
        arms: dict[str, set[str]] = {}
        for stage in stages - {""}:
            for of, arm in arms_of(spec, stage):
                arms.setdefault(of, set()).add(arm)
        for of, cited in arms.items():
            if len(cited) > 1:
                incomplete_claim(out, at, c, "", "unbound_cross_arm", "it rests on measurements "
                           f"of arms {', '.join(sorted(cited))} of comparison {of!r} "
                           "and draws no comparison between them", comparison=of)
        return out
    if guided is not None and c.kind == "primary" and guided["comparison"] not in ("", cid):
        incomplete_claim(out, at, c, "", "comparison_mismatch", f"it draws comparison {cid!r}, "
                   f"and the guided design measures {guided['comparison']!r}",
                   comparison=cid)
    spec_of = getattr(spec.workflow.design, "comparisons", {})[cid]
    for arm in drawn["arms"]:
        if arm["value"] is not None and arm["arm"] in spec_of.contrast_arms():
            check_provenance(out, view, spec, at, c, arm["deliverable"], arm["stage"])
    of = (f"comparison {cid!r} has {drawn['completed_starts']} of its "
          f"{drawn['attempted_starts']} matched start(s) complete")
    if drawn["unresolved"]:
        incomplete_claim(out, at, c, "", "unresolved_design", f"comparison {cid!r} binds no one "
                   "measurement to each arm of each matched start ("
                   + ", ".join(dict.fromkeys(u["reason"] for u in drawn["unresolved"]))
                   + ")", comparison=cid)
    if drawn["incomplete_starts"] or not drawn["completed_starts"]:
        incomplete_claim(out, at, c, "", "incomplete_comparison", of + ": "
                   + ", ".join(drawn["incomplete_starts"]) + " lack an arm"
                   + (" (" + ", ".join(drawn["mixed_unit_starts"]) + " state their arms "
                      "in different units)" if drawn["mixed_unit_starts"] else ""),
                   comparison=cid)
    return out


def claim_result(cid: str, drawn: dict) -> dict:
    """A contrast beside its criteria, with the control of each arm it draws on."""
    return {"kind": "contrast", "comparison": cid,
            "statement": drawn["statement"],
            "reading": "conformers",
            "measured": {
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
                         if a["arm"] in drawn["contrast_arms"]}}


def claim_evidence(ws, spec: SimulationSpec, view: LedgerView, digests: set[str], since,
                   compact: bool = False) -> dict[str, dict]:
    """The same paired measurements supply both the report and the execution digest."""
    if not getattr(spec.workflow.design, "comparisons", {}):
        return {}
    evidence = comparison_evidence(ws, spec, view, digests, since)
    items = {cid: {"record": drawn, "rows": comparison_rows(cid, drawn),
                   "result": claim_result(cid, drawn),
                   "reading": {"start_spread": "the spread across the starts as they were "
                               "made, not a variation between conformers"}}
             for cid, drawn in evidence.items()}
    if compact:
        _compact(evidence)
    return items


def _compact(evidence: dict) -> None:
    """Keep identities and exceptional arms when a comparison spans many starts."""
    for comparison in evidence.values():
        rows = comparison["arms"]
        if len(rows) > 24:
            comparison["arm_events"] = {r["stage"]: r["event"] for r in rows}
            comparison["arms"] = [r for r in rows if r["reason"] or r["value"] is None
                                  or comparison["window_ratio"].get(r["start"], 1) != 1
                                  or (r["controls"]["control"] or {}).get("reason")
                                  or r["controls"]["stopped_at"]]
            comparison["detail_source"] = "myrmidon.ledger.jsonl"
