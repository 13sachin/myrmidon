"""What the report of a QM/MM study reads of its design: which declared measurement answers
the state it characterizes, or each arm of each matched start of the comparison it draws,
the roles its figures take, and the skill that teaches the report."""

from __future__ import annotations

from myrmidon.analysis.observables import OBSERVABLES
from myrmidon.core.simulation import SimulationSpec
from myrmidon.core.tool import ToolContext
from myrmidon.core.validation import Precondition
from myrmidon.workflows.qmmm.spec import ComparisonSpec, NamedComparisons, SingleStateDesign

#: what marks a deliverable's name as several things listed in words
LISTED = (",", ";", "\n")

#: the skill lookup that teaches how a guided QM/MM study is reported
GUIDE = 'skill_lookup(topic="active-site-qmmm")'
#: the figures the report of a guided design rests on, in the order shown: the primary
#: state trace or occupancy (the primary contrast of a comparison), the process the
#: question follows, and the motif's reporter
FIGURE_ROLES = ("primary", "process", "motif")
#: what two arms' deliverables agree on to be one observable: the property, the atoms and
#: the cutoffs that define the number; the stage is what the comparison varies
_MATCHED_FIELDS = frozenset({"property", "target", "reference", "atoms", "pairs", "angles",
                             "dihedrals", "cutoff_angstrom", "angle_cutoff_deg", "element",
                             "identity"})


def figure_roles(spec, protocol) -> list[str]:
    """The figure roles a guided design's report owes: every one of ``FIGURE_ROLES``."""
    return [] if isinstance(protocol.workflow.design, NamedComparisons) else list(FIGURE_ROLES)


def design_record(rows: list[dict], unresolved: list[dict],
                  compared: ComparisonSpec | None, *, kind: str, guided: bool,
                  state: str = "", comparison: str = "", expected_sign: str | None = None,
                  meaningful_effect: float | None = None) -> dict:
    """An evidence design as it resolves, the one record its readers take:

    - ``kind``: the design's, or ``legacy_comparison``; ``guided`` whether it was stated.
    - ``state``, ``comparison``, ``contrast``, ``expected_sign``, ``meaningful_effect``: of
      the state or the comparison it answers by ("" or None where it has none);
      ``meaningful_effect_unit`` the unit its primary measurement is stated in, which the
      smallest effect is in ("" where nothing declares it).
    - ``bindings``: per primary measurement its ``start`` and ``arm`` (a single state: ""
      and the state's label), ``stage``, ``deliverable``, ``quantity`` and ``unit`` ("" where
      nothing declares them).
    - ``unresolved``: what keeps it from binding one measurement each, by ``reason`` with
      its ``message`` and where it is; empty for a design that resolves. A measurement
      bound more than once is added here."""
    cells = [(row["stage"], row["deliverable"], row["quantity"]) for row in rows]
    unresolved += [{"reason": "ambiguous_binding", **row,
                    "message": f"{row['deliverable']!r} over {row['stage']} is bound more "
                    "than once: each state, start and arm is read by a measurement of its "
                    "own"} for row, cell in zip(rows, cells, strict=True)
                   if cells.count(cell) > 1]
    return {
        "kind": kind, "guided": guided, "state": state, "comparison": comparison,
        "contrast": compared.contrast if compared else "",
        "expected_sign": expected_sign or (compared.expected_sign if compared else None),
        "meaningful_effect": meaningful_effect
        or (compared.meaningful_effect if compared else None),
        "meaningful_effect_unit": next((row["unit"] for row in rows if row.get("unit")), ""),
        "bindings": rows, "unresolved": unresolved}


def _reaction_roles(ctx: ToolContext, spec: SimulationSpec
                    ) -> tuple[list[Precondition], dict[str, dict[str, dict]]]:
    """(what keeps the reaction roles stated from being the reaction's, comparison -> arm
    -> the atoms its roles resolved to): each comparison's roles and the workflow's
    declared roles, resolved against the system's manifest
    and structure and the topology each arm's stages run on
    (analysis/selection.py::resolve_reaction_roles). A protocol with no built
    system resolves none: nothing of it can run."""
    from myrmidon.analysis.selection import protocol_manifest, resolve_reaction_roles
    from myrmidon.core.lineage import stage_parameters, system_file

    ws = ctx.workspace
    stated = {cid: (comp.roles, {arm: [start.stages[arm] for start in comp.matched_starts]
                                 for arm in comp.arms})
              for cid, comp in getattr(spec.workflow.design, "comparisons", {}).items()
              if comp.roles is not None}
    design = spec.workflow.design
    if isinstance(design, SingleStateDesign) and design.roles is not None:
        stated[design.state] = (design.roles, {design.state: design.production})
    manifest = protocol_manifest(ctx, spec) if stated else None
    if manifest is None:
        return [], {}
    refusals: list[Precondition] = []
    resolved: dict[str, dict[str, dict]] = {}
    for cid, (roles, arms) in stated.items():
        seen: dict[tuple[str, str], object] = {}
        for arm, names in arms.items():
            for name in dict.fromkeys(names):
                topology = stage_parameters(ws, spec, spec.stage(name))[0]
                structure = system_file(ws, spec, "structure", name)
                if not (topology and structure):
                    continue
                if (topology, structure) not in seen:
                    seen[topology, structure] = found = resolve_reaction_roles(
                        ctx, ws.resolve(topology), ws.resolve(structure), manifest,
                        roles, selections=spec.system.selections)
                    if isinstance(found, Precondition):
                        found.details.update(comparison=cid, arm=arm, stage=name)
                        refusals.append(found)
                found = seen[topology, structure]
                if not isinstance(found, Precondition):
                    resolved.setdefault(cid, {})[arm] = found.model_dump(
                        exclude_defaults=True)
    return refusals, resolved


def protocol_checks(ctx: ToolContext, spec: SimulationSpec) -> tuple[list[Precondition], dict]:
    """Bind the primary measurements and any reaction roles before pricing the study."""
    design = resolved(spec)
    if design is not None and design["unresolved"]:
        # nothing is priced for a question no declared measurement answers
        return [Precondition(
            id=f"{spec.workflow.kind.upper()}_DESIGN_UNRESOLVED", needs=["workflow"],
            message=said["message"],
            suggestion="protocol_write with workflow.design binding each production stage, "
            "or each arm of each matched start, to one observable the protocol declares over "
            "that stage",
            details={k: v for k, v in said.items() if k != "message"})
            for said in design["unresolved"]], {}
    checks, roles = _reaction_roles(ctx, spec)
    return checks, {**(design or {}), **({"reaction_roles": roles} if roles else {})}


def approval(protocol: SimulationSpec) -> dict:
    """Pin the guided design and stage groups eligible for parallel runs.

    Comparisons measured by name alone have no guided primary design to freeze.
    """
    design = protocol.workflow.design
    return {"design": None if isinstance(design, NamedComparisons) else design.model_dump(
                mode="json"),
            "stage_groups": [list(start.stages.values())
                             for comp in getattr(design, "comparisons", {}).values()
                             for start in comp.matched_starts]}


def _bound(spec: SimulationSpec, binding,
           where: dict, unresolved: list[dict]) -> dict:
    """One primary binding as it resolves on the protocol: its row, with the quantity and
    unit the deliverable's property declares where the binding leaves them unset; what
    keeps it from binding one measurement is added to ``unresolved``."""
    row = {**where, "stage": binding.stage, "deliverable": binding.deliverable,
           "quantity": binding.quantity, "unit": binding.unit}

    def no(reason: str, message: str) -> dict:
        unresolved.append({"reason": reason, **where, "stage": binding.stage,
                           "deliverable": binding.deliverable,
                           "message": f"{binding.deliverable!r} over {binding.stage}: "
                           + message})
        return row

    o = spec.observables.get(binding.deliverable)
    if o is None:
        if any(mark in binding.deliverable for mark in LISTED):
            return no("prose_list", "a list in words names no one deliverable")
        return no("deliverable_unknown", "the protocol declares no such observable ("
                  + (", ".join(spec.observables) or "it declares none") + ")")
    if o.over != binding.stage:
        return no("stage_mismatch", f"that observable is measured over {o.over or 'no stage'}")
    declared = OBSERVABLES.get(o.property)
    if declared is None:  # a tool's or a script's own measurement: nothing declares its parts
        return row if binding.quantity else no(
            "measurement_undeclared", "a measurement no property declares states the "
            "quantity read of it")
    names = (list(getattr(o, declared.named_atoms))
             if declared.named_atoms and not declared.combines
             else [declared.name] if declared.stated_by == "extractor" else [])
    if binding.quantity and names and binding.quantity not in names:
        return no("quantity_unknown", f"it states {', '.join(names)}, not {binding.quantity}")
    if not binding.quantity and len(names) > 1:
        return no("quantity_ambiguous", f"it states {', '.join(names)}: name one")
    if binding.unit and declared.unit and binding.unit != declared.unit:
        return no("unit_mismatch", f"it is stated in {declared.unit}, not {binding.unit}")
    return {**row, "quantity": binding.quantity or (names[0] if names else ""),
            "unit": binding.unit or declared.unit}


def _compared_rows(spec: SimulationSpec, design,
                   comp: ComparisonSpec, unresolved: list[dict]) -> list[dict]:
    """The rows of a comparison design, one per matched start and arm it binds, held to the
    comparison it references: a binding for every arm of every start and for no other, on
    the stage that start runs the arm on, all of one observable in one unit, and the arms'
    Hamiltonians the ones its kind compares."""
    def no(reason: str, message: str, **where) -> None:
        unresolved.append({"reason": reason, **where, "message": message})

    rows: list[dict] = []
    bound: list[dict] = []  # the rows nothing keeps from binding, compared with each other
    starts = {start.id: start for start in comp.matched_starts}
    for sid, arms in design.bindings.items():
        for arm in arms if sid in starts else [""]:
            if sid not in starts or arm not in comp.arms:
                no("binding_unmatched", f"the comparison has no matched start {sid!r}"
                   + (f" with an arm {arm!r}" if arm else ""), start=sid, arm=arm)
    for sid, start in starts.items():
        for arm in comp.arms:
            binding = design.bindings.get(sid, {}).get(arm)
            where = {"start": sid, "arm": arm}
            if binding is None:
                no("binding_missing", f"matched start {sid} binds no deliverable for arm "
                   f"{arm}", **where)
            elif binding.stage != start.stages[arm]:
                no("stage_mismatch", f"matched start {sid} runs arm {arm} on "
                   f"{start.stages[arm]}, not {binding.stage}", **where, stage=binding.stage,
                   deliverable=binding.deliverable)
            else:
                open_before = len(unresolved)
                rows.append(_bound(spec, binding, where, unresolved))
                bound += rows[-1:] if len(unresolved) == open_before else []
    def matched(name: str) -> dict:
        definition = spec.observables[name].model_dump(mode="json", include=_MATCHED_FIELDS)
        if design.kind == "chemical_state_comparison":
            # arms built apart name their own atoms (a proton's hydrogen differs by state):
            # what they share is the labels of the atoms' tuples
            definition |= {f: sorted(definition[f]) for f in ("pairs", "angles", "dihedrals")
                           if f in definition}
        return definition

    stated = [(row, matched(row["deliverable"])) for row in bound]
    for row, definition in stated[1:]:
        first, reference = stated[0]
        where = {"start": row["start"], "arm": row["arm"], "deliverable": row["deliverable"]}
        if definition != reference or row["quantity"] != first["quantity"]:
            no("definition_mismatch", f"{row['deliverable']!r} is not the observable "
               f"{first['deliverable']!r} is: an effect is taken between two measurements "
               "of one property of the same atoms", **where)
        elif row["unit"] and first["unit"] and row["unit"] != first["unit"]:
            no("unit_mismatch", f"{row['deliverable']!r} is stated in {row['unit']} and "
               f"{first['deliverable']!r} in {first['unit']}", **where)
    if any(mark in comp.observable for mark in LISTED):
        no("prose_list", f"comparison {design.comparison} names its observable as a list "
           "in words; a design measures one", deliverable=comp.observable)
    if None not in (design.meaningful_effect, comp.meaningful_effect) \
            and design.meaningful_effect != comp.meaningful_effect:
        no("effect_mismatch", f"the design's smallest effect that matters is "
           f"{design.meaningful_effect:g} and comparison {design.comparison}'s "
           f"{comp.meaningful_effect:g}")
    coupled = {arm: {spec.stage(start.stages[arm]).regime != "mm" for start in starts.values()}
               for arm in comp.arms}
    pair = comp.contrast_arms()
    held = (all(c == {True} for c in coupled.values())
            if design.kind == "chemical_state_comparison" else
            sorted(map(sorted, (coupled[arm] for arm in pair))) == [[False], [True]])
    if not held:
        no("regime_mismatch", "two chemical states are both sampled with the coupled "
           "Hamiltonian at every matched start"
           if design.kind == "chemical_state_comparison" else
           f"a classical baseline contrasts one arm sampled with the coupled Hamiltonian "
           f"and one with the classical at every matched start, and {' and '.join(pair)} "
           "are not that")
    return rows


def production_problem(name, stage, bindings):
    """What prevents a single state's production stage from carrying its primary."""
    reason = ("stage_mismatch" if stage is None else
              "regime_mismatch" if stage.regime == "mm" else
              "binding_missing" if bindings is not None and all(b.stage != name for b in bindings)
              else "")
    if reason:
        return {"reason": reason, "stage": name, "message": {
            "stage_mismatch": f"production stage {name!r} is no stage of the protocol",
            "regime_mismatch": f"production stage {name} is classical: one state is "
            "characterized over stages sampled with the coupled Hamiltonian",
            "binding_missing": f"production stage {name} binds no primary "
            "deliverable"}[reason]}
    return None


def resolved(protocol: SimulationSpec, comparison: str = "") -> dict | None:
    """The guided design a protocol states, as it resolves on that protocol
    (``design_record``): one state's primary bindings over its production stages, or a
    comparison design's over each arm of each matched start. None where the protocol
    states no such design, or ``comparison`` names another comparison than the one the
    design references."""
    design = protocol.design_of("qmmm")
    if (design is None or isinstance(design, NamedComparisons)
            or comparison not in ("", getattr(design, "comparison", None))):
        return None
    unresolved: list[dict] = []
    if design.kind == "single_state":
        rows = []
        for name in design.production:
            stage = protocol.stage(name)
            problem = production_problem(name, stage, design.primary)
            if problem:
                unresolved.append(problem)
        for binding in design.primary:
            where = {"start": "", "arm": design.state}
            if binding.stage not in design.production:
                unresolved.append({
                    "reason": "stage_mismatch", **where, "stage": binding.stage,
                    "deliverable": binding.deliverable,
                    "message": f"{binding.deliverable!r} is bound over {binding.stage}, "
                    "which is none of the design's production stages"})
            else:
                rows.append(_bound(protocol, binding, where, unresolved))
        compared = None
    else:
        compared = design.comparisons.get(design.comparison)
        if compared is None:
            unresolved.append({
                "reason": "comparison_unknown", "message": f"the protocol states no "
                f"comparison {design.comparison!r} ("
                + (", ".join(design.comparisons) or "it states none") + ")"})
        rows = _compared_rows(protocol, design, compared, unresolved) if compared else []
    return design_record(rows, unresolved, compared, kind=design.kind, guided=True,
                         state=getattr(design, "state", ""),
                         comparison=getattr(design, "comparison", ""),
                         expected_sign=getattr(design, "expected_sign", None),
                         meaningful_effect=getattr(design, "meaningful_effect", None))
