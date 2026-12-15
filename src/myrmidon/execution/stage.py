"""A protocol's stage compiled into what an engine reads, and priced.

A stage says what physically happens (``energy_minimization``; NPT dynamics at 300 K and 1 bar for
100 ps with the protein and the ligand restrained). A **stage template**
(``knowledge/stages/<engine>.<kind>.yaml``) says how one engine is told so, key by key, each
key in one of five tabular forms — no expression language:

- ``value``: the template's own, with its source;
- ``from_stage``: a stage field or a quantity derived from it (``steps`` from the length
  and the method's step, ``sampling_steps``, ``qm_region.charge``);
- ``from_method``: a constant of the Hamiltonian's method (``knowledge/methods/``),
  converted to the ``unit`` the engine takes;
- ``from_system``: a fact read from the system's files, ``for: restraints`` the part of it
  belonging to the subsystems the stage restrains;
- ``by_stage``: a derived quantity (``thermostat``, ``barostat``, ``geometry``, ``kind``)
  mapped to the engine's word; a quantity the map has no word for leaves the key out, or,
  for a ``required`` key, says the engine cannot run the stage so.

``when`` keeps a key to the stages it applies to, ``with`` appends values on the key's line,
``repeat`` writes the value once per axis a derived count names, ``in_key`` writes the value
into the key's own line. A template may ``extends`` another, whose keys it shares, and
names the ensembles it can run. Every compiled key keeps its origin (``template:``,
``stage:``, ``method:``, ``mandate:``, ``system:``, ``user``) in the :class:`Resolution`, so
the sidecar beside a rendered file says where each value came from.

Nothing here reads a file: the facts a template takes from the system are read by the
engine's own reader (engines/) and passed in.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, get_origin

from pydantic import BaseModel, Field

from myrmidon.analysis.observables import OBSERVABLES
from myrmidon.analysis.resolve import reads_over, resolve_deliverable
from myrmidon.core.simulation import (
    Ramp,
    SimulationSpec,
    Stage,
    bound_locks,
    field_value,
    lock_path,
    restraint_key,
)
from myrmidon.core.validation import Finding
from myrmidon.engines.qm import QMStepPricer
from myrmidon.engines.registry import adapter, compiled_seed, seed_problem
from myrmidon.execution.pace import Pace, Price, price_stage
from myrmidon.knowledge.catalog import SystemFact, ValueBasis, load
from myrmidon.knowledge.inputsets import (
    Resolution,
    _per_coupling_group,
    engine_key,
    engine_number,
    engine_value,
    owner_of,
)
from myrmidon.knowledge.methods import (
    COMPONENT_KINDS,
    FROM_RUN,
    PS_PER,
    Form,
    Methods,
    Template,
    TemplateStore,
    _numbers,
    derived,
    effective_step_ps,
    extends_chain,
    flattened,
    settled_keys,
    templates_for,
    timestep_key,
)

#: what of a run its sampling interval sets how much of: a frame of its trajectory and of its
#: energy file each interval
SAMPLED = ("trajectory", "energy")

#: the method value a stage measured by a deliverable divides its length into, as intervals
#: between frames, when it states no sampling_ps
DEFAULT_FRAMES = "default_frames_per_deliverable_stage"


def ramp_started(stage: Stage, start_k: float, step_ps: float | None,
                 hold_au: float | None = None) -> Stage:
    """The stage with its ramp started where the stage it starts from ended (``start_k``,
    unless the stage states its start), and, when the stage states no rate, the rate that
    reaches the target ``hold_au`` before the stage ends (its template's hold; at most half
    the stage, so a short stage still ramps over half of it), at the method's integration
    step. A stage that does not ramp, or whose ramp states both, is returned as is."""
    ramp = stage.temperature_k
    if not isinstance(ramp, Ramp) or (ramp.start_k is not None
                                      and ramp.rate_k_per_au is not None):
        return stage
    start = ramp.start_k if ramp.start_k is not None else round(start_k, 3)
    rate = ramp.rate_k_per_au
    steps = stage.steps or (round(stage.duration_ps / step_ps)
                            if stage.duration_ps and step_ps else None)
    if rate is None and steps and step_ps:
        total_au = steps * step_ps / PS_PER["au"]
        ramp_au = max(total_au - (hold_au or 0.0), total_au / 2)
        rate = float(f"{(ramp.to_k - start) / ramp_au:.6g}")
    return stage.model_copy(update={"temperature_k": ramp.model_copy(update={
        "start_k": start, "rate_k_per_au": rate})})


def _stage_value(stage: dict, quantities: dict, name: str):
    return quantities[name] if name in quantities else field_value(stage, name)


def _applies(form: Form, quantities: dict) -> bool:
    for name, wanted in form.when.items():
        have = quantities.get(name)
        options = wanted if isinstance(wanted, list) else [wanted]
        if str(have) not in {str(o) for o in options}:
            return False
    return True


class Compiled(Resolution):
    """A stage's resolution, and the keys no render can supply because the stage, as
    stated, cannot be told to this engine (a subsystem without restraints, an ensemble the
    engine has no word for); each is also in ``missing``. ``frames`` is what a run of the
    stage writes at the interval its keys set, ``sampling`` where that interval came from."""

    unbuildable: dict[str, str] = Field(default_factory=dict)
    frames: Frames | None = Field(default=None, exclude=True)
    sampling: str = Field(default="", exclude=True)


def measured_reads(spec: SimulationSpec, stage_name: str | None) -> set[str]:
    """What of a run of the stage the observables measured over it read: its trajectory,
    its energy file, its log."""
    stage = spec.stage(stage_name) if stage_name else None
    if stage is None:
        return set()
    return {reads_over(d.property, stage) for d in spec.observables.values()
            if d.over == stage.name and d.property in OBSERVABLES}


def unstated_sampling(spec: SimulationSpec, view: dict, methods: Methods, steps: int | None,
                      templates: TemplateStore) -> tuple[int, str] | None:
    """(the steps between two frames, its origin) of a stage that states no sampling_ps,
    where a default other than its templates' own sets them: a coupled stage's, the
    coupling method's by kind; a dynamics stage whose trajectory or energy file a
    deliverable reads, its length divided into the method's :data:`DEFAULT_FRAMES`
    intervals, in whole steps, above the multiple its templates (or those they extend) hold
    a longer interval to in whole multiples of it — unless the stage's default without the
    deliverable writes as many frames or more. None where the templates' own defaults hold."""
    regime, kind = view.get("regime", "mm"), str(view.get("kind"))
    by_kind = methods.values.get("coupling", {}).get("default_sampling_steps")
    # an annealing dynamics stage writes at its own stride
    key = "simulated_annealing" if view.get("annealing_factor") is not None else kind
    otherwise = None if regime == "mm" or by_kind is None or by_kind[0].get(key) is None \
        else (by_kind[0][key], f"default:{by_kind[1].removeprefix('method:')}"
              ".default_sampling_steps")
    if kind != "molecular_dynamics" or not steps:
        return otherwise
    count = next((found for role in (("mm",) if regime == "mm" else ("coupling", "mm"))
                  if (found := methods.values.get(role, {}).get(DEFAULT_FRAMES))), None)
    if count is None or int(count[0]) <= 0 \
            or not measured_reads(spec, view.get("name")) & set(SAMPLED):
        return otherwise
    stage_templates = templates_for(view, templates)
    multiple = math.lcm(*(next((x.sampling_multiple for x in extends_chain(t, templates)
                                if x.sampling_multiple), 1) for t in stage_templates))
    exact = steps / int(count[0])
    unit = multiple if exact > multiple else 1
    # the nearer whole number of units, one dividing the steps first, the finer on a tie
    stride = min({max(unit, math.floor(exact / unit) * unit), math.ceil(exact / unit) * unit},
                 key=lambda m: (steps % m != 0, abs(m - exact), m))
    own = [otherwise[0]] if otherwise else [
        int(f.default) for t in stage_templates for f in flattened(t, templates)[0].values()
        if f.from_stage == "sampling_steps" and f.default is not None]
    if own and min(own) <= stride:  # the deliverable never thins what the stage writes
        return otherwise
    return stride, f"default:{count[1].removeprefix('method:')}.{DEFAULT_FRAMES}"


def compile_stage(spec: SimulationSpec, stage: Stage | dict | str, template: Template, *,
                  templates: TemplateStore, methods: Methods,
                  facts: dict[str, SystemFact] | None = None,
                  overrides: dict[str, Any] | None = None, rules: list = ()) -> Compiled:
    """One stage told one engine: every key the template states, from the stage, the
    method, the system's facts and the template itself, each with its origin, and the step
    the researcher's ``rules`` settle; a key the template requires and nothing supplies is
    in ``missing`` with how to supply it."""
    if isinstance(stage, str):
        found = spec.stage(stage)
        if found is None:
            raise KeyError(f"no stage {stage!r} in the protocol")
        stage = found
    view = stage.model_dump(mode="json") if isinstance(stage, Stage) else dict(stage)
    params, sources = flattened(template, templates)
    template_origins = {key: f"template:{layer.ref}"
                        for layer in reversed(extends_chain(template, templates))
                        for key in layer.parameters}
    method_offsets, by_ref = {}, {}
    for method in methods.layered():
        method_offsets[method.ref], by_ref[method.ref] = len(sources), method
        sources.extend(method.sources)
    facts = facts or {}
    step, settled = effective_step_ps(list(rules), view, template, methods, templates)
    quantities = derived(view, spec, step, facts)
    origin_of: dict[str, str] = {}
    if quantities["sampling_steps"] is None and (by_default := unstated_sampling(
            spec, view, methods, quantities["steps"], templates)):
        quantities["sampling_steps"], origin_of["sampling_steps"] = by_default
    res = Compiled(inputset=template.id, version=template.version, renders=template.renders,
                   method=", ".join(m.ref for m in methods.layered()) or None,
                   sources=sources)
    try:
        catalog = load(template.engine)
        res.engine_defaults = f"{catalog.engine}-{catalog.version}"
    except Exception:  # noqa: BLE001
        catalog = None
    # a target a lock names alone is the stage's own restraint of it, as the lock holds it
    named = spec.stage(view.get("name"))
    own = {r.target: r for r in (named.restraints if named is not None else [])}
    restrained = restraint_key([own.get(r, r) if isinstance(r, str) else r
                                for r in view.get("restraints") or []], spec.default_restrained)
    name = view.get("name", "*")

    def place(key: str, value: Any, origin: str, basis: ValueBasis | None = None) -> None:
        res.evidence[key] = basis or ValueBasis(validated_on="not stated")
        res.values[key] = engine_number(value) if not isinstance(value, bool) else value
        res.origin[key] = origin
        if catalog is not None and engine_key(catalog, key) is not None:
            res.owner[key] = owner_of(origin)

    for key, form in params.items():
        if not _applies(form, quantities):
            continue
        value, origin, why, stated = None, "", "", False
        basis = None
        if form.value is not None:
            value, origin = form.value, template_origins[key]
        elif form.from_stage:
            value = _stage_value(view, quantities, form.from_stage)
            origin = origin_of.get(form.from_stage) or f"stage:{name}.{form.from_stage}"
            why = f"the stage's {form.from_stage}"
            if form.from_stage == "steps" and view.get("duration_ps") is not None and not step:
                why = "the stated duration needs a time step: name the Hamiltonian's method"
                stated = True
        elif form.by_stage:
            have = _stage_value(view, quantities, form.by_stage)
            value = form.map.get(str(have))
            origin = f"stage:{name}.{form.by_stage}"
            why = (f"{template.engine} has no {key} for a stage whose {form.by_stage} is "
                   f"{have}")
            stated = True
        elif form.from_method:
            role = form.of or template.reads
            found = methods.values.get(role, {}).get(form.from_method)
            if found is not None:
                value, origin = found
                if origin.startswith("method:"):
                    ref = origin.removeprefix("method:")
                    spec = by_ref[ref].parameters[form.from_method]
                    basis = ValueBasis(rationale=spec.rationale,
                                       source=method_offsets[ref] + spec.source
                                       if spec.source is not None else None,
                                       validated_on=spec.validated_on or "not stated")
                if form.unit:
                    unit = form.from_method.rsplit("_", 1)[-1]
                    value = float(value) * PS_PER[unit] / PS_PER[form.unit]
            why = f"the {role} method's {form.from_method}"
        elif form.from_system:
            fact = facts.get(key)
            why = f"read from the system by {form.from_system}: pass its files"
            if form.for_ == "restraints" and restrained and fact is None:
                why = f"no topology among the system files to read the restraints {restrained} from"
                stated = True
            elif fact is not None and form.for_ == "restraints":
                value, why = _restraints_of(fact, restrained)
                origin, stated = fact.origin, True
            elif fact is not None:
                value, origin = fact.value, fact.origin
            if fact is not None:
                res.read[key] = {"rule": fact.rule, "files": fact.read,
                                 "sha256": fact.sha256}
        if value is None and form.default is not None:
            value, origin = form.default, template_origins[key]
        if value is None or value == "":
            # a fact the system was not read for is missing; a method silent on a key
            # leaves it to the engine; restraints on nothing are no restraints
            if form.required or (value is None and form.from_system):
                res.missing[key] = why or "the template requires it"
                if stated and value is None:  # the stage itself cannot be told so
                    res.unbuildable[key] = why
            continue
        if origin.startswith("template:"):
            basis = ValueBasis(rationale=form.rationale, source=form.source,
                               validated_on=form.validated_on or "not stated")
        if form.repeat:
            value = " ".join([str(engine_number(value))] * int(quantities.get(form.repeat) or 1))
        if form.with_:
            value = " ".join(str(engine_number(v)) for v in (value, *form.with_))
        if form.in_key:
            key, value = f"{key} {value}", True
        place(key, value, origin, basis)

    if settled is not None:
        # the step a choice settled is the one written, in the unit the template writes
        key, unit = timestep_key(template, templates)
        place(key, step / PS_PER[unit], settled)
    # Match the complete written key: modifiers can select independent engine settings.
    engine = adapter(template.engine)
    key_form = engine.key_form or str
    spelled = {key_form(k): k for k in [*params, *res.values]}
    # an engine key the researcher settled on one value is that value, as the gate holds the
    # file to it; a list or a range only bounds what the file may hold
    named = catalog.identity if catalog is not None else str
    identity = {named(k): k for k in [*params, *res.values]}
    stepped = named(timestep_key(template, templates)[0]) if settled is not None else None
    for said, given, value in settled_keys(list(rules), view.get("name"), template):
        if (isinstance(value, (dict, list)) or given == stepped
                or (engine.reads_key and not engine.reads_key(given))):
            continue
        key = identity.get(given, given)
        if key not in res.values:
            res.additions.append(key)
        res.missing.pop(key, None)
        place(key, engine_value(value), f"mandate:{said}")
    for given, value in (overrides or {}).items():
        value = engine_value(value)
        key = spelled.setdefault(key_form(given), given)
        was = res.values.get(key)
        if key not in res.values:
            res.additions.append(key)
        elif str(was) != str(value):
            res.overrides[key] = {"inputset": was, "user": value}
        res.missing.pop(key, None)
        place(key, value, "user")
    _per_coupling_group(res)
    stride = next((k for k, f in params.items()
                   if f.from_stage == "sampling_steps" and k in res.values), None)
    if (stride is not None and quantities["steps"] and step
            and view.get("kind") == "molecular_dynamics"):
        every = _numbers(res.values[stride])
        if every and int(every[0]) > 0:
            res.frames = Frames(count=quantities["steps"] // int(every[0]) + 1,
                                spacing_ps=int(every[0]) * step)
        res.sampling = res.origin[stride]
    return res


def _restraints_of(fact: SystemFact, key: str) -> tuple[str | None, str]:
    """The switches that hold exactly what a stage's restraints ask, as the system's facts
    were read for them, or why nothing does."""
    if not key:
        return "", ""
    if key in fact.parts:
        return fact.parts[key], ""
    return None, fact.unmet.get(key) or f"the restraints {key} were not read from the system"


def _uniform(value):
    """The one number a per-group value repeats (``"300 300"``), else the value."""
    numbers = _numbers(value)
    if isinstance(value, str) and numbers and len(numbers) > 1 and len(set(numbers)) == 1:
        return engine_number(numbers[0])
    return value


def _list_field(field: str) -> bool:
    info = Stage.model_fields.get(field)
    return info is not None and get_origin(info.annotation) is list


def _options(stage: dict, field: str, constraint) -> tuple[str, list[dict]]:
    """(how the options combine, the stage as each option of a lock has it): ``one`` for
    an equal lock, ``any`` for one of a list, ``range`` for ``{min, max}``; ``min`` or
    ``max`` for a range with that one end: the stage at it, then at a value above it,
    which shows the way each key moves with the field (``_one_sided``)."""
    current = field_value(stage, field)

    def at(value) -> dict:
        out = {**stage}
        parts = field.split(".")
        node = out
        for part in parts[:-1]:
            node[part] = dict(node.get(part) or {})
            node = node[part]
        node[parts[-1]] = value
        return out

    if isinstance(constraint, dict) and constraint and set(constraint) <= {"min", "max"}:
        stated = [(end, constraint.get(end)) for end in ("min", "max")
                  if constraint.get(end) is not None]
        if len(stated) == 1:
            (how, end), = stated
            return how, [at(end), at(end + max(abs(end), 1))]
        return "range", [at(v) for _, v in stated]
    if isinstance(constraint, dict):  # some items of a mapping field
        return "one", [at({**(current or {}), **constraint})]
    if isinstance(constraint, list) and not (isinstance(current, list) or _list_field(field)):
        return "any", [at(v) for v in constraint]
    return "one", [at(constraint)]


def _alternatives(form: Form, option: dict, value, spec: SimulationSpec,
                  step_ps: float | None, facts: dict[str, SystemFact] | None = None) -> list:
    """The values a file may hold for a key of this option: a word the template chooses
    among for a physical state (a barostat for NPT, whichever the restraints call for) is
    any of the words for that state; a number repeated per group is that number."""
    if not form.by_stage:
        return [_uniform(value)]
    if form.by_stage == "barostat":  # any barostat the ensemble allows, wherever it starts
        states = (("NPT_restrained", "NPT_from_rest", "NPT_free")
                  if option.get("ensemble") == "NPT" else ("none",))
        return list(dict.fromkeys(form.map[s] for s in states if s in form.map)) or [value]
    words = []
    for restraints in ([], ["any"]):
        kinds = {k: v for k, v in (facts or {}).items() if k == COMPONENT_KINDS}
        quantities = derived({**option, "restraints": restraints}, spec, step_ps, kinds)
        word = form.map.get(str(_stage_value(option, quantities, form.by_stage)))
        if word is not None and word not in words:
            words.append(word)
    return words or [value]


def _constraint(form: Form, how: str, values: list, probes: list = ()):
    """One constraint over what each option allows: on a line whose later numbers the
    template appends (a thermostat's frequency after its temperature), the first number
    only; a range of numbers as ``{min, max}``, and a lock's one end as that end alone; one
    value equal; several one of."""
    if form.with_:
        firsts = [(_numbers(v) or [None])[0] for v in values]
        if None not in firsts:
            free = [None] * len(form.with_)
            ends = sorted({engine_number(f) for f in firsts})
            if how == "any" and len(ends) > 1:
                return [{"min": [e, *free], "max": [e, *free]} for e in ends]
            if how in ("min", "max"):
                moved = [(_numbers(v) or [None])[0] for v in probes]
                return _one_sided(how, [[f] for f in firsts],
                                  [[m] for m in moved if m is not None], free)
            return {"min": [ends[0], *free], "max": [ends[-1], *free]}
    if how in ("range", "min", "max"):
        numbers = [_numbers(v) for v in values]
        if all(n is not None and len(n) == 1 for n in numbers):
            if how != "range":
                return _one_sided(how, numbers, [n for n in map(_numbers, probes)
                                                 if n is not None and len(n) == 1])
            ends = [n[0] for n in numbers]
            return {"min": engine_number(min(ends)), "max": engine_number(max(ends))}
        if all(n is not None for n in numbers) and len({len(n) for n in numbers}) == 1:
            # several numbers (a thermostat's rows, one per region): each position its own
            # range, so the positions the lock does not move hold as compiled
            if how != "range":
                return _one_sided(how, numbers, [n for n in map(_numbers, probes)
                                                 if n is not None and len(n) == len(numbers[0])],
                                  listed=True)
            columns = list(zip(*numbers, strict=True))
            return {"min": [engine_number(min(c)) for c in columns],
                    "max": [engine_number(max(c)) for c in columns]}
    kept = list(dict.fromkeys(values))
    return kept[0] if len(kept) == 1 else kept


def _one_sided(how: str, ends: list[list[float]], probes: list[list[float]],
               free: list | None = None, listed: bool = False) -> dict:
    """The constraint a lock with one end (``how``) puts on a key's numbers, as compiled at
    that end (``ends``) and above it (``probes``): a position that moves with the field
    is bounded on the side the lock is, or the other where it moves against it; one that
    does not move, or was not compiled again, holds as compiled; ``free`` positions (the
    template's) are unbounded."""
    low: list = []
    high: list = []
    for i in range(len(ends[0])):
        lo, hi = min(e[i] for e in ends), max(e[i] for e in ends)
        moved = [p[i] for p in probes]
        up = any(m > hi for m in moved)  # a key not compiled again holds as compiled
        down = any(m < lo for m in moved)
        below = (how == "min") == (up and not down)  # the open side is above the key
        moves = up or down
        low.append(engine_number(lo) if not moves or below else None)
        high.append(engine_number(hi) if not moves or not below else None)
    if free is not None:
        low, high, listed = [*low, *free], [*high, *free], True
    if not listed:
        return {k: v[0] for k, v in (("min", low), ("max", high)) if v[0] is not None}
    return {k: v for k, v in (("min", low), ("max", high))
            if any(x is not None for x in v[:len(ends[0])])}


def binds(form: Form, field: str) -> bool:
    """Whether a lock on ``field`` binds a key: the key follows that field, a part of it
    (a lock on ``qm_region`` binds its charge), or the whole it is part of."""
    return not form.in_key and any(
        d == field or d.startswith(field + ".") or field.startswith(d + ".")
        for d in form.depends())


def _bound(template: Template, templates: TemplateStore, field: str) -> dict[str, Form]:
    params, _ = flattened(template, templates)
    return {k: f for k, f in params.items() if binds(f, field)}


def expected_keys(spec: SimulationSpec, rules: list, stage_name: str | None, engine: str, *,
                  templates: TemplateStore, methods: Methods,
                  facts: dict[str, SystemFact] | None = None
                  ) -> tuple[dict[str, tuple[Any, str]], list[str]]:
    """What a parameter file of ``engine`` written for ``stage_name`` must hold for the
    researcher's locks (``rules``): key -> (constraint, their words, whether leaving it unset breaks
    the lock), each constraint in the form a lock has (equal, one of, ``{min, max}``),
    and what cannot be compiled. A key only
    a render supplies (a ramp's start, read from the run before) is the render's. A stage
    the protocol does not name is held to every stage's locks, as any template of the engine
    would compile them."""
    stage = spec.stage(stage_name)
    out: dict[str, tuple[Any, str]] = {}
    unresolved: list[str] = []
    for field, constraint, said in bound_locks(spec, rules, stage_name):
        if stage is not None:
            view = stage.model_dump(mode="json")
            bases = [(view, t) for t in templates_for(view, templates, engine)]
        else:
            bases = [({"name": "*", "kind": kind, "regime": regime, "ensemble": ens}, t)
                     for t in templates.all() if t.engine == engine
                     for kind in t.kinds for regime in t.regimes
                     for ens in ((None, "NVE", "NVT", "NPT") if kind == "molecular_dynamics"
                                 else (None,))]
        # key -> (its form, per base: per option, the values the file may hold)
        per_key: dict[str, tuple[Form, list[list[list]]]] = {}
        how = "one"
        for b, (view, template) in enumerate(bases):
            how, options = _options(view, field, constraint)
            bound = _bound(template, templates, field)
            for i, option in enumerate(options):
                res = compile_stage(spec, option, template, templates=templates,
                                    methods=methods, facts=facts, rules=rules)
                step, _ = effective_step_ps(rules, option, template, methods, templates)
                probe = how in ("min", "max") and i == 1  # only which way a key moves
                for key, form in bound.items():
                    by_base = per_key.setdefault(key, (form, []))[1]
                    while len(by_base) <= b:
                        by_base.append([[] for _ in options])
                    held = by_base[b][i]
                    if key in res.unbuildable:
                        if not probe:
                            unresolved.append(f"{key} for \"{said}\": {res.unbuildable[key]}")
                    elif key in res.missing:
                        if form.from_stage not in FROM_RUN and not probe:
                            unresolved.append(f"{key} for \"{said}\": {res.missing[key]}")
                    elif key in res.values:
                        held.extend(_alternatives(form, option, res.values[key], spec, step,
                                                  facts))
                    elif form.from_method:
                        if not probe:
                            unresolved.append(f"{key} for \"{said}\": no method here "
                                              f"states {form.from_method}")
                    else:
                        held.append("")
        one_sided = how in ("min", "max")
        for key, (form, by_base) in per_key.items():
            # with one end, each base's end and probe apart, so each base's key is read
            # against its own probe; otherwise every option of every base together
            groups = ([(opts[0], opts[1]) for opts in by_base] if one_sided
                      else [([v for opts in by_base for vs in opts for v in vs], [])])
            if stage is None and form.for_ != "restraints":
                # any template's, so a key it leaves unset binds nothing; restraints left
                # out are no restraints, which the lock may say
                groups = [([v for v in values if v != ""], probes) for values, probes in groups]
            found: list = []
            for values, probes in groups:
                if values and (c := _constraint(form, how, values, probes)) not in found:
                    found.append(c)
            if not found:
                continue  # never compiled where the lock holds
            # a run of no named stage need not set what it does not use; restraints it
            # leaves out are restraints it does not have; under several templates, any one's
            out[key] = (found[0] if len(found) == 1 else found, said,
                        stage is not None or form.for_ == "restraints")
    return out, list(dict.fromkeys(unresolved))


def lock_problems(spec: SimulationSpec, rules: list, templates: TemplateStore) -> list[str]:
    """Each lock nothing compiled for its stages reads: it would hold nothing the
    researcher approved."""
    return [why for *_, why in unread_locks(spec, rules, templates)]


def unread_locks(spec: SimulationSpec, rules: list, templates: TemplateStore
                 ) -> list[tuple[int, str, str | None, str]]:
    """(the rule's index among ``rules``, the lock's path, the mapping item or None for the
    whole lock, why) for each lock, or item of a locked mapping, nothing compiled for its
    stages reads."""
    out = []
    for at, decision in enumerate(rules):
        for path, constraint in decision.locks.items():
            on, field = lock_path(path)
            stages = [s for s in spec.stages if (on == "*" or s.name == on)
                      and field_value(s, field) is not None]
            # a mapping is locked item by item: each item must bind on its own
            items = ([f"{field}.{k}" for k in constraint] if isinstance(constraint, dict)
                     and not set(constraint) <= {"min", "max"} else [field])
            for item in items:
                if stages and not any(_bound(t, templates, item)
                                      for s in stages
                                      for t in templates_for(s.model_dump(mode="json"),
                                                             templates)):
                    out.append((at, path, item.removeprefix(f"{field}.") if item != field
                                else None, f"\"{decision.said}\" locks {on}.{item}, which "
                                f"nothing compiled for {', '.join(s.name for s in stages)} "
                                "reads: keep their words with no lock, and the stage as they "
                                "said it"))
    return out


# --- the protocol as a whole ------------------------------------------------------------


@dataclass(frozen=True)
class Frames:
    """How many frames a run writes, and the time between two of them: one at the start and
    one each whole interval."""

    count: int
    spacing_ps: float


class Sampled(BaseModel):
    """What a stage writes for an observable: the frames of the file it reads (its
    trajectory, its energy file), an energy file's terms, and where the interval between two
    frames came from (``stage:``, ``default:``, ``template:``, ``user``)."""

    reads: str
    frames: Frames
    terms: list[str] = Field(default_factory=list)
    origin: str = ""

    @property
    def by_default(self) -> bool:
        return self.origin.startswith(("default:", "template:"))

    def words(self) -> str:
        """As the researcher approves it: ``101 trajectory frames, one every 0.1 ps``."""
        of = f" of {', '.join(self.terms)}" if self.terms else ""
        whose = "a default" if self.origin.startswith("default:") \
            else "the engine template's default"
        return (f"{self.frames.count} {self.reads} frames{of}, one every "
                f"{self.frames.spacing_ps:g} ps"
                + (f" ({whose}: the stage states no sampling_ps)" if self.by_default else ""))


class ProtocolCompiled(BaseModel):
    """The protocol's stages as the engines are told them, and priced."""

    requirements: list[Finding] = Field(default_factory=list)
    problems: list[str] = Field(default_factory=list)  # what keeps a stage from binding
    notes: list[str] = Field(default_factory=list)  # what the researcher should know
    lines: dict[str, list[str]] = Field(default_factory=dict)  # stage -> what it sets
    priced: dict[str, str] = Field(default_factory=dict)  # stage -> its price and basis
    prices: dict[str, Price] = Field(default_factory=dict)  # stage -> its price
    unpriced: list[str] = Field(default_factory=list)
    measured: dict[str, str] = Field(default_factory=dict)  # observable -> its call
    sampled: dict[str, Sampled] = Field(default_factory=dict)  # observable -> its frames
    estimate_core_h: float = 0.0

    def sampled_words(self) -> dict[str, str]:
        """Each observable's frames as the approval line states them."""
        return {name: s.words() for name, s in self.sampled.items()}


#: the facts a structure gives about how a run starting from it starts
STARTING_STATE = frozenset({"continuation", "gen-vel"})


def solvent_findings(spec: SimulationSpec, manifest) -> list[Finding]:
    """Replacement solvent not yet equilibrated: one finding naming each coupled dynamics
    stage whose chain of starting stages holds no classical stage."""
    replacement = manifest.solvent_replacement if manifest else None
    if not replacement or replacement.equilibrated:
        return []

    def classical_ancestor(stage) -> bool:
        seen: set[str] = set()
        while (stage := spec.starts_from(stage)) is not None and stage.name not in seen:
            if stage.regime == "mm":
                return True
            seen.add(stage.name)
        return False

    names = [s.name for s in spec.stages
             if s.regime != "mm" and s.kind == "molecular_dynamics"
             and not classical_ancestor(s)]
    if not names:
        return []
    return [Finding(
        id="SYSTEM_SOLVENT_NOT_EQUILIBRATED",
        message=f"the replacement solvent has not been equilibrated and the coupled "
        f"dynamics stage(s) {', '.join(names)} start without a classical stage before them",
        suggestion="start this system with classical equilibration before coupled stages, "
        "or continue from an equilibrated structure",
        details={"stages": names})]


def compile_protocol(spec: SimulationSpec, *, templates: TemplateStore, methods: Methods,
                     facts: dict[str, SystemFact], atoms: int | None, paces: list[Pace],
                     compute, sides: dict | None = None,
                     manifest=None, ws=None, qm: QMStepPricer | None = None,
                     rules: list = ()) -> ProtocolCompiled:
    """Every stage compiled by each template that tells an engine it: the keys its
    physical terms set, what only a render supplies, what the stage as stated cannot be
    told at all; and its price on this machine, each at the step the researcher's ``rules``
    settle. An observable's sides are the atoms each reference resolved to (``sides``) in
    ``manifest``; a structure it is measured from is held to that manifest in the study
    ``ws``."""
    from myrmidon.engines.facts import system_requirements

    out = ProtocolCompiled(notes=list(methods.missing),
                           problems=lock_problems(spec, rules, templates))
    generated_regimes = {s.regime for s in spec.stages
                         if not compiled_seed(s)}
    out.requirements = [f for regime in sorted(generated_regimes)
                        for f in system_requirements(regime, facts)]
    out.requirements += solvent_findings(spec, manifest)
    # the system's structure is where the first stage starts; a later one starts from what
    # the stage before it leaves, which its render reads
    later_facts = {k: v for k, v in facts.items() if k not in STARTING_STATE}
    framed: dict[str, Compiled] = {}  # stage -> the compile that states its frames
    for at, stage in enumerate(spec.stages):
        if problem := seed_problem(stage):
            out.problems.append(problem)
            continue
        view = stage.model_dump(mode="json")
        lines = out.lines.setdefault(stage.name, [])
        if compiled_seed(stage):
            lines.append("compiled seed: supplied scientific bytes; interpretation coverage "
                         "unverified")
            lines += [f"{file.destination} ({file.role}): "
                      f"{file.pin.sha256 if file.pin else 'unresolved source'}"
                      for file in stage.seed.files]
            out.unpriced.append(stage.name)
            out.priced[stage.name] = (
                "compiled seed: explicit walltime and bounded resources required")
            continue
        found = templates_for(view, templates)
        if not found:
            if templates_for(view, templates, any_ensemble=True):
                out.problems.append(f"stage {stage.name}: no engine here runs a "
                                    f"{stage.regime} {stage.kind} in {stage.ensemble}")
            else:
                lines.append("no engine template tells this stage: its own tool runs it")
            continue
        for template in found:
            res = compile_stage(spec, stage, template, templates=templates,
                                methods=methods, facts=facts if at == 0 else later_facts,
                                rules=rules)
            if res.frames is not None:
                framed.setdefault(stage.name, res)
            forms, _ = flattened(template, templates)
            out.problems += [f"stage {stage.name}: {why}" for why in res.unbuildable.values()]
            later = [k for k in res.missing if k not in res.unbuildable]
            shown = [f"{k} {v}" for k, v in res.values.items()
                     if k in forms and forms[k].depends()]
            lines.append(f"{template.id}: " + (", ".join(shown) or "nothing of the stage's")
                         + (f"; set at render: {', '.join(later)}" if later else ""))
        price = price_stage(spec, stage, templates=templates, methods=methods, atoms=atoms,
                            paces=paces, compute=compute, qm=qm, rules=rules)
        out.prices[stage.name] = price
        out.priced[stage.name] = (f"{price.core_h:g} core-h ({price.walltime_min} min): "
                                  if price.core_h is not None else "") + price.basis
        if price.core_h is None:
            out.unpriced.append(stage.name)
        out.estimate_core_h += price.core_h or 0.0
    stages = {s.name for s in spec.stages}
    for name, d in spec.observables.items():
        if d.over and stages and d.over not in stages:
            out.problems.append(f"deliverable {name} is measured over {d.over!r}, no stage "
                                f"of the protocol ({', '.join(sorted(stages))})")
        if d.property:
            measured = resolve_deliverable(spec, name, d, sides or {}, manifest, ws=ws,
                                           ran=False)
            out.problems += measured.problems
            out.notes += measured.notes
            out.measured[name] = measured.line()
            if measured.reads in SAMPLED and not measured.problems and d.over in framed:
                at = framed[d.over]
                out.sampled[name] = Sampled(
                    reads=measured.reads, frames=at.frames, origin=at.sampling,
                    terms=[measured.reader.term] if measured.reader else [])
    out.problems = list(dict.fromkeys(out.problems))
    out.estimate_core_h = round(out.estimate_core_h, 3)
    return out
