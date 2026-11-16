"""A mandate's stage compiled into what an engine reads, and priced.

A stage says what physically happens (``minimize``; NPT dynamics at 300 K and 1 bar for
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
from functools import cache
from typing import Any, Literal, get_origin

from pydantic import BaseModel, ConfigDict, Field, model_validator

from myrmidon.core.mandate import (
    Mandate,
    Ramp,
    Stage,
    field_value,
    lock_path,
    locks_on,
    restraint_key,
)
from myrmidon.core.manifest import ResolvedSelection, selection_key
from myrmidon.core.pace import Pace
from myrmidon.core.validation import Finding
from myrmidon.engines.registry import adapter_running
from myrmidon.knowledge.catalog import SystemFact, load
from myrmidon.knowledge.inputsets import (
    Invariant,
    Resolution,
    _identity,
    _per_coupling_group,
    engine_key,
    engine_number,
    engine_value,
    owner_of,
)
from myrmidon.knowledge.layered import LayeredStore, Scope
from myrmidon.knowledge.sources import Source, ValueBasis
from myrmidon.observables.registry import OBSERVABLES
from myrmidon.observables.resolve import reads_over, resolve_deliverable

#: a picosecond in each time unit a method states its step in
PS_PER = {"ps": 1.0, "fs": 1e-3, "au": 2.418884326585747e-5}
#: the stage fields a derived quantity stands for: a lock on one binds the keys the
#: quantity sets (a thermostat is the ensemble's, not the temperature's)
DERIVED = {
    "steps": ("steps", "duration_ps"),
    "sampling_steps": ("sampling_ps",),
    "thermostat": ("kind", "ensemble"),
    "barostat": ("ensemble",),
    "geometry": (),
    "pressure_axes": (),
    "open_shell": ("qm_region.multiplicity",),
    "temperature_k": ("temperature_k",),
    "temperature_ramp": ("temperature_k",),
    "ramp_start_k": ("temperature_k",),
}
#: the stage fields the integration step stands for: a length is steps times the step
STEP_BOUND = ("duration_ps", "sampling_ps")
#: derived quantities a render supplies from the run before (a ramp starts where it ended)
FROM_RUN = ("temperature_ramp", "ramp_start_k")
#: the fact a render passes when the stage it starts from ran and left no state to restart
#: from (a classical stage before a coupled one)
FRESH_START = "fresh_start"
#: the kinds of the system's components, as its manifest describes them
COMPONENT_KINDS = "component_kinds"
#: what of a run its sampling interval sets how much of: a frame of its trajectory and of its
#: energy file each interval
SAMPLED = ("trajectory", "energy")
#: the method value a stage measured by a deliverable divides its length into, as intervals
#: between frames, when it states no sampling_ps
DEFAULT_FRAMES = "default_frames_per_deliverable_stage"


class Form(ValueBasis):
    """Where one engine key's value comes from, with its source and validated_on scope."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    value: Any = None
    from_stage: str | None = None
    from_method: str | None = None
    of: Literal["mm", "qm", "coupling"] | None = None  # whose method; the template's
    from_system: str | None = None
    for_: Literal["restraints"] | None = Field(default=None, alias="for")
    by_stage: str | None = None
    map: dict[str, Any] = Field(default_factory=dict)
    when: dict[str, Any] = Field(default_factory=dict)
    with_: list[Any] = Field(default_factory=list, alias="with")
    repeat: str | None = None  # a derived count: the value written once per axis
    unit: str | None = None
    in_key: bool = False
    default: Any = None
    required: bool = False

    @model_validator(mode="before")
    @classmethod
    def _scalar(cls, data: Any) -> Any:
        return data if isinstance(data, dict) else {"value": data}

    @model_validator(mode="after")
    def _one_source(self) -> Form:
        named = [n for n in ("value", "from_stage", "from_method", "from_system", "by_stage")
                 if getattr(self, n) is not None]
        if len(named) != 1:
            raise ValueError("a key has exactly one of value, from_stage, from_method, "
                             f"from_system, by_stage; this one has {named or 'none'}")
        return self

    def depends(self) -> set[str]:
        """The stage fields this key's value follows, by their paths."""
        names = [n for n in (self.from_stage, self.by_stage) if n]
        out = {f for n in names for f in DERIVED.get(n, (n,))}
        if self.for_ == "restraints":
            out.add("restraints")
        if self.from_method and self.from_method.startswith("timestep_"):
            out |= set(STEP_BOUND)
        return out


class Template(BaseModel):
    """How one engine is told one kind of stage, key by key."""

    id: str
    title: str
    engine: str
    renders: str
    file_name: str = ""  # the file a stage renders to, when not named after the stage
    kinds: list[str] = Field(default_factory=list)  # none: only extended, never chosen
    regimes: list[str] = Field(default_factory=list)
    ensembles: list[str] = Field(default_factory=list)  # none: any the stage has
    reads: Literal["mm", "qm"] = "mm"  # the Hamiltonian part ``from_method`` reads
    extends: str | None = None
    applicability: str = ""
    pricing: dict[str, Any] = Field(default_factory=dict)
    #: a.u. a ramping stage holds its target after the ramp: several of its thermostat's
    #: relaxation times, so the ions reach the target before the stage ends; none, the
    #: ramp ends at the stage's last step
    ramp_hold_au: float | None = None
    ramp_hold_basis: ValueBasis | None = None
    #: a file another engine's command reads, rendered with the stage and never run or
    #: compiled on its own: a fit's classical rerun input, which the fit runs itself
    auxiliary: bool = False
    #: the stage fields the engine's command line reads, beside the file it renders
    command_follows: list[str] = Field(default_factory=list)
    #: the steps a stage's interval between frames, where a default sets it above them, is
    #: a whole multiple of, so the engine keeps the interval as compiled
    sampling_multiple: int | None = Field(default=None, gt=0)
    parameters: dict[str, Form] = Field(default_factory=dict)
    sources: list[Source] = Field(min_length=1)
    pitfalls: list[str] = Field(default_factory=list)  # finding ids that bite this
    invariants: list[Invariant] = Field(default_factory=list)
    notes: str = ""
    version: int = 1
    scope: Scope = "project"
    layer: Scope | None = Field(default=None, exclude=True)
    sha256: str = Field(default="", exclude=True)

    @model_validator(mode="after")
    def _keys_read(self) -> Template:
        try:
            catalog = load(self.engine)
        except Exception:  # noqa: BLE001 — an engine with no catalog is checked by its runs
            catalog = None
        if (self.ramp_hold_basis and self.ramp_hold_basis.source is not None
                and self.ramp_hold_basis.source >= len(self.sources)):
            raise ValueError(f"{self.id}: ramp hold points at an absent source")
        for key, form in self.parameters.items():
            if catalog is not None and engine_key(catalog, key) is None:
                raise ValueError(f"{self.id}: {key!r} is not a key {self.engine} reads")
            if form.source is not None and form.source >= len(self.sources):
                raise ValueError(f"{self.id}: {key} points at source {form.source} of "
                                 f"{len(self.sources)}")
        return self

    @property
    def ref(self) -> str:
        return f"{self.id}@v{self.version}"


class MethodValue(ValueBasis):
    model_config = ConfigDict(extra="forbid")

    value: Any

    @model_validator(mode="before")
    @classmethod
    def _scalar(cls, data: Any) -> Any:
        return data if isinstance(data, dict) else {"value": data}


class MethodSpec(BaseModel):
    """A Hamiltonian's constants, from its papers, in no engine's words; a name's suffix
    is its unit (``timestep_fs``, ``cutoff_nm``, ``cutoff_ry``)."""

    id: str
    title: str
    kind: Literal["mm", "qm", "coupling"]
    elements: list[str] | None = None
    forcefields: list[str] = Field(default_factory=list)  # force-field directory prefixes
    applicability: str = ""
    parameters: dict[str, MethodValue] = Field(default_factory=dict)
    sources: list[Source] = Field(min_length=1)
    notes: str = ""
    version: int = 1
    scope: Scope = "project"
    layer: Scope | None = Field(default=None, exclude=True)
    sha256: str = Field(default="", exclude=True)

    @model_validator(mode="after")
    def _coverage_and_sources(self) -> MethodSpec:
        if self.kind == "qm" and not self.elements:
            raise ValueError(f"{self.id}: a QM method must state its elements")
        for name, value in self.parameters.items():
            if value.source is not None and value.source >= len(self.sources):
                raise ValueError(f"{self.id}: {name} points at source {value.source} of "
                                 f"{len(self.sources)}")
        return self

    @property
    def ref(self) -> str:
        return f"{self.id}@v{self.version}"


class TemplateStore(LayeredStore[Template]):
    model = Template
    kind = "stage template"
    dirname = "stages"


class MethodStore(LayeredStore[MethodSpec]):
    model = MethodSpec
    kind = "method"
    dirname = "methods"


def extends_chain(template: Template, store: TemplateStore) -> list[Template]:
    """The template and every template it extends, itself first."""
    chain, seen = [template], {template.id}
    while chain[-1].extends:
        base = store.get(chain[-1].extends)
        if base.id in seen:
            raise ValueError(f"{template.id}: extends itself through {base.id}")
        seen.add(base.id)
        chain.append(base)
    return chain


def with_inherited(template: Template, store: TemplateStore) -> Template:
    """The template with the pitfalls and invariants of every template it extends: a rule
    on the keys an extender shares holds for the extender too."""
    chain = extends_chain(template, store)
    pitfalls = list(dict.fromkeys(p for t in reversed(chain) for p in t.pitfalls))
    invariants = list({i.id: i for t in reversed(chain) for i in t.invariants}.values())
    return template.model_copy(update={"pitfalls": pitfalls, "invariants": invariants})


def flattened(template: Template, store: TemplateStore) -> tuple[dict[str, Form],
                                                                 list[Source]]:
    """A template's keys with those of the templates it extends, its own last, and the
    sources they point at, renumbered into one list."""
    chain = extends_chain(template, store)
    params: dict[str, Form] = {}
    sources: list[Source] = []
    for layer in reversed(chain):
        offset = len(sources)
        sources += layer.sources
        for key, form in layer.parameters.items():
            if form.source is not None:
                form = form.model_copy(update={"source": form.source + offset})
            params.pop(key, None)  # the extending template's place and value
            params[key] = form
    return params, sources


def templates_for(stage: dict, store: TemplateStore, engine: str | None = None,
                  any_ensemble: bool = False) -> list[Template]:
    """The templates that tell an engine this kind of stage in this regime and ensemble."""
    return store.matching(
        lambda t: stage.get("kind") in t.kinds and stage.get("regime", "mm") in t.regimes
        and (any_ensemble or not t.ensembles or stage.get("ensemble") is None
             or stage.get("ensemble") in t.ensembles)
        and (engine is None or t.engine == engine))


def running_adapter(stage):
    """The adapter of the engine that runs this stage: a coupled stage's main program. None
    for a stage no template tells an engine."""
    templates = templates_for(stage.model_dump(mode="json"), TemplateStore.default())
    return adapter_running([t.engine for t in templates if not t.auxiliary])


class Methods(BaseModel):
    """The Hamiltonian a stage is computed with: each part's method and its values, the
    mandate's calibration over the method's own, and what has no method here."""

    specs: dict[str, MethodSpec] = Field(default_factory=dict)
    values: dict[str, dict[str, tuple[Any, str]]] = Field(default_factory=dict)
    missing: list[str] = Field(default_factory=list)

    def step_ps(self, regime: str) -> float | None:
        """The integration step in ps of the part that integrates a stage of ``regime``,
        from the ``timestep_<unit>`` its method states."""
        for name, (value, _) in self.values.get(
                "qm" if regime in ("qmmm", "qm") else "mm", {}).items():
            unit = name.removeprefix("timestep_")
            if name.startswith("timestep_") and unit in PS_PER:
                return float(value) * PS_PER[unit]
        return None


def methods_for(mandate: Mandate, store: MethodStore, forcefield: str | None = None
                ) -> Methods:
    """The mandate's Hamiltonian as methods: ``mm`` by its id, else by the force field the
    topology includes; ``qm`` and ``coupling`` by id, with the values the mandate states
    over the method's own."""
    ham = mandate.system.hamiltonian
    out = Methods()
    known = {m.id: m for m in store.all()}

    def take(role: str, ref: str, overlay: dict[str, Any]) -> None:
        spec = known.get(ref)
        if spec is None or spec.kind != role:
            out.missing.append(f"no {role} method {ref!r}; known: "
                               + ", ".join(sorted(k for k, m in known.items()
                                                  if m.kind == role)))
            return
        out.specs[role] = spec
        values = {k: (v.value, f"method:{spec.ref}") for k, v in spec.parameters.items()}
        values.update({k: (v, f"mandate:hamiltonian.{role}.{k}")
                       for k, v in overlay.items() if v is not None})
        out.values[role] = values

    def covering(name: str) -> MethodSpec | None:
        """The MM method whose force-field prefix the name starts with, the longest prefix
        winning (a site's amber14sb over the shipped amber); None when none or a tie."""
        hits = sorted(((len(p), m) for m in known.values() if m.kind == "mm"
                       for p in m.forcefields if name.lower().startswith(p.lower())),
                      key=lambda hit: -hit[0])
        if not hits or (len(hits) > 1 and hits[0][0] == hits[1][0]
                        and hits[0][1].id != hits[1][1].id):
            return None
        return hits[0][1]

    # the force field by its method's id, or by its own name (amber99sb-ildn), which must
    # agree with the force field the topology includes
    if ham.mm in known:
        by_topology = covering(forcefield) if forcefield else None
        if by_topology is not None and by_topology.id != ham.mm:
            out.missing.append(f"system.hamiltonian.mm is {ham.mm}, and the topology "
                               f"includes {forcefield} ({by_topology.id}): name the one the "
                               "topology is")
        else:
            take("mm", ham.mm, {})
    elif ham.mm or forcefield:
        by_name = covering(ham.mm) if ham.mm else None
        by_topology = covering(forcefield) if forcefield else None
        if by_name and by_topology and by_name.id != by_topology.id:
            out.missing.append(f"system.hamiltonian.mm names {ham.mm} ({by_name.id}), and the "
                               f"topology includes {forcefield} ({by_topology.id}): name the "
                               "one the topology is")
        elif by_name or by_topology:
            take("mm", (by_name or by_topology).id, {})
        else:
            out.missing.append(
                f"no method here covers the force field {ham.mm or forcefield} (known: "
                + ", ".join(sorted(k for k, m in known.items() if m.kind == "mm"))
                + "): its constants (step, cutoffs, electrostatics) go in "
                "~/.config/myrmidon/methods/")
    if ham.qm is not None:
        take("qm", ham.qm.method, {"cutoff_ry": ham.qm.cutoff_ry})
    if ham.coupling is not None:
        take("coupling", ham.coupling.scheme, {
            name: getattr(ham.coupling, name) for name in ("multipole_order", "cutoff_bohr")})
    return out


def timestep_key(template: Template, templates: TemplateStore) -> tuple[str, str] | None:
    """(the key a template writes the integration step under, the unit it writes it in): the
    key it takes from the method's ``timestep_<unit>``, in the unit the template converts
    to, else the method's. None for a template that writes no step."""
    params, _ = flattened(template, templates)
    for key, form in params.items():
        if form.from_method and form.from_method.startswith("timestep_"):
            unit = form.unit or form.from_method.removeprefix("timestep_")
            if unit in PS_PER:
                return key, unit
    return None


def effective_step_ps(mandate: Mandate, stage: Stage | dict, template: Template,
                      methods: Methods, templates: TemplateStore
                      ) -> tuple[float | None, str | None]:
    """The integration step of a stage in ps, and where it comes from, in one order: a
    settled choice on the key the stage's template writes the step under (a decision of the
    researcher's, else a proposal, holding that key on every parameter file, on the stage
    or on the template; read in the unit the template writes), else the method's step
    (origin None). What a run's length in steps and its sampling interval are derived
    from, so a settled step sets them too."""
    view = stage.model_dump(mode="json") if isinstance(stage, Stage) else dict(stage)
    found = timestep_key(template, templates)
    if found is not None:
        _, unit = found
        for said, value in settled_steps(mandate, view.get("name"), template, templates):
            step = one_step(value)
            if step is not None:
                return step * PS_PER[unit], f"mandate:{said}"
    return methods.step_ps(view.get("regime", "mm")), None


def one_step(value: Any) -> float | None:
    """The one positive number a settled step states, however it is written (a number, its
    text, a list of it alone); None for anything else (a range, several values, zero)."""
    numbers = _numbers(value[0] if isinstance(value, list) and len(value) == 1 else value) \
        if not isinstance(value, bool | dict) else None
    return float(numbers[0]) if numbers and len(numbers) == 1 and numbers[0] > 0 else None


def settled_steps(mandate: Mandate, stage: str | None, template: Template,
                  templates: TemplateStore) -> list[tuple[str, Any]]:
    """(whose words, the value as written) of every settled choice on the step of a stage
    told with ``template``: a decision of the researcher's, then a proposal, holding the
    template's step key, in any spelling its engine reads, on every parameter file, on the
    stage or on the template."""
    found = timestep_key(template, templates)
    if found is None:
        return []
    try:
        catalog = load(template.engine)
    except Exception:  # noqa: BLE001 - an engine with no catalog reads a key as spelled
        catalog = None
    key = _identity(catalog, found[0])
    return [(said, value)
            for said, held in [*((d.said, d) for d in mandate.decisions.yours),
                               *((p.what, p) for p in mandate.decisions.proposed)]
            if held.target.split("@")[0] in ("*", stage, template.id)
            for given, value in held.keys.items() if _identity(catalog, given) == key]


def step_problems(mandate: Mandate, templates: TemplateStore) -> list[str]:
    """Why a settled step cannot be applied as written, for each stage it is settled on: it
    is not one positive number, or two choices settle it differently."""
    out = []
    for stage in mandate.method.stages:
        for template in templates_for(stage.model_dump(mode="json"), templates):
            held = settled_steps(mandate, stage.name, template, templates)
            unread = [f"\"{said}\" ({value!r})" for said, value in held
                      if one_step(value) is None]
            if unread:
                out.append(f"the integration step of {stage.name} is settled as "
                           f"{', '.join(unread)}, which is not one positive number: a step "
                           "is a single value")
            elif len({one_step(value) for _, value in held}) > 1:
                out.append(f"the integration step of {stage.name} is settled differently by "
                           + " and ".join(f"\"{said}\" ({value!r})" for said, value in held))
    return list(dict.fromkeys(out))


def spin_multiplicity(stated: int | None) -> int:
    """The stated spin multiplicity, or the closed-shell default for rendering."""
    return stated if stated is not None else 1


def derived(stage: dict, mandate: Mandate, step_ps: float | None,
            facts: dict[str, SystemFact] | None = None) -> dict[str, Any]:
    """The quantities a template reads that the stage implies rather than states; the
    system's facts say whether the structure it starts from carries velocities."""
    temp = stage.get("temperature_k")
    ramp = temp if isinstance(temp, dict) else None
    out: dict[str, Any] = {"kind": stage.get("kind")}
    # no run to continue: the first stage, or a run before it that left no wavefunction
    source = mandate.method.starts_from(stage["name"]) if stage.get("name") else None
    out["fresh_start"] = bool(facts and FRESH_START in facts) or (
        source is None and bool(mandate.method.stages))
    steps = stage.get("steps")
    if steps is None and stage.get("duration_ps") and step_ps:
        steps = round(stage["duration_ps"] / step_ps)
    out["steps"] = steps
    sampling = stage.get("sampling_ps")
    out["sampling_steps"] = round(sampling / step_ps) if sampling and step_ps else None
    if stage.get("kind") != "dynamics" or stage.get("ensemble") in (None, "NVE"):
        out["thermostat"] = "none"
    else:
        out["thermostat"] = "ramp" if ramp is not None else "constant"
    # a free box continues earlier dynamics, or starts from rest — after a minimisation, as
    # the first stage, or from a structure that carries no velocities — and draws them afresh
    if facts and "gen-vel" in facts:  # the structure says it
        continues = str(facts["gen-vel"].value).lower() != "yes"
    else:
        continues = source is not None and source.kind == "dynamics"
    out["barostat"] = ("none" if stage.get("ensemble") != "NPT"
                       else "NPT_restrained" if stage.get("restraints")
                       else "NPT_free" if continues else "NPT_from_rest")
    kinds = (facts[COMPONENT_KINDS].value.split() if facts and COMPONENT_KINDS in facts
             else [s.kind for s in mandate.system.subsystems.values()])
    membrane = "membrane" in kinds
    out["geometry"] = "membrane" if membrane else "bulk"
    out["pressure_axes"] = 2 if membrane else 1  # in the plane, along the normal
    region = stage.get("qm_region") or {}
    out["open_shell"] = bool(region) and spin_multiplicity(region.get("multiplicity")) > 1
    out["temperature_k"] = ramp.get("to_k") if ramp is not None else temp
    out["ramp_start_k"] = ramp.get("start_k") if ramp is not None else None
    out["temperature_ramp"] = (
        " ".join(f"{v:g}" for v in (ramp["start_k"], ramp["to_k"], ramp["rate_k_per_au"]))
        if ramp is not None and ramp.get("start_k") is not None
        and ramp.get("rate_k_per_au") is not None else None)
    return out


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


def measured_reads(mandate: Mandate, stage_name: str | None) -> set[str]:
    """What of a run of the stage the deliverables measured over it read: its trajectory,
    its energy file, its log."""
    stage = mandate.method.stage(stage_name) if stage_name else None
    if stage is None:
        return set()
    return {reads_over(d.property, stage) for d in mandate.deliverables
            if d.over == stage.name and d.property in OBSERVABLES}


def unstated_sampling(mandate: Mandate, view: dict, methods: Methods, steps: int | None,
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
    otherwise = None if regime == "mm" or by_kind is None or by_kind[0].get(kind) is None \
        else (by_kind[0][kind], f"default:{by_kind[1].removeprefix('method:')}"
              ".default_sampling_steps")
    if kind != "dynamics" or not steps:
        return otherwise
    count = next((found for role in (("mm",) if regime == "mm" else ("coupling", "mm"))
                  if (found := methods.values.get(role, {}).get(DEFAULT_FRAMES))), None)
    if count is None or int(count[0]) <= 0 \
            or not measured_reads(mandate, view.get("name")) & set(SAMPLED):
        return otherwise
    stage_templates = [t for t in templates_for(view, templates) if not t.auxiliary]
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


def compile_stage(mandate: Mandate, stage: Stage | dict | str, template: Template, *,
                  templates: TemplateStore, methods: Methods,
                  facts: dict[str, SystemFact] | None = None,
                  overrides: dict[str, Any] | None = None) -> Compiled:
    """One stage told one engine: every key the template states, from the stage, the
    method, the system's facts and the template itself, each with its origin; a key the
    template requires and nothing supplies is in ``missing`` with how to supply it."""
    if isinstance(stage, str):
        found = mandate.method.stage(stage)
        if found is None:
            raise KeyError(f"no stage {stage!r} in the mandate's method")
        stage = found
    view = stage.model_dump(mode="json") if isinstance(stage, Stage) else dict(stage)
    params, sources = flattened(template, templates)
    template_origins = {key: f"template:{layer.ref}"
                        for layer in reversed(extends_chain(template, templates))
                        for key in layer.parameters}
    method_offsets = {}
    for role, method in methods.specs.items():
        method_offsets[role] = len(sources)
        sources.extend(method.sources)
    facts = facts or {}
    step, settled = effective_step_ps(mandate, view, template, methods, templates)
    quantities = derived(view, mandate, step, facts)
    origin_of: dict[str, str] = {}
    if quantities["sampling_steps"] is None and (by_default := unstated_sampling(
            mandate, view, methods, quantities["steps"], templates)):
        quantities["sampling_steps"], origin_of["sampling_steps"] = by_default
    res = Compiled(inputset=template.id, version=template.version, renders=template.renders,
                   method=", ".join(m.ref for m in methods.specs.values()) or None,
                   sources=sources)
    try:
        catalog = load(template.engine)
        res.engine_defaults = f"{catalog.engine}-{catalog.version}"
    except Exception:  # noqa: BLE001
        catalog = None
    # a target a lock names alone is the stage's own restraint of it, as the lock holds it
    named = mandate.method.stage(view.get("name"))
    own = {r.target: r for r in (named.restraints if named is not None else [])}
    restrained = restraint_key([own.get(r, r) if isinstance(r, str) else r
                                for r in view.get("restraints") or []], mandate.schema_version)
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
                    spec = methods.specs[role].parameters[form.from_method]
                    basis = ValueBasis(rationale=spec.rationale,
                                       source=method_offsets[role] + spec.source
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
    # an override by the spelling the template writes its key in: one key, one line
    spelled = {_identity(catalog, k): k for k in [*params, *res.values]}
    for given, value in (overrides or {}).items():
        value = engine_value(value)
        key = spelled.get(_identity(catalog, given), given)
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
    if stride is not None and quantities["steps"] and step and view.get("kind") == "dynamics":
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


# --- what a lock binds ------------------------------------------------------------------


def _numbers(value) -> list[float] | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int | float):
        return [float(value)]
    try:
        return [float(t) for t in str(value).split()] or None
    except ValueError:
        return None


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
    an equal lock, ``any`` for one of a list, ``range`` for ``{min, max}``."""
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
        ends = [constraint.get("min"), constraint.get("max")]
        return "range", [at(v) for v in ends if v is not None]
    if isinstance(constraint, dict):  # some items of a mapping field
        return "one", [at({**(current or {}), **constraint})]
    if isinstance(constraint, list) and not (isinstance(current, list) or _list_field(field)):
        return "any", [at(v) for v in constraint]
    return "one", [at(constraint)]


def _alternatives(form: Form, option: dict, value, mandate: Mandate,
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
        quantities = derived({**option, "restraints": restraints}, mandate, step_ps, kinds)
        word = form.map.get(str(_stage_value(option, quantities, form.by_stage)))
        if word is not None and word not in words:
            words.append(word)
    return words or [value]


def _constraint(form: Form, how: str, values: list):
    """One constraint over what each option allows: on a line whose later numbers the
    template appends (a thermostat's frequency after its temperature), the first number
    only; a range of numbers as ``{min, max}``; one value equal; several one of."""
    if form.with_:
        firsts = [(_numbers(v) or [None])[0] for v in values]
        if None not in firsts:
            free = [None] * len(form.with_)
            ends = sorted({engine_number(f) for f in firsts})
            if how == "any" and len(ends) > 1:
                return [{"min": [e, *free], "max": [e, *free]} for e in ends]
            return {"min": [ends[0], *free], "max": [ends[-1], *free]}
    if how == "range":
        numbers = [_numbers(v) for v in values]
        if all(n is not None and len(n) == 1 for n in numbers):
            ends = [n[0] for n in numbers]
            return {"min": engine_number(min(ends)), "max": engine_number(max(ends))}
    kept = list(dict.fromkeys(values))
    return kept[0] if len(kept) == 1 else kept


def binds(form: Form, field: str) -> bool:
    """Whether a lock on ``field`` binds a key: the key follows that field, a part of it
    (a lock on ``qm_region`` binds its charge), or the whole it is part of."""
    return not form.in_key and any(
        d == field or d.startswith(field + ".") or field.startswith(d + ".")
        for d in form.depends())


def _bound(template: Template, templates: TemplateStore, field: str) -> dict[str, Form]:
    params, _ = flattened(template, templates)
    return {k: f for k, f in params.items() if binds(f, field)}


def expected_keys(mandate: Mandate, stage_name: str | None, engine: str, *,
                  templates: TemplateStore, methods: Methods,
                  facts: dict[str, SystemFact] | None = None
                  ) -> tuple[dict[str, tuple[Any, str]], list[str]]:
    """What a parameter file of ``engine`` written for ``stage_name`` must hold for the
    researcher's locks: key -> (constraint, their words, whether leaving it unset breaks
    the lock), each constraint in the form a decision has (equal, one of, ``{min, max}``),
    and what cannot be compiled. A key only
    a render supplies (a ramp's start, read from the run before) is the render's. A stage
    the method does not name is held to every stage's locks, as any template of the engine
    would compile them."""
    stage = mandate.method.stage(stage_name)
    out: dict[str, tuple[Any, str]] = {}
    unresolved: list[str] = []
    for field, constraint, said in locks_on(mandate, stage_name):
        if stage is not None:
            view = stage.model_dump(mode="json")
            if field_value(view, field) is None:
                continue  # every stage's lock binds the stages that have the field
            bases = [(view, t) for t in templates_for(view, templates, engine)]
        else:
            bases = [({"name": "*", "kind": kind, "regime": regime, "ensemble": ens}, t)
                     for t in templates.all() if t.engine == engine
                     for kind in t.kinds for regime in t.regimes
                     for ens in ((None, "NVE", "NVT", "NPT") if kind == "dynamics"
                                 else (None,))]
        per_key: dict[str, tuple[Form, list]] = {}
        how = "one"
        for view, template in bases:
            how, options = _options(view, field, constraint)
            bound = _bound(template, templates, field)
            for option in options:
                res = compile_stage(mandate, option, template, templates=templates,
                                    methods=methods, facts=facts)
                step, _ = effective_step_ps(mandate, option, template, methods, templates)
                for key, form in bound.items():
                    if key in res.unbuildable:
                        unresolved.append(f"{key} for \"{said}\": {res.unbuildable[key]}")
                    elif key in res.missing:
                        if form.from_stage not in FROM_RUN:
                            unresolved.append(f"{key} for \"{said}\": {res.missing[key]}")
                    elif key in res.values:
                        per_key.setdefault(key, (form, []))[1].extend(
                            _alternatives(form, option, res.values[key], mandate, step,
                                          facts))
                    elif form.from_method:
                        unresolved.append(f"{key} for \"{said}\": no method here states "
                                          f"{form.from_method}")
                    else:
                        per_key.setdefault(key, (form, []))[1].append("")
        for key, (form, values) in per_key.items():
            if stage is None and form.for_ != "restraints":
                # any template's, so a key it leaves unset binds nothing; restraints left
                # out are no restraints, which the lock may say
                values = [v for v in values if v != ""]
                if not values:
                    continue
            # a run of no named stage need not set what it does not use; restraints it
            # leaves out are restraints it does not have
            out[key] = (_constraint(form, how, values), said,
                        stage is not None or form.for_ == "restraints")
    return out, list(dict.fromkeys(unresolved))


def lock_problems(mandate: Mandate, templates: TemplateStore) -> list[str]:
    """Each lock nothing compiled for its stages reads: it would hold nothing the
    researcher approved."""
    return [why for *_, why in unread_locks(mandate, templates)]


def unread_locks(mandate: Mandate, templates: TemplateStore
                 ) -> list[tuple[int, str, str | None, str]]:
    """(the decision's index, the lock's path, the mapping item or None for the whole lock,
    why) for each lock, or item of a locked mapping, nothing compiled for its stages
    reads."""
    out = []
    for at, decision in enumerate(mandate.decisions.yours):
        for path, constraint in decision.locks.items():
            on, field = lock_path(path)
            stages = [s for s in mandate.method.stages if (on == "*" or s.name == on)
                      and field_value(s, field) is not None]
            # a mapping is locked item by item: each item must bind on its own
            items = ([f"{field}.{k}" for k in constraint] if isinstance(constraint, dict)
                     and not set(constraint) <= {"min", "max"} else [field])
            for item in items:
                if stages and not any(_bound(t, templates, item) or item in t.command_follows
                                      for s in stages
                                      for t in templates_for(s.model_dump(mode="json"),
                                                             templates)):
                    out.append((at, path, item.removeprefix(f"{field}.") if item != field
                                else None, f"\"{decision.said}\" locks {on}.{item}, which "
                                f"nothing compiled for {', '.join(s.name for s in stages)} "
                                "reads: keep their words with no lock, and the stage as they "
                                "said it"))
    return out


# --- what a stage costs -----------------------------------------------------------------


#: how much longer than the measured pace a booking allows
MARGIN = 1.5


class Price(BaseModel):
    stage: str
    core_h: float | None = None
    walltime_min: int | None = None
    basis: str = ""
    measured: bool = False


def pace_for(paces: list[Pace], rate: str, cores: int, *, booking: bool = False
             ) -> tuple[Pace | None, float]:
    """The measurement for a run on ``cores``: one on as many cores first, else the
    nearest, and the factor its rate scales by to that many — linear in cores for a price;
    for a booking, never faster than measured, since runs do not scale perfectly."""
    found = [p for p in paces if getattr(p, rate)]
    same = next((p for p in found if p.cores == cores), None)
    if same is not None or not found:
        return same, 1.0
    near = min(found, key=lambda p: abs(math.log((p.cores or 1) / cores)))
    factor = cores / (near.cores or 1)
    return near, min(factor, 1.0) if booking else factor


def walltime(*, ns: float, atoms: int | None, cores: int, paces: list[Pace], compute,
             margin: float = MARGIN, booking: bool = False) -> tuple[float, str, bool]:
    """(minutes, why, measured) a dynamics run of ``ns`` on ``cores`` needs here, before
    the scheduler's rounding: at the pace measured on this machine, scaled to its atoms
    and cores, with a margin; else at ``compute.plausible_ns_per_day``, the fastest a run
    plausibly goes, so a floor."""
    pace, factor = pace_for(paces, "ns_per_day", cores, booking=booking)
    if pace is not None and atoms:
        rate = pace.ns_per_day * pace.atoms / atoms * factor
        why = (f"{ns:g} ns at {rate:.3g} ns/day: measured {pace.ns_per_day:g} ns/day on "
               f"{pace.atoms} atoms and {pace.cores} core(s) ({pace.where}), scaled to "
               f"{atoms} atoms" + (f" and {cores} cores" if factor != 1 else ""))
        measured = True
    else:
        rate = compute.plausible_ns_per_day
        why = (f"at least: {ns:g} ns at {rate:g} ns/day, the fastest plausible here; "
               "unmeasured on this machine, re-priced after the first stage")
        measured = False
    return ns / rate * 24 * 60 * margin, why, measured


def plausible_s_per_step(compute, qm_atoms: int | None, cutoff_ry: float | None, cores: int,
                         *, engine: str) -> tuple[float, str]:
    """(seconds, why) one coupled step plausibly takes before any has been measured here: the
    machine's reference step (``compute.plausible_s_per_step``), scaled to this QM region, this
    cutoff and these cores by the exponents the engine's catalog states."""
    scaling = load(engine).decomposition.get("qm_step_scaling", {})
    ref = compute.plausible_s_per_step
    atoms, cutoff = qm_atoms or ref.qm_atoms, cutoff_ry or ref.cutoff_ry
    seconds = (ref.s_per_step
               * (atoms / ref.qm_atoms) ** scaling.get("qm_atoms", 2.0)
               * (cutoff / ref.cutoff_ry) ** scaling.get("cutoff_ry", 1.5)
               * (cores / ref.cores) ** scaling.get("cores", -0.5))
    return seconds, (f"unmeasured here: {seconds:.3g} s/step, scaled from {ref.s_per_step:g} "
                     f"s/step on {ref.qm_atoms} QM atoms at {ref.cutoff_ry:g} Ry and "
                     f"{ref.cores} cores (compute.plausible_s_per_step) to {atoms} QM atoms at "
                     f"{cutoff:g} Ry and {cores} cores; scaling exponents are unmeasured; "
                     "re-priced once a step is measured")


def measured_s_per_step(paces: list[Pace], qm_atoms: int | None, cutoff_ry: float | None,
                        cores: int, *, engine: str) -> tuple[Pace | None, float]:
    """(the measurement, the seconds per step it means on ``cores``), on the same QM region size
    and cutoff — a step's cost grows steeply with both, so no other measurement stands in — and
    scaled to these cores by the exponent the engine's catalog states."""
    same = [p for p in paces if p.engine == engine and p.atoms == qm_atoms
            and p.cutoff_ry == cutoff_ry]
    pace, _ = pace_for(same, "s_per_step", cores)
    if pace is None:
        return None, 0.0
    exponent = load(engine).decomposition.get("qm_step_scaling", {}).get("cores", -0.5)
    return pace, pace.s_per_step * (cores / (pace.cores or cores)) ** exponent


def qm_walltime(*, engine: str, steps: int, qm_atoms: int | None, cutoff_ry: float | None,
                cores: int, paces: list[Pace], compute=None) -> tuple[float | None, str]:
    """(minutes, why) a coupled run of ``steps`` needs here, at the seconds per step measured
    on this region (``measured_s_per_step``); with none, at the machine's reference step scaled
    to this region, so the first coupled run survives to measure the real pace. (None, why) when
    given no machine to scale from."""
    pace, seconds = measured_s_per_step(paces, qm_atoms, cutoff_ry, cores, engine=engine)
    if pace is None:
        if compute is None:
            return None, (f"no coupled step measured here on {qm_atoms} QM atoms at "
                          f"{cutoff_ry} Ry")
        seconds, why = plausible_s_per_step(compute, qm_atoms, cutoff_ry, cores, engine=engine)
        return steps * seconds / 60 * MARGIN, f"{steps} steps; {why}"
    return (steps * seconds / 60 * MARGIN,
            f"{steps} steps at {seconds:.3g} s/step, measured on {qm_atoms} QM atoms at "
            f"{cutoff_ry} Ry ({pace.where})"
            + ("; " + "; ".join(f.message for f in pace.findings) if pace.findings else ""))


def booked_minutes(minutes: float, start: float = 2.0) -> int:
    """A walltime as a scheduler is asked for it: ``start`` minutes to start, in 5-min
    steps; a template's fixed walltime is booked as it states it (``start=0``)."""
    return max(5, 5 * math.ceil((minutes + start) / 5))


def price_stage(mandate: Mandate, stage: Stage, *, templates: TemplateStore,
                methods: Methods, atoms: int | None, paces: list[Pace], compute,
                margin: float = MARGIN, qm_atoms: int | None = None) -> Price:
    """A stage's booking, one node of the default partition: its walltime from the
    template's fixed walltime, or from its length at the pace measured on this machine
    (the study's own runs first, then the machine's cache), scaled to the system's atoms
    and the node's cores; unmeasured, at ``compute.plausible_ns_per_day``, the fastest a
    run plausibly goes here, so the price is a floor and says so, and a coupled stage at the
    machine's reference step scaled to its QM region. A walltime is capped at what the
    partition grants."""
    view = stage.model_dump(mode="json")
    chosen = [t for t in templates_for(view, templates) if not t.auxiliary]
    priced_by = next((t for t in chosen if t.pricing.get("throughput")),
                     next((t for t in chosen if t.pricing), None))
    pricing = priced_by.pricing if priced_by is not None else {}
    engine = priced_by.engine if priced_by is not None else ""
    paces = [p for p in paces if p.engine == engine]
    _, billing = compute.billing()
    price = Price(stage=stage.name)
    step_ps = (effective_step_ps(mandate, stage, priced_by, methods, templates)[0]
               if priced_by is not None else methods.step_ps(stage.regime))
    steps = derived(view, mandate, step_ps)["steps"]
    if steps is None and stage.kind == "single_point":
        # from a cold start, several coupled steps' worth of wavefunction optimisation
        steps = (load(engine).decomposition.get("single_point_steps", 10)
                 if pricing.get("throughput") == "s_per_step" else 1)
    start = 2.0
    if "walltime_min" in pricing:
        minutes, start = float(pricing["walltime_min"]), 0.0
        price.basis = f"{minutes:g} min, the template's walltime for a {stage.kind}"
    elif pricing.get("throughput") == "ns_per_day":
        if not steps or not step_ps:
            price.basis = "unpriced: no length"
            return price
        minutes, price.basis, price.measured = walltime(
            ns=steps * step_ps / 1000.0, atoms=atoms, cores=billing.cores_per_node,
            paces=paces, compute=compute, margin=margin)
    elif pricing.get("throughput") == "s_per_step":
        cutoff = methods.values.get("qm", {}).get("cutoff_ry")
        cutoff_ry = float(cutoff[0]) if cutoff else None
        pace, seconds = measured_s_per_step(paces, qm_atoms, cutoff_ry, billing.cores_per_node,
                                            engine=engine)
        if not steps:
            price.basis = "unpriced: no length"
            return price
        if pace is None:
            seconds, why = plausible_s_per_step(compute, qm_atoms, cutoff_ry,
                                                billing.cores_per_node, engine=engine)
            minutes = max(steps * seconds / 60 * margin, compute.unmeasured_walltime_min)
            price.basis = f"{steps} steps; {why}"
        else:
            minutes = steps * seconds / 60 * margin
            price.basis = f"{steps} steps at {seconds:.3g} s/step ({pace.where})"
            if pace.findings:
                price.basis += "; " + "; ".join(f.message for f in pace.findings)
            price.measured = True
    else:
        price.basis = "unpriced: no template prices this stage"
        return price
    if stage.scan is not None:
        minutes *= len(stage.scan.values)
        price.basis += f", × {len(stage.scan.values)} scan points"
    price.walltime_min = booked_minutes(minutes, start)
    if billing.max_walltime_min and price.walltime_min > billing.max_walltime_min:
        price.basis += (f", capped at the {billing.max_walltime_min} min the partition grants: "
                        "the stage runs in segments")
        price.walltime_min = billing.max_walltime_min
    price.core_h = round(price.walltime_min / 60 * billing.billed_per_node_h, 3)
    return price


# --- the mandate as a whole -------------------------------------------------------------


@dataclass(frozen=True)
class Frames:
    """How many frames a run writes, and the time between two of them: one at the start and
    one each whole interval."""

    count: int
    spacing_ps: float


class Sampled(BaseModel):
    """What a stage writes for a deliverable: the frames of the file it reads (its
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


class MandateCompiled(BaseModel):
    """The mandate's stages as the engines are told them, and priced."""

    requirements: list[Finding] = Field(default_factory=list)
    problems: list[str] = Field(default_factory=list)  # what keeps a stage from binding
    notes: list[str] = Field(default_factory=list)  # what the researcher should know
    lines: dict[str, list[str]] = Field(default_factory=dict)  # stage -> what it sets
    priced: dict[str, str] = Field(default_factory=dict)  # stage -> its price and basis
    prices: dict[str, Price] = Field(default_factory=dict)  # stage -> its price
    unpriced: list[str] = Field(default_factory=list)
    measured: dict[str, str] = Field(default_factory=dict)  # deliverable -> its call
    sampled: dict[str, Sampled] = Field(default_factory=dict)  # deliverable -> its frames
    estimate_core_h: float = 0.0

    def sampled_words(self) -> dict[str, str]:
        """Each deliverable's frames as the approval line states them."""
        return {name: s.words() for name, s in self.sampled.items()}


#: the facts a structure gives about how a run starting from it starts
STARTING_STATE = frozenset({"continuation", "gen-vel"})


def compile_mandate(mandate: Mandate, *, templates: TemplateStore, methods: Methods,
                    facts: dict[str, SystemFact], atoms: int | None, paces: list[Pace],
                    compute, invariants: list = (), sides: dict | None = None,
                    manifest=None, ws=None) -> MandateCompiled:
    """Every stage compiled by each template that tells an engine it: the keys its
    physical terms set, what only a render supplies, what the stage as stated cannot be
    told at all; and its price on this machine. ``invariants`` relate values of its stages
    (``$<stage>.<key>``, a protocol's): one its compiled values break is a problem, one on a
    value only a render supplies is checked then. A deliverable's sides are the atoms each
    reference resolved to (``sides``) in ``manifest``; a structure it is measured from is
    held to that manifest in the study ``ws``."""
    from myrmidon.core.invariants import evaluate_invariants
    from myrmidon.core.mandate import solvent_findings
    from myrmidon.engines.facts import system_requirements

    out = MandateCompiled(notes=list(methods.missing),
                          problems=lock_problems(mandate, templates))
    out.requirements = [f for regime in sorted({s.regime for s in mandate.method.stages})
                        for f in system_requirements(regime, facts)]
    out.requirements += solvent_findings(mandate, manifest)
    # the system's structure is where the first stage starts; a later one starts from what
    # the stage before it leaves, which its render reads
    later_facts = {k: v for k, v in facts.items() if k not in STARTING_STATE}
    compiled_values: dict[str, dict] = {}
    framed: dict[str, Compiled] = {}  # stage -> the compile that states its frames
    for at, stage in enumerate(mandate.method.stages):
        view = stage.model_dump(mode="json")
        lines = out.lines.setdefault(stage.name, [])
        found = templates_for(view, templates)
        if not found:
            if templates_for(view, templates, any_ensemble=True):
                out.problems.append(f"stage {stage.name}: no engine here runs a "
                                    f"{stage.regime} {stage.kind} in {stage.ensemble}")
            else:
                lines.append("no engine template tells this stage: its own tool runs it")
            continue
        for template in found:
            res = compile_stage(mandate, stage, template, templates=templates,
                                methods=methods, facts=facts if at == 0 else later_facts)
            if res.frames is not None and not template.auxiliary:
                framed.setdefault(stage.name, res)
            compiled_values.setdefault(stage.name, {}).update(res.values)
            forms, _ = flattened(template, templates)
            out.problems += [f"stage {stage.name}: {why}" for why in res.unbuildable.values()]
            later = [k for k in res.missing if k not in res.unbuildable]
            shown = [f"{k} {v}" for k, v in res.values.items()
                     if k in forms and forms[k].depends()]
            lines.append(f"{template.id}: " + (", ".join(shown) or "nothing of the stage's")
                         + (f"; set at render: {', '.join(later)}" if later else ""))
        qm_fact = facts.get("qm_atoms")
        qm_atoms = int(qm_fact.value) if qm_fact else None
        references = stage.qm_region.components if stage.qm_region else []
        selected = [(sides or {}).get(selection_key(n)) for n in references]
        if selected and manifest is not None and all(
                isinstance(s, ResolvedSelection) and s.manifest == manifest.digest
                for s in selected):
            qm_atoms = len({a for s in selected for a in s.atoms()})
        price = price_stage(mandate, stage, templates=templates, methods=methods, atoms=atoms,
                            paces=paces, compute=compute,
                            qm_atoms=qm_atoms)
        out.prices[stage.name] = price
        out.priced[stage.name] = (f"{price.core_h:g} core-h ({price.walltime_min} min): "
                                  if price.core_h is not None else "") + price.basis
        if price.core_h is None:
            out.unpriced.append(stage.name)
        out.estimate_core_h += price.core_h or 0.0
    out.problems += [f"{r.id}: {r.message} ({r.detail})"
                     for r in evaluate_invariants(list(invariants), compiled_values)
                     if r.status == "violated"]
    stages = {s.name for s in mandate.method.stages}
    for d in mandate.deliverables:
        if d.over and stages and d.over not in stages:
            out.problems.append(f"deliverable {d.name} is measured over {d.over!r}, no stage "
                                f"of the method ({', '.join(sorted(stages))})")
        if d.property:
            measured = resolve_deliverable(mandate, d, sides or {}, manifest, ws=ws,
                                           ran=False)
            out.problems += measured.problems
            out.notes += measured.notes
            out.measured[d.name] = measured.line()
            if measured.reads in SAMPLED and not measured.problems and d.over in framed:
                at = framed[d.over]
                out.sampled[d.name] = Sampled(
                    reads=measured.reads, frames=at.frames, origin=at.sampling,
                    terms=[measured.reader.term] if measured.reader else [])
    out.problems = list(dict.fromkeys(out.problems))
    out.estimate_core_h = round(out.estimate_core_h, 3)
    return out


@cache
def decided_keys(engine: str) -> frozenset[str]:
    """The engine keys the harness reasons about: those a shipped stage template states, by
    the name the catalog gives them (an mdp key canonically, a CPMD keyword as
    SECTION/NAME). A file setting any other key away from the engine's default has stepped
    outside what the harness checks, and is told so."""
    catalog = load(engine)
    out: set[str] = set()
    for template in TemplateStore.builtin().all():
        if template.engine != engine:
            continue
        for key in template.parameters:
            entry = engine_key(catalog, key)
            if entry is not None:
                out.add(catalog.identity(key))
    return frozenset(out)
