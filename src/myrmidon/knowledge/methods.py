"""What the knowledge says of a stage: the methods, the stage templates and the protocols,
their stores, a stage's step and derived quantities, the keys the templates decide, a
method's element coverage against a region and its installed species, and the method
evidence read once for lookup, preview and mandate proposals.

A stage **template** (``knowledge/stages/<engine>.<kind>.yaml``) says how an
engine is told one kind of stage, and a **method** what a Hamiltonian's constants are and who
says so; a **protocol** is what a mandate is written from: its stages in physical terms, the
deliverables they are measured for, the Hamiltonian they are computed with, the rules across
its stages no single template can see, and the class of system it holds for. It names no
tool and no core-hour: how a stage is run is the harness's, and what it costs is this
machine's. A **mandate** (`core/mandate.py`) is one study's instance — its system, its
decisions, its ceiling, its approval — and names the protocol it starts from, if one.

**A protocol is a starting point, never a rule.** "Equilibrate classically, then run QM/MM"
is one published pipeline; it is not a law, and a researcher building a new sequence is
doing the work rather than making a mistake. Nothing here gates a study that departs from a
protocol: `protocol_preview` prices it on the built system, and adapting it raises no
finding, because adapting it is the point. Building the system it starts from (a box, its
solvent, a ligand's parameters) is what the skills guide; the mandate hashes what that made.

The three layers are the InputSetStore's: the pack shipped in the package, the machine's
`~/.config/myrmidon/protocols/`, and `protocols/` in the project directory; the nearest
definition of an id wins.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Mapping
from functools import cache
from typing import Annotated, Any, Literal

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, model_validator

from myrmidon.core.contracts import canonical
from myrmidon.core.invariants import Invariant, InvariantResult, evaluate_invariants
from myrmidon.core.manifest import Manifest, ResolvedSelection
from myrmidon.core.simulation import (
    QM,
    Hamiltonian,
    SimulationSpec,
    Stage,
    canonical_kind,
    canonical_template,
    observable_of,
    stage_graph_problems,
)
from myrmidon.engines.registry import adapter_running, adapters
from myrmidon.knowledge.catalog import LayeredStore, Scope, Source, SystemFact, ValueBasis, load
from myrmidon.knowledge.inputsets import _identity, engine_key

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
    "local_thermostat": ("kind", "ensemble", "regime", "qm_region"),
    "nose_ions_local": ("temperature_k",),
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

#: the facts of the system's atom counts: all atoms (the structure's), and the QM atoms
#: (the coupled input's &ATOMS, boundary caps included)
TOTAL_ATOMS, QM_ATOMS = "atoms", "qm_atoms"

#: cm^-1, the frequency of each Nose-Hoover chain a coupled stage thermostats its regions with
NOSE_FREQUENCY = 4000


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
    aliases: list[str] = Field(default_factory=list)  # ids it was published under before
    # none: only extended, never chosen; an older template's kind read by its present name
    kinds: list[Annotated[str, BeforeValidator(canonical_kind)]] = Field(default_factory=list)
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
            if catalog is not None and catalog.reads(key) == "unknown":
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
    #: a part of the Hamiltonian, or how a classical part is fitted to a QM/MM one
    kind: Literal["mm", "qm", "coupling", "force_matching"]
    #: a QM method holding the numerics every QM part takes (cell, solver, step) beneath a
    #: preset and the mandate's own choices; it names no functional or potentials
    base: bool = False
    #: the program a QM method's values are stated for (``cpmd``), which tells its stages
    engine: str | None = None
    #: the program that integrates a coupled run's equations of motion, a coupling's
    driver: str | None = None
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
    def _sources(self) -> MethodSpec:
        if self.base and self.kind != "qm":
            raise ValueError(f"{self.id}: only a QM method is a base")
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


def seed_renders(role: str) -> tuple[str, str] | None:
    """(the engine that reads a seed deck of this file kind, what its stage file renders as);
    None for a kind no engine renders."""
    from myrmidon.engines.registry import rendered_files
    from myrmidon.knowledge.inputsets import rendering_engine

    renders = next((r for r, (kind, _) in rendered_files().items() if kind == canonical(role)),
                   None)
    return (rendering_engine(renders), renders) if renders else None


def templates_for(stage: dict, store: TemplateStore, engine: str | None = None,
                  any_ensemble: bool = False, *, active_engines: set[str] | None = None
                  ) -> list[Template]:
    """The templates that tell an engine this kind of stage in this regime and ensemble; for a
    seeded stage, each deck no template renders, of an engine the regime runs, is a template
    of its own (``seed_template``). With ``active_engines`` (:func:`active_engines_for`) and
    no ``engine``, a template of a QM program the Hamiltonian does not name is not one:
    two programs that tell the same stage are told apart by the Hamiltonian's QM part."""
    seed = stage.get("seed") or {}
    if any(file.get("role") == "tpr" for file in seed.get("files", [])):
        return []  # a compiled seed is transported, never rendered
    found = store.matching(
        lambda t: stage.get("kind") in t.kinds and stage.get("regime", "mm") in t.regimes
        and (any_ensemble or not t.ensembles or stage.get("ensemble") is None
             or stage.get("ensemble") in t.ensembles)
        and (engine is None or t.engine == engine))
    rendered = {t.renders for t in found}
    regime = stage.get("regime", "mm")
    # a deck of an engine some shipped template tells this regime: a CPMD input on a classical
    # stage is read by nothing, and the stage's preparation says so (SEED_DECK_UNREAD)
    seeded = [seed_template(stage, file) for file in seed.get("files", [])
              if (deck := seed_renders(file.get("role", ""))) and deck[1] not in rendered
              and store.matching(lambda t, e=deck[0]: t.engine == e and regime in t.regimes)]
    told = [*found, *(t for t in seeded if engine is None or t.engine == engine)]
    if active_engines is None or engine is not None:
        return told
    quantum = {a.name for a in adapters() if a.qm_method is not None}
    return [t for t in told if t.engine in active_engines or t.engine not in quantum]


def active_engines_for(spec: SimulationSpec, methods: Methods) -> set[str] | None:
    """The QM programs the protocol's Hamiltonian names: its QM part's engine (stated, else
    its preset's) and the program that drives its coupling; None when it names none, so every
    program's templates stand."""
    qm, preset = spec.hamiltonian.qm, methods.specs.get("qm")
    coupling = methods.specs.get("coupling")
    named = {(qm.engine if qm is not None and qm.engine else None)
             or (preset.engine if preset is not None else None),
             coupling.driver if coupling is not None else None} - {None}
    return named or None


def seed_template(stage: dict, file: dict) -> Template:
    """A researcher's deck for an engine no template tells this stage (a normal-mode run, a
    geometry optimisation, a property calculation): a template stating nothing, so the
    stage's file is the deck and the caller's overrides, its sources the pinned bytes."""
    engine, renders = seed_renders(file["role"])
    pin = file.get("pin") or {}
    return Template(
        id=f"seed.{file['role']}", title=f"the researcher's {file['role']}", engine=engine,
        renders=renders, kinds=[stage.get("kind")], regimes=[stage.get("regime", "mm")],
        sources=[Source(kind="in_house", text=f"the researcher's deck {file['destination']}",
                        locator=pin.get("path") or file.get("source"),
                        sha256=pin.get("sha256"))])


def running_adapter(stage):
    """The adapter of the engine that runs this stage: a coupled stage's main program, a
    compiled seed's by the engines its files are read by. None for a stage no template or
    seed tells an engine."""
    if stage.seed is not None and stage.seed.compiled:
        return adapter_running([a.name for a in adapters() for f in stage.seed.files
                                if canonical(f.role) in a.run_input_kinds])
    templates = templates_for(stage.model_dump(mode="json"), TemplateStore.default())
    return adapter_running([t.engine for t in templates])


class Methods(BaseModel):
    """The Hamiltonian a stage is computed with: each part's method and its values, the
    mandate's calibration over the method's own, and what has no method here."""

    specs: dict[str, MethodSpec] = Field(default_factory=dict)
    #: a role whose values come from several methods: every one of them, lowest first
    layers: dict[str, list[MethodSpec]] = Field(default_factory=dict)
    values: dict[str, dict[str, tuple[Any, str]]] = Field(default_factory=dict)
    missing: list[str] = Field(default_factory=list)

    def layered(self) -> list[MethodSpec]:
        """Every method a value comes from, each once, in role order."""
        out: dict[str, MethodSpec] = {}
        for role, spec in self.specs.items():
            for layer in self.layers.get(role, [spec]):
                out.setdefault(layer.ref, layer)
        return list(out.values())

    def step_ps(self, regime: str) -> float | None:
        """The integration step in ps of the part that integrates a stage of ``regime``,
        from the ``timestep_<unit>`` its method states."""
        for name, (value, _) in self.values.get(
                "qm" if regime in ("qmmm", "qm") else "mm", {}).items():
            unit = name.removeprefix("timestep_")
            if name.startswith("timestep_") and unit in PS_PER:
                return float(value) * PS_PER[unit]
        return None


def methods_for(spec: SimulationSpec, store: MethodStore, forcefield: str | None = None
                ) -> Methods:
    """The protocol's Hamiltonian as methods: ``mm`` by its id, else by the force field the
    topology includes; ``qm`` and ``coupling`` by id, with the values the protocol states
    over the method's own."""
    ham = spec.hamiltonian
    out = Methods()
    if spec.stages and all(s.seed and s.seed.compiled for s in spec.stages):
        return out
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
        _take_qm(out, ham.qm, known)
    if ham.coupling is not None:
        take("coupling", ham.coupling.scheme, {
            name: getattr(ham.coupling, name) for name in ("multipole_order", "cutoff_bohr")})
    return out


def _take_qm(out: Methods, qm: QM, known: dict[str, MethodSpec]) -> None:
    """The QM part's values in three layers: the base numerics, the preset ``qm.method``
    over them, the mandate's own choices over both; a per-element map merges by element."""
    layers = [m for m in known.values() if m.kind == "qm" and m.base]
    if len(layers) > 1:
        out.missing.append("several base QM methods: " + ", ".join(m.id for m in layers))
        return
    if qm.method:
        preset = known.get(qm.method)
        if preset is None or preset.kind != "qm" or preset.base:
            out.missing.append(f"no qm method {qm.method!r}; known: " + ", ".join(sorted(
                k for k, m in known.items() if m.kind == "qm" and not m.base)))
            return
        layers.append(preset)
    values = {k: (v.value, f"method:{s.ref}") for s in layers for k, v in s.parameters.items()}
    for field, stated in qm.model_dump(exclude={"method", "engine"}, exclude_none=True).items():
        under = values.get(field)
        origin = f"mandate:hamiltonian.qm.{field}"
        if isinstance(stated, dict) and under and isinstance(under[0], dict):
            values[field] = ({**under[0], **stated}, f"{origin} over {under[1]}")
        else:
            values[field] = (stated, origin)
    if layers:
        out.specs["qm"], out.layers["qm"] = layers[-1], layers
    out.values["qm"] = values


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


def effective_step_ps(rules: list, stage: Stage | dict, template: Template,
                      methods: Methods, templates: TemplateStore
                      ) -> tuple[float | None, str | None]:
    """The integration step of a stage in ps, and where it comes from, in one order: a
    settled choice on the key the stage's template writes the step under (one of ``rules``,
    the researcher's, holding that key on every parameter file, on the stage or on the
    template; read in the unit the template writes), else the method's step
    (origin None). What a run's length in steps and its sampling interval are derived
    from, so a settled step sets them too."""
    view = stage.model_dump(mode="json") if isinstance(stage, Stage) else dict(stage)
    found = timestep_key(template, templates)
    if found is not None:
        _, unit = found
        for said, value in settled_steps(rules, view.get("name"), template, templates):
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


def settled_steps(rules: list, stage: str | None, template: Template,
                  templates: TemplateStore) -> list[tuple[str, Any]]:
    """(whose words, the value as written) of every settled choice on the step of a stage
    told with ``template``: each of ``rules`` (their words in ``said``, the engine keys they
    hold in ``keys`` on ``target``) holding the template's step key, in any spelling its
    engine reads, on every parameter file, on the stage or on the template."""
    found = timestep_key(template, templates)
    if found is None:
        return []
    try:
        catalog = load(template.engine)
    except Exception:  # noqa: BLE001 - an engine with no catalog reads a key as spelled
        catalog = None
    key = _identity(catalog, found[0])
    return [(held.said, value) for held in rules
            if canonical_template(held.target.split("@")[0]) in ("*", stage, template.id)
            for given, value in held.keys.items() if _identity(catalog, given) == key]


def step_problems(spec: SimulationSpec, rules: list, templates: TemplateStore) -> list[str]:
    """Why a step ``rules`` settle cannot be applied as written, for each stage it is settled
    on: it is not one positive number, or two choices settle it differently."""
    out = []
    for stage in spec.stages:
        for template in templates_for(stage.model_dump(mode="json"), templates):
            held = settled_steps(rules, stage.name, template, templates)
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


def _count(facts: dict[str, SystemFact] | None, key: str) -> int | None:
    """An atom count a fact states, when it is a whole number."""
    value = str(facts[key].value).strip() if facts and key in facts else ""
    return int(value) if value.isdigit() else None


def derived(stage: dict, spec: SimulationSpec, step_ps: float | None,
            facts: dict[str, SystemFact] | None = None) -> dict[str, Any]:
    """The quantities a template reads that the stage implies rather than states; the
    system's facts say whether the structure it starts from carries velocities."""
    temp = stage.get("temperature_k")
    ramp = temp if isinstance(temp, dict) else None
    out: dict[str, Any] = {"kind": stage.get("kind")}
    # no run to continue: the first stage, or a run before it that left no wavefunction
    source = spec.starts_from(stage["name"]) if stage.get("name") else None
    out["fresh_start"] = bool(facts and FRESH_START in facts) or (
        source is None and bool(spec.stages))
    steps = stage.get("steps")
    if steps is None and stage.get("duration_ps") and step_ps:
        steps = round(stage["duration_ps"] / step_ps)
    out["steps"] = steps
    sampling = stage.get("sampling_ps")
    out["sampling_steps"] = round(sampling / step_ps) if sampling and step_ps else None
    if stage.get("kind") != "molecular_dynamics" or stage.get("ensemble") in (None, "NVE"):
        out["thermostat"] = "none"
    else:
        out["thermostat"] = "ramp" if ramp is not None else "constant"
    # a free box continues earlier dynamics, or starts from rest — after a minimisation, as
    # the first stage, or from a structure that carries no velocities — and draws them afresh
    if facts and "gen-vel" in facts:  # the structure says it
        continues = str(facts["gen-vel"].value).lower() != "yes"
    else:
        continues = source is not None and source.kind == "molecular_dynamics"
    out["barostat"] = ("none" if stage.get("ensemble") != "NPT"
                       else "NPT_restrained" if stage.get("restraints")
                       else "NPT_free" if continues else "NPT_from_rest")
    kinds = (facts[COMPONENT_KINDS].value.split() if facts and COMPONENT_KINDS in facts
             else [s.kind for s in spec.system.subsystems.values()])
    membrane = "membrane" in kinds
    out["geometry"] = "membrane" if membrane else "bulk"
    out["pressure_axes"] = 2 if membrane else 1  # in the plane, along the normal
    region = stage.get("qm_region") or {}
    out["open_shell"] = bool(region) and spin_multiplicity(region.get("multiplicity")) > 1
    out["temperature_k"] = ramp.get("to_k") if ramp is not None else temp
    # a coupled run's QM atoms come first in CPMD's order, every MM atom after them: one
    # thermostat chain each, so the few stiff QM atoms are not left to a chain the MM
    # water of the whole box satisfies
    qm, total = _count(facts, QM_ATOMS), _count(facts, TOTAL_ATOMS)
    out["local_thermostat"] = (stage.get("regime") == "qmmm" and qm is not None
                               and total is not None and 0 < qm < total)
    target = out["temperature_k"]
    out["nose_ions_local"] = (
        f"2\n{target:g} {NOSE_FREQUENCY:g}\n{target:g} {NOSE_FREQUENCY:g}\n"
        f"2\n1 1 {qm}\n2 {qm + 1} {total}"
        if out["local_thermostat"] and out["thermostat"] == "constant"
        and isinstance(target, int | float) else None)
    out["ramp_start_k"] = ramp.get("start_k") if ramp is not None else None
    out["temperature_ramp"] = (
        " ".join(f"{v:g}" for v in (ramp["start_k"], ramp["to_k"], ramp["rate_k_per_au"]))
        if ramp is not None and ramp.get("start_k") is not None
        and ramp.get("rate_k_per_au") is not None else None)
    return out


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


class MethodFit(BaseModel):
    verdict: Literal["compatible", "incompatible", "unknown"]
    elements: list[str] = Field(default_factory=list)
    reason: str


class Protocol(BaseModel):
    """A published sequence of stages, with the source that published it."""

    id: str
    title: str
    applicability: str  # when this pipeline is the right one to start from
    system_class: str = ""  # the class of system its sequence holds for
    aliases: list[str] = Field(default_factory=list)  # ids it was published under before
    scope: Scope = "project"
    given: list[str] = Field(default_factory=list)  # the file kinds the researcher brings
    # how the energy is computed beyond the topology's force field: a QM method and its
    # coupling, for a protocol whose stages are QM/MM
    hamiltonian: Hamiltonian | None = None
    stages: list[Stage] = Field(min_length=1)
    stage_basis: dict[str, ValueBasis] = Field(default_factory=dict)
    #: each in a deliverable's words: its name, the observable's fields, and the
    #: ``reference_frame`` it is measured from (core/simulation.py::observable_of)
    deliverables: list[dict[str, Any]] = Field(default_factory=list)
    # rules across its stages, each value as ``$<stage>.<key>`` of what the stage renders
    invariants: list[Invariant] = Field(default_factory=list)
    sources: list[Source] = Field(min_length=1)  # without a source it is somebody's habit
    pitfalls: list[str] = Field(default_factory=list)  # finding ids that bite this
    validated_by: list[str] = Field(default_factory=list)
    notes: str = ""
    version: int = 1

    # where this file was actually found, which is not always what it claims
    layer: Scope | None = Field(default=None, exclude=True)

    @property
    def ref(self) -> str:
        return f"{self.id}@v{self.version}"

    def check_invariants(self, values: dict[str, dict]) -> list[InvariantResult]:
        """The rules relating values its stages render, against what is known of them:
        ``values`` holds each stage's values by name, every file of it at once. A rule on a
        stage not rendered yet is deferred."""
        return evaluate_invariants(self.invariants, values)

    @model_validator(mode="after")
    def _holds_together(self) -> Protocol:
        """Its stages as a protocol holds them (each named once, each starting from an
        earlier one), its deliverables over its stages, its rules on them."""
        said = stage_graph_problems(self.stages)
        if said:
            raise ValueError(f"{self.id}: {said[0]}")
        names = {s.name for s in self.stages}
        for name, basis in self.stage_basis.items():
            if name not in names:
                raise ValueError(f"{self.id}: basis names absent stage {name!r}")
            if basis.source is not None and basis.source >= len(self.sources):
                raise ValueError(f"{self.id}: stage {name} points at an absent source")
        spec = SimulationSpec.model_construct(stages=self.stages)
        for d in self.deliverables:
            over = d.get("over") or ""
            if over and over not in names:
                raise ValueError(f"{self.id}: deliverable {d.get('name')} is measured over "
                                 f"{over!r}, no stage of the protocol")
            try:
                observable_of(d, spec)
            except ValueError as exc:
                raise ValueError(f"{self.id}: deliverable {d.get('name')}: {exc}") from exc
        for invariant in self.invariants:
            unknown = sorted(invariant.scopes - {""} - names)
            if unknown:
                raise ValueError(f"{self.id}: invariant {invariant.id} names stage(s) not in "
                                 f"this protocol: {unknown}")
        return self


class ProtocolStore(LayeredStore[Protocol]):
    """Published pipelines, layered like the input sets (knowledge/catalog.py). An empty
    query lists them all; its stages' kinds and regimes count as what the protocol is."""

    model = Protocol
    kind = "protocol"
    dirname = "protocols"
    empty_query_lists_all = True

    def primary_text(self, item: Protocol) -> str:
        return f"{item.id} {item.title} " + " ".join(
            f"{s.name} {s.kind} {s.regime}" for s in item.stages)


class ValueCard(BaseModel):
    value: Any
    rationale: str | None = None
    source: Source | None = None
    validated_on: str = "not stated"
    reference: str


class MethodCard(BaseModel):
    id: str
    reference: str
    kind: str
    title: str
    applicability: str
    #: whether the region's potentials resolve, from the engine's species plan
    fit: MethodFit | None = None
    values: dict[str, ValueCard]
    sources: list[Source]


class ProtocolCard(BaseModel):
    reference: str
    sources: list[Source]
    stage_basis: dict[str, ValueBasis]


class MethodContext(BaseModel):
    methods: list[MethodCard] = Field(default_factory=list)
    protocol: ProtocolCard | None = None

    def compact(self) -> str:
        """Keep coverage and every value; coalesce identical validation statements."""
        lines = []
        validations: dict[str, list[str]] = {}
        for method in self.methods:
            line = method.reference.removeprefix("method:")
            if method.fit:
                line += f": {method.fit.verdict}" + (
                    f" for {','.join(method.fit.elements)}" if method.fit.elements else "")
            cutoff = method.values.get("cutoff_ry")
            if cutoff:
                source = cutoff.source
                basis = source.kind if source else (cutoff.rationale or "harness choice")
                line += f"; cutoff {cutoff.value:g} Ry ({basis})"
            lines.append(line)
            for name, value in method.values.items():
                validation = value.validated_on
                if validation.lower().startswith("not stated"):
                    validation = "not stated"
                if value.source is None or "harness choice" in value.validated_on.lower():
                    validation += "; " + ("mandate choice" if value.reference.startswith(
                        "mandate:") else "harness choice")
                validations.setdefault(validation, []).append(name)
        if self.protocol:
            lines.append(self.protocol.reference)
        lines.append("Validation:")
        for validation, names in validations.items():
            lines.append(",".join(dict.fromkeys(names)) + ": " + validation)
        return "\n".join(lines)


    def approval_lines(self) -> list[str]:
        """The compact account plus identifiable citations and stage-length evidence."""
        lines = self.compact().splitlines()
        for method in self.methods:
            cutoff = method.values.get("cutoff_ry")
            if cutoff and cutoff.source:
                source = cutoff.source
                lines.append(f"{method.reference}#cutoff_ry: {source.text}"
                             + (f" ({source.locator})" if source.locator else ""))
        if self.protocol:
            for stage, basis in self.protocol.stage_basis.items():
                source = self.protocol.sources[basis.source] if basis.source is not None else None
                citation = ((source.locator or source.text) if source
                            else "no source; harness choice")
                lines.append(f"{stage}: {basis.rationale or 'rationale not stated'}; "
                             f"validated on: {basis.validated_on or 'not stated'}; {citation}")
        return lines


def protocol_of(ctx, spec: SimulationSpec | None) -> Protocol | None:
    """The published protocol a study's stages follow; None when it names none this
    machine has (unknown, or a layer's file that does not load)."""
    if spec is None or not spec.protocol:
        return None
    store = ctx.protocols or ProtocolStore.default()
    try:
        return store.get_versioned(spec.protocol)[0]
    except (KeyError, ValueError):
        return None


def region_elements(manifest: Manifest | None,
                    selections: Iterable[ResolvedSelection] | None) -> dict[str, int] | None:
    """The selected atoms' elements from the manifest; any unknown atom leaves the fit unknown."""
    if manifest is None or selections is None:
        return None
    atoms = {atom for selection in selections for atom in selection.atoms()}
    return element_counts(manifest, atoms) if atoms else None


def element_counts(manifest: Manifest, ordinals: Iterable[int]) -> dict[str, int] | None:
    """Each element's count over these atoms, each once; None when one has no element."""
    counts: Counter[str] = Counter()
    for ordinal in set(ordinals):
        found = manifest.atom(ordinal)
        if found is None or found[1].element is None:
            return None
        counts[found[1].element] += 1
    return dict(counts)


def method_context(methods: Iterable[MethodSpec], protocol: Protocol | None = None, *,
                   fits: Mapping[str, MethodFit] | None = None,
                   choices: Mapping[str, Mapping[str, tuple[Any, str]]] | None = None
                   ) -> MethodContext:
    """Build cards from loaded knowledge and the engine's species evidence; nothing written."""
    cards = []
    for method in methods:
        cards.append(MethodCard(
            id=method.id, reference=f"method:{method.ref}", kind=method.kind,
            title=method.title, applicability=method.applicability,
            fit=(fits or {}).get(method.id),
            values={key: ValueCard(value=value.value, rationale=value.rationale,
                                  source=method.sources[value.source]
                                  if value.source is not None else None,
                                  validated_on=value.validated_on or "not stated",
                                  reference=f"method:{method.ref}#{key}")
                    for key, value in method.parameters.items()}, sources=method.sources))
    for card in cards:
        for name, (value, origin) in (choices or {}).get(card.id, {}).items():
            if origin.startswith("mandate:"):
                card.values[name] = ValueCard(value=value, rationale="mandate choice",
                                              reference=origin)
    return MethodContext(methods=cards, protocol=ProtocolCard(
        reference=f"protocol:{protocol.ref}", sources=protocol.sources,
        stage_basis=protocol.stage_basis) if protocol else None)


def knowledge_exists(reference: str, *, methods: MethodStore | None = None,
                     protocols: ProtocolStore | None = None,
                     templates: TemplateStore | None = None) -> bool:
    """Resolve an exact loaded version and optional parameter; never substitute another version."""
    match = re.fullmatch(r"(method|protocol|template):(.+)@v(\d+)(?:#(.+))?", reference)
    if match is None:
        return False
    kind, name, version, parameter = match.groups()
    store = {"method": methods, "protocol": protocols, "template": templates}[kind]
    if store is None:
        return False
    try:
        item = store.get(name)
    except KeyError:
        return False
    return (str(item.version) == version
            and (parameter is None or parameter in getattr(item, "parameters", {})))


def knowledge_resolver(protocols: ProtocolStore | None = None):
    """``knowledge_exists`` over the loaded stores, the given protocols in place of the
    published ones: what a basis's knowledge references are checked against."""
    from functools import partial

    return partial(knowledge_exists, methods=MethodStore.default(),
                   protocols=protocols or ProtocolStore.default(),
                   templates=TemplateStore.default())
