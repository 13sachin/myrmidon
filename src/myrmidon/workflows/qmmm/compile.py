"""A QM/MM study's spec carried to its study: what keeps it from compiling, each system it
runs on built through the recorded steps (one per arm of a chemical-state comparison, else
one), and the protocol and mandate calls over them."""

from __future__ import annotations

import re
from pathlib import PurePath
from typing import Any

from myrmidon.core.mandate import LockRule
from myrmidon.core.provenance import ProvenanceEvent
from myrmidon.core.simulation import QMRegion, Scan, SimulationSpec, Stage
from myrmidon.core.study_spec import CompiledSpec, resname, value_at
from myrmidon.core.tool import ToolContext
from myrmidon.core.validation import Precondition
from myrmidon.orchestration.spec import STATED, arm_files, bare_key, length_keys
from myrmidon.workflows.qmmm.binding import (
    _atom,
    _bound_system,
    _observable,
    _subsystem,
    _System,
    _unbound,
)
from myrmidon.workflows.qmmm.evidence import production_problem, resolved
from myrmidon.workflows.qmmm.spec import ComparisonSpec, NamedComparisons, QMMMSpec, undecided

#: the published sequence ``sampling`` sets where the spec names none (``sampling.protocol``):
#: classical conditioning, then the coupled anneal, NVE check, heating, equilibration and
#: production of a region crossing bonds
SAMPLED_PROTOCOL = "qmmm_covalent_region"
#: the spec's names for the stages of the published sequence it sets
ROLES = {"classical_equilibration": "equilibrate", "coupled_production": "production"}
#: the classical arm of a classical baseline: a production from the classical equilibration
CLASSICAL_PRODUCTION = "mm_production"
#: each stage length a spec states, by the stage word it sets
LENGTHS = {"sampling.classical.restrained_nvt_ps": "equilibrate_nvt",
           "sampling.classical.restrained_npt_ps": "equilibrate_npt",
           "sampling.classical.equilibration_ps": "classical_equilibration",
           "sampling.classical.production_ps": "classical_production",
           "sampling.coupled.production_ps": "coupled_production"}
#: where a spec states the length of a coupled stage before the production
COUPLED_STAGES = "sampling.coupled.stages"
DEFAULT = "protocol default"


def sampled_protocol(spec: QMMMSpec) -> str:
    """The published sequence the spec's sampling sets: the one it names
    (``sampling.protocol``), else ``SAMPLED_PROTOCOL``."""
    named = spec.sampling.protocol if spec.sampling is not None else None
    return named or SAMPLED_PROTOCOL


def published_stages(protocol: str) -> dict[str, Stage]:
    """The stages of a published sequence, by name; none for a name nothing is published
    under."""
    from myrmidon.knowledge.methods import ProtocolStore

    try:
        return {s.name: s for s in ProtocolStore.default().get(protocol).stages}
    except KeyError:
        return {}


def coupled_stages(protocol: str = SAMPLED_PROTOCOL) -> dict[str, Stage]:
    """The coupled stages of a published sequence whose length ``sampling.coupled.stages``
    states, by name: each before the production, whose length is ``production_ps``."""
    return {name: s for name, s in published_stages(protocol).items()
            if s.regime == "qmmm" and name != ROLES["coupled_production"]}


def default_rows(spec: QMMMSpec) -> list[tuple[str, Any, str]]:
    """Each length, annealing factor and cutoff the study leaves to its protocol or preset."""
    rows = []
    template = sampled_protocol(spec)
    basis = f"{DEFAULT} ({template})"
    if spec.method is not None or spec.sampling is not None:  # it runs the coupled stages
        stated = spec.sampling.coupled.stages if spec.sampling and spec.sampling.coupled else {}
        for name, stage in coupled_stages(template).items():
            said = stated[name].model_fields_set if name in stated else set()
            kept = {"steps", "duration_ps", "annealing_factor"} - said
            if said & {"steps", "duration_ps"}:
                kept -= {"steps", "duration_ps"}
            held = stage.model_dump(mode="json", include=kept, exclude_none=True)
            # a stage stated in part keeps the rest of the protocol's on rows of their own
            rows_of = list(held.items()) if name in stated else [(None, held)] * bool(held)
            for key, value in rows_of:
                path = ".".join(filter(None, [COUPLED_STAGES, name, key]))
                rows.append((path, value, basis))
    published = published_stages(template)
    if spec.sampling is not None and spec.sampling.classical is not None:
        for path, word in LENGTHS.items():  # a restrained phase the spec leaves to the protocol
            if word in published and value_at(spec, path) is None:
                rows.append((path, published[word].duration_ps, basis))
    if spec.method is not None and spec.method.cutoff_ry is None:
        rows.append(("method.cutoff_ry", None, f"{spec.method.preset} preset"))
    return rows


def length_origins(spec: QMMMSpec, names: list[str]) -> dict[str, str]:
    """Whether each named stage of the compiled protocol has its length stated in the spec
    or keeps the protocol's: a stage is read as the published (or design-added) stage it
    copies, whatever arm prefix or start suffix the copy carries; a stage of no length is
    left out."""
    published = published_stages(sampled_protocol(spec))
    sampling = spec.sampling
    stated = {ROLES["coupled_production"], CLASSICAL_PRODUCTION}
    if sampling is not None and sampling.classical is not None:
        stated.add(ROLES["classical_equilibration"])
        stated |= {word for path, word in LENGTHS.items()
                   if word in published and value_at(spec, path) is not None}
    if sampling is not None and sampling.coupled is not None:
        stated |= {name for name, held in sampling.coupled.stages.items()
                   if held.steps or held.duration_ps}
    bases = sorted([*published, CLASSICAL_PRODUCTION], key=len, reverse=True)
    out = {}
    for name in names:
        base = next((b for b in bases
                     if re.fullmatch(rf"(?:\w+_)?{re.escape(b)}(?:_s\d+)?", name)), None)
        if base in stated:
            out[name] = STATED
        elif base in published and (published[base].steps or published[base].duration_ps):
            out[name] = DEFAULT
    return out


#: the reference calculation over the coupled production's frames, for a calibration
REFERENCE_FORCES = "reference_forces"


#: the fields whose lock the harness holds: a stage's length and step at the gate, an engine
#: key the spec passes through, the built system the mandate pins, the budget its digest
#: holds, and a comparison's design as its signed baseline freezes it
LOCKABLE = ("sampling.classical.equilibration_ps", "sampling.classical.production_ps",
            "sampling.classical.restrained_nvt_ps", "sampling.classical.restrained_npt_ps",
            "sampling.coupled.production_ps", "sampling.coupled.stages",
            "sampling.classical.timestep_fs",
            "sampling.coupled.timestep_fs", "overrides", "system.source", "system.keep",
            "system.states", "system.model", "system.conditions.temperature_k",
            "system.conditions.pressure_bar", "budget")


FROZEN_DESIGN = ("design.primary", "design.roles", "design.arms", "design.contrast",
                 "design.meaningful_effect", "design.contrasts")


def stage_words(spec: QMMMSpec) -> set[str]:
    """The names a spec's ``over`` and ``overrides`` may give a stage: each stage of the
    published sequence it starts from, the role words for them, and the stages and roles the
    design adds (a comparison's ``each_arm``, a classical baseline's classical production,
    the reference calculation)."""
    words = set(published_stages(sampled_protocol(spec))) | set(ROLES)
    if spec.design.compares:
        words.add("each_arm")
    if spec.design.mode == "classical_baseline":
        words |= {CLASSICAL_PRODUCTION, "classical_production"}
    if spec.sampling is not None and spec.sampling.coupled is not None \
            and spec.sampling.coupled.reference_frames:
        words.add(REFERENCE_FORCES)
    return words


def _question(spec):
    return spec.aim or f"{spec.design.kind} {spec.design.state or spec.design.mode}"


def problems(spec: QMMMSpec, ctx: ToolContext | None = None) -> list[str]:
    """What keeps a QM/MM spec from compiling, each as ``field: cause``: a value of its own
    nobody decided, a sequence it cannot start from, a design or measurement this harness
    cannot bind yet, a name that is no stage of the sequence, a lock nothing can hold, and,
    given the context that knows the engines' keys, an override key no stage reads."""
    from myrmidon.knowledge.methods import MethodStore, ProtocolStore
    from myrmidon.orchestration.mandate import question_problem
    from myrmidon.orchestration.spec import system_problems

    out = [f"{name}: undecided" for name in undecided(spec)]
    if issue := question_problem(_question(spec)):
        out.append(f"aim: {issue.summary}")
    if not spec.system.source.files:
        out += system_problems(spec)
    template = sampled_protocol(spec)
    published = published_stages(template)
    if not _sets_lengths(published):
        sequences = ", ".join(p.id for p in ProtocolStore.default().all()
                              if _sets_lengths(published_stages(p.id)))
        return [*out, f"sampling.protocol: no protocol is published as {template}; the "
                f"published QM/MM protocols: {sequences}" if not published else
                f"sampling.protocol: the spec's lengths need both a classical stage "
                f"{ROLES['classical_equilibration']} and a coupled stage "
                f"{ROLES['coupled_production']}, which {template} lacks; the published "
                f"protocols that have both: {sequences}"]
    stages = stage_words(spec)
    methods = {m.id: m for m in MethodStore.default().all()}
    if spec.method is not None and getattr(methods.get(spec.method.preset), "kind", "") != "qm":
        out.append(f"method.preset: {spec.method.preset!r} is no published QM method")
    for name, measure in spec.measure.items():
        out += [f"measure.{name}.{why}" for why in _unbound(
            measure, stages, set(spec.system.keep.chains) if spec.system.keep else set(),
            template)]
    if spec.system.source.files:
        if spec.design.mode == "chemical_state":
            out.append("system.source: a chemical-state comparison builds each arm's system "
                       "from a deposit or a structure, not from prepared files")
        out += [f"system.states.{label}.form: prepared files are built in their own forms; "
                "a residue's form is set where a deposit or a structure is built"
                for label, state in spec.system.states.items() if state.form is not None]
    region = spec.method.region if spec.method else None
    if region is not None and region.charge is not None and spec.design.mode == "chemical_state":
        members = region.residues + region.ligands + region.hetero
        members += [resname(label) for label in members]
        out += [f"method.region.charge: arm {arm} sets the state of {label}, in the QM region, "
                "so the region's charge differs between the arms; leave it to be derived"
                for arm, held in spec.design.arms.items() for label in held.states
                if label in members]
    out += _proton_problems(spec)
    primary = spec.measure.get(spec.design.primary)
    if not spec.design.compares and primary:
        name = ROLES.get(primary.over, primary.over)
        if name in published and (problem := production_problem(name, published[name], None)):
            out.append(f"measure.{spec.design.primary}.over: {problem['message']}")
    several = [held for held in [primary.pairs, *primary.arm_pairs.values()] if len(held) > 1
               ] if primary is not None and primary.quantity == "pair_distance" else []
    if several:  # the design binds one quantity
        out.append(f"measure.{spec.design.primary}.pairs: it states "
                   f"{', '.join(several[0])}: name one")
    if spec.design.compares and primary is not None \
            and primary.over not in ("each_arm", "coupled_production"):
        out.append(f"measure.{spec.design.primary}.over: a comparison's primary measurement "
                   "is taken over each arm (each_arm)")
    coupled = spec.sampling.coupled if spec.sampling is not None else None
    stated = coupled.stages if coupled is not None else {}
    named = coupled_stages(template)
    out += [f"{COUPLED_STAGES}.{name}: no coupled stage of {template} before its "
            f"production is named so; its stages: {', '.join(named)}"
            for name in stated if name not in named]
    out += [f"{COUPLED_STAGES}.{name}.annealing_factor: {name} of {template} does not "
            "anneal" for name, length in stated.items()
            if length.annealing_factor is not None and name in named
            and named[name].annealing_factor is None]
    out += [f"{path}: no stage of {template} is named {word}" for path, word in LENGTHS.items()
            if word not in published and word not in ROLES and word != "classical_production"
            and value_at(spec, path) is not None]
    lengths = length_keys()
    for name, keys in spec.overrides.items():
        if name not in stages:
            out.append(f"overrides.{name}: no stage of {template} is named so")
        field = (f"{COUPLED_STAGES}.{name}.steps or .duration_ps" if name in named
                 else "sampling")
        out += [f"overrides.{name}.{key}: a stage's length is set in the spec ({field}) or "
                "by the protocol, which price it; an engine key cannot set it"
                for key in keys if bare_key(key) in lengths]
    if ctx is not None:
        out += _unread_overrides(ctx, spec, lengths)
    keep = spec.system.keep
    kept = set(keep.ligands + keep.hetero + keep.waters) if keep else None
    region = spec.method.region if spec.method else None
    if region is not None and kept is not None:
        out += [f"method.region: {label} is not kept (system.keep)"
                for label in region.ligands + region.hetero + region.waters
                if label not in kept]
        chains = set(spec.system.keep.chains)
        out += [f"method.region.residues: {label} is in no kept chain"
                for label in region.residues if label.split(":")[0] not in chains]
    lockable = LOCKABLE + (FROZEN_DESIGN if spec.design.compares else ())
    out += [f"locks: {lock.field} cannot be held by a lock yet" for lock in spec.locks
            if not any(lock.field == f or lock.field.startswith(f + ".") for f in lockable)]
    out += [f"locks: {lock.field} holds no length the spec states" for lock in spec.locks
            if lock.field == COUPLED_STAGES and not stated
            or lock.field.startswith(COUPLED_STAGES + ".")
            and lock.field.split(".")[3] not in stated]
    if ctx and ctx.workspace and spec.system.source.files and spec.method:
        from myrmidon.engines.facts import system_manifest

        files = spec.system.source.files
        paths = {kind: ctx.workspace.resolve(path) for kind, path in files.items()}
        manifest = system_manifest(ctx, paths, cached_only=True)
        if manifest is not None:
            held = _bound_system(ctx, spec, files, spec.system.states, out, manifest)
            if held:
                _measurements(spec, {"": held}, out)
    return out


def _sets_lengths(published: dict[str, Stage]) -> bool:
    """Whether a published sequence has the classical stage and the coupled production whose
    lengths a QM/MM spec sets."""
    return getattr(published.get(ROLES["classical_equilibration"]), "regime", "") == "mm" \
        and getattr(published.get(ROLES["coupled_production"]), "regime", "") == "qmmm"


def _proton_problems(spec: QMMMSpec) -> list[str]:
    """Each ``proton_on`` that names no atom able to carry the proton of its state's form."""
    from myrmidon.knowledge.chemistry import proton_sites

    held = {f"system.states.{label}": state for label, state in spec.system.states.items()}
    if spec.design.arms and spec.design.mode == "chemical_state":
        held |= {f"design.arms.{arm}.states.{label}": state
                 for arm, one in spec.design.arms.items() for label, state in one.states.items()}
    return [f"{where}.proton_on: {state.proton_on} cannot carry the proton of {state.form}"
            + (f"; its atoms: {', '.join(proton_sites(state.form))}" if proton_sites(state.form)
               else "; this form has one place for it")
            for where, state in held.items()
            if state.proton_on is not None and state.proton_on not in proton_sites(state.form)]


def _unread_overrides(ctx: ToolContext, spec: QMMMSpec, lengths: set[str]) -> list[str]:
    """Each override key that no stage it is stated for reads, with the nearest keys the
    stage does read, as the mandate refuses it once built: the stages are the published
    sequence's and a classical baseline's classical production."""
    from myrmidon.orchestration.mandate import unread_targets

    stages = list(published_stages(sampled_protocol(spec)).values())
    if spec.design.mode == "classical_baseline":
        stages.append(_classical_production(spec))
    names = {s.name for s in stages}
    out = []
    for word, said in spec.overrides.items():
        keys = {k: v for k, v in said.items() if bare_key(k) not in lengths}
        read = {**ROLES, "classical_production": CLASSICAL_PRODUCTION}.get(word, word)
        targets = ([ROLES["coupled_production"], *([CLASSICAL_PRODUCTION] * (CLASSICAL_PRODUCTION
                                                                          in names))]
                   if word == "each_arm" else [read])
        for target in dict.fromkeys(t for t in targets if t in names):
            out += [f"overrides.{word}: {finding.message}" for finding in unread_targets(
                ctx, [LockRule(said=f"overrides.{word}", target=target, keys=keys)], stages)]
    return out


def _arms(spec: QMMMSpec) -> list[str]:
    """The arms the design samples; one unnamed arm for a single state."""
    return list(spec.design.arms) if spec.design.compares else [""]


def _systems_of(spec: QMMMSpec) -> list[str]:
    """The systems the design builds: one per arm of a chemical-state comparison, else one."""
    return list(spec.design.arms) if spec.design.mode == "chemical_state" else [""]


def _arm_states(spec: QMMMSpec, system: str) -> dict:
    """The chemical states a system is built in: the system's, each arm's over them."""
    states = dict(spec.system.states)
    if system:
        states.update(spec.design.arms[system].states)
    return states


def _classical_production(spec: QMMMSpec) -> Stage:
    """The classical arm of a classical baseline: a production from the classical
    equilibration."""
    sampling = spec.sampling
    return Stage.model_validate({
        "name": CLASSICAL_PRODUCTION, "kind": "molecular_dynamics",
        "starts_from": ROLES["classical_equilibration"], "ensemble": "NVT",
        "temperature_k": spec.system.conditions.temperature_k,
        # a length nobody stated is reported as undecided, and the stage held to a placeholder
        "duration_ps": (sampling.classical.production_ps if sampling and sampling.classical
                        else None) or 1.0})


def _sequence(spec: QMMMSpec, published, systems: dict[str, _System | None]
              ) -> tuple[list[Stage], dict[str, list[str]], dict[tuple[str, str], str]]:
    """The stages the design runs, the stages each spec word stands for, and the stage each
    arm of each start is read on: the published sequence with the spec's lengths and
    conditions and its system's region; a classical baseline's classical production
    branching from the classical equilibration; for a chemical-state comparison, the
    sequence once per arm (``<arm>_<stage>``), each on its own built system; each further
    start a copy of the sequence from its classical equilibration on (``<stage>_s<n>``);
    and, for reference frames, the reference calculation over the coupled production's
    frames, the production writing one frame per reference."""
    conditions, sampling = spec.system.conditions, spec.sampling
    coupled, production = sampling.coupled, ROLES["coupled_production"]
    base: list[Stage] = []
    for at, stage in enumerate(published.stages):
        data = stage.model_dump(mode="json", exclude_defaults=True)
        if at and not data.get("starts_from"):  # written out, so a copy keeps its chain
            data["starts_from"] = published.stages[at - 1].name
        if isinstance(data.get("temperature_k"), (int, float)):
            data["temperature_k"] = conditions.temperature_k
        elif isinstance(data.get("temperature_k"), dict):
            data["temperature_k"] = {**data["temperature_k"], "to_k": conditions.temperature_k}
        if data.get("pressure_bar") is not None and conditions.pressure_bar is not None:
            data["pressure_bar"] = conditions.pressure_bar
        if stage.name == ROLES["classical_equilibration"]:
            data.pop("steps", None)
            data["duration_ps"] = sampling.classical.equilibration_ps
        for path, word in LENGTHS.items():  # the restrained phases, where the spec states them
            if word == stage.name and (said := value_at(spec, path)) is not None:
                data["duration_ps"] = said
        if stage.name == production:
            data.pop("steps", None)
            data["duration_ps"] = coupled.production_ps
            if coupled.reference_frames:
                data["sampling_ps"] = round(coupled.production_ps / coupled.reference_frames, 9)
        if stage.name in coupled.stages:
            stated = coupled.stages[stage.name].model_dump(exclude_none=True)
            if {"steps", "duration_ps"} & set(stated):  # a length stated replaces the protocol's
                data.pop("steps", None)
                data.pop("duration_ps", None)
            data.update(stated)
        base.append(Stage.model_validate(data))
    if spec.design.mode == "classical_baseline":
        base.append(_classical_production(spec))
    if coupled.reference_frames:
        base.append(Stage(
            name=REFERENCE_FORCES, kind="single_point_calculation", regime="qmmm",
            starts_from=production, qm_region=QMRegion(components=["quantum_region"]),
            scan=Scan(parameter="frames", values=list(range(1, coupled.reference_frames + 1)))))
    names = [s.name for s in base]
    shared = set(names[:names.index(ROLES["classical_equilibration"])])
    read = {"qmmm": production, "mm": CLASSICAL_PRODUCTION}
    first = next(iter(systems))
    stages: list[Stage] = []
    named: dict[str, list[str]] = {}
    read_on: dict[tuple[str, str], str] = {}
    for system, held in systems.items():
        for start in range(1, spec.design.starts + 1):
            def renamed(name: str, start: int = start, system: str = system) -> str:
                again = f"s{start}" if start > 1 and name not in shared else ""
                return "_".join(filter(None, [system, name, again])) if name else ""

            for stage in base:
                if start > 1 and stage.name in shared:
                    continue
                copy = stage.model_copy(deep=True, update={
                    "name": renamed(stage.name), "starts_from": renamed(stage.starts_from)})
                if held is not None and system != first:
                    copy.parameters_from = held.files["topology"]
                if held is not None and copy.qm_region is not None:
                    copy.qm_region = QMRegion.model_validate(held.region)
                stages.append(copy)
                named.setdefault(stage.name, []).append(copy.name)
            for arm in [system] if system else _arms(spec):
                read_on[(arm, f"start_{start}")] = renamed(read.get(arm, production))
    for word, stage in (*ROLES.items(), ("classical_production", CLASSICAL_PRODUCTION)):
        named[word] = named.get(stage, [])
    order = [s.name for s in stages]
    named["each_arm"] = sorted(set(read_on.values()), key=order.index)
    return stages, named, read_on


def build(ctx: ToolContext, spec: QMMMSpec, deposit: str | None, step
          ) -> dict[str, dict[str, str]] | str | None:
    """The systems a QM/MM study runs on, built from its deposit through the recorded steps
    (``step``): one per arm of a chemical-state comparison, else one, each by name (""
    for the one system); none for a spec of prepared files; None where a step stopped, a
    ``field: cause`` where the deposit does not hold what the spec keeps."""
    systems: dict[str, dict[str, str]] = {}
    for system in _systems_of(spec) if deposit else []:
        built = _build_system(ctx, spec, deposit, system, step)
        if built is None or isinstance(built, str):
            return built
        systems[system] = built
    return systems


def _hamiltonian(spec, published):
    method = spec.method
    hamiltonian = published.hamiltonian.model_dump(mode="json", exclude_defaults=True)
    if spec.system.model is not None:  # the MM method is the one covering the force field
        hamiltonian["mm"] = spec.system.model.force_field
    hamiltonian["qm"] = {"method": method.preset,
                         **({"cutoff_ry": method.cutoff_ry} if method.cutoff_ry else {}),
                         **({"pseudopotential_species": {
                             el: pp.file for el, pp in method.pseudopotentials.items()},
                             "pseudopotential_lmax": {
                             el: pp.lmax for el, pp in method.pseudopotentials.items()}}
                            if method.pseudopotentials else {})}
    return hamiltonian


def preview_spec(spec: QMMMSpec) -> CompiledSpec:
    """Expand every arm and start before binding the region to particular atoms."""
    from myrmidon.knowledge.methods import ProtocolStore

    if undecided(spec) or not _sets_lengths(published_stages(sampled_protocol(spec))):
        return CompiledSpec()
    published = ProtocolStore.default().get(sampled_protocol(spec))
    stages, named, _ = _sequence(spec, published, dict.fromkeys(_systems_of(spec)))
    return CompiledSpec(protocol={"stages": stages, "protocol": published.ref,
                                  "hamiltonian": _hamiltonian(spec, published)},
                        mandate={"locks": _locks(spec, stages, named)})


def _measurements(spec, bound, problems):
    """Bind the measurements and site to the available systems, independently of timing."""
    first = next(iter(bound.values()))
    definitions, selections = {}, {}
    for name, measure in spec.measure.items():
        defined = {}  # per system the arm is built on: a state may rename an atom it holds
        for key, held in bound.items():
            at = _observable(name, measure, held, selections, problems, key)
            if at is not None:
                defined[key] = at
        if not defined:
            continue
        definitions[name] = defined
    site = spec.design.site  # each part of the site the design names, a selection the study reads
    for part, label in ([("metal", site.metal), ("ligand", site.ligand)] + [
            (f"residue_{n}", label) for n, label in enumerate(site.residues, 1)]
            if site is not None else []):
        if label is not None and _subsystem(label, first, selections, f"site_{part}") is None:
            problems.append(f"design.site: {label!r} names nothing of the built system")
    return definitions, selections


def compile_spec(ctx: ToolContext, spec: QMMMSpec, systems: dict[str, dict[str, str]],
                 archived: str) -> CompiledSpec:
    """The published sequence with the spec's lengths, conditions and region; a
    comparison's arms and starts; the measurements; the design; the locks and the recovery
    allowed; and the archived revision pinned."""
    from myrmidon.knowledge.methods import ProtocolStore

    out = CompiledSpec()
    published = ProtocolStore.default().get(sampled_protocol(spec))
    bound: dict[str, _System] = {}
    for system, files in systems.items():
        held = _bound_system(ctx, spec, files, _arm_states(spec, system), out.problems)
        if held is None:
            return out
        bound[system] = held
    if out.problems:
        return out
    first = next(iter(bound.values()))
    stages, named, read_on = _sequence(spec, published, bound)
    design = spec.design

    definitions, selections = _measurements(spec, bound, out.problems)
    observables = {}
    for name, defined in definitions.items():
        measure = spec.measure[name]
        shared = next(iter(defined.values()))
        over = named.get(measure.over) or [measure.over]
        if design.compares and measure.over in ("each_arm", "coupled_production"):
            for (arm, start), stage in read_on.items():
                observables[f"{name}_{arm}_{start}"] = {
                    **defined.get(arm, shared), "over": stage}
        elif len(over) == 1:
            observables[name] = {**shared, "over": over[0]}
        else:
            observables.update({f"{name}_{stage}": {**shared, "over": stage}
                                for stage in over})
    if out.problems:
        return out

    system_files = [{"path": path, "kind": kind} for kind, path in first.files.items()] + [
        {"path": held.files["topology"], "kind": "topology"}
        for held in list(bound.values())[1:]]
    out.protocol.update({
        "system_description": f"{spec.system.source.pdb or 'supplied system'}: "
                              f"{design.kind} {design.state or design.mode}",
        "system_files": system_files, "hamiltonian": _hamiltonian(spec, published),
        "protocol": published.ref,
        "stages": [s.model_dump(mode="json", exclude_defaults=True) for s in stages],
        "observables": observables, **({"selections": selections} if selections else {})})
    roles = (_roles(design.roles, first) if design.roles is not None else None)
    if design.compares:
        starts = sorted({start for _, start in read_on})
        followup = ([{"id": "further_start", "trigger": "the first starts leave the sign or "
                      "the size of the contrast unresolved"}]
                    if design.allow_followup_start else [])
        # a classical baseline's arms both continue from one start, as the design's table
        # states; a chemical state's arms are seeded apart on the start they share
        independence = ("shared_start" if design.mode == "classical_baseline"
                        else "velocity_seed")

        contrasts = design.all_contrasts()
        leading = contrasts[0]

        def compared(name: str, held) -> dict:
            """One contrast of one measurement between the arms, with that contrast's
            hypothesis and expected sign; the primary's in the first contrast is the one
            the result is read from, with the follow-up, and the primary's in each contrast
            carries that contrast's smallest effect."""
            primary = name == design.primary
            return ComparisonSpec.model_validate({
                "hypothesis": held.hypothesis,
                "competing_explanation": held.competing_explanation,
                "observable": name, "arms": list(design.arms), "contrast": held.contrast,
                "matched_starts": [{"id": start, "independence": independence,
                                    "stages": {arm: read_on[(arm, start)]
                                               for arm in design.arms}} for start in starts],
                **({"expected_sign": held.expected_sign} if held.expected_sign else {}),
                **({"meaningful_effect": held.meaningful_effect}
                   if primary and held.meaningful_effect else {}),
                **({"roles": roles} if roles else {}),
                "allowed_followups": followup if primary and held is leading else []}
            ).model_dump(mode="json", exclude_defaults=True)

        # every measurement over each arm is contrasted and reported, once per contrast:
        # the first contrast under the measurement's name, each further one under
        # <measurement>_<contrast>; the primary of the first is the result
        comparisons = {
            name if held is leading else f"{name}_{held.contrast}": compared(name, held)
            for held in contrasts for name, measure in spec.measure.items()
            if measure.over == "each_arm"}
        stated = {
            "kind": f"{design.mode}_comparison", "comparison": design.primary,
            "comparisons": comparisons,
            "bindings": {start: {arm: {"stage": read_on[(arm, start)],
                                       "deliverable": f"{design.primary}_{arm}_{start}"}
                                 for arm in design.arms} for start in starts},
            **({"expected_sign": leading.expected_sign} if leading.expected_sign else {}),
            **({"meaningful_effect": leading.meaningful_effect}
               if leading.meaningful_effect else {})}
    else:
        production = observables[design.primary]["over"]
        stated = {
            "kind": "single_state", "state": design.state, "production": [production],
            "primary": [{"stage": production, "deliverable": design.primary}],
            **({"roles": roles} if roles else {})}
    out.protocol["workflow"] = {"kind": "qmmm", "design": stated}

    locks = _locks(spec, stages, named)
    budget = spec.budget
    out.mandate = {"question": _question(spec),
                   "ceiling_core_h": budget.ceiling_core_h, "reruns": budget.reruns,
                   "model_fixes": budget.model_fixes,
                   "locks": [lock.model_dump(mode="json", exclude_defaults=True)
                             for lock in locks],
                   "system_files": [archived, *arm_files(systems)]}
    return out


def _locks(spec, stages, named):
    from myrmidon.knowledge.methods import PS_PER, TemplateStore, templates_for, timestep_key

    locks: list[LockRule] = []
    said = {lock.field: lock.said for lock in spec.locks}
    for path, word in LENGTHS.items():
        if path in said:
            locks += [LockRule(said=said[path],
                               locks={f"{stage}.duration_ps": value_at(spec, path)})
                      for stage in named.get(word, [])]
    for name, length in spec.sampling.coupled.stages.items():
        path = f"{COUPLED_STAGES}.{name}"
        held = next((said[f] for f in said if f in (COUPLED_STAGES, path)
                     or f.startswith(path + ".")), None)
        if held is not None:
            locks += [LockRule(said=held, locks={f"{stage}.{key}": value for key, value in
                                                  length.model_dump(exclude_none=True).items()})
                      for stage in named.get(name, [])]
    # a condition held on every stage that states it, as that stage states it (a ramp to it)
    for condition in ("temperature_k", "pressure_bar"):
        path = f"system.conditions.{condition}"
        if path in said:
            locks += [LockRule(said=said[path], locks={
                f"{stage.name}.{condition}": stage.model_dump(mode="json",
                                                              exclude_none=True)[condition]})
                for stage in stages if getattr(stage, condition) is not None]
    # a step the spec states is settled on the key the templates of its dynamics write it
    # under, once per template
    templates = TemplateStore.default()
    for regime, word in (("mm", "classical"), ("qmmm", "coupled")):
        part = getattr(spec.sampling, word)
        if part is None or part.timestep_fs is None:
            continue
        stepped = {t.id: t for stage in stages
                   if stage.regime == regime and stage.kind == "molecular_dynamics"
                   for t in templates_for(stage.model_dump(mode="json"), templates)}
        for template in stepped.values():
            found = timestep_key(template, templates)
            if found is not None:
                key, unit = found
                locks.append(LockRule(
                    said=said.get(f"sampling.{word}.timestep_fs",
                                  f"sampling.{word}.timestep_fs = {part.timestep_fs:g}"),
                    target=template.id,
                    keys={key: round(part.timestep_fs * PS_PER["fs"] / PS_PER[unit], 6)}))
    for name, keys in spec.overrides.items():
        locks += [LockRule(said=said.get(f"overrides.{name}", f"overrides.{name}"),
                           target=stage, keys=keys) for stage in named.get(name, [])]
    return locks


def _roles(roles, system: _System) -> dict | None:
    atoms = {k: _atom(getattr(roles, k), system) for k in ("donor", "acceptor", "proton")
             if getattr(roles, k)}
    return None if None in atoms.values() else {"kind": roles.kind, **atoms}


def _build_system(ctx: ToolContext, spec: QMMMSpec, deposit: str, system: str, step
                  ) -> dict[str, str] | str | None:
    """One system of the spec built from its deposit, in the states of its arm (``system``;
    "" for the one system of a design that compares no chemical states): the chains, hetero
    groups and waters kept with the residue forms renamed, each kept ligand split out and
    parametrised from its molecule (or taken as the researcher's parameters), and the system
    built in a run directory of its own. Its structure, topology and index; None where a
    step stopped; a ``field: cause`` where a kept ligand was not split out."""
    from myrmidon.engines.structure.prepare import (
        ComponentFiles,
        StructureSelectRequest,
        select_structure,
    )
    from myrmidon.execution.jobs import (
        LigandRequest,
        build_system,
        parametrize_ligand,
    )

    keep, states = spec.system.keep, _arm_states(spec, system)
    forms = [f"{label}->{state.form}" for label, state in states.items()
             if ":" in label and state.form and state.form != resname(label)]
    selected = step(select_structure, StructureSelectRequest(
        structure=deposit, chains=keep.chains, keep=keep.hetero + keep.waters, mutations=forms,
        proton_on=[f"{label}:{state.proton_on}" for label, state in states.items()
                   if ":" in label and state.proton_on],
        ligands=list(dict.fromkeys(resname(label) for label in keep.ligands)),
        protein_output=f"{system or 'protein'}.pdb"), "system.keep")
    if selected is None:
        return None
    components = []
    for label in keep.ligands:
        stated = next(key for key in (label, resname(label)) if key in states)
        state, where = states[stated], f"system.states.{stated}"
        chain, residue = label.split(":")
        copy = next((a.path for a in selected[1:] if PurePath(a.path).stem.split("_")[:2] == [
            resname(label), chain + residue.removeprefix(resname(label))]), None)
        if copy is None:
            return f"system.keep.ligands: {label} was not split out of the deposit"
        if state.itp is not None:
            components.append(ComponentFiles(structure=state.gro or copy, itp=state.itp))
            continue
        made = step(parametrize_ligand, LigandRequest(
            structure=copy, smiles=state.smiles, net_charge=state.net_charge,
            multiplicity=state.multiplicity or 1, atom_types=state.atom_types,
            charge_method=state.charge_method, name=resname(label), by="researcher",
            said=f"{where} in the study spec"), where)
        if made is None:
            return None
        role = {a.role: a.path for a in made}
        components.append(ComponentFiles(structure=role["structure"], itp=role["itp"],
                                         restraints=role.get("position_restraints")))
    from myrmidon.orchestration.spec import system_request

    structure = next(a.path for a in selected if a.role == "structure")
    built = step(build_system, system_request(spec.system.model, structure, components,
                                              system or "system"), "system.model")
    if built is None:
        return None
    return {role: next(a.path for a in built if a.role == role)
            for role in ("structure", "topology", "index")}


#: what of a comparison stands once a run of one of its matched starts was submitted
_FROZEN_FIELDS = ("hypothesis", "competing_explanation", "observable", "roles", "arms",
                 "contrast", "meaningful_effect", "allowed_followups")


def _comparisons_frozen(existing: SimulationSpec, spec: SimulationSpec, ran: set[str]
                        ) -> list[Precondition]:
    """Keep each started comparison intact, allowing a single declared follow-up."""
    proposed = getattr(spec.design_of("qmmm"), "comparisons", {})
    refusals: list[Precondition] = []
    for cid, old in getattr(existing.workflow.design, "comparisons", {}).items():
        begun = [s for s in old.matched_starts if ran & set(s.stages.values())]
        if not begun:
            continue
        new = proposed.get(cid)
        stated = {s.id: s for s in new.matched_starts} if new is not None else {}
        held = {s.id: s for s in old.matched_starts}
        added = [s for s in stated.values() if s.id not in held]
        changed = [f for f in _FROZEN_FIELDS
                   if new is None or getattr(new, f) != getattr(old, f)]
        changed += [f"matched_starts.{s.id}" for s in begun if stated.get(s.id) != s]
        changed += [f"matched_starts.{s.id}.followup" for s in old.matched_starts
                    if s not in begun and s.id in stated
                    and stated[s.id].followup != s.followup]
        changed += [f"matched_starts.{s.id}" for s in added if not s.followup]
        if changed:
            refusals.append(Precondition(
                id="COMPARISON_FROZEN", needs=["workflow"],
                message=f"comparison {cid} has runs of its matched start(s) "
                f"{', '.join(s.id for s in begun)} submitted, and this write changes its "
                f"{', '.join(changed)}: what a comparison tests is stated before it is run",
                suggestion=f"protocol_write with workflow.design.comparisons.{cid} as the study "
                "holds it (leave workflow out to keep it); a matched start is added only with "
                "its followup naming one of the comparison's allowed_followups ("
                + (", ".join(f.id for f in old.allowed_followups) or "it allows none")
                + "), and a new question is a new comparison under another name",
                details={"comparison": cid, "reason": "design_changed", "fields": changed}))
            continue
        if not added:
            continue
        before = [s.id for s in old.matched_starts if s.followup and s.id in stated]
        if len(added) > 1 or before:
            refusals.append(Precondition(
                id="COMPARISON_BRANCH_EXHAUSTED", needs=["workflow"],
                message=f"comparison {cid} takes one follow-up once its runs are submitted, "
                f"and this write adds {', '.join(s.id for s in added)}"
                + (f" beside {', '.join(before)}" if before else ""),
                suggestion="study_report the comparison over the matched starts it has, "
                "with what remains open as the claim's next_test",
                details={"comparison": cid, "starts": [s.id for s in added],
                         "reason": "second_followup"}))
    return refusals


def _bindings_frozen(existing: SimulationSpec, spec: SimulationSpec, ran: set[str]
                  ) -> list[Precondition]:
    """What refuses a change to the guided design the study holds, given the stages a run
    was submitted of (``ran``): one state's design stands whole once one of its production
    stages ran; a comparison design's kind, comparison, expected sign and smallest effect,
    and the primary bindings of each matched start already run, stand once one of those
    starts ran (QMMM_DESIGN_FROZEN). A follow-up start binds its own arms."""
    old = existing.design_of("qmmm")
    if old is None or isinstance(old, NamedComparisons):
        return []
    if old.kind == "single_state":
        begun = {""} if ran & set(old.production) else set()
    else:
        compared = old.comparisons.get(old.comparison)
        begun = {start.id for start in (compared.matched_starts if compared else [])
                 if ran & set(start.stages.values())}
    if not begun:
        return []

    def standing(of: SimulationSpec) -> dict:
        stated = of.design_of("qmmm")
        bound = resolved(of) if stated is not None else None
        if bound is None:
            return {}
        return {**{k: bound[k] for k in ("kind", "state", "comparison", "expected_sign",
                                         "meaningful_effect")},
                "production": getattr(stated, "production", None),
                "roles": getattr(stated, "roles", None),
                "bindings": [row for row in bound["bindings"] if row["start"] in begun]}

    was, now = standing(existing), standing(spec)
    changed = [k for k, v in was.items() if (now.get(k) or None) != (v or None)]
    if not changed:
        return []
    return [Precondition(
        id=f"{existing.workflow.kind.upper()}_DESIGN_FROZEN", needs=["workflow"],
        message="a production run the study's design reads was submitted, and this write "
        f"changes its {', '.join(changed)}: what a study measures to answer its question is "
        "stated before it is run",
        suggestion="protocol_write with workflow as the study holds it (leave it out "
        "to keep it); another primary contrast is a design of its own in a new study",
        details={"reason": "design_changed", "fields": changed})]


def matches_approval(current: dict, approved: dict) -> dict | None:
    """Identify a single permitted addition. Every other signed field must agree."""
    design = current.get("design", {})
    cid = design.get("comparison")
    old = approved.get("design", {}).get("comparisons", {}).get(cid, {})
    allowed = {f["id"]: f["trigger"] for f in old.get("allowed_followups", [])}
    previous = {s["id"] for s in old.get("matched_starts", [])}
    now = design.get("comparisons", {}).get(cid, {})
    extra = [s for s in now.get("matched_starts", []) if s["id"] not in previous]
    if len(extra) != 1 or extra[0].get("followup") not in allowed:
        return None
    start = extra[0]
    now["matched_starts"].remove(start)
    design.get("bindings", {}).pop(start["id"], None)
    stages = list(start["stages"].values())
    if current != approved:
        return None
    return {"identity": {"comparison": cid, "start": start}, "stages": stages,
            "trigger": allowed[start["followup"]], "check": _followup_evidence}


def _followup_evidence(ws, identity: dict, trigger: str, record: dict) -> list[str]:
    """Events supporting a recorded decision on a completed pair, or none."""
    from myrmidon.core.evidence import study_decisions

    evidence = record.get("claim_evidence", {}).get(identity["comparison"], {})
    arms = [a for a in evidence.get("arms", []) if a["value"] is not None and a["event"]]
    basis = [a["event"] for a in arms]
    # Trigger descriptions are scientific judgments. Require the recorded decision
    # to identify the approved trigger and cite both measured arms of a completed pair.
    pairs = [{a["event"] for a in arms if a["start"] == row["start"]
              and a["arm"] in evidence["contrast_arms"]} for row in evidence["per_start"]]
    for _, decision in study_decisions(ws.ledger.events(), forms=False):
        if decision.subject != identity["start"]["followup"] or decision.choice != trigger:
            continue
        cited = {r.ref for r in decision.basis.references if r.kind == "event"}
        if any(pair and pair <= cited for pair in pairs):
            return basis
    return []


def design_frozen(existing: SimulationSpec | dict, spec: SimulationSpec, ran: set[str],
                  events: tuple[ProvenanceEvent, ...]) -> tuple[list[Precondition], dict | None]:
    """Check a rewrite against submitted runs, or an extension against signed terms."""
    if isinstance(existing, dict):
        return [], matches_approval(spec.guided_design() or {}, existing)
    return [*_bindings_frozen(existing, spec, ran),
            *_comparisons_frozen(existing, spec, ran)], None
