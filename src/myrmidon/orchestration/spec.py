"""A study spec carried into a study: checked against what the harness knows, its system built
through the recorded steps, compiled to the protocol and the mandate, and shown as the table
of its fields with who decided each.

The spec writes the mandate: its question is the spec's aim, its locks compile from the
spec's (each to the stage field or engine key that can hold it), and the spec revision is
archived in the study and pinned by its bytes among the mandate's files, so the approval
covers the design and the measurements the protocol does not hold."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path, PurePath

import yaml

from myrmidon.core.mandate import SPEC_PINS, LockRule, over_ceiling
from myrmidon.core.manifest import NamedAtom, SelectionDefinition
from myrmidon.core.observation import Observation
from myrmidon.core.simulation import CriteriaSet, QMBoundary, QMRegion, Scan, Stage
from myrmidon.core.study_spec import (
    PAIR_QUANTITIES,
    Measure,
    StudySpec,
    resname,
    undecided,
    value_at,
    workflow,
)
from myrmidon.core.tool import ToolContext

#: the published sequence a site design runs: classical conditioning, then the coupled
#: anneal, NVE check, heating, equilibration and production of a region crossing bonds
SITE_PROTOCOL = "qmmm_covalent_region"
#: the spec's names for the stages of the published sequence it sets
ROLES = {"classical_equilibration": "equilibrate", "coupled_production": "production"}
#: the classical arm of a classical baseline: a production from the classical equilibration
CLASSICAL_PRODUCTION = "mm_production"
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
                 "design.meaningful_effect")
#: each stage length a spec states, by the stage word it sets
LENGTHS = {"sampling.classical.restrained_nvt_ps": "equilibrate_nvt",
           "sampling.classical.restrained_npt_ps": "equilibrate_npt",
           "sampling.classical.equilibration_ps": "classical_equilibration",
           "sampling.classical.production_ps": "classical_production",
           "sampling.coupled.production_ps": "coupled_production"}
#: where a spec states the length of a coupled stage before the production
COUPLED_STAGES = "sampling.coupled.stages"
STATED, DEFAULT = "stated in the spec", "protocol default"
#: where a workflow package keeps its own criteria sets, and the framework those of the kinds
#: it answers, each as ``<name>@<version>.yaml``
CRITERIA = "criteria"


def _published():
    from myrmidon.knowledge.methods import ProtocolStore

    return ProtocolStore.default().get(SITE_PROTOCOL)


def coupled_stages() -> dict[str, Stage]:
    """The coupled stages of the published sequence whose length ``sampling.coupled.stages``
    states, by name: each before the production, whose length is ``production_ps``."""
    from myrmidon.knowledge.methods import ProtocolStore

    return {s.name: s for s in ProtocolStore.default().get(SITE_PROTOCOL).stages
            if s.regime == "qmmm" and s.name != ROLES["coupled_production"]}


def stage_words(spec: StudySpec) -> set[str]:
    """The names a spec's ``over`` and ``overrides`` may give a stage: each stage of the
    published sequence, the role words for them, and the stages and roles the design adds
    (a comparison's ``each_arm``, a classical baseline's classical production, the reference
    calculation)."""
    from myrmidon.knowledge.methods import ProtocolStore

    words = {s.name for s in ProtocolStore.default().get(SITE_PROTOCOL).stages} | set(ROLES)
    if spec.design.kind == "comparison":
        words.add("each_arm")
    if spec.design.mode == "classical_baseline":
        words |= {CLASSICAL_PRODUCTION, "classical_production"}
    if spec.sampling is not None and spec.sampling.coupled is not None \
            and spec.sampling.coupled.reference_frames:
        words.add(REFERENCE_FORCES)
    return words


def spec_problems(spec: StudySpec, ctx: ToolContext | None = None) -> list[str]:
    """What keeps the spec from compiling, each as ``field: cause``: a value nobody decided,
    a design or measurement this harness cannot bind yet, a name that is no stage of the
    sequence, a lock nothing can hold, and, given the context that knows the engines' keys,
    an override key no stage reads."""
    from myrmidon.knowledge.methods import MethodStore

    held = workflow(spec.design.kind)
    judged = resolved_criteria(spec, ctx.config.criteria_set if ctx is not None else None)[2]
    if held is not None:  # the workflow's own undecided fields stop it where it says
        own = set(held.undecided(spec))
        return [f"{name}: undecided" for name in undecided(spec) if name not in own] + \
            held.problems(spec, ctx) + judged
    out = [f"{name}: undecided" for name in undecided(spec)] + judged
    if spec.design.kind not in ("site", "comparison"):
        out.append(f"design.kind: a {spec.design.kind} design is not yet available from a spec")
        return out
    stages = stage_words(spec)
    methods = {m.id: m for m in MethodStore.default().all()}
    if spec.method is not None and getattr(methods.get(spec.method.preset), "kind", "") != "qm":
        out.append(f"method.preset: {spec.method.preset!r} is no published QM method")
    for name, measure in spec.measure.items():
        out += [f"measure.{name}.{why}" for why in _unbound(
            measure, stages, set(spec.system.keep.chains) if spec.system.keep else set())]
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
    several = [held for held in [primary.pairs, *primary.arm_pairs.values()] if len(held) > 1
               ] if primary is not None and primary.quantity == "pair_distance" else []
    if several:  # the design binds one quantity
        out.append(f"measure.{spec.design.primary}.pairs: it states "
                   f"{', '.join(several[0])}: name one")
    if spec.design.kind == "comparison" and primary is not None \
            and primary.over not in ("each_arm", "coupled_production"):
        out.append(f"measure.{spec.design.primary}.over: a comparison's primary measurement "
                   "is taken over each arm (each_arm)")
    coupled = spec.sampling.coupled if spec.sampling is not None else None
    stated = coupled.stages if coupled is not None else {}
    named = coupled_stages()
    out += [f"{COUPLED_STAGES}.{name}: no coupled stage of {SITE_PROTOCOL} before its "
            f"production is named so; its stages: {', '.join(named)}"
            for name in stated if name not in named]
    out += [f"{COUPLED_STAGES}.{name}.annealing_factor: {name} of {SITE_PROTOCOL} does not "
            "anneal" for name, length in stated.items()
            if length.annealing_factor is not None and name in named
            and named[name].annealing_factor is None]
    lengths = length_keys()
    for name, keys in spec.overrides.items():
        if name not in stages:
            out.append(f"overrides.{name}: no stage of {SITE_PROTOCOL} is named so")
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
    lockable = LOCKABLE + (FROZEN_DESIGN if spec.design.kind == "comparison" else ())
    out += [f"locks: {lock.field} cannot be held by a lock yet" for lock in spec.locks
            if not any(lock.field == f or lock.field.startswith(f + ".") for f in lockable)]
    out += [f"locks: {lock.field} holds no length the spec states" for lock in spec.locks
            if lock.field == COUPLED_STAGES and not stated
            or lock.field.startswith(COUPLED_STAGES + ".")
            and lock.field.split(".")[3] not in stated]
    return out


def criteria_source(spec: StudySpec, preferred: str | None = None) -> tuple[str, str]:
    """(the criteria set a spec is judged against as ``<name>@<version>``, where it comes
    from): the one the spec names; else the lab's preferred set (``preferred``, the machine
    config's ``criteria_set``); else the one the design's template names; ("", "") where
    none does."""
    from myrmidon import knowledge
    from myrmidon.text import YAML_LOADER

    if spec.criteria is not None and spec.criteria.set_:
        return spec.criteria.set_, STATED
    if preferred:
        return preferred, "the lab's preferred set (machine config criteria_set)"
    template = Path(knowledge.__file__).parent / "specs" / f"{spec.design.kind}.yaml"
    named = ((yaml.load(template.read_text(), Loader=YAML_LOADER) or {}).get("criteria") or {}
             if template.is_file() else {})
    return ((named["set"], f"the {spec.design.kind} template's set") if named.get("set")
            else ("", ""))


def resolved_criteria(spec: StudySpec, preferred: str | None = None
                      ) -> tuple[CriteriaSet | None, str, list[str]]:
    """(the criteria set a spec is judged against, resolved: the set's criteria with the
    values the spec states for the study in place, and its digest; where it comes from
    (``criteria_source``); what keeps it from being resolved, each as ``field: cause``).
    The set is read from the workflow package of the design's kind first, then from the
    framework's (``knowledge/criteria/``); a criterion no value decides is undecided."""
    from myrmidon import knowledge
    from myrmidon.text import YAML_LOADER

    ref, origin = criteria_source(spec, preferred)
    stated = spec.criteria.overrides if spec.criteria is not None else {}
    if not ref:
        return None, "", [f"criteria.overrides.{name}: no criteria set is named to hold it"
                          for name in stated]
    held = workflow(spec.design.kind)
    roots = [Path(held.__file__).parent] if held is not None else []
    roots.append(Path(knowledge.__file__).parent)
    found = next((path for root in roots
                  if (path := root / CRITERIA / f"{ref}.yaml").is_file()), None)
    if found is None:
        return None, origin, [f"criteria.set: no criteria set {ref}"]
    shipped = CriteriaSet.model_validate(yaml.load(found.read_text(), Loader=YAML_LOADER))
    if f"{shipped.name}@{shipped.version}" != ref:
        return None, origin, [f"criteria.set: {found.name} holds "
                              f"{shipped.name}@{shipped.version}"]
    problems = [f"criteria.overrides.{name}: no criterion of {ref}" for name in stated
                if name not in shipped.criteria]
    out = shipped.model_copy(update={"criteria": {
        name: c.model_copy(update={"value": stated[name], "origin": "researcher"})
        if name in stated else c for name, c in shipped.criteria.items()}})
    out.digest = out.computed_digest()
    problems += [f"criteria.{name}: undecided" for name, c in out.criteria.items()
                 if c.value is None]
    return out, origin, problems


def _proton_problems(spec: StudySpec) -> list[str]:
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


def _unread_overrides(ctx: ToolContext, spec: StudySpec, lengths: set[str]) -> list[str]:
    """Each override key that no stage it is stated for reads, with the nearest keys the
    stage does read, as the mandate refuses it once built: the stages are the published
    sequence's and a classical baseline's classical production."""
    from myrmidon.core.mandate import LockRule
    from myrmidon.knowledge.methods import ProtocolStore
    from myrmidon.orchestration.mandate import unread_targets

    stages = list(ProtocolStore.default().get(SITE_PROTOCOL).stages)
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


def bare_key(key: str) -> str:
    """An engine key as any engine spells it: ``&CPMD/MAXSTEP``, ``MAXSTEP`` and ``maxstep``
    alike."""
    return key.strip("&").rstrip("/").split("/")[-1].lower().replace("-", "_")


def length_keys() -> set[str]:
    """The keys of any engine's run input that state how long a run goes."""
    from myrmidon.engines.registry import adapters

    return {bare_key(key) for engine in adapters() for key in engine.length_keys}


def _unbound(measure: Measure, stages: set[str], chains: set[str]) -> list[str]:
    out = []
    counted = measure.quantity in ("coordination_number", "donor_occupancy")
    if counted and len(measure.candidates.groups) > 1:
        out.append(f"candidates.groups: a {measure.quantity} is of one group; measure each "
                   "group on its own")
    if measure.quantity == "coordination_number":
        if measure.identity == "atom":
            out.append("identity: a coordination number counts molecules; the occupancy of "
                       "each atom is a donor_occupancy")
        if measure.candidates.element is not None:
            out.append("candidates.element: a coordination count takes whole molecules of "
                       "its groups")
        if ":" not in measure.of or measure.of.count(":") > 1:
            out.append(f"of: {measure.of!r} is no residue label (A:MG130)")
    if measure.quantity == "donor_occupancy" and (
            ":" not in measure.of or measure.of.count(":") == 1
            and (measure.of.split(":")[0] in chains or len(measure.of.split(":")[0]) == 1)):
        out.append(f"of: {measure.of!r} is no atom: a residue's (A:MG130:MG) or a ligand's "
                   "by its residue name (BEN:N2)")
    if measure.over not in stages:
        out.append(f"over: no stage of {SITE_PROTOCOL} is named {measure.over!r}")
    return out


@dataclass
class CompiledSpec:
    """What a spec compiles to over its built system: the protocol call, the mandate call,
    and what kept it from compiling."""

    protocol: dict = field(default_factory=dict)
    mandate: dict = field(default_factory=dict)
    problems: list[str] = field(default_factory=list)


def _group(manifest, word: str) -> str | None:
    """The manifest group a spec's group word names: itself, or for ``water`` the group
    whose components are all solvent."""
    if word in manifest.groups:
        return word
    kinds = {c.molecule: c.kind for c in manifest.components}
    if word == "water":
        return next((g for g, ids in manifest.groups.items() if ids and all(
            kinds.get(i.rpartition("#")[0]) == "solvent" for i in ids)), None)
    return None


def _kept_copies(spec: StudySpec, manifest) -> dict[str, SelectionDefinition | None]:
    """Each kept hetero group, crystal water and ligand, by its deposited label, as the copy
    of the built system that holds it; None where that copy is not the residue the label
    names. The selection writes the kept residues after the polymer, each residue name a
    chain of its own in the order the spec keeps them and a name's copies in deposit order;
    the build places each ligand after them, in the order the spec keeps them, before it
    adds solvent and ions."""
    keep = spec.system.keep
    if keep is None:
        return {}
    labels = keep.hetero + keep.waters
    names = list(dict.fromkeys(resname(label) for label in labels))
    ordered = [label for name in names for label in sorted(
        (lab for lab in labels if resname(lab) == name), key=_resnumber)] + keep.ligands
    copies = [(f"{c.molecule}#{c.index + n}", {a.resname for a in manifest.templates[c.molecule]})
              for c in manifest.components if c.kind not in ("protein", "nucleic")
              for n in range(c.copies)]
    waters = _waters()
    out = {}
    for label, (cid, held) in zip(ordered, copies, strict=False):
        name = resname(label)
        same = held == {name} or (name in waters and held <= waters)
        out[label] = SelectionDefinition(of=cid) if same else None
    return out


def _resnumber(label: str) -> int:
    return int(re.search(r"(-?\d+)[A-Za-z]?$", label).group(1))


def _waters() -> set[str]:
    from myrmidon.knowledge.chemistry import water_names

    return set(water_names())


def _bound_system(ctx: ToolContext, spec: StudySpec, files: dict[str, str],
                  states: dict, problems: list[str]):
    """One built system read for the spec: its manifest, a way to name a deposited label's
    residue in it, and the QM region it holds with its charge (the states stated, crystal
    waters neutral, the rest from the topology's whole residues, so a residue cut at C-alpha
    to C-beta keeps its side chain's formal charge). None where it cannot be read."""
    from myrmidon.analysis.selection import protocol_manifest, protocol_selection, union
    from myrmidon.core.manifest import ResolvedSelection
    from myrmidon.core.simulation import SimulationSpec

    system_files = [{"path": path, "kind": kind} for kind, path in files.items()]
    bound = SimulationSpec.model_validate({"system": {"files": system_files}, "stages": []})
    manifest = protocol_manifest(ctx, bound)
    if manifest is None:
        problems.append("system: the built system has no manifest to bind labels to")
        return None
    copies = _kept_copies(spec, manifest)
    problems += [f"system.keep: {label} is not the copy of the built system it was kept as"
                 for label, held in copies.items() if held is None]

    def labelled(label: str) -> SelectionDefinition | None:
        """A residue by its deposited label: the copy it was kept as, else the group that
        holds a residue of that label (a supplied system whose residues carry them)."""
        if label in copies:
            return copies[label]
        for group in manifest.groups:
            definition = SelectionDefinition(of=group, residues=[label], numbering="deposit")
            if isinstance(protocol_selection(ctx, bound, definition, manifest),
                          ResolvedSelection):
                return definition
        problems.append(f"{label}: no residue of the built system carries this label")
        return None

    def protein(labels: list[str], atoms: str | None = None) -> SelectionDefinition:
        return SelectionDefinition(of="protein", residues=labels, numbering="deposit",
                                   **({"atoms": atoms} if atoms else {}))

    region = spec.method.region
    kept = {label: labelled(label) for label in region.ligands + region.hetero + region.waters}
    components = ([protein(region.residues, "sidechain")] if region.residues else []) + [
        d for d in kept.values() if d is not None]

    def stated_charge(label: str) -> int | None:
        state = states.get(label) or states.get(resname(label))
        if state is None:
            return None
        return state.net_charge if state.ligand else state.charge

    stated = {label: stated_charge(label) for label in kept
              if stated_charge(label) is not None}
    rest = [d for label, d in kept.items()
            if d is not None and label not in stated and label not in region.waters]
    parts = ([protein(region.residues)] if region.residues else []) + rest
    found = [protocol_selection(ctx, bound, d, manifest) for d in parts]
    total = (None if any(not isinstance(f, ResolvedSelection) for f in found)
             else union(manifest, found, "spec-region").charge if found else 0.0)
    charge = region.charge
    if charge is None and total is not None and abs(total - round(total)) <= 1e-3:
        charge = round(total) + sum(stated.values())
    elif charge is None and region.residues:
        problems.append(f"method.region: its atoms' charges sum to {total}, no integer; "
                        "state each kept group's charge (system.states) or the region's")
        return None
    held = {"components": [c.model_dump(mode="json") for c in components],
            **({"charge": charge} if charge is not None else {}),
            "multiplicity": region.multiplicity,
            "boundaries": [QMBoundary(core=NamedAtom(of="protein", residue=label, name="CB"),
                                      cap=NamedAtom(of="protein", residue=label, name="CA")
                                      ).model_dump(mode="json")
                           for label in region.residues]}
    def holds(atom: dict) -> bool:
        return isinstance(protocol_selection(
            ctx, bound, NamedAtom.model_validate(atom).selection(), manifest), ResolvedSelection)

    return _System(files=files, manifest=manifest, kept=list(copies), labelled=labelled,
                   region=held, holds=holds, renamed=proton_exchanges(states))


@dataclass
class _System:
    """A built system as the compile reads it: its files and manifest, the labels it keeps,
    how a label names its residue, and the QM region it holds."""

    files: dict[str, str]
    manifest: object
    kept: list[str]
    labelled: object
    region: dict
    #: whether the built system holds an atom as the protocol names it
    holds: object = None
    #: per residue label, the deposited atom names whose built names differ (``OD1``: ``OD2``)
    renamed: dict[str, dict[str, str]] = field(default_factory=dict)


def proton_exchanges(states: dict) -> dict[str, dict[str, str]]:
    """Per residue label, the deposited name of each atom whose name the build exchanges to
    place the proton where a state states it, as the built system names it."""
    from myrmidon.knowledge.chemistry import proton_sites

    out = {}
    for label, state in states.items():
        sites = proton_sites(state.form) if state.proton_on else ()
        if sites and state.proton_on != sites[-1]:
            out[label] = {sites[0]: sites[-1], sites[-1]: sites[0]}
    return out


def _arms(spec: StudySpec) -> list[str]:
    """The arms the design samples; one unnamed arm for a single state."""
    return list(spec.design.arms) if spec.design.kind == "comparison" else [""]


def _systems_of(spec: StudySpec) -> list[str]:
    """The systems the design builds: one per arm of a chemical-state comparison, else one."""
    return list(spec.design.arms) if spec.design.mode == "chemical_state" else [""]


def _arm_states(spec: StudySpec, system: str) -> dict:
    """The chemical states a system is built in: the system's, each arm's over them."""
    states = dict(spec.system.states)
    if system:
        states.update(spec.design.arms[system].states)
    return states


def _classical_production(spec: StudySpec) -> Stage:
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


def _sequence(spec: StudySpec, published, systems: dict[str, _System]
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
                if system != first:
                    copy.parameters_from = held.files["topology"]
                if copy.qm_region is not None:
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


def compile_spec(ctx: ToolContext, spec: StudySpec, systems: dict[str, dict[str, str]],
                 archived: str) -> CompiledSpec:
    """The protocol and mandate calls a spec states over its built systems (``systems``: per
    arm of a chemical-state comparison, else one under "", each its structure, topology and
    index), compiled by the workflow of the design's kind or, for a kind the framework
    answers, by ``_framework_compile``; with the criteria set the claims are judged against,
    resolved with its digest (``resolved_criteria``), in the protocol."""
    held = workflow(spec.design.kind)
    out = (held.compile_spec if held is not None else _framework_compile)(
        ctx, spec, systems, archived)
    criteria, _, problems = resolved_criteria(spec, ctx.config.criteria_set)
    out.problems += [p for p in problems if p not in out.problems]
    if criteria is not None and not out.problems:
        out.protocol["criteria"] = criteria.model_dump(mode="json")
    return out


def _framework_compile(ctx: ToolContext, spec: StudySpec, systems: dict[str, dict[str, str]],
                       archived: str) -> CompiledSpec:
    """The published site sequence with the spec's lengths, conditions and region; a
    comparison's arms and starts; the measurements; the design; the locks and the recovery
    allowed; and the archived revision pinned."""
    from myrmidon.core.simulation import ComparisonSpec
    from myrmidon.knowledge.methods import (
        PS_PER,
        ProtocolStore,
        TemplateStore,
        templates_for,
        timestep_key,
    )

    out = CompiledSpec()
    published = ProtocolStore.default().get(SITE_PROTOCOL)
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

    observables, selections = {}, {}
    for name, measure in spec.measure.items():
        defined = {}  # per system the arm is built on: a state may rename an atom it holds
        for key, held in bound.items():
            at = _observable(name, measure, held, selections, out.problems, key)
            if at is not None:
                defined[key] = at
        if not defined:
            continue
        shared = next(iter(defined.values()))
        over = named.get(measure.over) or [measure.over]
        if design.kind == "comparison" and measure.over in ("each_arm", "coupled_production"):
            for (arm, start), stage in read_on.items():
                observables[f"{name}_{arm}_{start}"] = {
                    **defined.get(arm, shared), "over": stage}
        elif len(over) == 1:
            observables[name] = {**shared, "over": over[0]}
        else:
            observables.update({f"{name}_{stage}": {**shared, "over": stage}
                                for stage in over})
    site = design.site  # each part of the site the design names, a selection the study reads
    for part, label in ([("metal", site.metal), ("ligand", site.ligand)] + [
            (f"residue_{n}", label) for n, label in enumerate(site.residues, 1)]
            if site is not None else []):
        if label is not None and _subsystem(label, first, selections, f"site_{part}") is None:
            out.problems.append(f"design.site: {label!r} names nothing of the built system")
    if out.problems:
        return out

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
    system_files = [{"path": path, "kind": kind} for kind, path in first.files.items()] + [
        {"path": held.files["topology"], "kind": "topology"}
        for held in list(bound.values())[1:]]
    out.protocol.update({
        "system_description": f"{spec.system.source.pdb or 'supplied system'}: "
                              f"{design.kind} {design.state or design.mode}",
        "system_files": system_files, "hamiltonian": hamiltonian, "protocol": published.ref,
        "stages": [s.model_dump(mode="json", exclude_defaults=True) for s in stages],
        "observables": observables, **({"selections": selections} if selections else {})})
    roles = (_roles(design.roles, first) if design.roles is not None else None)
    if design.kind == "comparison":
        starts = sorted({start for _, start in read_on})
        followup = ([{"id": "further_start", "trigger": "the first starts leave the sign or "
                      "the size of the contrast unresolved"}]
                    if design.allow_followup_start else [])
        # a classical baseline's arms both continue from one start, as the design's table
        # states; a chemical state's arms are seeded apart on the start they share
        independence = ("shared_start" if design.mode == "classical_baseline"
                        else "velocity_seed")

        def compared(name: str) -> dict:
            """The contrast of one measurement between the arms, each with the design's
            expected sign; the primary's is the one the verdict is read from, with the
            smallest effect and the follow-up."""
            primary = name == design.primary
            return ComparisonSpec.model_validate({
                "hypothesis": design.hypothesis,
                "competing_explanation": design.competing_explanation,
                "observable": name, "arms": list(design.arms),
                "contrast": "_minus_".join(design.contrast_arms()),
                "matched_starts": [{"id": start, "independence": independence,
                                    "stages": {arm: read_on[(arm, start)]
                                               for arm in design.arms}} for start in starts],
                **({"expected_sign": design.expected_sign} if design.expected_sign else {}),
                **({"meaningful_effect": design.meaningful_effect}
                   if primary and design.meaningful_effect else {}),
                **({"roles": roles} if roles else {}),
                "allowed_followups": followup if primary else []}).model_dump(
                    mode="json", exclude_defaults=True)

        # every measurement over each arm is contrasted and reported; the primary decides
        out.protocol["comparisons"] = {name: compared(name) for name, measure in
                                       spec.measure.items() if measure.over == "each_arm"}
        out.protocol["active_site"] = {
            "kind": f"{design.mode}_comparison", "comparison": design.primary,
            "bindings": {start: {arm: {"stage": read_on[(arm, start)],
                                       "deliverable": f"{design.primary}_{arm}_{start}"}
                                 for arm in design.arms} for start in starts},
            **({"expected_sign": design.expected_sign} if design.expected_sign else {}),
            **({"meaningful_effect": design.meaningful_effect}
               if design.meaningful_effect else {})}
    else:
        production = observables[design.primary]["over"]
        out.protocol["active_site"] = {
            "kind": "single_state", "state": design.state, "production": [production],
            "primary": [{"stage": production, "deliverable": design.primary}],
            **({"roles": roles} if roles else {})}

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
                           target=stage, keys=keys) for stage in named.get(name, [name])]
    budget = spec.budget
    out.mandate = {"question": spec.aim or f"{design.kind} {design.state or design.mode}",
                   "ceiling_core_h": budget.ceiling_core_h, "reruns": budget.reruns,
                   "model_fixes": budget.model_fixes,
                   "locks": [lock.model_dump(mode="json", exclude_defaults=True)
                             for lock in locks],
                   "system_files": [archived, *arm_files(systems)]}
    return out


def arm_files(systems: dict[str, dict[str, str]]) -> list[str]:
    """The files of every system the design builds beyond the first, each once: an arm's
    stages are built from its own structure, topology and index, so the approval pins them
    as it pins the first system's, which the protocol holds."""
    first, *others = systems.values()
    return list(dict.fromkeys(path for files in others for path in files.values()
                              if path not in first.values()))


def _atom(atom: str, system: _System) -> dict | None:
    """A spec's atom as the protocol names it: ``A:ASP189:OD1`` within the residue its label
    names; ``BEN:N2`` within the one kept copy of that residue name, else the component or
    group of that name."""
    *where, name = atom.split(":")
    label = ":".join(where)
    if len(where) == 1:
        kept = [lab for lab in system.kept if resname(lab) == label]
        if len(kept) != 1:
            return NamedAtom(of=label, name=name).model_dump(mode="json")
        label = kept[0]
    held = system.labelled(label)
    if held is None:
        return None
    return NamedAtom(of=held.of, residue=label if held.residues else "",
                     name=system.renamed.get(label, {}).get(name, name)).model_dump(mode="json")


def _subsystem(word: str, system: _System, selections: dict, as_name: str) -> str | None:
    """A spec's subsystem word as the protocol names it: a residue's label, held as a named
    selection; a group of the built system; None where it is neither."""
    if ":" in word:
        held = system.labelled(word)
        if held is None:
            return None
        selections[as_name] = held.model_dump(mode="json")
        return as_name
    return _group(system.manifest, word)


def _observable(name: str, measure: Measure, system: _System, selections: dict,
                problems: list[str], arm: str = "") -> dict | None:
    """The protocol observable a spec's measurement defines on one built system (the arm's,
    where each arm is built on its own), over the stage set later."""
    out: dict = {"property": measure.quantity}
    lost = len(problems)
    if measure.quantity in PAIR_QUANTITIES:
        out["pairs"] = {}
        for pair, ends in (measure.arm_pairs.get(arm) or measure.pairs).items():
            atoms = [_atom(atom, system) for atom in ends]
            absent = [atom for atom, held in zip(ends, atoms, strict=True)
                      if held is not None and system.holds and not system.holds(held)]
            problems += [f"measure.{name}.pairs.{pair}: {atom} is no atom of the built system"
                         + (f" of arm {arm}" if arm else "") for atom in absent]
            if None not in atoms and not absent:
                out["pairs"][pair] = atoms
    if measure.quantity == "coordination_number":
        target = _subsystem(measure.of, system, selections, f"{name}_of")
    if measure.quantity == "donor_occupancy":  # one atom, held as a named selection
        atom = _atom(measure.of, system)
        target = None if atom is None else f"{name}_of"
        if atom is not None:
            selections[target] = NamedAtom.model_validate(atom).selection().model_dump(
                mode="json")
    if measure.quantity in ("coordination_number", "donor_occupancy"):
        groups = [_group(system.manifest, g) for g in measure.candidates.groups]
        problems += [f"measure.{name}.candidates.groups: {g!r} is no group of the built system"
                     for g, held in zip(measure.candidates.groups, groups, strict=True)
                     if held is None]
        if target is None and not problems[lost:]:
            problems.append(f"measure.{name}.of: {measure.of!r} names nothing of the built "
                            "system")
        out.update({"target": target, "reference": groups[0],
                    "cutoff_angstrom": measure.distance.cutoff_angstrom})
        if measure.quantity == "donor_occupancy":
            out.update({"identity": measure.identity or "atom",
                        **({"element": measure.candidates.element}
                           if measure.candidates.element else {})})
    if measure.quantity in ("hydrogen_bonds", "rmsd"):
        out["target"] = _subsystem(measure.of, system, selections, f"{name}_of")
        if measure.reference:
            out["reference"] = _subsystem(measure.reference, system, selections,
                                          f"{name}_reference")
        if measure.distance is not None:
            out["cutoff_angstrom"] = measure.distance.cutoff_angstrom
        if measure.angle_cutoff_deg is not None:
            out["angle_cutoff_deg"] = measure.angle_cutoff_deg
        if measure.align_to is not None:
            out["align_to"] = {"subsystem": _subsystem(
                measure.align_to.subsystem, system, selections, f"{name}_align"),
                "atoms": measure.align_to.atoms}
        unnamed = [word for word, held in ((measure.of, out["target"]), (
            measure.reference, out.get("reference")), (
            measure.align_to and measure.align_to.subsystem,
            (out.get("align_to") or {}).get("subsystem"))) if word and held is None]
        problems += [f"measure.{name}: {word!r} is no label or group of the built system"
                     for word in unnamed]
    if measure.quantity in ("dipole_moment", "interaction_energy") and measure.of:
        out["target"] = _subsystem(measure.of, system, selections, f"{name}_of")
    return None if problems[lost:] else out


def _roles(roles, system: _System) -> dict | None:
    atoms = {k: _atom(getattr(roles, k), system) for k in ("donor", "acceptor", "proton")
             if getattr(roles, k)}
    return None if None in atoms.values() else {"kind": roles.kind, **atoms}


def archive_spec(ws, text: str) -> str:
    """The spec revision's bytes kept in the study, under the digest of those bytes: its
    workspace path. A revision archived before keeps its file."""
    digest = hashlib.sha256(text.encode()).hexdigest()
    path = ws.root / SPEC_PINS / f"{digest[:12]}.yaml"
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return ws.relpath(path)


def _reused(ws, tool: str, params: dict) -> list | None:
    """The outputs of the latest recorded call of ``tool`` with exactly these params (an
    unset value and an empty one alike), whose files, those it read and those it wrote,
    still hold the bytes it recorded; None when there is none to reuse. A call that wrote
    nothing, a job submitted in its place, is never reused, nor one whose input a later
    step wrote anew (a system built from the selection before a revision)."""
    from myrmidon.core.artifacts import sha256_cached

    def stated(values: dict) -> dict:
        return {k: v for k, v in values.items() if v not in (None, [], {})}

    def held(ref) -> bool:
        path = ws.resolve(ref.path)
        return path.is_file() and sha256_cached(path) == ref.sha256

    for event in reversed(list(ws.ledger.events())):
        if event.tool != tool or not event.ok or not event.outputs \
                or stated(event.params) != stated(params):
            continue
        if all(held(ref) for ref in [*event.inputs, *event.outputs]):
            return event.outputs
    return None


@dataclass
class SpecBuild:
    """How far a spec was carried: ``ready`` (the mandate awaits approval), else the step
    it stopped at and why, each problem by its field."""

    ok: bool
    step: str
    problems: list[str] = field(default_factory=list)
    reused: list[str] = field(default_factory=list)
    mandate: Observation | None = None


def build_spec(ctx: ToolContext, spec: StudySpec, text: str) -> SpecBuild:
    """The study a spec states, carried to its mandate through the recorded steps: the
    deposit fetched, selected and built (each step reused where a recorded call with the
    same values left its files as they were), the spec revision archived, the protocol and
    the mandate written; a design kind a workflow answers is built by that workflow.
    Nothing is booked; a ligand whose parameters are too large to compute in the session
    stops the build, its job named, for the researcher to state."""
    from myrmidon.engines.structure.prepare import FetchPdbRequest, fetch_pdb
    from myrmidon.orchestration.mandate import MandateStatement, write_mandate
    from myrmidon.orchestration.protocol import ProtocolStatement, write_study_protocol

    problems = spec_problems(spec, ctx)
    if problems:
        return SpecBuild(ok=False, step="check", problems=problems)
    ws = ctx.workspace
    result = SpecBuild(ok=False, step="build")

    def step(run, request, field: str) -> list | None:
        """The files one recorded step wrote: a recorded call of it with the same values,
        its files unchanged, else the step run now; None where it failed or left a job to
        collect first (a ligand's charges too large to compute in the session)."""
        name = run.step.name
        # matched as its event records it: sized as run_step sizes a call (as given where
        # sizing fails), None left out
        try:
            recorded = request.sized(ctx) if hasattr(request, "sized") else request
        except Exception:  # noqa: BLE001 — run_step runs such a call as given
            recorded = request
        held = _reused(ws, name, recorded.model_dump(mode="json", exclude_none=True))
        if held is not None:
            result.reused.append(name)
            return held
        obs = run(ctx, request)
        if not obs.ok or obs.job_id:
            result.step = name
            result.problems.append(f"{field}: {obs.summary}" if not obs.ok else
                                   f"{field}: its calculation is too large for the session "
                                   f"and was submitted as job {obs.job_id}; state the files it "
                                   "writes as the ligand's own parameters (itp, gro)")
            return None
        return obs.artifacts

    source = spec.system.source
    systems: dict[str, dict[str, str]] = {}
    if source.files:
        systems[""] = dict(source.files)
    deposit = source.structure
    if source.pdb:
        fetched = step(fetch_pdb, FetchPdbRequest(pdb_id=source.pdb), "system.source")
        if fetched is None:
            return result
        deposit = fetched[0].path
    held = workflow(spec.design.kind)
    if held is not None:  # a workflow builds the systems it runs on
        built = held.build(ctx, spec, deposit, step)
        if built is None:
            return result
        systems.update(built)
    for system in _systems_of(spec) if deposit and held is None else []:
        built = _build_system(ctx, spec, deposit, system, step, result)
        if built is None:
            return result
        systems[system] = built
    archived = archive_spec(ws, text)
    compiled = compile_spec(ctx, spec, systems, archived)
    if compiled.problems:
        result.step, result.problems = "compile", compiled.problems
        return result
    written = write_study_protocol(ctx, ProtocolStatement.model_validate(compiled.protocol))
    if not written.ok:
        result.step, result.problems = "protocol", [f"protocol: {written.summary}"]
        return result
    mandate = write_mandate(ctx, MandateStatement.model_validate(
        {**compiled.mandate, **({"revise": True, "reason": "the spec was revised"}
                                if _approved_before(ctx) else {})}))
    result.mandate = mandate
    if not mandate.ok:
        result.step, result.problems = "mandate", [f"mandate: {mandate.summary}"]
        return result
    over = over_ceiling(mandate.estimate_core_h or 0.0, mandate.ceiling_core_h or 0.0)
    if over:  # no critic reads a proposal the researcher's ceiling cannot fund
        result.step, result.problems = "budget", [f"budget.ceiling_core_h: {over}"]
        return result
    result.ok, result.step = True, "ready"
    return result


def _build_system(ctx: ToolContext, spec: StudySpec, deposit: str, system: str, step,
                  result: SpecBuild) -> dict[str, str] | None:
    """One system of the spec built from its deposit, in the states of its arm (``system``;
    "" for the one system of a design that compares no chemical states): the chains, hetero
    groups and waters kept with the residue forms renamed, each kept ligand split out and
    parametrised from its molecule (or taken as the researcher's parameters), and the system
    built in a run directory of its own. Its structure, topology and index; None where a
    step stopped."""
    from myrmidon.engines.structure.prepare import (
        ComponentFiles,
        StructureSelectRequest,
        select_structure,
    )
    from myrmidon.execution.jobs import (
        BuildRequest,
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
            result.step = select_structure.step.name
            result.problems.append(f"system.keep.ligands: {label} was not split out of "
                                   "the deposit")
            return None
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
    model = spec.system.model
    built = step(build_system, BuildRequest(
        structure=next(a.path for a in selected if a.role == "structure"), ligands=components,
        forcefield=model.force_field, water=model.water, box_type=model.box.shape,
        distance_nm=model.box.clearance_nm, neutralize=model.ions.neutralise,
        concentration_mol_l=model.ions.salt_molar, output_prefix=system or "system"),
        "system.model")
    if built is None:
        return None
    return {role: next(a.path for a in built if a.role == role)
            for role in ("structure", "topology", "index")}


def _approved_before(ctx: ToolContext) -> bool:
    from myrmidon.core import mandate as mandates

    return bool(mandates.approved_digests(ctx.workspace))


def spec_rows(ctx: ToolContext | None, spec: StudySpec, *, every_criterion: bool = False
              ) -> list[dict]:
    """The spec's fields as the approval reads them, each with its value, who decided it,
    the basis, and whether it is locked: a value the spec states is the researcher's once
    they approve the view that shows it; one the published sequence or method gives is a
    default; a field nobody filled is undecided. A choice the agent recorded on a field
    (a decision whose subject is the field's path) is the agent's, with its basis. The
    criteria set is one row (its name, version, where it comes from and its digest), then
    a row for each criterion the study values itself and each left undecided; every
    criterion of the set where ``every_criterion``."""
    from myrmidon.core.evidence import study_decisions

    decided = {}
    if ctx is not None and ctx.workspace is not None:
        decided = {d.subject: d for _, d in study_decisions(ctx.workspace.ledger.events())}
    locked = {lock.field: lock.said for lock in spec.locks}
    rows = []

    def row(path: str, value, origin: str, basis: str = ""):
        decision = decided.get(path)
        if decision is not None and decision.by == "model":
            origin, basis = "agent", decision.basis.says
        lock = next((said for f, said in locked.items()
                     if path == f or path.startswith(f + ".")), None)
        rows.append({"field": path, "value": value, "origin": origin,
                     "basis": f"\"{lock}\"" if lock else basis, "lock": lock is not None})

    def walk(path: str, value):
        if value in ({}, []):
            return
        if isinstance(value, dict) and (path.count(".") < 2 or path == COUPLED_STAGES):
            for key, inner in value.items():
                walk(f"{path}.{key}", inner)
        else:
            length = path in LENGTHS or path.startswith(COUPLED_STAGES + ".")
            row(path, value, "researcher", STATED if length else "")

    data = spec.model_dump(mode="json", by_alias=True, exclude_none=True,
                           exclude={"aim", "locks", "schema_", "criteria"})
    for key, value in data.items():
        walk(key, value)
    if spec.design.kind in ("site", "comparison"):  # a coupled design runs the coupled stages
        stated = spec.sampling.coupled.stages if spec.sampling and spec.sampling.coupled else {}
        for name, stage in coupled_stages().items():
            said = stated[name].model_fields_set if name in stated else set()
            kept = {"steps", "duration_ps", "annealing_factor"} - said
            if said & {"steps", "duration_ps"}:
                kept -= {"steps", "duration_ps"}
            held = stage.model_dump(mode="json", include=kept, exclude_none=True)
            # a stage stated in part keeps the rest of the protocol's on rows of their own
            rows_of = list(held.items()) if name in stated else [(None, held)] * bool(held)
            for key, value in rows_of:
                row(".".join(filter(None, [COUPLED_STAGES, name, key])), value, "default",
                    f"{DEFAULT} ({SITE_PROTOCOL})")
    published = {s.name: s for s in _published().stages}
    if spec.sampling is not None and spec.sampling.classical is not None:
        for path, word in LENGTHS.items():  # a restrained phase the spec leaves to the protocol
            if word in published and value_at(spec, path) is None:
                row(path, published[word].duration_ps, "default", f"{DEFAULT} ({SITE_PROTOCOL})")
    if spec.method is not None and spec.method.cutoff_ry is None:
        row("method.cutoff_ry", None, "default", f"{spec.method.preset} preset")
    for name in undecided(spec):
        row(name, None, "undecided")
    judged, origin, _ = resolved_criteria(spec, ctx.config.criteria_set if ctx else None)
    if judged is not None:
        row("criteria.set", f"{judged.name}@{judged.version}",
            "researcher" if origin == STATED else "default",
            f"{judged.title}; {origin}; digest {judged.digest[:12]}")
    for name, c in judged.criteria.items() if judged is not None else ():
        if every_criterion or c.origin == "researcher" or c.value is None:
            row(f"criteria.{name}", c.value, "undecided" if c.value is None else
                "researcher" if c.origin == "researcher" else "default",
                f"{' '.join(c.means.split())} (governs {c.governs.words()})")
    return rows


def length_origins(spec: StudySpec, names: list[str]) -> dict[str, str]:
    """Whether each named stage of the compiled protocol has its length stated in the spec
    or keeps the protocol's: a stage is read as the published (or design-added) stage it
    copies, whatever arm prefix or start suffix the copy carries; a stage of no length is
    left out."""
    from myrmidon.knowledge.methods import ProtocolStore

    published = {s.name: s for s in ProtocolStore.default().get(SITE_PROTOCOL).stages}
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


def render_rows(rows: list[dict]) -> str:
    """The table of the spec's rows: field, value, origin, basis, lock."""
    import json

    def cell(value) -> str:
        if value is None:
            return "—"
        return value if isinstance(value, str) else json.dumps(value, separators=(", ", ": "))

    lines = [("field", "value", "origin", "basis")] + [
        (r["field"], cell(r["value"]), r["origin"],
         (r["basis"] + "  LOCK") if r["lock"] else r["basis"]) for r in rows]
    widths = [min(max(len(line[i]) for line in lines), 48) for i in range(3)]
    return "\n".join(f"{a:<{widths[0]}}  {b[:48]:<{widths[1]}}  {c:<{widths[2]}}  {d}".rstrip()
                     for a, b, c, d in lines)


def pinned_spec(ws) -> tuple[str, StudySpec] | None:
    """The spec revision the study's mandate pins, (its path, the spec); None for a study
    started without one."""
    from myrmidon.core import mandate as mandates
    from myrmidon.core.study_spec import read_spec

    mandate = mandates.read_mandate(ws)
    for pin in mandate.system_pins if mandate is not None else []:
        if pin.path.startswith(SPEC_PINS) and ws.resolve(pin.path).is_file():
            return pin.path, read_spec(ws.resolve(pin.path))
    return None


def spec_view(ctx: ToolContext) -> str:
    """The table of the spec revision the mandate pins, as the approval shows it above the
    mandate; empty for a study started without one."""
    held = pinned_spec(ctx.workspace)
    if held is None:
        return ""
    path, spec = held
    return f"SPEC          {path}\n\n{render_rows(spec_rows(ctx, spec))}\n\n"
