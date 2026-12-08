"""A study spec carried into a study: checked against what the harness knows, its system built
through the recorded steps, compiled to the protocol and the mandate, and shown as the table
of its fields with who decided each.

The spec writes the mandate: its question is the spec's aim, its locks compile from the
spec's (each to the stage field or engine key that can hold it), and the spec revision is
archived in the study and pinned by its bytes among the mandate's files, so the approval
covers the design, the measurements and the criteria the protocol does not hold."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

from myrmidon.core.mandate import LockRule
from myrmidon.core.manifest import NamedAtom, SelectionDefinition
from myrmidon.core.observation import Observation
from myrmidon.core.simulation import QMBoundary, QMRegion, Stage
from myrmidon.core.study_spec import (
    Measure,
    StudySpec,
    resname,
    undecided,
    value_at,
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
#: the measurement quantities a spec binds, each to the observable property measuring it
QUANTITIES = {"pair_distance": "pair_distance", "coordination_number": "coordination_number",
              "donor_occupancy": "donor_occupancy", "hydrogen_bonds": "hydrogen_bonds",
              "rmsd": "rmsd", "dipole_moment": "dipole_moment",
              "interaction_energy": "interaction_energy"}
#: the fields whose lock the harness holds: a stage's length at the gate, an engine key the
#: spec passes through, and everything the pinned revision itself holds
LOCKABLE = ("sampling.classical.equilibration_ps", "sampling.coupled.production_ps",
            "overrides.", "system.", "design.", "measure.", "criteria.", "budget.")


def _stage_of(name: str) -> str:
    return ROLES.get(name, name)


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


def spec_problems(spec: StudySpec) -> list[str]:
    """What keeps the spec from compiling, each as ``field: cause``: a value nobody decided,
    a design or measurement this harness cannot bind yet, a name that is no stage of the
    sequence, a lock nothing can hold."""
    from myrmidon.knowledge.methods import MethodStore

    out = [f"{name}: undecided" for name in undecided(spec)]
    if spec.design.kind not in ("site", "comparison"):
        out.append(f"design.kind: a {spec.design.kind} design is not yet available from a spec")
        return out
    stages = stage_words(spec)
    methods = {m.id: m for m in MethodStore.default().all()}
    if spec.method is not None and getattr(methods.get(spec.method.preset), "kind", "") != "qm":
        out.append(f"method.preset: {spec.method.preset!r} is no published QM method")
    for name, measure in spec.measure.items():
        out += [f"measure.{name}.{why}" for why in _unbound(measure, stages)]
    primary = spec.measure.get(spec.design.primary)
    if spec.design.kind == "comparison" and primary is not None \
            and primary.over not in ("each_arm", "coupled_production"):
        out.append(f"measure.{spec.design.primary}.over: a comparison's primary measurement "
                   "is taken over each arm (each_arm)")
    for name in spec.overrides:
        if name not in stages:
            out.append(f"overrides.{name}: no stage of {SITE_PROTOCOL} is named so")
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
    out += [f"locks: {lock.field} cannot be held by a lock yet" for lock in spec.locks
            if not any(lock.field == f or (f.endswith(".") and lock.field.startswith(f))
                       for f in LOCKABLE)]
    return out


def _unbound(measure: Measure, stages: set[str]) -> list[str]:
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
    if measure.quantity == "donor_occupancy" and ":" not in measure.of:
        out.append(f"of: {measure.of!r} is no atom (A:MG130:MG, BEN:N2)")
    if measure.over not in stages:
        out.append(f"over: no stage of {SITE_PROTOCOL} is named {measure.over!r}")
    return out


@dataclass
class Compiled:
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
    """Each kept hetero group and crystal water, by its deposited label, as the copy of the
    built system that holds it; None where that copy is not the residue the label names.
    The selection writes the kept residues after the polymer, each residue name a chain of
    its own in the order the spec keeps them and a name's copies in deposit order, and the
    build keeps that order before it adds solvent and ions."""
    keep = spec.system.keep
    if keep is None:
        return {}
    labels = keep.hetero + keep.waters
    names = list(dict.fromkeys(resname(label) for label in labels))
    ordered = [label for name in names for label in sorted(
        (lab for lab in labels if resname(lab) == name), key=_resnumber)]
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
    import re

    return int(re.search(r"(-?\d+)[A-Za-z]?$", label).group(1))


def _waters() -> set[str]:
    from myrmidon.knowledge.chemistry import water_names

    return set(water_names())


def compile_spec(ctx: ToolContext, spec: StudySpec, files: dict[str, str],
                 archived: str) -> Compiled:
    """The protocol and mandate calls a spec states over its built ``files`` (structure,
    topology, index): the published site sequence with the spec's lengths, conditions and
    region; the measurements; the design; the locks; and the archived revision pinned."""
    from myrmidon.analysis.selection import protocol_manifest, protocol_selection, union
    from myrmidon.core.manifest import ResolvedSelection
    from myrmidon.core.simulation import SimulationSpec
    from myrmidon.knowledge.methods import (
        PS_PER,
        ProtocolStore,
        TemplateStore,
        templates_for,
        timestep_key,
    )

    out = Compiled()
    system_files = [{"path": path, "kind": kind} for kind, path in files.items()]
    bound = SimulationSpec.model_validate({"system": {"files": system_files}, "stages": []})
    manifest = protocol_manifest(ctx, bound)
    if manifest is None:
        out.problems.append("system: the built system has no manifest to bind labels to")
        return out
    published = ProtocolStore.default().get(SITE_PROTOCOL)
    copies = _kept_copies(spec, manifest)
    out.problems += [f"system.keep: {label} is not the copy of the built system it was kept as"
                     for label, held in copies.items() if held is None]
    region, method = spec.method.region, spec.method

    def protein(labels: list[str], atoms: str | None = None) -> SelectionDefinition:
        return SelectionDefinition(of="protein", residues=labels, numbering="deposit",
                                   **({"atoms": atoms} if atoms else {}))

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
        out.problems.append(f"{label}: no residue of the built system carries this label")
        return None

    kept = {label: labelled(label) for label in region.hetero + region.waters}
    components = ([protein(region.residues, "sidechain")] if region.residues else []) + [
        d for d in kept.values() if d is not None]
    # the region's charge: each kept group's as the spec states it, crystal waters neutral,
    # and the rest from the topology (whole residues, so a residue cut at C-alpha to C-beta
    # keeps its side chain's formal charge); unread, a region that cuts no bond leaves it to
    # the protocol to derive, one that cuts bonds cannot be compiled
    stated = {label: spec.system.states[label].charge for label in kept
              if label in spec.system.states and spec.system.states[label].charge is not None}
    rest = [d for label, d in kept.items()
            if d is not None and label not in stated and label not in region.waters]
    parts = ([protein(region.residues)] if region.residues else []) + rest
    found = [protocol_selection(ctx, bound, d, manifest) for d in parts]
    total = (None if any(not isinstance(f, ResolvedSelection) for f in found)
             else union(manifest, found, "spec-region").charge if found else 0.0)
    charge = None
    if total is not None and abs(total - round(total)) <= 1e-3:
        charge = round(total) + sum(stated.values())
    elif region.residues:
        out.problems.append(f"method.region: its atoms' charges sum to {total}, no integer; "
                            "state each kept group's charge (system.states)")
        return out
    spins = [s.multiplicity for s in spec.system.states.values() if s.multiplicity]
    if any(m != 1 for m in spins):
        out.problems.append("system.states: an open-shell region is not compiled yet")
        return out
    region_held = {"components": [c.model_dump(mode="json") for c in components],
                 **({"charge": charge} if charge is not None else {}), "multiplicity": 1,
                 "boundaries": [QMBoundary(core=NamedAtom(of="protein", residue=label, name="CB"),
                                           cap=NamedAtom(of="protein", residue=label, name="CA")
                                           ).model_dump(mode="json")
                                for label in region.residues]}

    conditions = spec.system.conditions
    sampling = spec.sampling
    stages = []
    for stage in published.stages:
        data = stage.model_dump(mode="json", exclude_defaults=True)
        if isinstance(data.get("temperature_k"), (int, float)):
            data["temperature_k"] = conditions.temperature_k
        elif isinstance(data.get("temperature_k"), dict):
            data["temperature_k"] = {**data["temperature_k"], "to_k": conditions.temperature_k}
        if data.get("pressure_bar") is not None and conditions.pressure_bar is not None:
            data["pressure_bar"] = conditions.pressure_bar
        if stage.name == ROLES["classical_equilibration"]:
            data.pop("steps", None)
            data["duration_ps"] = sampling.classical.equilibration_ps
        if stage.name == ROLES["coupled_production"]:
            data.pop("steps", None)
            data["duration_ps"] = sampling.coupled.production_ps
        compiled = Stage.model_validate(data)
        if compiled.qm_region is not None:  # the spec's region on every coupled stage
            compiled.qm_region = QMRegion.model_validate(region_held)
        stages.append(compiled)

    observables = {}
    for name, measure in spec.measure.items():
        target = labelled(measure.of)
        groups = [_group(manifest, g) for g in measure.candidates.groups]
        if None in groups or target is None:
            out.problems += [f"measure.{name}.candidates.groups: {g!r} is no group of the "
                             "built system" for g, held in zip(measure.candidates.groups, groups,
                                                               strict=True) if held is None]
            continue
        out.protocol.setdefault("selections", {})[f"{name}_of"] = target.model_dump(
            mode="json")
        observables[name] = {"property": QUANTITIES[measure.quantity], "target": f"{name}_of",
                             "reference": groups[0],
                             "cutoff_angstrom": measure.distance.cutoff_angstrom,
                             "over": _stage_of(measure.over)}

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
    production = _stage_of(spec.measure[spec.design.primary].over)
    out.protocol.update({
        "system_description": f"{spec.system.source.pdb or 'supplied system'}: "
                              f"{spec.design.kind} {spec.design.state}",
        "system_files": system_files, "hamiltonian": hamiltonian, "protocol": published.ref,
        "stages": [s.model_dump(mode="json", exclude_defaults=True) for s in stages],
        "observables": observables,
        "active_site": {"kind": "single_state", "state": spec.design.state,
                        "production": [production],
                        "primary": [{"stage": production, "deliverable": spec.design.primary}]}})

    locks: list[LockRule] = []
    said = {lock.field: lock.said for lock in spec.locks}
    for path, stage in (("sampling.classical.equilibration_ps", "equilibrate"),
                        ("sampling.coupled.production_ps", "production")):
        if path in said:
            locks.append(LockRule(said=said[path],
                                  locks={f"{stage}.duration_ps": value_at(spec, path)}))
    # a step the spec states is settled on the key the templates of its dynamics write it
    # under, once per template
    templates = TemplateStore.default()
    for regime, word in (("mm", "classical"), ("qmmm", "coupled")):
        part = getattr(sampling, word)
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
        locks.append(LockRule(said=said.get(f"overrides.{name}", f"overrides.{name}"),
                              target=_stage_of(name), keys=keys))
    out.mandate = {"question": spec.aim or f"{spec.design.kind} {spec.design.state}",
                   "ceiling_core_h": spec.budget.ceiling_core_h,
                   "locks": [lock.model_dump(mode="json", exclude_defaults=True)
                             for lock in locks],
                   "system_files": [archived]}
    return out


def archive_spec(ws, text: str) -> str:
    """The spec revision's bytes kept in the study, under the digest of those bytes: its
    workspace path. A revision archived before keeps its file."""
    digest = hashlib.sha256(text.encode()).hexdigest()
    path = ws.root / "spec" / f"{digest[:12]}.yaml"
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return ws.relpath(path)


def _reused(ws, tool: str, params: dict) -> list | None:
    """The outputs of the latest recorded call of ``tool`` with these exact params whose
    files still hold the bytes it wrote; None when there is none to reuse."""
    from myrmidon.core.artifacts import sha256_cached

    stated = {k: v for k, v in params.items() if v not in (None, [], {})}
    for event in reversed(list(ws.ledger.events())):
        if event.tool != tool or not event.ok:
            continue
        held = {k: v for k, v in event.params.items() if v not in (None, [], {})}
        if any(held.get(k) != v for k, v in stated.items()):
            continue
        if all(ws.resolve(o.path).is_file() and sha256_cached(ws.resolve(o.path)) == o.sha256
               for o in event.outputs):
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
    the mandate written. Nothing is booked."""
    from myrmidon.engines.structure.prepare import (
        FetchPdbRequest,
        StructureSelectRequest,
        fetch_pdb,
        select_structure,
    )
    from myrmidon.execution.jobs import BuildRequest, build_system
    from myrmidon.orchestration.mandate import MandateStatement, write_mandate
    from myrmidon.orchestration.protocol import ProtocolStatement, write_study_protocol

    problems = spec_problems(spec)
    if problems:
        return SpecBuild(ok=False, step="check", problems=problems)
    ws = ctx.workspace
    result = SpecBuild(ok=False, step="build")

    def step(run, request, field: str) -> list | None:
        """The files one recorded step wrote: a recorded call of it with the same values,
        its files unchanged, else the step run now; None where it failed."""
        name = run.step.name
        held = _reused(ws, name, request.model_dump(mode="json"))
        if held is not None:
            result.reused.append(name)
            return held
        obs = run(ctx, request)
        if not obs.ok:
            result.step = name
            result.problems.append(f"{field}: {obs.summary}")
            return None
        return obs.artifacts

    source, files = spec.system.source, dict(spec.system.source.files)
    if source.pdb:
        fetched = step(fetch_pdb, FetchPdbRequest(pdb_id=source.pdb), "system.source")
        if fetched is None:
            return result
        keep = spec.system.keep
        forms = [f"{label}->{state.form}" for label, state in spec.system.states.items()
                 if state.form and state.form != resname(label)]
        selected = step(select_structure, StructureSelectRequest(
            structure=fetched[0].path, chains=keep.chains, keep=keep.hetero + keep.waters,
            mutations=forms), "system.keep")
        if selected is None:
            return result
        model = spec.system.model
        built = step(build_system, BuildRequest(
            structure=next(a.path for a in selected if a.role == "structure"),
            forcefield=model.force_field, water=model.water, box_type=model.box.shape,
            distance_nm=model.box.clearance_nm, neutralize=model.ions.neutralise,
            concentration_mol_l=model.ions.salt_molar), "system.model")
        if built is None:
            return result
        for role in ("structure", "topology", "index"):
            files[role] = next(a.path for a in built if a.role == role)
    archived = archive_spec(ws, text)
    compiled = compile_spec(ctx, spec, files, archived)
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
    result.ok, result.step = True, "ready"
    return result


def _approved_before(ctx: ToolContext) -> bool:
    from myrmidon.core import mandate as mandates

    return bool(mandates.approved_digests(ctx.workspace))


def spec_rows(ctx: ToolContext | None, spec: StudySpec) -> list[dict]:
    """The spec's fields as the approval reads them, each with its value, who decided it,
    the basis, and whether it is locked: a value the spec states is the researcher's once
    they approve the view that shows it; one the published sequence or method gives is a
    default; a field nobody filled is undecided. A choice the agent recorded on a field
    (a decision whose subject is the field's path) is the agent's, with its basis."""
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
        if isinstance(value, dict) and path.count(".") < 2:
            for key, inner in value.items():
                walk(f"{path}.{key}", inner)
        else:
            row(path, value, "researcher")

    data = spec.model_dump(mode="json", by_alias=True, exclude_none=True,
                           exclude={"aim", "locks", "amendments", "schema_"})
    for key, value in data.items():
        walk(key, value)
    if spec.method is not None and spec.method.cutoff_ry is None:
        row("method.cutoff_ry", None, "default", f"{spec.method.preset} preset")
    for name in undecided(spec):
        row(name, None, "undecided")
    return rows


def render_rows(rows: list[dict]) -> str:
    """The table §-style: field, value, origin, basis, lock."""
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
        if pin.path.startswith("spec/") and ws.resolve(pin.path).is_file():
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
