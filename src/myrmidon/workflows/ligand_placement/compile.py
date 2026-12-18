"""A ligand placement's spec carried to its study: what keeps it from compiling, each
candidate built into the receptor through the recorded steps, and the protocol and mandate
calls over the built candidates.

Every candidate runs the same stages on its own system: the published preparation's
minimisation and restrained equilibration, a fixed-length refinement on the work map, and
``releases.count`` releases with the density forces off, each drawing its velocities from a
seed of its own. The mandate holds every refinement's and release's engine keys, pins the
spec revision (so the approval covers the evaluation block, which no stage holds), each
candidate's files and both maps, and waits on the researcher for each field undecided that
stops approval."""

from __future__ import annotations

from pathlib import PurePosixPath

from myrmidon.core.mandate import LockRule
from myrmidon.core.simulation import Stage
from myrmidon.core.study_spec import CompiledSpec, WorkflowBuild
from myrmidon.core.tool import ToolContext
from myrmidon.knowledge.methods import PS_PER
from myrmidon.workflows.ligand_placement.assessment import (
    ROUNDING_A,
    AssessmentRequest,
    assess,
)
from myrmidon.workflows.ligand_placement.measures import bind, measure_problems, write_binding
from myrmidon.workflows.ligand_placement.spec import SITE_ONLY, LigandPlacementSpec, questions

#: the published sequence whose minimisation and restrained equilibration every candidate runs
PREPARATION = "protein_ligand_complex_in_water"
PS_PER_NS = 1e3 * PS_PER["ps"]
#: the engine keys a refinement on the work map sets (GROMACS, density-guided simulation)
#: the key a refinement's lock moves the built atoms into the maps' frame by
SHIFT_KEY = "density-guided-simulation-shift-vector"
REFINE_KEYS = ("density-guided-simulation-active", "density-guided-simulation-group",
               "density-guided-simulation-reference-density-filename",
               "density-guided-simulation-force-constant",
               "density-guided-simulation-adaptive-force-scaling", SHIFT_KEY)
#: the engine keys a release sets: the density forces off, velocities drawn from its seed
RELEASE_KEYS = ("density-guided-simulation-active", "gen-vel", "gen-seed", "continuation")


def _prepared() -> list[Stage]:
    """The published preparation's stages a candidate runs before its refinement: the
    minimisation and each restrained equilibration."""
    from myrmidon.knowledge.methods import ProtocolStore

    return [s for s in ProtocolStore.default().get(PREPARATION).stages
            if s.kind == "energy_minimization" or s.restraints]


def stage_words() -> list[str]:
    """The words a spec's ``overrides`` may name a candidate's stages by."""
    return [*(s.name for s in _prepared()), "refine", "release"]


def _question(spec):
    return spec.aim or f"ligand placement of {spec.ligand}"


def problems(spec: LigandPlacementSpec, ctx: ToolContext | None = None) -> list[str]:
    """What keeps a ligand placement from compiling, each as ``field: cause``: a measurement
    it does not take, retries stated outside the evaluation block, and an override on no
    stage word or setting a length or a key the refinement or the releases set. A regime
    that simulates the candidates also needs the refinement and releases sections and a
    pressure for the equilibration. One undecided or stopping at assessment needs neither."""
    from myrmidon.orchestration.mandate import question_problem
    from myrmidon.orchestration.spec import bare_key, length_keys, system_problems

    out = measure_problems(spec)
    if issue := question_problem(_question(spec)):
        out.append(f"aim: {issue.summary}")
    if not stops_at_assessment(spec):
        out += system_problems(spec)
    if ctx is not None and ctx.blinded:
        files = {"system.source.structure": spec.system.source.structure,
                 "maps.work": spec.maps.work, "maps.reserved": spec.maps.reserved,
                 f"system.states.{spec.ligand}.itp": spec.system.states[spec.ligand].itp,
                 **{f"design.candidates.{name}": path
                    for name, path in spec.design.candidates.items()}}
        out += [f"{field}: supply the local file {path}" for field, path in files.items()
                if path and not ctx.workspace.resolve(path).is_file()]
    if spec.budget is not None and "reruns" in spec.budget.model_fields_set:
        out.append("budget.reruns: a ligand placement's retries are "
                   "evaluation.retry_allowance")
    regime = spec.design.regime
    if regime is not None and regime not in SITE_ONLY:  # each candidate is simulated
        if spec.system.conditions.pressure_bar is None:
            out.append("system.conditions.pressure_bar: each candidate is equilibrated at "
                       "constant pressure")
        out += [f"{section}: regime {regime} {does}; state the section"
                for section, does in (("refinement", "refines each candidate on the work map"),
                                      ("releases", "releases each refined candidate"))
                if getattr(spec, section) is None]
    if regime in SITE_ONLY:
        out += [f"overrides.{word}: regime {regime} stops at assessment, so no "
                "candidate stage runs" for word in spec.overrides]
    words, lengths = stage_words(), length_keys()
    set_here = {bare_key(key) for key in (*REFINE_KEYS, *RELEASE_KEYS)}
    for word, keys in spec.overrides.items():
        if word not in words:
            out.append(f"overrides.{word}: no stage of a ligand placement is named so; its "
                       f"stages: {', '.join(words)}")
        out += [f"overrides.{word}.{key}: a stage's length is set in refinement or releases, "
                "which price it; an engine key cannot set it"
                for key in keys if bare_key(key) in lengths]
        out += [f"overrides.{word}.{key}: the spec's refinement and releases set it"
                for key in keys if bare_key(key) in set_here]
    return out


def _release(candidate: str, n: int) -> str:
    return f"{candidate}_release_{n}"


def placement_stages(spec: LigandPlacementSpec, systems: dict[str, dict[str, str] | None]
                     ) -> list[Stage]:
    """Each candidate's stages in turn, every candidate but the first on its own built
    system: the published minimisation and restrained equilibration at the spec's
    conditions; the refinement at constant volume for ``refinement.length_ns``, the work map
    placed beside its run; then ``releases.count`` releases from it at constant volume, so
    their frames stay in the frame the refinement ran in, side by side where there are
    several."""
    conditions, count = spec.system.conditions, spec.releases.count
    heat = {"temperature_k": conditions.temperature_k}
    work = spec.maps.work
    first = next(iter(systems))
    stages = []
    for candidate, files in systems.items():
        own = {} if candidate == first or files is None else {"parameters_from": files["topology"]}
        before = ""
        for stage in _prepared():
            data = stage.model_dump(mode="json", exclude_defaults=True)
            data.update(name=f"{candidate}_{stage.name}", starts_from=before, **own)
            if data.get("temperature_k") is not None:
                data.update(heat)
            if data.get("pressure_bar") is not None:
                data["pressure_bar"] = conditions.pressure_bar
            stages.append(Stage.model_validate(data))
            before = data["name"]
        refine = f"{candidate}_refine"
        stages.append(Stage.model_validate({
            "name": refine, "kind": "molecular_dynamics", "ensemble": "NVT", **heat,
            "starts_from": before, "duration_ps": spec.refinement.length_ns * PS_PER_NS,
            "gpus": spec.refinement.gpus,
            "seed": {"files": [{"source": work, "destination": PurePosixPath(work).name,
                                "role": "companion"}]}, **own}))
        stages += [Stage.model_validate({
            "name": _release(candidate, n), "kind": "molecular_dynamics", "ensemble": "NVT",
            **heat, "starts_from": refine, "duration_ps": spec.releases.length_ns * PS_PER_NS,
            "gpus": spec.releases.gpus,
            **own, **({"parallel_group": f"{candidate}_release"} if count > 1 else {})})
            for n in range(1, count + 1)]
    return stages


def _named(spec: LigandPlacementSpec) -> dict[str, list[str]]:
    """The stages each stage word stands for, every candidate's in turn."""
    candidates, count = list(spec.design.candidates), spec.releases.count
    out = {s.name: [f"{c}_{s.name}" for c in candidates] for s in _prepared()}
    out["refine"] = [f"{c}_refine" for c in candidates]
    out["release"] = [_release(c, n) for c in candidates for n in range(1, count + 1)]
    return out


def _shift(ctx: ToolContext, spec: LigandPlacementSpec, candidate: str, structure: str
           ) -> tuple[float, float, float] | str:
    """The shift vector of one candidate's build, −Δr in nm: the ligand's heavy atoms as the
    candidate's file places them, in the maps' frame, against the same atoms of the ligand's
    residue in the built structure, which the build translated into its box; each heavy
    atom paired one to one with its own through the declared molecule
    (``assessment.heavy_order``), any pairing its symmetry allows. A cause where the atoms
    are not the molecule's or were moved other than by one translation."""
    import numpy as np

    from myrmidon.analysis.trajectory import universe
    from myrmidon.core.tool import Refused
    from myrmidon.workflows.ligand_placement.assessment import (
        chemistry,
        elements_of,
        heavy_order,
        ligand_atoms,
        named_elements,
    )
    from myrmidon_study.poses import automorphisms, heavy_atom_graph

    ws, ligand = ctx.workspace, spec.ligand
    state = spec.system.states[ligand]
    graph, source = chemistry(ws, state.smiles, state.itp)
    declared = named_elements(graph)
    names, elements, placed, _ = ligand_atoms(ws.resolve(spec.design.candidates[candidate]),
                                              declared)
    atoms = universe(ws.resolve(structure)).select_atoms(f"resname {ligand}")
    built = atoms.positions.astype(np.float64)
    # a .gro states no elements: each built atom takes the declared molecule's element of
    # its name, else the candidate's atom of that name
    by_name = {**{n.upper(): e for n, e in zip(names, elements, strict=True)}, **declared}
    try:
        own = heavy_order(graph, f"{source}, design.candidates.{candidate}", names, elements,
                          placed)
        theirs = heavy_order(graph, f"{source}, the built {ligand}",
                             [str(n) for n in atoms.names], elements_of(atoms, by_name), built)
    except Refused as exc:
        return exc.findings[0].message
    given, boxed = placed[own], built[theirs]
    moved = boxed.mean(axis=0) - given.mean(axis=0)
    mol = heavy_atom_graph([elements[i] for i in own], given)
    if min(np.abs(boxed[list(m)] - moved - given).max() for m in automorphisms(mol)) \
            > ROUNDING_A:
        return "the build moved the candidate's atoms other than by one translation"
    return tuple(round(-float(x) / 10.0, 3) + 0.0 for x in moved)


def _refine_keys(spec: LigandPlacementSpec, shift: tuple[float, float, float]) -> dict:
    """A refinement's engine keys (``REFINE_KEYS``): the density forces on the ligand, from
    the work map beside the run, at the spec's force constant and scaling, the built atoms
    moved back into the maps' frame by ``shift``; a force constant still undecided is left
    out, the mandate waiting on it."""
    refinement = spec.refinement
    return {key: value for key, value in zip(REFINE_KEYS, (
        "yes", spec.ligand, PurePosixPath(spec.maps.work).name, refinement.force_constant,
        "yes" if refinement.adaptive_scaling else "no", " ".join(f"{x:g}" for x in shift)),
        strict=True) if value is not None}


def stops_at_assessment(spec: LigandPlacementSpec) -> bool:
    """Whether the study runs no candidate stage: its regime still undecided, which the
    researcher chooses from the assessment, or one that stops at assessment
    (``SITE_ONLY``)."""
    return spec.design.regime is None or spec.design.regime in SITE_ONLY


#: the role of the assessment record among the files a placement's build hands its compiler
ASSESSMENT_ROLE = "placement_assessment"


def build(ctx: ToolContext, spec: LigandPlacementSpec, deposit: str, step):
    """The receptor selected, the placement assessed on the work map
    (``assessment.assess``), and then, unless the study stops at assessment
    (``stops_at_assessment``), each candidate built into the receptor: the receptor's
    chains, hetero groups and waters kept with the residue forms renamed (one selection);
    the ligand parametrised once, from the first candidate, or taken as the researcher's
    parameters, so every candidate runs on the same atom types and charges; and each
    candidate built with the receptor in a run directory of its own. A ``WorkflowBuild``:
    each candidate's structure, topology and index by its name (none where it stops at
    assessment), with the assessment record and the selected receptor by role; None where a
    step stopped.
    Nothing undecided stops it: each undecided field stops the study later
    (``spec.BLOCKS``)."""
    from myrmidon.core.artifacts import sha256_file
    from myrmidon.core.study_spec import resname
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
    from myrmidon.workflows.ligand_placement.evidence import receptor_source

    keep, states, ligand = spec.system.keep, spec.system.states, spec.ligand
    forms = [f"{label}->{state.form}" for label, state in states.items()
             if ":" in label and state.form and state.form != resname(label)]
    selected = step(select_structure, StructureSelectRequest(
        structure=deposit, chains=keep.chains, keep=keep.hetero + keep.waters, mutations=forms,
        proton_on=[f"{label}:{state.proton_on}" for label, state in states.items()
                   if ":" in label and state.proton_on],
        protein_output="receptor.pdb"), "system.keep")
    if selected is None:
        return None
    receptor = next(a for a in selected if a.role == "structure")
    state, where = states[ligand], f"system.states.{ligand}"
    candidates, decoys, maps, ws = spec.design.candidates, spec.decoys, spec.maps, ctx.workspace
    assessed = step(assess, AssessmentRequest(
        receptor=receptor.path, candidates=candidates, work_map=maps.work,
        reserved_sha256=sha256_file(ws.resolve(maps.reserved)) if maps.reserved else None,
        resolution_a=spec.evaluation.resolution_a, receptor_source=receptor_source(ws, spec),
        mask_padding_nm=spec.site.mask_padding_nm, smiles=state.smiles, itp=state.itp,
        rotations_deg=decoys.rotations_deg, flips=decoys.flips,
        translations_nm=decoys.translations_nm, cluster_rmsd_nm=decoys.cluster_rmsd_nm),
        "maps")
    if assessed is None:
        return None
    artifacts = {ASSESSMENT_ROLE: next(a for a in assessed if a.role == "measurement_data"),
                 "receptor": receptor}
    if stops_at_assessment(spec):  # nothing is parametrised, solvated or run
        return WorkflowBuild(systems={}, artifacts=artifacts)
    if state.itp is not None:
        itp, restraints = state.itp, None
    else:
        made = step(parametrize_ligand, LigandRequest(
            structure=next(iter(candidates.values())), smiles=state.smiles,
            net_charge=state.net_charge, multiplicity=state.multiplicity or 1,
            atom_types=state.atom_types, charge_method=state.charge_method, name=ligand,
            by="researcher", said=f"{where} in the study spec"), where)
        if made is None:
            return None
        role = {a.role: a.path for a in made}
        itp, restraints = role["itp"], role.get("position_restraints")
    from myrmidon.orchestration.spec import system_request

    systems = {}
    for candidate, path in candidates.items():
        components = [ComponentFiles(structure=path, itp=itp, restraints=restraints)]
        built = step(build_system, system_request(spec.system.model, receptor.path, components,
                                                  candidate), f"design.candidates.{candidate}")
        if built is None:
            return None
        systems[candidate] = {role: next(a.path for a in built if a.role == role)
                              for role in ("structure", "topology", "index")}
    return WorkflowBuild(systems=systems, artifacts=artifacts)


def preview_spec(spec: LigandPlacementSpec) -> CompiledSpec:
    """Expand the candidate stages without reading maps or binding atoms."""
    if not spec.system.model or (not stops_at_assessment(spec) and
                                 not (spec.refinement and spec.releases)):
        return CompiledSpec()
    systems = dict.fromkeys(spec.design.candidates)
    stages = [] if stops_at_assessment(spec) else placement_stages(spec, systems)
    locks = _locks(spec, stages, _named(spec), systems, {}) if stages else []
    return CompiledSpec(protocol={"stages": stages,
                                  "hamiltonian": {"mm": spec.system.model.force_field}},
                        mandate={"locks": locks})


def compile_spec(ctx: ToolContext, spec: LigandPlacementSpec,
                 systems: dict[str, dict[str, str]], archived: str,
                 artifacts: dict | None = None):
    """The protocol and mandate calls of a ligand placement over its built candidates
    (``systems``, by the candidate's name): each candidate's stages on its own system, its
    refinement on the work map by the shift vector its build published, and the record of
    each candidate's stages and the maps' roles (its ``workflow`` design); each refinement's
    and release's engine keys, the lengths' and conditions' locks and the overrides; and the
    spec revision (``archived``), every candidate's files, both maps and the build's
    ``artifacts`` (the assessment record, the selected receptor) pinned. Where the study
    stops at assessment (``stops_at_assessment``) no system is built: the protocol states
    the selected receptor and no stage, and the mandate pins what the assessment read."""
    from myrmidon.knowledge.methods import ProtocolStore
    from myrmidon.orchestration.spec import arm_files

    out = CompiledSpec()
    ws, maps, candidates = ctx.workspace, spec.maps, spec.design.candidates
    out.problems += [f"maps.{role}: {path} is no file of the study"
                     for role, path in (("work", maps.work), ("reserved", maps.reserved))
                     if path and not ws.resolve(path).is_file()]
    shifts, bound = {}, []
    for candidate, files in systems.items():
        shift = _shift(ctx, spec, candidate, files["structure"])
        if isinstance(shift, str):
            out.problems.append(f"design.candidates.{candidate}: {shift}")
        shifts[candidate] = shift
        receptor = (artifacts or {}).get("receptor")
        if receptor is None:
            out.problems.append(f"design.candidates.{candidate}: the build handed no selected "
                                "receptor to bind its scored atoms through; build the spec "
                                "again")
        # every scored atom resolved before any MD is approved, the ligand where its build
        # kept it
        elif not isinstance(shift, str):
            binding, unbound = bind(ws, spec, receptor.path, files["structure"])
            out.problems += unbound
            if binding is not None:
                bound.append(write_binding(ws, candidate, binding))
    if out.problems:
        return out
    # a study stopping at assessment states the selected receptor and runs nothing
    stopped = stops_at_assessment(spec)
    stages = [] if stopped else placement_stages(spec, systems)
    named = {word: [] for word in stage_words()} if stopped else _named(spec)
    first, *others = systems or [""]
    pinned = {role: a.path for role, a in (artifacts or {}).items()}
    source = spec.system.source
    out.protocol.update({
        "system_description": f"{len(candidates)} placements of {spec.ligand} in "
                              f"{source.pdb or source.structure}: ligand_placement",
        "system_files": [{"path": path, "kind": kind} for kind, path in systems[first].items()]
        + [{"path": systems[c]["topology"], "kind": "topology"} for c in others]
        if systems else [{"path": pinned["receptor"], "kind": "structure"}]
        if "receptor" in pinned else [],
        "hamiltonian": {"mm": spec.system.model.force_field},
        # a study stopping at assessment runs no published sequence: none is attached
        **({} if stopped else {"protocol": ProtocolStore.default().get(PREPARATION).ref}),
        "stages": [s.model_dump(mode="json", exclude_defaults=True) for s in stages],
        # what the walk keeps each candidate's terminal status by and the reserved map's
        # seal opens on; the frozen evaluation block is the pinned spec's
        **({} if stopped else {"workflow": {"kind": "ligand_placement", "design": {
            "candidates": {c: {"prepare": [f"{c}_{s.name}" for s in _prepared()],
                               "refine": f"{c}_refine", "release": [
                                   _release(c, n) for n in range(1, spec.releases.count + 1)]}
                           for c in systems},
            "maps": "half_maps" if maps.reserved else "full_map", "work_map": maps.work,
            "reserved_map": maps.reserved or ""}}})})
    locks = _locks(spec, stages, named, systems, shifts)
    budget = spec.budget
    out.mandate = {
        "question": _question(spec),
        "ceiling_core_h": budget.ceiling_core_h, "reruns": spec.evaluation.retry_allowance,
        "model_fixes": budget.model_fixes, "questions": questions(spec, "approval"),
        "locks": [lock.model_dump(mode="json", exclude_defaults=True) for lock in locks],
        "system_files": list(dict.fromkeys([
            archived, *(arm_files(systems) if systems else []), *candidates.values(),
            *filter(None, (maps.work, maps.reserved)), *pinned.values(), *bound]))}
    return out


def _locks(spec, stages, named, systems, shifts):
    said = {lock.field: lock.said for lock in spec.locks}

    def held(path: str) -> str | None:
        return next((said[f] for f in said if path == f or path.startswith(f + ".")), None)

    locks = []
    if stages:
        count = spec.releases.count
        locks += [LockRule(said=f"refinement of candidate {c} on maps.work, by its build's "
                           "shift vector", target=f"{c}_refine", keys=_refine_keys(spec, shift))
                  for c, shift in shifts.items()]
        locks += [LockRule(said=f"release {n} of candidate {c}: density off, velocities from "
                           f"seed {n}", target=_release(c, n),
                           keys=dict(zip(RELEASE_KEYS, ("no", "yes", n, "no"), strict=True)))
                  for c in systems for n in range(1, count + 1)]
        for path, word, length_ns in (
                ("refinement.length_ns", "refine", spec.refinement.length_ns),
                ("releases.length_ns", "release", spec.releases.length_ns)):
            if (words := held(path)) is not None:
                locks += [LockRule(said=words,
                                   locks={f"{stage}.duration_ps": length_ns * PS_PER_NS})
                          for stage in named[word]]
    for condition in ("temperature_k", "pressure_bar"):
        if (words := held(f"system.conditions.{condition}")) is not None:
            locks += [LockRule(said=words, locks={f"{s.name}.{condition}": getattr(s, condition)})
                      for s in stages if getattr(s, condition) is not None]
    for word, keys in spec.overrides.items():
        locks += [LockRule(said=said.get(f"overrides.{word}", f"overrides.{word}"),
                           target=stage, keys=keys) for stage in named.get(word, [])]
    return locks
