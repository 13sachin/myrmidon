"""The chemical state a study has built, read from its ledger: the residue states its
structure was selected with, each ligand's parametrised state, the polymer's build (chains,
kept heteroatoms, force field, water, termini, disulfides, box and ions) and each stage's
QM/MM partition (charge, multiplicity, covalent cuts and the MM charge left beside them);
where a study built more than one system, as the arms of a comparison are, each of them.

Every fact is what a successful call stated or recorded, in ledger order, the latest call
standing for the state it sets: a reader checks protonation, ligand charges and covalent
cuts without reopening a file.

The atoms a comparison says react are resolved here against a built system's manifest and
covalent graph (``resolve_reaction_roles``): the hydrogen a donor gives is one its topology
bonds to it, never one a residue name implies."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from myrmidon.core.artifacts import sha256_cached
from myrmidon.core.contracts import canonical
from myrmidon.core.evidence import PreparedForm, StructurePreparation
from myrmidon.core.manifest import Manifest, manifest_location, read_manifest
from myrmidon.core.simulation import QMBoundary, ReactionRoleSpec
from myrmidon.core.tool import ToolContext
from myrmidon.core.validation import Precondition
from myrmidon.core.workspace import Workspace
from myrmidon.engines.structure.prepare import select_structure
from myrmidon.execution.jobs import build_system, parametrize_ligand
from myrmidon.execution.qm_region import partition_region


class _State(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ResidueState(_State):
    """A residue's identity as the structure was selected: a protonation state renamed
    (``A:GLU35`` to ``GLH``) or a point mutation."""

    label: str
    target_state: str
    source_tool: str
    event_id: str


class LigandState(_State):
    """A small molecule's chemical state and parameters as its parametrisation stated them."""

    label: str
    net_charge: int | None = None
    ph: float | None = None
    smiles: str = ""
    atom_types: str = ""
    charge_method: str = ""
    decided_by: str = ""
    event_id: str = ""


class PolymerBuildState(_State):
    """The macromolecule's model: the chains and heteroatoms kept, and how it was built."""

    forcefield: str = ""
    water: str = ""
    chains_kept: list[str] = Field(default_factory=list)
    retained_hetero: list[str] = Field(default_factory=list)
    termini: dict = Field(default_factory=dict)
    disulfides: Any = None
    box_type: str = ""
    neutralize: bool | None = None
    concentration_mol_l: float | None = None
    event_id: str = ""


class QuantumPartitionState(_State):
    """A stage's QM region as its partition recorded it: its charge and multiplicity, the
    covalent bonds it cuts, and the MM charge the atoms outside it keep."""

    stage: str = ""
    declared_charge: int | None = None
    multiplicity: int | None = None
    cut_bonds: list = Field(default_factory=list)
    mm_residue_remainders: list = Field(default_factory=list)
    mm_remaining_charge: float | None = None
    total_coupled_charge: float | None = None
    event_id: str = ""


class BuiltSystemState(_State):
    """One system a study built: its files and the manifest read of them, how it was built,
    and the residue states and ligands that stood when it was."""

    event_id: str
    structure: str = ""
    topology: str = ""
    manifest_digest: str = ""
    forcefield: str = ""
    water: str = ""
    box_type: str = ""
    residue_states: list[ResidueState] = Field(default_factory=list)
    ligands: list[LigandState] = Field(default_factory=list)


class ChemicalState(_State):
    polymer: PolymerBuildState | None = None
    residue_states: list[ResidueState] = Field(default_factory=list)
    ligands: list[LigandState] = Field(default_factory=list)
    quantum_partitions: list[QuantumPartitionState] = Field(default_factory=list)
    #: every system built, oldest first, where the study built more than one; a study of
    #: one system states it as ``polymer``
    systems: list[BuiltSystemState] = Field(default_factory=list)

    def is_empty(self) -> bool:
        return not (self.polymer or self.residue_states or self.ligands
                    or self.quantum_partitions)

    def markdown_lines(self) -> list[str]:
        """The state as a list a biochemist reads at a glance, each line naming its event."""
        out = []
        if (p := self.polymer) is not None:
            built = [f"chains {', '.join(p.chains_kept)}" if p.chains_kept else "",
                     f"kept {', '.join(p.retained_hetero)}" if p.retained_hetero else "",
                     "/".join(v for v in (p.forcefield, p.water) if v),
                     "termini " + "; ".join(f"{c} {'/'.join(map(str, t.values()))}"
                                            for c, t in p.termini.items()) if p.termini else "",
                     f"disulfides {_said(p.disulfides)}" if p.disulfides is not None else "",
                     f"box {p.box_type}" if p.box_type else "",
                     {True: "neutralized", False: "not neutralized"}.get(p.neutralize, ""),
                     f"salt {p.concentration_mol_l:g} mol/l"
                     if p.concentration_mol_l is not None else ""]
            out.append(f"- polymer: {'; '.join(b for b in built if b)} ({p.event_id})")
        out += [f"- residue {r.label} -> {r.target_state} ({r.source_tool} {r.event_id})"
                for r in self.residue_states]
        for lig in self.ligands:
            state = [f"net charge {lig.net_charge:+d}" if lig.net_charge else
                     "net charge 0" if lig.net_charge == 0 else "",
                     f"pH {lig.ph:g}" if lig.ph is not None else "",
                     "/".join(v for v in (lig.atom_types, lig.charge_method) if v),
                     f"SMILES {lig.smiles}" if lig.smiles else "",
                     f"by {lig.decided_by}" if lig.decided_by else ""]
            out.append(f"- ligand {lig.label}: {'; '.join(s for s in state if s)} "
                       f"({lig.event_id})")
        out += [f"- system {b.topology or b.structure}: "
                + "; ".join(x for x in (
                    "/".join(v for v in (b.forcefield, b.water) if v),
                    f"box {b.box_type}" if b.box_type else "",
                    "residues " + ", ".join(f"{r.label} -> {r.target_state}"
                                            for r in b.residue_states)
                    if b.residue_states else "",
                    "ligands " + ", ".join(
                        lig.label + (f" ({lig.net_charge:+d})" if lig.net_charge else "")
                        for lig in b.ligands) if b.ligands else "") if x)
                + f" ({b.event_id})" for b in self.systems]
        for q in self.quantum_partitions:
            region = [f"charge {q.declared_charge}" if q.declared_charge is not None
                      else "charge open",
                      f"multiplicity {q.multiplicity}" if q.multiplicity is not None
                      else "multiplicity open",
                      "cuts " + ", ".join(f"{c['core']} | {c['cap']}" for c in q.cut_bonds)
                      if q.cut_bonds else "",
                      f"MM remainder {q.mm_remaining_charge:g}"
                      + (" (" + ", ".join(f"{r.get('residue')} {r.get('charge') or 0:g}"
                                         for r in q.mm_residue_remainders) + ")"
                         if q.mm_residue_remainders else "")
                      if q.mm_remaining_charge is not None else "",
                      f"coupled charge {q.total_coupled_charge:g}"
                      if q.total_coupled_charge is not None else ""]
            out.append(f"- QM region {q.stage}: {'; '.join(r for r in region if r)} "
                       f"({q.event_id})")
        return out


def _said(value) -> str:
    return (", ".join("-".join(pair) for pair in value) if isinstance(value, list)
            else str(value))


def _residue_states(params: dict, event_id: str) -> list[ResidueState]:
    """Each ``CHAIN:OLD<number>->NEW`` a selection was made with."""
    out = []
    for spec in params.get("mutations") or []:
        label, sep, target = str(spec).partition("->")
        if sep and label.strip() and target.strip():
            out.append(ResidueState(label=label.strip(), target_state=target.strip().upper(),
                                    source_tool=select_structure.step.name,
                                    event_id=event_id))
    return out


def _ligand(params: dict, result, event_id: str) -> LigandState:
    label = (result.molecule if isinstance(result, PreparedForm)
             else params.get("name") or str(params.get("structure", "")).rsplit("/", 1)[-1]
             .rsplit(".", 1)[0])
    charge = (result.net_charge if isinstance(result, PreparedForm)
              else params.get("net_charge"))
    return LigandState(label=label, net_charge=charge, ph=params.get("ph"),
                       smiles=params.get("smiles") or "",
                       atom_types=params.get("atom_types") or "",
                       charge_method=params.get("charge_method") or "",
                       decided_by=params.get("by") or "", event_id=event_id)


def _partition_record(ws: Workspace, ev) -> dict:
    """What a partition's record beside its QM input states, read only while the file is
    the one the call wrote (another partition into the same stage replaces it)."""
    for ref in ev.outputs:
        if ref.role != "provenance":
            continue
        path = ws.root / ref.path
        try:
            if sha256_cached(path) != ref.sha256:
                return {}
            data = json.loads(path.read_text())
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}
    return {}


def _cut_bonds(params: dict) -> list[dict]:
    cuts = []
    for raw in params.get("boundaries") or []:
        try:
            bond = QMBoundary.model_validate(raw)
        except ValidationError:
            continue
        cuts.append({"core": bond.core.words(), "cap": bond.cap.words()})
    return cuts


def _partition(ws: Workspace, ev) -> QuantumPartitionState:
    params, record = ev.params, _partition_record(ws, ev)

    def stated(key: str, kind) -> Any:  # the record's, else the call's, else unstated
        return next((v for v in (record.get(key), params.get(key))
                     if isinstance(v, kind) and not isinstance(v, bool)), None)

    charge, remaining = stated("charge", int), record.get("mm_remaining_charge")
    remaining = (float(remaining) if isinstance(remaining, int | float)
                 and not isinstance(remaining, bool) else None)
    return QuantumPartitionState(
        stage=params.get("stage", ""), declared_charge=charge,
        multiplicity=stated("multiplicity", int),
        cut_bonds=_cut_bonds(params),
        mm_residue_remainders=record.get("mm_residue_remainders") or [],
        mm_remaining_charge=remaining,
        total_coupled_charge=round(charge + remaining, 6)
        if charge is not None and remaining is not None else None,
        event_id=ev.event_id)


def _built_system(ws: Workspace, ev, residues: list[ResidueState],
                  ligands: list[LigandState]) -> BuiltSystemState:
    """A build as its ledger event records it: the structure and topology it wrote, and the
    digest of the manifest beside that topology while it is of the topology's recorded
    bytes."""
    wrote = {}
    for ref in ev.outputs:
        wrote.setdefault(canonical(ref.role), ref)
    structure, topology = wrote.get("structure"), wrote.get("topology")
    manifest = (read_manifest(manifest_location(ws, ws.resolve(topology.path)))
                if topology is not None else None)
    current = manifest is not None and any(
        f.role == "topology" and f.sha256 == topology.sha256 for f in manifest.files)
    params = ev.params
    return BuiltSystemState(
        event_id=ev.event_id, structure=structure.path if structure else "",
        topology=topology.path if topology else "",
        manifest_digest=manifest.digest if current else "",
        forcefield=params.get("forcefield") or "", water=params.get("water") or "",
        box_type=params.get("box_type") or "", residue_states=list(residues),
        ligands=ligands)


def harvest_chemical_state(ws: Workspace) -> ChemicalState:
    """The study's chemical state from the successful calls its ledger records, in order: the
    latest selection's residue states, chains and kept heteroatoms; the latest build's force
    field, water, termini, disulfides, box and ions; the latest parametrisation of each
    ligand; the latest partition of each stage's QM region."""
    select, build = select_structure.step.name, build_system.step.name
    ligand_step, partition_step = parametrize_ligand.step.name, partition_region.step.name
    residues: list[ResidueState] = []
    selected: dict = {}
    built: dict = {}
    systems: list[BuiltSystemState] = []
    ligands: dict[str, LigandState] = {}
    partitions: dict[str, QuantumPartitionState] = {}
    for ev in ws.ledger.events():
        if not (ev.ok and ev.kind == "call"):
            continue
        params = ev.params
        if ev.tool == select:
            residues = _residue_states(params, ev.event_id)
            kept = (list(ev.result.kept) if isinstance(ev.result, StructurePreparation)
                    else list(params.get("keep") or []))
            selected = {"chains_kept": list(params.get("chains") or []),
                        "retained_hetero": kept, "event_id": ev.event_id}
        elif ev.tool == build and params.get("rebox_from"):
            # a new box and solvent around a run's solute: its model and ions stand
            built = {**built, "box_type": params.get("box_type") or "",
                     "event_id": ev.event_id}
            if systems:  # the system whose topology the solute was run with, else the latest
                kept = params.get("topology")
                kept = ws.relpath(ws.resolve(kept)) if kept else ""
                at = next((i for i, b in enumerate(systems) if b.topology == kept),
                          len(systems) - 1)
                wrote = _built_system(ws, ev, [], []).model_dump(
                    include={"structure", "topology", "manifest_digest", "box_type",
                             "event_id"})
                systems[at] = systems[at].model_copy(update={
                    k: v for k, v in wrote.items() if v})
        elif ev.tool == build:
            built = {"forcefield": params.get("forcefield") or "",
                     "water": params.get("water") or "", "termini": params.get("termini") or {},
                     "disulfides": params.get("disulfides"),
                     "box_type": params.get("box_type") or "",
                     "neutralize": params.get("neutralize"),
                     "concentration_mol_l": params.get("concentration_mol_l"),
                     "event_id": ev.event_id}
            systems.append(_built_system(ws, ev, residues, list(ligands.values())))
        elif ev.tool == ligand_step and not params.get("preview"):
            ligand = _ligand(params, ev.result, ev.event_id)
            ligands.pop(ligand.label, None)
            ligands[ligand.label] = ligand
        elif ev.tool == partition_step:
            partition = _partition(ws, ev)
            partitions.pop(partition.stage, None)
            partitions[partition.stage] = partition
    polymer = (PolymerBuildState.model_validate({**selected, **built})
               if selected or built else None)
    return ChemicalState(polymer=polymer, residue_states=residues,
                         ligands=list(ligands.values()),
                         quantum_partitions=list(partitions.values()),
                         systems=systems if len(systems) > 1 else [])


# --- the atoms that react ---------------------------------------------------------------


class ResolvedReactionRoles(_State):
    """The atoms a comparison's reaction roles denote in one built system, as 1-based
    ordinals: the donor and the acceptor, the hydrogen transferred and the donor's other
    hydrogens, the donor plane's atoms and the side of it the acceptor faces (+1 where
    ``(p1 - p0) x (p2 - p0)`` points, -1 opposite)."""

    kind: Literal["hydride_transfer", "proton_relay", "nucleophilic_attack"]
    donor: int
    acceptor: int
    transferable_hydrogen: int | None = None
    spectator_hydrogens: list[int] = Field(default_factory=list)
    donor_plane: list[int] = Field(default_factory=list)
    reacting_face: Literal[1, -1] | None = None


def _is_element(manifest: Manifest, ordinal: int, symbol: str) -> bool:
    """Whether an atom is of this element: by the manifest's element, else by its name."""
    atom = manifest.atom(ordinal)[1]
    return (atom.element.upper() == symbol if atom.element
            else atom.name.upper().startswith(symbol))


def resolve_reaction_roles(ctx: ToolContext, topology: Path, structure: Path,
                           manifest: Manifest, spec: ReactionRoleSpec, *,
                           selections: dict | None = None
                           ) -> ResolvedReactionRoles | Precondition:
    """The atoms ``spec`` names in the system of ``topology`` and ``structure``, each
    endpoint one atom of ``manifest`` (``selections``: the protocol's named ones), or the
    refusal that says why they are not the reaction's.

    A hydride or a proton is given by a donor the topology bonds a hydrogen to: the one
    ``spec.proton`` names, which must be such a hydrogen, else the bonded hydrogen nearest
    the acceptor in ``structure``. A hydride donor that is a carbon bonded to one hydrogen
    and two carbons and nothing else (an aromatic or vinylic C-H, as the C4 of an oxidized
    pyridinium ring is) holds no hydride to give, whatever its residue is called: the
    reduced form is four-coordinate. With a donor plane, the side of it the acceptor faces
    is read from ``structure``."""
    from myrmidon.analysis.selection import SelectionFinding, atom_words, resolve
    from myrmidon.engines.registry import adapter_with

    def unresolved(reason: str, message: str, suggestion: str, **details) -> Precondition:
        return Precondition(
            id="REACTION_ROLE_UNRESOLVED", message=message, suggestion=suggestion,
            needs=["comparisons"], details={"reason": reason, "kind": spec.kind, **details})

    restate = ("protocol_write with comparisons naming one atom of the built system for "
               "each role, as the manifest names its components, residues and atoms")
    stated = {"donor": spec.donor, "acceptor": spec.acceptor,
              **({"proton": spec.proton} if spec.proton is not None else {}),
              **{f"donor_plane[{i}]": atom for i, atom in enumerate(spec.donor_plane)}}
    at: dict[str, int] = {}
    for role, endpoint in stated.items():
        found = resolve(manifest, endpoint if isinstance(endpoint, int)
                        else endpoint.selection(), selections, ctx.workspace)
        atoms = [] if isinstance(found, SelectionFinding) else found.atoms()
        if len(atoms) != 1:
            words = endpoint if isinstance(endpoint, int) else endpoint.words()
            return unresolved(
                "endpoint_unresolved", f"the {role} {words!r} is "
                + (f"no atom of the system: {found.message}"
                   if isinstance(found, SelectionFinding)
                   else f"{len(atoms)} atoms of the system, not one"), restate, role=role)
        at[role] = atoms[0]
    donor, acceptor = at["donor"], at["acceptor"]
    plane = [at[f"donor_plane[{i}]"] for i in range(len(spec.donor_plane))]
    resolved = ResolvedReactionRoles(kind=spec.kind, donor=donor, acceptor=acceptor,
                                     donor_plane=plane)
    hydrogens: list[int] = []
    if spec.kind != "nucleophilic_attack":
        partner = adapter_with("partner")
        graph = (partner.partner.topology_graph(ctx, topology, structure, manifest.context)
                 if partner is not None else None)
        if graph is None or graph.value is None or graph.unread:
            return unresolved(
                "connectivity_unread", f"the covalent bonds of {topology.name} are not read "
                "in full, so the hydrogens bonded to the donor "
                f"{atom_words(manifest, donor)} are unknown", "system_build the system "
                "again so its topology states every bond, then protocol_write")
        bonded = sorted({b if a == donor else a for a, b in graph.value.edges
                         if donor in (a, b)})
        hydrogens = [n for n in bonded if _is_element(manifest, n, "H")]
        heavy = [n for n in bonded if n not in hydrogens]
        said = (f"the donor {atom_words(manifest, donor)} is bonded to {len(hydrogens)} "
                f"hydrogen(s) and {len(heavy)} other atom(s)")
        if "proton" in at and at["proton"] not in hydrogens:
            return unresolved(
                "proton_not_bonded_to_donor", f"{atom_words(manifest, at['proton'])} is no "
                f"hydrogen the topology bonds to the donor: {said}", restate,
                donor=donor, bonded_hydrogens=hydrogens)
        if not hydrogens:
            return unresolved(
                "missing_transferable_hydrogen", f"{said}: it has no hydrogen to transfer",
                "name the donor atom that carries the hydrogen with protocol_write, or "
                "ligand_parametrize the molecule in the state that carries it and "
                "system_build again", donor=donor)
        if (spec.kind == "hydride_transfer" and _is_element(manifest, donor, "C")
                and len(hydrogens) == 1 and len(heavy) == 2
                and all(_is_element(manifest, n, "C") for n in heavy)):
            return unresolved(
                "oxidized_or_unsaturated_carbon_donor", f"{said}, both carbons: a "
                "three-coordinate unsaturated carbon whose one hydrogen is aromatic or "
                "vinylic is not a reduced hydride donor (the reduced form is "
                "four-coordinate, with two hydrogens), and a residue name does not "
                "establish the redox state", "ligand_parametrize the cofactor in its "
                "reduced state, with both hydrogens on the donor carbon, and system_build "
                "again", donor=donor, bonded_hydrogens=hydrogens, bonded_heavy=heavy)
    if (len(hydrogens) > 1 and "proton" not in at) or plane:
        try:
            geometry = _role_geometry(structure, manifest.n_atoms, acceptor, hydrogens, plane)
        except (OSError, ValueError) as exc:
            return unresolved(
                "coordinates_unread", f"{structure.name} does not give the positions the "
                f"roles are read from: {exc}", "protocol_write with system_files naming "
                "the built system's structure")
        nearest, face = geometry
    else:
        nearest, face = (hydrogens[0] if hydrogens else None), None
    given = at.get("proton", nearest)
    return resolved.model_copy(update={
        "transferable_hydrogen": given,
        "spectator_hydrogens": [h for h in hydrogens if h != given],
        "reacting_face": face})


def _role_geometry(structure: Path, n_atoms: int, acceptor: int, hydrogens: list[int],
                   plane: list[int]) -> tuple[int | None, int | None]:
    """(the hydrogen of ``hydrogens`` nearest ``acceptor``, the side of ``plane`` the
    acceptor is on) in ``structure``, by minimum image; None for no hydrogens, and for no
    plane or an acceptor in it. ValueError where the file does not hold the system's
    atoms."""
    import numpy as np
    from MDAnalysis import Universe
    from MDAnalysis.lib.distances import distance_array

    from myrmidon_study.metrics import plane_displacement

    u = Universe(str(structure))
    if len(u.atoms) != n_atoms:
        raise ValueError(f"it holds {len(u.atoms)} atoms, the system {n_atoms}")
    nearest = None
    if hydrogens:
        apart = distance_array(u.atoms[acceptor - 1].position,
                               u.atoms[np.array(hydrogens) - 1].positions,
                               box=u.dimensions)[0]
        nearest = hydrogens[int(np.argmin(apart))]
    face = None
    if plane:
        side = float(plane_displacement(u, u.atoms[acceptor - 1],
                                        u.atoms[np.array(plane) - 1])[1][0])
        face = 1 if side > 0 else -1 if side < 0 else None
    return nearest, face
