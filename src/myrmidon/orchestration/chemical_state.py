"""The chemical state a study has built, read from its ledger: the residue states its
structure was selected with, each ligand's parametrised state, the polymer's build (chains,
kept heteroatoms, force field, water, termini, disulfides, box and ions) and each stage's
QM/MM partition (charge, multiplicity, covalent cuts and the MM charge left beside them);
where a study built more than one system, as the arms of a comparison are, each of them.

Every fact is what a successful call stated or recorded, in ledger order, the latest call
standing for the state it sets: a reader checks protonation, ligand charges and covalent
cuts without reopening a file."""

from __future__ import annotations

import json
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from myrmidon.core.artifacts import sha256_cached
from myrmidon.core.contracts import canonical
from myrmidon.core.evidence import PreparedForm, StructurePreparation
from myrmidon.core.manifest import manifest_location, read_manifest
from myrmidon.core.simulation import QMBoundary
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
