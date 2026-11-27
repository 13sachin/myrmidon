"""Resolve public QM-region requests into trusted engine capability inputs."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from pydantic import BaseModel, Field, model_validator

from myrmidon.core.mandate import Decision, Mandate, QMBoundary, Stage, read_mandate
from myrmidon.core.manifest import SelectionDefinition, selection_key
from myrmidon.core.observation import Observation, failed
from myrmidon.core.tool import ToolContext, precheck
from myrmidon.core.workspace import Workspace
from myrmidon.engines.facts import system_facts, system_requirements
from myrmidon.engines.inputs import resolve_in_ws
from myrmidon.engines.qm import (
    PartitionPreparation,
    PartitionRequest,
    QMSelection,
    RegionQuestions,
    ResolvedBoundary,
    SelectionEvidence,
)
from myrmidon.engines.registry import qm_partitioner


class QMRegionParams(BaseModel):
    components: list[str | SelectionDefinition] = Field(default_factory=list, description=(
        "components, groups, named selections or inline definitions: "
        "{of: protein, residues: ['A:42A'], atoms: sidechain}; residue labels use the "
        "deposit's numbering. Each adds exactly its resolved atoms before raw selections"))
    boundaries: list[QMBoundary] = Field(default_factory=list)
    charge: int | None = None
    multiplicity: int | None = Field(default=None, ge=1)
    topology: str = Field(description="GROMACS topology (.top)")
    coords: str = Field(description="coordinate file (.gro)")
    selections: list[str] = Field(default_factory=list, description=(
        "expert MiMiCPy commands: 'add SEL', 'add-bound SEL', 'delete SEL', 'clear'. "
        "SEL uses 'KEYWORD is VALUE' (resname, resid, name, id) joined by and/or. "
        "resid reads the topology's residue column and is refused where the system's "
        "residue numbers are not plain integers (insertion codes): name residues by deposit "
        "label in components"))
    padding_nm: float = Field(gt=0, description=(
        "vacuum between the QM atoms and the QM cell wall, per side (nm); prepqm's default of 0 "
        "crashes CPMD; 0.3-0.5 nm is typical for an isolated-molecule Poisson solver"))
    template: str | None = Field(default=None, description="CPMD template input — prepqm -inp")
    pp_info: str | None = Field(default=None, description=(
        "pseudopotential table (element, file, ..., LMAX) — prepqm -pp, its files in CPMD's "
        "PP_LIBRARY_PATH; without it every species gets LMAX=S"))
    atomtypes_map: dict[str, str] = Field(default_factory=dict, description=(
        "atom type -> element, for a type guessed_elements shows misread — prepqm -nsa"))
    qm_group: str = Field(default="QMatoms", description="index group name for the QM atoms")
    stage: str = Field(default="qmmm", description="the coupled runs' stage (its &MIMIC PATHS)")

    @model_validator(mode="after")
    def _names_atoms(self) -> QMRegionParams:
        if not (self.selections or self.components):
            raise ValueError("name the region's atoms: selections, components or both")
        if self.boundaries and self.selections:
            raise ValueError("explicit boundaries require semantic core components "
                             "without raw commands")
        return self

    def request(self, resolution: QMSelection) -> PartitionRequest:
        """Bind trusted resolution to public input without changing the public request."""
        return PartitionRequest(topology=self.topology, coords=self.coords,
            padding_nm=self.padding_nm, components=self.components,
            selections=[*resolution.commands, *self.selections], resolution=resolution,
            template=self.template, pp_info=self.pp_info, atomtypes_map=self.atomtypes_map,
            boundaries=self.boundaries, charge=self.charge, multiplicity=self.multiplicity,
            qm_group=self.qm_group, stage=self.stage)


def region_selections(ctx: ToolContext, topology: str, coords: str,
                      names: list[str | SelectionDefinition],
                      boundaries: list[QMBoundary] = ()
                      ) -> QMSelection:
    """(the selection commands the named atoms come to, why a name does not resolve, what
    each name resolved to): the atoms the mandate pinned for each name, else the ones the
    manifest of these files resolves it to, held to these files' own layout and taken in by
    their ordinals, in the partitioning engine's words."""
    from myrmidon.analysis.selection import (
        SelectionFinding,
        mandate_manifest,
        mandate_selection,
        resolve,
        same_layout,
        union,
    )
    from myrmidon.engines.facts import system_manifest

    names = [SelectionDefinition.model_validate(n) if isinstance(n, dict) else n for n in names]
    if not names:
        return QMSelection()
    engine = qm_partitioner()
    if engine is None:
        return QMSelection(unresolved=[f"{n}: no engine here selects a QM region" for n in names])
    files = {"topology": resolve_in_ws(ctx, topology), "structure": resolve_in_ws(ctx, coords)}
    here = system_manifest(ctx, files)
    mandate = read_mandate(ctx.workspace)
    manifest = mandate_manifest(ctx, mandate) if mandate is not None else here
    if manifest is None or here is None:
        return QMSelection(unresolved=[f"{n}: no manifest of these files to resolve it in"
                                       for n in names])
    if not same_layout(manifest, here):
        return QMSelection(unresolved=[f"{n}: {topology} does not lay its atoms out as the "
                                       "system's manifest does" for n in names])
    unresolved, found_all, resolved = [], [], {}
    for name in names:
        found = (mandate_selection(ctx, mandate, name, manifest) if mandate is not None
                 else resolve(manifest, name, ws=ctx.workspace))
        if isinstance(found, SelectionFinding):
            unresolved.append(f"{name}: {found.message}")
            continue
        found_all.append(found)
        resolved[selection_key(name)] = SelectionEvidence(
            found.digest, found.manifest, list(found.findings))
    # each atom once: prepqm takes an atom added twice into the region twice
    spans = (union(manifest, found_all, "+".join(selection_key(n) for n in names)).spans
             if found_all else [])
    pairs = []
    for boundary in boundaries:
        endpoints = []
        for endpoint in (boundary.core, boundary.cap):
            name = endpoint.selection()
            found = (mandate_selection(ctx, mandate, name, manifest) if mandate is not None
                     else resolve(manifest, name, ws=ctx.workspace))
            if isinstance(found, SelectionFinding) or sum(b - a + 1 for a, b in found.spans) != 1:
                unresolved.append(f"{endpoint.words()}: boundary endpoint must resolve to one atom")
                continue
            endpoints.append(found.spans[0][0])
            resolved[selection_key(name)] = SelectionEvidence(
                found.digest, found.manifest, list(found.findings))
        if len(endpoints) == 2:
            pairs.append(ResolvedBoundary(*endpoints))
    atoms = tuple(i for a, b in spans for i in range(a, b + 1))
    return QMSelection(engine.atom_selections(spans), unresolved, resolved,
                       atoms, tuple(pairs), manifest)


def partition_region(ctx: ToolContext, params: QMRegionParams) -> Observation:
    engine = qm_partitioner()
    selection = region_selections(ctx, params.topology, params.coords, params.components,
                                  params.boundaries)
    if selection.unresolved:
        return failed("QM_COMPONENT_UNRESOLVED",
                      f"cannot select {'; '.join(selection.unresolved)}",
                      "name those atoms in selections, or give components the system's "
                      "manifest names",
                      summary=f"cannot select {'; '.join(selection.unresolved)}: name those "
                      "atoms as selections")
    if engine is None:
        return failed("QM_PARTITION_UNAVAILABLE", "no engine here partitions a QM region")
    facts = system_facts({"structure": resolve_in_ws(ctx, params.coords)})
    precheck(ctx, [*facts.findings("system"), *system_requirements("qmmm", facts.value)])
    return engine.partition_qm(ctx, params.request(selection))


def preparation_request(ctx: ToolContext, mandate: Mandate, stage: Stage,
                        structure: str | None, topology: str | None) -> PartitionPreparation:
    """Resolve current and prior semantic selections before engine preparation chooses reuse."""
    engine = qm_partitioner()
    if not structure or not topology or stage.qm_region is None or engine is None:
        return PartitionPreparation(mandate, stage, structure, topology, QMSelection())
    selection = region_selections(ctx, topology, structure, stage.qm_region.components,
                                  stage.qm_region.boundaries)
    previous = {}
    for event in ctx.workspace.ledger.events():
        if event.tool == engine.tool and event.ok and event.kind == "call":
            previous[event.event_id] = region_selections(
                ctx, topology, structure, event.params.get("components") or [],
                [QMBoundary.model_validate(b) for b in event.params.get("boundaries", [])])
    return PartitionPreparation(mandate, stage, structure, topology, selection, previous)


def open_chemistry(ws: Workspace, stages: list[Stage], decisions: list[Decision],
                   selected_for: str | None = None) -> RegionQuestions:
    """Ask the partition capability about chemistry the generated stages leave open."""
    engine = qm_partitioner()
    generated = [stage for stage in stages if not (stage.seed and stage.seed.compiled)]
    return (engine.open_chemistry(ws, generated, decisions, selected_for)
            if engine else RegionQuestions())


def atoms_extent_bohr(structure: Path, ordinals: Iterable[int]
                      ) -> tuple[float, float, float] | None:
    """The extent along x, y and z, in bohr, of these 1-based atoms of a coordinate file
    (MDAnalysis reads it); None when it cannot be read or holds none of them."""
    import MDAnalysis as mda
    import numpy as np

    atoms = sorted(set(ordinals))
    try:
        positions = mda.Universe(str(structure)).atoms.positions
    except (OSError, ValueError, IndexError):
        return None
    if not atoms or atoms[-1] > len(positions):
        return None
    span = np.ptp(positions[np.array(atoms) - 1], axis=0) / 0.529177210903  # Å per bohr
    return float(span[0]), float(span[1]), float(span[2])
