"""Partition a system into its QM region and the rest, in one call, by the engine that runs
the region (``EngineAdapter.partition_qm``); which atoms are quantum is the researcher's."""

from __future__ import annotations

from pydantic import BaseModel, Field, PrivateAttr, model_validator

from myrmidon.core.contracts import Contract, Produces
from myrmidon.core.mandate import read_mandate
from myrmidon.core.manifest import SelectionDefinition, selection_key
from myrmidon.core.observation import Observation, failed
from myrmidon.core.tool import ToolContext, precheck, tool
from myrmidon.engines.facts import system_facts, system_requirements
from myrmidon.engines.inputs import resolve_in_ws
from myrmidon.engines.registry import adapter_with


class QMRegionParams(BaseModel):
    components: list[str | SelectionDefinition] = Field(default_factory=list, description=(
        "components, groups, named selections or inline definitions: "
        "{of: protein, residues: ['A:42A'], atoms: sidechain}; residue labels use the "
        "deposit's numbering. Each adds exactly its resolved atoms before raw selections"))
    topology: str = Field(description="GROMACS topology (.top)")
    coords: str = Field(description="coordinate file (.gro)")
    selections: list[str] = Field(default_factory=list, description=(
        "expert MiMiCPy commands: 'add SEL', 'add-bound SEL', 'delete SEL', 'clear'. "
        "SEL uses 'KEYWORD is VALUE' (resname, resid, name, id) joined by and/or. "
        "resid is the engine's sequential number, not the deposited residue label"))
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
    _unresolved: list[str] = PrivateAttr(default_factory=list)  # names no atoms resolve to
    #: name -> the selection file's SHA-256 and the manifest it was resolved in
    _resolved: dict = PrivateAttr(default_factory=dict)

    @model_validator(mode="after")
    def _names_atoms(self) -> QMRegionParams:
        if not (self.selections or self.components):
            raise ValueError("name the region's atoms: selections, components or both")
        return self

    def sized(self, ctx: ToolContext) -> QMRegionParams:
        """Each component as the commands its atoms come to, so the ledger records what
        made it."""
        if not self.components:
            return self
        commands, unresolved, resolved = region_selections(ctx, self.topology, self.coords,
                                                           self.components)
        out = self.model_copy(update={"selections": [*commands, *self.selections]})
        out._unresolved, out._resolved = unresolved, resolved
        return out


def region_selections(ctx: ToolContext, topology: str, coords: str,
                      names: list[str | SelectionDefinition]
                      ) -> tuple[list[str], list[str], dict]:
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
    engine = adapter_with("select_atoms")
    if engine is None:
        return [], [f"{n}: no engine here selects a QM region" for n in names], {}
    files = {"topology": resolve_in_ws(ctx, topology), "structure": resolve_in_ws(ctx, coords)}
    here = system_manifest(ctx, files)
    mandate = read_mandate(ctx.workspace)
    manifest = mandate_manifest(ctx, mandate) if mandate is not None else here
    if manifest is None or here is None:
        return [], [f"{n}: no manifest of these files to resolve it in" for n in names], {}
    if not same_layout(manifest, here):
        return [], [f"{n}: {topology} does not lay its atoms out as the system's manifest "
                    "does" for n in names], {}
    unresolved, found_all, resolved = [], [], {}
    for name in names:
        found = (mandate_selection(ctx, mandate, name, manifest) if mandate is not None
                 else resolve(manifest, name, ws=ctx.workspace))
        if isinstance(found, SelectionFinding):
            unresolved.append(f"{name}: {found.message}")
            continue
        found_all.append(found)
        resolved[selection_key(name)] = {"sha256": found.digest, "manifest": found.manifest,
            "findings": [f.model_dump(mode="json") for f in found.findings]}
    # each atom once: prepqm takes an atom added twice into the region twice
    spans = (union(manifest, found_all, "+".join(selection_key(n) for n in names)).spans
             if found_all else [])
    return engine.select_atoms(spans), unresolved, resolved


@tool(
    "qm_region",
    report_params=('coords', 'selections', 'padding_nm', 'template'),
    description="Select the QM region; writes the system's CPMD input, the QM index group and "
    "the selection file, and says the charge, multiplicity and electrons the selection leaves "
    "and the elements guessed for atom types the topology gives no atomic number for.",
    tags={"qmmm"}, requires=adapter_with("partition_qm").partition_requires,
    contract=Contract(consumes={"topology": "topology", "coords": "structure",
                                "template": "cpmd_input", "pp_info": "pp_info"},
                      upstream="template",
                      produces=(Produces("cpmd_input"), Produces("index"),
                                Produces("qm_selection"))),
)
def qm_region(ctx: ToolContext, params: QMRegionParams) -> Observation:
    engine = adapter_with("partition_qm")
    if params._unresolved:
        return failed("QM_COMPONENT_UNRESOLVED",
                      f"cannot select {'; '.join(params._unresolved)}",
                      "name those atoms in selections, or give components the system's "
                      "manifest names",
                      summary=f"cannot select {'; '.join(params._unresolved)}: name those "
                      "atoms as selections")
    if engine is None:
        return failed("QM_PARTITION_UNAVAILABLE", "no engine here partitions a QM region")
    facts = system_facts({"structure": resolve_in_ws(ctx, params.coords)})
    precheck(ctx, [*facts.findings("system"), *system_requirements("qmmm", facts.value)])
    return engine.partition_qm(ctx, params)
