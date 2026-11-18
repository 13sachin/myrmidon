"""A simulation system built in one call from a structure and its components: topology,
box, water, ions and index.

The force field, the water model, the box and the ions are the researcher's; the engine's
adapter runs each step on files of its own and returns every completed step's files when a
later one fails, so system_build can continue from those files."""

from __future__ import annotations

from typing import Literal

from pydantic import AliasChoices, BaseModel, Field, field_validator, model_validator

from myrmidon.core.contracts import Contract, Produces
from myrmidon.core.lineage import written_with
from myrmidon.core.observation import Observation, failed
from myrmidon.core.stage_run import StageRun, StageRunError
from myrmidon.core.tool import ToolContext, tool
from myrmidon.engines.inputs import resolve_in_ws
from myrmidon.engines.registry import adapter_with


class ComponentIn(BaseModel):
    structure: str = Field(description="its coordinates (.gro) in the system's frame: "
                           "ligand_parametrize's structure")
    itp: str = Field(validation_alias=AliasChoices("itp", "parameters"),
                     description="its molecule (.itp), also spelled parameters: "
                     "ligand_parametrize's, or one built outside (a metal centre, a cofactor)")
    restraints: str | None = Field(
        default=None, description="its heavy atoms' [ position_restraints ], numbered within "
        "it; null takes those the call that wrote its .itp recorded beside it "
        "(ligand_parametrize's), and leaves it unrestrained when none did")
    restraints_define: str | None = Field(
        default=None, description="the define that switches them on (default "
        "POSRES_<MOLECULE>, as ligand_parametrize reports it)")


#: what a component's files are read as
COMPONENT_KINDS = {"structure": "structure", "itp": "itp", "restraints": "position_restraints"}


class BuildParams(BaseModel):
    rebox_from: str | None = Field(default=None, description="replace solvent around this "
                                   "run structure, keeping its solute geometry and ion counts")
    structure: str | None = Field(
        default=None, description="the polymer's structure (.pdb: structure_select's), or "
        "with topology an already parametrised system (.gro); null builds the components "
        "alone in the force field")
    topology: str | None = Field(
        default=None, description="the structure's topology when it is already parametrised "
        "(a membrane system built outside); null runs pdb2gmx on the structure")
    ligands: list[ComponentIn] = Field(default_factory=list,
                                       description="the components placed beside it, in order")
    forcefield: str | None = Field(default=None, description="force field, e.g. "
                                   "'amber99sb-ildn'; required without topology")
    water: str | None = Field(default=None, description="water model, e.g. 'tip3p'; required "
                              "to solvate, null in vacuum")
    ignore_hydrogens: bool = Field(default=False, description="pdb2gmx -ignh")
    termini: dict[str, dict[Literal['start', 'end'], str]] = Field(
        default_factory=dict, description="per input chain, start and end terminus names "
        "from the force field's terminus database, e.g. {'A': {'start': 'NH3+', 'end': 'COO-'}}; "
        "when set, give every terminus the engine asks for; unavailable choices stop preparation")
    disulfides: Literal['as_found', 'none'] | list[tuple[str, str]] = Field(
        default='as_found', description="as_found keeps the engine's automatic selection; "
        "none rejects disulfide links; otherwise pairs of deposited residue labels, "
        "e.g. [['A:CYS6', 'B:CYS12']]. Pairs the engine does not offer are reported")
    merge_chains: Literal['no', 'all'] | list[tuple[str, str]] = Field(
        default='no', description="merge chemical chains into molecule types while retaining "
        "termini: no, all, or pairs of adjacent input chain ids to merge")
    box_type: str | None = Field(default=None, description="cubic | triclinic | dodecahedron "
                                 "| octahedron; null keeps the structure's box")
    distance_nm: float | None = Field(default=None, description="solute-box distance, nm")
    solvate: bool = Field(default=True, description="fill the box with the water model")
    neutralize: bool = Field(default=True, description="add counter-ions to a net charge")
    concentration_mol_l: float | None = Field(default=None, description="salt, mol/l")
    positive_ion: str | None = Field(default=None, description="cation molecule name "
                                     "(default: sodium as the force field's ions.itp names it)")
    negative_ion: str | None = Field(default=None, description="anion molecule name "
                                     "(default: chloride as the force field's ions.itp names it)")
    output_prefix: str = Field(default="system", description="bare name of the .gro/.top")

    @field_validator("water")
    @classmethod
    def _no_water(cls, water: str | None) -> str | None:
        return None if water is None or water.lower() == "none" else water

    @model_validator(mode="after")
    def _complete(self) -> BuildParams:
        if (self.termini or self.disulfides != 'as_found' or self.merge_chains != 'no') and (
                self.topology is not None or self.rebox_from or self.structure is None):
            raise ValueError("termini, disulfides and merge_chains apply when parametrising "
                             "a structure; leave them unset with an existing topology")
        if self.rebox_from:
            if self.structure and self.structure != self.rebox_from:
                raise ValueError("rebox_from is the structure; give only one source")
            self.structure = self.rebox_from
            if self.ligands or self.forcefield or not self.box_type or not self.solvate:
                raise ValueError("reboxing needs a new box and solvent on the existing topology")
            if self.concentration_mol_l or self.positive_ion or self.negative_ion:
                raise ValueError("reboxing preserves the source ion populations")
        if self.structure is None and not self.ligands:
            raise ValueError("give a structure, ligands, or both")
        if self.topology is None and self.forcefield is None and not self.rebox_from:
            raise ValueError("give forcefield: without a topology the system is parametrised "
                             "in it")
        if self.topology is not None:
            if self.structure is None:
                raise ValueError("a topology describes a structure: give that structure")
            if self.forcefield is not None:
                raise ValueError("the topology names its force field; leave forcefield unset")
        if (self.box_type is None) != (self.distance_nm is None):
            raise ValueError("give box_type and distance_nm together")
        if self.solvate and self.box_type is None and self.topology is None:
            raise ValueError("a box to solvate: give box_type and distance_nm")
        if self.solvate and self.water is None:
            raise ValueError("name the water model to solvate with")
        return self

    def sized(self, ctx: ToolContext) -> BuildParams:
        """Each component without restraints given those the call that wrote its molecule's
        bytes recorded with them, so the ledger records the file the build reads."""
        if self.rebox_from and self.topology is None:
            try:
                top = StageRun.input_for(ctx.workspace, resolve_in_ws(ctx, self.rebox_from),
                                         "topology")
            except StageRunError:
                return self
            return self.model_copy(update={"topology": top.path})
        ligands = []
        for c in self.ligands:
            itp = ctx.workspace.resolve(c.itp)
            found = (written_with(ctx.workspace, itp, "position_restraints")
                     if c.restraints is None and itp.is_file() else None)
            ligands.append(c.model_copy(update={"restraints": found}) if found else c)
        return self.model_copy(update={"ligands": ligands})


@tool(
    "system_build",
    report_params=('structure',
     'topology',
     'ligands',
     'forcefield',
     'water',
     'box_type',
     'distance_nm',
     'solvate',
     'neutralize',
     'concentration_mol_l',
     'positive_ion',
     'negative_ion'),
    description="Build a simulation system in one call: topology (pdb2gmx, or the one given), "
                "components placed, box, water, ions, index. Returns the final files, net charge "
                "and manifest; on a failure, every completed step's files and the failing log.",
    tags={"prep"},
    contract=Contract(consumes={"structure": "structure", "topology": "topology",
                                "rebox_from": "structure",
                                "ligands": COMPONENT_KINDS},
                      reads={"atom_mapping": "data"},
                      produces=(Produces("structure", layout_of=lambda p: (
                          ("mapped", "atom_mapping") if p.get("rebox_from") else "new")),
                                Produces("topology"), Produces("index"),
                                Produces(kind_of=lambda ctx, p: "itp" if p.get("ligands")
                                         else None))),
)
def system_build(ctx: ToolContext, params: BuildParams) -> Observation:
    if params.rebox_from and params.topology is None:
        return failed("REBOX_TOPOLOGY_UNRESOLVED",
                      "no unambiguous unchanged topology is recorded for the source run",
                      "give topology: the parameters the source coordinates were run with")
    engine = adapter_with("build_system")
    if engine is None:
        return failed("BUILD_ENGINE_UNAVAILABLE", "no engine here builds a simulation system")
    return engine.build_system(ctx, params)
