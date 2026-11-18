"""Assembling a polymer with its components: one coordinate file and one topology, each
component's atom types, molecule and restraints placed where grompp reads them
(``engines/gromacs/complex.py``), with the counts and the net charge read back."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field, model_validator

from myrmidon.core.artifacts import ArtifactRef
from myrmidon.core.contracts import Contract, Produces, new_atoms
from myrmidon.core.observation import Observation, refused
from myrmidon.core.tool import ToolContext, tool
from myrmidon.engines.gromacs.common import read_gro_info, stage_topology
from myrmidon.engines.gromacs.complex import Component, Refusal, assemble
from myrmidon.engines.gromacs.system import coupling_groups, forcefield, restraint_defines
from myrmidon.engines.inputs import resolve_in_ws, stage_output
from myrmidon.engines.structure.prepare import SystemProfile
from myrmidon.engines.structure.tools_system import COMPONENT_KINDS, ComponentIn


class ComplexParams(BaseModel):
    structure: str = Field(description="the polymer's coordinates (.gro), gmx_pdb2gmx's")
    topology: str = Field(description="the polymer's topology (.top), gmx_pdb2gmx's")
    ligands: list[ComponentIn] = Field(
        default_factory=list, description="the components, in order; or one through the "
        "ligand_* parameters")
    ligand_structure: str | None = Field(default=None, description="one ligand's coordinates "
                                         "(.gro), ligand_parametrize's, in the polymer's frame")
    ligand_itp: str | None = Field(default=None, description="its .itp, ligand_parametrize's")
    ligand_restraints: str | None = Field(
        default=None, description="its [ position_restraints ] (.itp), numbered within it: "
        "ligand_parametrize's position_restraints. null leaves it unrestrained")
    restraints_define: str = Field(
        default="POSRES_LIG", description="the define that switches its restraints on; the "
        "run's mdp names it in define (-DPOSRES_LIG)")
    output_prefix: str = Field(default="complex", description="bare name of the .gro/.top")

    @model_validator(mode="after")
    def _one_form(self) -> ComplexParams:
        single = self.ligand_structure is not None or self.ligand_itp is not None
        if single == bool(self.ligands) or (single and None in (self.ligand_structure,
                                                                self.ligand_itp)):
            raise ValueError("give ligands, or one ligand as ligand_structure and ligand_itp")
        return self


@tool(
    "complex_assemble",
    report_params=('structure', 'ligands', 'ligand_itp', 'ligand_restraints', 'restraints_define'),
    description="Assemble a polymer with its components from gmx_pdb2gmx's and "
                "ligand_parametrize's outputs: atom types, molecules, restraints, [ molecules ] "
                "rows, coordinates appended. Reports atom counts and the net charge read back; "
                "box, solvent and ions follow.",
    tags={"gromacs", "prep", "ligand"},
    contract=Contract(consumes={"structure": "structure", "topology": "topology",
                                "ligands": COMPONENT_KINDS,
                                "ligand_structure": "structure", "ligand_itp": "itp",
                                "ligand_restraints": "position_restraints"},
                      produces=(Produces("structure", layout_of=new_atoms),
                                Produces("topology"), Produces("itp"))),
)
def complex_assemble(ctx: ToolContext, params: ComplexParams) -> Observation:
    protein_gro = resolve_in_ws(ctx, params.structure)
    protein_top = resolve_in_ws(ctx, params.topology)
    given = params.ligands or [ComponentIn(
        structure=params.ligand_structure, itp=params.ligand_itp,
        restraints=params.ligand_restraints, restraints_define=params.restraints_define)]
    components = [Component(
        structure=resolve_in_ws(ctx, c.structure), itp=resolve_in_ws(ctx, c.itp),
        restraints=resolve_in_ws(ctx, c.restraints) if c.restraints else None,
        define=c.restraints_define,
        label=f"ligands[{i}]" if params.ligands else "ligand_itp")
        for i, c in enumerate(given)]
    gmx_info = ctx.engines.get("gromacs")
    search = (Path(gmx_info.data_dir),) if gmx_info is not None and gmx_info.data_dir else ()
    stage = ctx.workspace.stage("complex")
    staged = stage_topology(stage, protein_top)
    prefix = stage_output(stage, f"{params.output_prefix}.top").stem
    made = assemble(protein_gro, staged, components, stage, prefix, search)
    if staged.name != f"{prefix}.top":
        staged.unlink()
    if isinstance(made, Refusal):
        return refused(made.findings, summary=made.summary)

    n_atoms, box_nm = read_gro_info(made.gro)
    charge = (f"{made.net_charge:g}" if made.net_charge is not None
              else f"not read (unresolved includes: {', '.join(made.unresolved)})")
    ff = forcefield(made.top)
    profile = SystemProfile(
        protein_atoms=made.host_atoms,
        ligand=made.placed[0].molecule if len(made.placed) == 1 else None,
        ligand_atoms=sum(c.atoms for c in made.placed),
        forcefield=ff.value if ff else None,
        restraint_defines=[d for d in restraint_defines(made.top, list(search)).value.split()
                           if d],
        tc_grps=coupling_groups(made.top, list(search)).value,
    )
    one = made.placed[0] if len(made.placed) == 1 else None
    root = ctx.workspace.root
    return Observation(
        ok=True,
        summary=f"Complex assembled: {made.host_atoms} polymer atoms + "
        + " + ".join(f"{c.atoms} {c.molecule} atoms" for c in made.placed)
        + f" = {n_atoms}; net charge {charge}"
        + "".join(f"; {c.restrained} {c.molecule} atoms restrained under -D{c.define}"
                  if c.define else f"; {c.molecule} unrestrained" for c in made.placed),
        artifacts=[ArtifactRef.from_path(made.gro, "structure", root=root),
                   ArtifactRef.from_path(made.top, "topology", root=root),
                   *(ArtifactRef.from_path(path, "itp", root=root) for path in made.includes)],
        n_atoms=n_atoms,
        box_nm=box_nm,
        net_charge=made.net_charge,
        protein_atoms=made.host_atoms,
        components=[vars(c) for c in made.placed],
        convention_unchecked=[c.molecule for c in made.placed if not c.convention_checked],
        molecule=one.molecule if one else None,
        ligand_atoms=one.atoms if one else None,
        restrained_atoms=one.restrained if one else None,
        restraints_define=one.define if one else None,
        system_profile=profile.model_dump(exclude_defaults=True),
    )
