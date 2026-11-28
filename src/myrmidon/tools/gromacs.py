"""GROMACS's own tools: assemble a polymer with its components, prepare a system step by step
(pdb2gmx, editconf, solvate, genion), and write index groups and position restraints. The
only tool module that imports the GROMACS engine's package; each step runs in its adapter:
the assembly in ``engines/gromacs/complex.py``, make_ndx in ``index.py``, genrestr in
``restraints.py``, the preparation steps in ``build.py``.

Force field and water model are REQUIRED parameters — myrmidon never picks them for you.
All reported counts/charges are parsed from GROMACS output.
"""

from __future__ import annotations

from pydantic import BaseModel, Field, field_validator, model_validator

from myrmidon.core.contracts import Contract, Produces, new_atoms, preserves
from myrmidon.core.observation import Observation
from myrmidon.core.tool import ToolContext, precheck, tool
from myrmidon.engines.gromacs.build import editconf, genion, pdb2gmx, solvate, solvation_findings
from myrmidon.engines.gromacs.complex import assemble_complex
from myrmidon.engines.gromacs.index import make_ndx
from myrmidon.engines.gromacs.restraints import genrestr
from myrmidon.tools.structure import COMPONENT_KINDS, ComponentIn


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
    return assemble_complex(ctx, params)


class MakeNdxParams(BaseModel):
    structure: str = Field(description="structure the groups are built over (.gro/.pdb/.tpr)")
    commands: list[str] = Field(
        min_length=1,
        description="make_ndx commands, applied in order; the tool ends the input itself. "
        "'r LIG' (residue name), 'a CA' (atom name), groups joined by '&' or '|' — by "
        "number bare ('1 | 13') or by name in double quotes ('\"Protein\" | \"Other\"'; a "
        "bare name is a syntax error), 'r LYS & a NZ', 'name 20 Protein_LIG', 'del 20'. A new "
        "group takes the next number after the existing ones, and the default groups depend on "
        "what the system holds: read them from a first call rather than assuming them",
    )
    index: str | None = Field(default=None, description="existing .ndx to extend (-n)")
    output: str = Field(default="index.ndx", description="bare file name, written in stage")
    stage: str = Field(default="prep")

    @field_validator("commands")
    @classmethod
    def _no_quit(cls, v: list[str]) -> list[str]:
        commands = []
        for given in v:
            text = given.strip()
            # the whole command quoted as a string ('r LIG', "r LIG\nname 1 X"): the quote
            # is the writing's. make_ndx never reads ', and reads "X" as copying group X,
            # whose name is one word: a " around words with a space between is the writing's
            q = text[:1]
            if len(text) > 1 and q in "'\"" and text.endswith(q) and q not in text[1:-1] \
                    and (q == "'" or any(ch.isspace() for ch in text[1:-1])):
                text = text[1:-1]
            commands += [c.strip() for c in text.splitlines() if c.strip()]
        while commands and commands[-1] == "q":  # the end the tool writes itself
            commands.pop()
        if "q" in commands:
            raise ValueError("leave out 'q': the tool ends make_ndx's input itself, and a "
                             "'q' before the last command drops the commands after it")
        return commands


@tool(
    "gmx_make_ndx",
    report_params=('structure', 'commands'),
    description="Build an index (.ndx) of atom groups with gmx make_ndx, for tc-grps, "
    "energygrps, a QM region, restraints or analysis. Reports every group with its atom "
    "count as written. A command make_ndx cannot apply is a refusal, not a smaller index "
    "(NDX_COMMAND_REJECTED).",
    tags={"gromacs", "prep"},
    requires={"gromacs"},
    contract=Contract(consumes={"structure": ("structure", "tpr"), "index": "index"},
                      produces=(Produces("index"),)),
)
def gmx_make_ndx(ctx: ToolContext, params: MakeNdxParams) -> Observation:
    return make_ndx(ctx, params.structure, params.commands, params.index, params.output,
                    params.stage)


class GenrestrParams(BaseModel):
    structure: str = Field(
        description="coordinates the atoms are numbered from (.gro/.pdb). For a molecule "
        "that is not the first in the system — a ligand in a complex — this is the "
        "molecule's own structure, so that its numbering starts at 1"
    )
    group: str = Field(description="group to restrain: its name or its number")
    force_constants: list[float] = Field(
        min_length=3, max_length=3,
        description="x, y, z force constants (kJ mol^-1 nm^-2); the researcher's choice. "
        "genrestr's own default is 1000 1000 1000",
    )
    topology: str = Field(
        description="the system's topology (.top): its [ molecules ] say which molecule "
        "the atoms belong to, so the numbering can be checked against it"
    )
    index: str | None = Field(default=None, description=".ndx holding the group (-n)")
    output: str = Field(default="posre_group.itp", description="bare file name")
    stage: str = Field(default="prep")


@tool(
    "gmx_genrestr",
    report_params=('structure', 'group', 'force_constants'),
    description="Write position restraints for a group with gmx genrestr. Restraints are numbered "
                "within one molecule, so a group not numbered from its molecule's first atom is "
                "refused. Reports the moleculetype the .itp must be included in.",
    tags={"gromacs", "prep"},
    requires={"gromacs"},
    contract=Contract(consumes={"structure": "structure", "topology": "topology",
                                "index": "index"},
                      produces=(Produces("position_restraints"),)),
)
def gmx_genrestr(ctx: ToolContext, params: GenrestrParams) -> Observation:
    return genrestr(ctx, params)


class Pdb2gmxParams(BaseModel):
    structure: str = Field(description="input structure (.pdb/.gro), workspace-relative")
    forcefield: str = Field(
        description="force field name, e.g. 'amber99sb-ildn' (required — never defaulted)"
    )
    water: str = Field(description="water model, e.g. 'tip3p' (required — never defaulted)")
    ignore_hydrogens: bool = Field(default=False, description="pass -ignh")
    output_prefix: str = Field(default="processed")


@tool(
    "gmx_pdb2gmx",
    report_params=('forcefield', 'water', 'ignore_hydrogens'),
    description="Generate a GROMACS topology from a structure. Force field and water "
    "model are required — myrmidon never chooses them silently. Reports atom count and "
    "net charge parsed from GROMACS output.",
    tags={"gromacs", "prep"},
    requires={"gromacs"},
    contract=Contract(consumes={"structure": "structure"},
                      produces=(Produces("structure", layout_of=new_atoms),
                                Produces("topology"))),
)
def gmx_pdb2gmx(ctx: ToolContext, params: Pdb2gmxParams) -> Observation:
    return pdb2gmx(ctx, params.structure, params.forcefield, params.water,
                   params.ignore_hydrogens, params.output_prefix)


class EditconfParams(BaseModel):
    structure: str
    box_type: str = Field(description="cubic | triclinic | dodecahedron | octahedron")
    distance_nm: float = Field(
        description="minimum solute-box distance in nm (required — never defaulted)"
    )
    output: str = Field(default="boxed.gro")


@tool(
    "gmx_editconf",
    report_params=('box_type', 'distance_nm'),
    description="Define the simulation box around a structure. The solute-box distance "
    "is required. Warns when the clearance is below 1.0 nm (periodic-image contact risk).",
    tags={"gromacs", "prep"},
    requires={"gromacs"},
    contract=Contract(consumes={"structure": "structure"},
                      produces=(Produces("structure", layout_of=preserves("structure")),)),
)
def gmx_editconf(ctx: ToolContext, params: EditconfParams) -> Observation:
    return editconf(ctx, params.structure, params.box_type, params.distance_nm,
                    params.output)


class SolvateParams(BaseModel):
    structure: str
    topology: str
    solvent_coords: str = Field(default="spc216.gro", description="solvent template")
    output: str = Field(default="solvated.gro")


@tool(
    "gmx_solvate",
    report_params=('solvent',),
    description="Solvate the boxed structure. The topology is copied into the stage and "
    "the copy is updated, so the topology you passed is left as the study's starting "
    "point — use the topology artifact this returns for every later step. Reports the "
    "solvent molecule count parsed from GROMACS output.",
    tags={"gromacs", "prep"},
    requires={"gromacs"},
    contract=Contract(consumes={"structure": "structure", "topology": "topology"},
                      produces=(Produces("structure"),
                                Produces("topology"))),
)
def gmx_solvate(ctx: ToolContext, params: SolvateParams) -> Observation:
    precheck(ctx, solvation_findings(ctx, params.structure)[0])
    return solvate(ctx, params.structure, params.topology, params.solvent_coords,
                   params.output)


class GenionParams(BaseModel):
    structure: str | None = Field(
        default=None, description="the solvated structure (gmx_solvate's): genion's run "
        "input is built from it with the gromacs.genion template. Give this or tpr")
    tpr: str | None = Field(default=None, description="a run input already made for genion; "
                            "leave unset to give structure instead")
    topology: str = Field(description="the solvated topology gmx_solvate returned")
    output: str = Field(default="ionized.gro")
    neutralize: bool = Field(default=True)
    concentration_mol_l: float | None = Field(
        default=None, description="add ions to this concentration (mol/l)"
    )
    positive_ion: str = Field(default="NA")
    negative_ion: str = Field(default="CL")
    replace_group: str = Field(default="SOL", description="the group of solvent molecules "
                               "replaced, named as the molecule [ molecules ] lists them")
    index: str | None = Field(default=None, description="an index holding replace_group, "
                              "when it is not a default group (the bulk water apart from "
                              "crystal waters kept before a ligand)")

    @model_validator(mode="after")
    def _one_input(self) -> GenionParams:
        if (self.structure is None) == (self.tpr is None):
            raise ValueError("give structure (the solvated .gro; genion's run input is built "
                             "from it) or tpr (one already made), not both and not neither")
        return self


@tool(
    "gmx_genion",
    report_params=('neutralize', 'concentration_mol_l', 'positive_ion', 'negative_ion'),
    description="Replace solvent molecules with ions to neutralize and/or reach a target "
    "concentration. The topology is copied into the stage and the copy is updated — use "
    "the topology artifact this returns for every later step. Reports ion counts parsed "
    "from GROMACS output.",
    tags={"gromacs", "prep"},
    requires={"gromacs"},
    contract=Contract(consumes={"tpr": "tpr", "structure": "structure",
                                "topology": "topology", "index": "index"},
                      produces=(Produces("structure"),
                                Produces("topology"))),
)
def gmx_genion(ctx: ToolContext, params: GenionParams) -> Observation:
    return genion(ctx, params)
