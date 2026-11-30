"""GROMACS's own tools: assemble a polymer with its components, prepare a system step by step
(pdb2gmx, editconf, solvate, genion), and write index groups and position restraints. The
only tool module that imports the GROMACS engine's package; each step runs in its adapter:
the assembly in ``engines/gromacs/complex.py``, make_ndx in ``index.py``, genrestr in
``restraints.py``, the preparation steps in ``build.py``.

Force field and water model are REQUIRED parameters — myrmidon never picks them for you.
All reported counts/charges are parsed from GROMACS output.
"""

from __future__ import annotations

from pydantic import Field, field_validator

from myrmidon.core.observation import Observation
from myrmidon.core.tool import ToolContext, tool
from myrmidon.engines.gromacs.build import (
    EditconfRequest,
    GenionRequest,
    Pdb2gmxRequest,
    SolvateRequest,
    editconf,
    genion,
    pdb2gmx,
    solvate,
)
from myrmidon.engines.gromacs.complex import ComplexRequest, assemble_complex
from myrmidon.engines.gromacs.index import MakeNdxRequest, make_ndx
from myrmidon.engines.gromacs.restraints import GenrestrRequest, genrestr


class ComplexParams(ComplexRequest):
    structure: str = Field(description="the polymer's coordinates (.gro), gmx_pdb2gmx's")
    topology: str = Field(description="the polymer's topology (.top), gmx_pdb2gmx's")
    ligand_structure: str | None = Field(
        default=None, description="one ligand's coordinates in the polymer's frame: "
        "ligand_parametrize's .gro, or another pose of that molecule (.pdb in Å or .gro in "
        "nm, atoms in any order) with ligand_parametrize's .itp, laid on its atoms so both "
        "poses share one set of charges")
    ligand_itp: str | None = Field(default=None, description="its .itp, ligand_parametrize's")
    ligand_restraints: str | None = Field(
        default=None, description="its [ position_restraints ] (.itp), numbered within it: "
        "ligand_parametrize's position_restraints. null leaves it unrestrained")


@tool(
    assemble_complex,
    report_params=('structure', 'ligands', 'ligand_itp', 'ligand_restraints', 'restraints_define'),
    description="Assemble a polymer with its components from gmx_pdb2gmx's and "
                "ligand_parametrize's outputs: atom types, molecules, restraints, [ molecules ] "
                "rows, coordinates appended. Reports atom counts and the net charge read back; "
                "box, solvent and ions follow.",
    tags={"gromacs", "prep", "ligand"},
)
def complex_assemble(ctx: ToolContext, params: ComplexParams) -> Observation:
    return assemble_complex(ctx, params)


class MakeNdxParams(MakeNdxRequest):
    commands: list[str] = Field(
        min_length=1,
        description="make_ndx commands, applied in order; the tool ends the input itself. "
        "'r LIG' (residue name), 'a CA' (atom name), groups joined by '&' or '|' — by "
        "number bare ('1 | 13') or by name in double quotes ('\"Protein\" | \"Other\"'; a "
        "bare name is a syntax error), 'r LYS & a NZ', 'name 20 Protein_LIG', 'del 20'. A new "
        "group takes the next number after the existing ones, and the default groups depend on "
        "what the system holds: read them from a first call rather than assuming them",
    )

    @field_validator("commands", mode="before")
    @classmethod
    def _as_written(cls, v):
        """Commands as a model writes them: one string of several lines, each quoted whole, a
        closing 'q'; the step's own check of what is left follows."""
        if not isinstance(v, list):
            return v
        commands = []
        for given in v:
            if not isinstance(given, str):
                return v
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
        return commands


@tool(
    make_ndx,
    report_params=('structure', 'commands'),
    description="Build an index (.ndx) of atom groups with gmx make_ndx, for tc-grps, "
    "energygrps, a QM region, restraints or analysis. Reports every group with its atom "
    "count as written. A command make_ndx cannot apply is a refusal, not a smaller index "
    "(NDX_COMMAND_REJECTED).",
    tags={"gromacs", "prep"},
)
def gmx_make_ndx(ctx: ToolContext, params: MakeNdxParams) -> Observation:
    return make_ndx(ctx, params)


class GenrestrParams(GenrestrRequest):
    pass


@tool(
    genrestr,
    report_params=('structure', 'group', 'force_constants'),
    description="Write position restraints for a group with gmx genrestr. Restraints are numbered "
                "within one molecule, so a group not numbered from its molecule's first atom is "
                "refused. Reports the moleculetype the .itp must be included in.",
    tags={"gromacs", "prep"},
)
def gmx_genrestr(ctx: ToolContext, params: GenrestrParams) -> Observation:
    return genrestr(ctx, params)


class Pdb2gmxParams(Pdb2gmxRequest):
    ignore_hydrogens: bool = Field(default=False, description="pass -ignh: the structure's "
                                   "hydrogens are dropped and rebuilt by the force field")


@tool(
    pdb2gmx,
    report_params=('forcefield', 'water', 'ignore_hydrogens'),
    description="Generate a GROMACS topology from a structure. Force field and water "
    "model are required — myrmidon never chooses them silently. Reports atom count and "
    "net charge parsed from GROMACS output.",
    tags={"gromacs", "prep"},
)
def gmx_pdb2gmx(ctx: ToolContext, params: Pdb2gmxParams) -> Observation:
    return pdb2gmx(ctx, params)


class EditconfParams(EditconfRequest):
    pass


@tool(
    editconf,
    report_params=('box_type', 'distance_nm'),
    description="Define the simulation box around a structure. The solute-box distance "
    "is required. Warns when the clearance is below 1.0 nm (periodic-image contact risk).",
    tags={"gromacs", "prep"},
)
def gmx_editconf(ctx: ToolContext, params: EditconfParams) -> Observation:
    return editconf(ctx, params)


class SolvateParams(SolvateRequest):
    pass


@tool(
    solvate,
    report_params=('solvent',),
    description="Solvate the boxed structure. The topology is copied into the stage and "
    "the copy is updated, so the topology you passed is left as the study's starting "
    "point — use the topology artifact this returns for every later step. Reports the "
    "solvent molecule count parsed from GROMACS output.",
    tags={"gromacs", "prep"},
)
def gmx_solvate(ctx: ToolContext, params: SolvateParams) -> Observation:
    return solvate(ctx, params)


class GenionParams(GenionRequest):
    structure: str | None = Field(
        default=None, description="the solvated structure (gmx_solvate's): genion's run "
        "input is built from it with the gromacs.genion template. Give this or tpr")
    tpr: str | None = Field(default=None, description="a run input already made for genion; "
                            "leave unset to give structure instead")
    topology: str = Field(description="the solvated topology gmx_solvate returned")


@tool(
    genion,
    report_params=('neutralize', 'concentration_mol_l', 'positive_ion', 'negative_ion'),
    description="Replace solvent molecules with ions to neutralize and/or reach a target "
    "concentration. The topology is copied into the stage and the copy is updated — use "
    "the topology artifact this returns for every later step. Reports ion counts parsed "
    "from GROMACS output.",
    tags={"gromacs", "prep"},
)
def gmx_genion(ctx: ToolContext, params: GenionParams) -> Observation:
    return genion(ctx, params)
