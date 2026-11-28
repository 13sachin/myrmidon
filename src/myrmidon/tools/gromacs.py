"""GROMACS's own tools: assemble a polymer with its components, prepare a system step by step
(pdb2gmx, editconf, solvate, genion), and write index groups and position restraints. The
only tool module that imports the GROMACS engine's package; each step runs in its adapter:
the assembly in ``engines/gromacs/complex.py``, make_ndx in ``index.py``, genrestr in
``restraints.py``, the preparation steps in ``build.py``.

Force field and water model are REQUIRED parameters — myrmidon never picks them for you.
All reported counts/charges are parsed from GROMACS output.
"""

from __future__ import annotations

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
    pass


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
    pass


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
    pass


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
    pass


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
