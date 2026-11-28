"""The structure tools: fetch a deposited structure, select what it contributes to a system,
parametrise a ligand, and build the simulation system.

Structure tools: fetch a deposited structure, and select what it contributes to a system.

A deposited structure carries more than the system a study simulates: crystal waters,
buffer and cryo-protectant molecules, alternate locations, other copies of the chain.
GROMACS reads what it is given: pdb2gmx keeps the first alternate location of every atom
without saying so, and solvate refuses a box that already holds waters. The selection is
made here, once, on the deposit read whole (an mmCIF entry of any size, with chain ids of
any length), every count it drops reported, and the residues it changes listed.

A small molecule parametrised as the engine that builds the system reads it: atom types,
charges, coordinates, a topology and its heavy atoms' position restraints.

The state (protonation, tautomer, net charge) is given, as a bonded file or a SMILES laid on
the deposited atoms, and the force-field family chosen; the engine's adapter runs the
parametrisation and checks what it wrote.

A simulation system built in one call from a structure and its components: topology,
box, water, ions and index.

The force field, the water model, the box and the ions are the researcher's; the engine's
adapter runs each step on files of its own and returns every completed step's files when a
later one fails, so system_build can continue from those files.
"""

from __future__ import annotations

from myrmidon.core.observation import Observation
from myrmidon.core.tool import ToolContext, tool
from myrmidon.engines.structure.prepare import (
    FetchPdbRequest,
    StructureSelectRequest,
    fetch_pdb,
    select_structure,
)
from myrmidon.execution.jobs import BuildRequest, LigandRequest, build_system, parametrize_ligand


class FetchPdbParams(FetchPdbRequest):
    pass


@tool(
    fetch_pdb,
    report_params=('pdb_id',),
    description="Fetch a PDB entry as mmCIF with its chains and experimental conditions, "
    "or a component's ideal coordinates with bonds and ligand sidecar. The dictionary's "
    "reference form is not its protonation at the study's pH.",
    tags={"knowledge", "structures"},
)
def pdb_fetch(ctx: ToolContext, params: FetchPdbParams) -> Observation:
    return fetch_pdb(ctx, params)


class StructureSelectParams(StructureSelectRequest):
    pass


@tool(
    select_structure,
    report_params=('structure', 'chains', 'ligand', 'ligands', 'keep', 'mutations', 'altloc'),
    description="Split a deposited structure (.cif or .pdb) into the macromolecule (chains kept, "
                "residues mutated or protonated as named), one file per ligand copy, and what "
                "is discarded (waters, buffer, other chains, alternate locations), with counts "
                "and dictionary facts.",
    tags={"prep", "structures"},
)
def structure_select(ctx: ToolContext, params: StructureSelectParams) -> Observation:
    return select_structure(ctx, params)


class LigandParams(LigandRequest):
    pass


@tool(
    parametrize_ligand,
    report_params=('structure', 'smiles', 'ph', 'net_charge', 'atom_types', 'charge_method',
                   'restraint_fc'),
    description="Parametrise a small organic molecule (acpype: GAFF2/GAFF types, AM1-BCC/"
                "Gasteiger charges) in the state given: coordinates, .itp, topology and "
                "heavy-atom restraints, the topology held to the molecule and its net charge.",
    tags={"prep", "ligand"},
)
def ligand_parametrize(ctx: ToolContext, params: LigandParams) -> Observation:
    return parametrize_ligand(ctx, params)


class BuildParams(BuildRequest):
    pass


@tool(
    build_system,
    report_params=('structure', 'topology', 'ligands', 'forcefield', 'water', 'box_type',
                   'distance_nm', 'solvate', 'neutralize', 'concentration_mol_l',
                   'positive_ion', 'negative_ion'),
    description="Build a simulation system in one call: topology (pdb2gmx, or the one given), "
                "components placed, box, water, ions, index. Returns the final files, net charge "
                "and manifest; on a failure, every completed step's files and the failing log.",
    tags={"prep"},
)
def system_build(ctx: ToolContext, params: BuildParams) -> Observation:
    return build_system(ctx, params)
