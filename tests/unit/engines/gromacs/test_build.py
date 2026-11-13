from pathlib import Path

import pytest

from myrmidon.core.artifacts import ArtifactRef
from myrmidon.core.provenance import ProvenanceEvent
from myrmidon.engines.gromacs.build import (
    bulk_water,
    ion_charges,
    layout_groups,
    recorded_restraints,
    salt_of,
    structure_findings,
    with_water_model,
)
from myrmidon.engines.gromacs.prep import SOLVATED_DENSITY, water_density
from myrmidon.tools.system import BuildParams

ACETONE = Path(__file__).parents[3] / "fixtures" / "acetone"


def _moltype(name, n, charge=0.0):
    rows = "".join(f"{i} X 1 {name} A{i} {i} {charge if i == 1 else 0.0} 1.0\n"
                   for i in range(1, n + 1))
    return f"[ moleculetype ]\n{name} 3\n[ atoms ]\n{rows}\n"


#: a protein with three crystal waters kept before its ligand, then the bulk water and ions
HOLO = (_moltype("Protein_chain_A", 10) + _moltype("SOL", 3) + _moltype("LIG", 4)
        + _moltype("NA", 1, 1.0) + "[ system ]\nx\n[ molecules ]\n"
        "Protein_chain_A 1\nSOL 3\nLIG 1\nSOL 20\nNA 2\n")
HOLO_ATOMS = 10 + 9 + 4 + 60 + 2


@pytest.fixture
def holo(tmp_path):
    (tmp_path / "topol.top").write_text(HOLO)
    return tmp_path / "topol.top"


def test_the_bulk_water_is_the_last_water_row_apart_from_crystal_waters(holo):
    assert bulk_water(holo, HOLO_ATOMS, ()) == ("SOL", list(range(24, 84)))


def test_the_solute_and_its_water_and_ions_are_the_atoms_the_topology_lays_out_for_each(holo):
    """Crystal waters are water to the index; genion's bulk group keeps them apart."""
    solute, solvent = layout_groups(holo, HOLO_ATOMS, ())
    assert (solute, solvent) == ([*range(1, 11), *range(20, 24)],
                                 [*range(11, 20), *range(24, 84), 84, 85])


def test_a_layout_the_structure_does_not_match_is_not_followed(holo):
    assert (bulk_water(holo, HOLO_ATOMS + 1, ()), layout_groups(holo, HOLO_ATOMS + 1, ())) == (
        None, None)


def test_a_topology_that_defines_no_water_includes_the_models_before_its_system():
    text = with_water_model("[ moleculetype ]\nACT 3\n[ system ]\nx\n", "amber03", "spc")
    assert text.index('#include "amber03.ff/spc.itp"') < text.index("[ system ]")


# (the molecules a force field's ions.itp defines, with their charge; the salt a build adds)
SALTS = [
    ({"NA": 1, "CL": -1, "MG": 2}, ("NA", "CL")),
    ({"SOD": 1, "CLA": -1}, ("SOD", "CLA")),  # CHARMM's names
    ({"MG": 2, "ZN": 2}, (None, None)),
]


@pytest.mark.parametrize("ions,salt", SALTS)
def test_the_salt_added_is_named_as_the_force_fields_ions_name_it(ions, salt):
    assert salt_of(ions) == salt


def test_an_ions_charge_is_its_atoms_rounded(tmp_path):
    (tmp_path / "ions.itp").write_text(_moltype("NA", 1, 1.0) + _moltype("CL", 1, -0.9999))
    assert ion_charges(tmp_path / "ions.itp") == {"NA": 1, "CL": -1}


@pytest.mark.parametrize("gro,solvated", [("acetone_equilibrated.gro", True),
                                          ("acetone_alone.gro", False)])
def test_a_box_is_solvated_when_its_water_is_as_dense_as_a_liquids(gro, solvated):
    density = water_density(ACETONE / gro)[2]
    assert (density > SOLVATED_DENSITY) is solvated


def test_a_component_without_restraints_takes_those_its_parametrization_recorded(ws_ctx):
    """A component's restraints left unnamed are the ones the call that wrote its molecule
    recorded beside it."""
    ws = ws_ctx.workspace
    run = ws.stage("ligand")
    itp, posre = run / "LIG_GMX.itp", run / "posre_LIG.itp"
    itp.write_text(_moltype("LIG", 4))
    posre.write_text("[ position_restraints ]\n1 1 1000 1000 1000\n")
    ws.ledger.append(ProvenanceEvent(tool="ligand_parametrize", outputs=[
        ArtifactRef.from_path(itp, "itp", root=ws.root),
        ArtifactRef.from_path(posre, "position_restraints", root=ws.root)]))
    assert recorded_restraints(ws, itp) == posre


def test_a_prepared_structure_that_is_not_gro_is_refused_by_the_engine():
    """A parametrised system's structure given beside its topology is read as a .gro."""
    p = BuildParams(structure="system.pdb", topology="system.top", solvate=False)
    assert [f.id for f in structure_findings(p)] == ["BUILD_STRUCTURE_NOT_GRO"]
