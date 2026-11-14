from pathlib import Path

import pytest

from myrmidon.knowledge.structures import (
    atom_charges_account,
    ccd_table,
    compare_forms,
    reference_charge_is_protons,
)

#: the dictionary's ibuprofen (ccd/README.md)
IBP = (Path(__file__).parents[2] / "fixtures" / "ccd" / "IBP.cif").read_text()


def test_a_dictionary_entry_states_its_atoms_and_its_bond_orders():
    table = ccd_table(IBP)
    assert (len(table["atoms"]), sorted({o for _, _, o in table["bonds"]})) == (33, [1, 2])


def test_a_components_ideal_coordinates_are_written_with_its_bonds(tmp_path):
    from myrmidon.engines.structure import parse_pdb_atoms, write_component

    table = ccd_table(IBP)
    record = write_component(tmp_path, 'IBP', table)
    atoms, _, bonds = parse_pdb_atoms((tmp_path / record['file']).read_text()).value
    assert len(atoms) == 33
    assert [(a.name, a.element, *a.xyz) for a in atoms] == [
        (a[0], a[1], *a[3:]) for a in table['atoms']]
    ids = {a.name: a.serial for a in atoms}
    for first, second, order in table['bonds']:
        row = next(line for line in bonds if int(line[6:11]) == ids[first])
        assert [int(row[i:i + 5]) for i in range(11, len(row), 5)].count(ids[second]) == order


@pytest.mark.parametrize('missing', ['?', '.', 'nan'])
def test_a_partly_missing_ideal_coordinate_table_cannot_write_a_component(tmp_path, missing):
    import gemmi

    from myrmidon.engines.structure import write_component

    block = gemmi.cif.read_string(IBP).sole_block()
    block.find_values('_chem_comp_atom.pdbx_model_Cartn_x_ideal')[0] = missing
    table = ccd_table(block.as_string())
    assert write_component(tmp_path, 'IBP', table) is None
    assert list(tmp_path.iterdir()) == []


def test_an_unstated_atom_charge_stays_unknown():
    table = ccd_table(IBP.replace("IBP  C1    C1    C  0", "IBP  C1    C1    C  ?"))
    assert table["atoms"][0][2] is None


def test_an_unstated_bond_order_stays_unknown():
    table = ccd_table(IBP.replace("IBP  C1   C6    SING", "IBP  C1   C6    ?   "))
    assert table["bonds"][0][2] is None


def test_an_entry_whose_atom_charges_miss_its_reference_charge_says_so():
    assert atom_charges_account({**ccd_table(IBP), "reference_charge": 1}) == "no"


# (the reference form, the filled valences, the deposited heavy atoms, the difference in
# hydrogens and in charge): one proton more at +1; agreeing; two hydrogens more at charge 0
# (more than protons); the filled form not computed; a deposit missing a heavy atom
FORMS = [
    ({"formula": "C2 H8 N", "hydrogens": 8, "reference_charge": 1},
     {"hydrogens": 7, "charge": 0}, 3, (1, 1)),
    ({"formula": "C2 H7 N", "hydrogens": 7, "reference_charge": 0},
     {"hydrogens": 7, "charge": 0}, 3, (0, 0)),
    ({"formula": "C2 H9 N", "hydrogens": 9, "reference_charge": 0},
     {"hydrogens": 7, "charge": 0}, 3, (2, 0)),
    ({"formula": "C2 H8 N", "hydrogens": 8, "reference_charge": 1}, None, 3, (None, None)),
    ({"formula": "C2 H8 N", "hydrogens": 8, "reference_charge": 1},
     {"hydrogens": 5, "charge": 0}, 2, (None, None)),
]


@pytest.mark.parametrize("reference,valence,heavy,difference", FORMS)
def test_two_forms_differ_by_what_their_counts_state(reference, valence, heavy, difference):
    found = compare_forms(reference, valence, heavy)
    assert (found["hydrogens"], found["charge"]) == difference


def _entry(charges: dict, bonds: list, reference: int) -> dict:
    """An entry of the atoms its bonds name, each atom's element the first letter of its
    name, the charges given."""
    names = sorted({n for b in bonds for n in b[:2]})
    return {"atoms": [[n, n[0], charges.get(n, 0), 0.0, 0.0, 0.0] for n in names],
            "bonds": bonds, "reference_charge": reference}


# (an entry, whether its reference charge is all protonation): an ammonium's N+ carrying a
# hydrogen; a quaternary N+ carrying none; atom charges that miss the reference charge
PROTONS = [
    (_entry({"N1": 1}, [["C1", "N1", 1], ["N1", "H1", 1]], 1), True),
    (_entry({"N1": 1}, [["C1", "N1", 1], ["C2", "N1", 1], ["C3", "N1", 1], ["C4", "N1", 1]],
            1), False),
    (_entry({}, [["C1", "N1", 1], ["N1", "H1", 1]], 1), False),
]


@pytest.mark.parametrize("entry,protons", PROTONS)
def test_a_reference_charge_is_protons_only_where_protonation_sets_it(entry, protons):
    assert reference_charge_is_protons(entry) is protons
