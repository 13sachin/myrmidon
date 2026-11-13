from pathlib import Path

from myrmidon.knowledge.structures import atom_charges_account, ccd_table

#: the dictionary's ibuprofen (ccd/README.md)
IBP = (Path(__file__).parents[2] / "fixtures" / "ccd" / "IBP.cif").read_text()


def test_a_dictionary_entry_states_its_atoms_and_its_bond_orders():
    table = ccd_table(IBP)
    assert (len(table["atoms"]), sorted({o for _, _, o in table["bonds"]})) == (33, [1, 2])


def test_an_unstated_atom_charge_stays_unknown():
    table = ccd_table(IBP.replace("IBP  C1    C1    C  0", "IBP  C1    C1    C  ?"))
    assert table["atoms"][0][2] is None


def test_an_unstated_bond_order_stays_unknown():
    table = ccd_table(IBP.replace("IBP  C1   C6    SING", "IBP  C1   C6    ?   "))
    assert table["bonds"][0][2] is None


def test_an_entry_whose_atom_charges_miss_its_reference_charge_says_so():
    assert atom_charges_account({**ccd_table(IBP), "reference_charge": 1}) == "no"
