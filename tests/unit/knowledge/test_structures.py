

def test_a_dictionary_entry_states_its_atoms_and_its_bond_orders():
    from pathlib import Path

    from myrmidon.knowledge.structures import ccd_table

    table = ccd_table((Path(__file__).parents[2] / "fixtures" / "ccd" / "IBP.cif").read_text())
    assert (len(table["atoms"]), sorted({o for _, _, o in table["bonds"]})) == (33, [1, 2])
