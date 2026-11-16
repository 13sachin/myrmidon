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


#: a basic group's dictionary entry stored neutral: its reference form, the form with every
#: valence filled, and Open Babel's pH model protonating it at the reference pH
NEUTRAL_BASE = {"formula": "C2 H6 N2", "hydrogens": 6, "reference_charge": 0}
FILLED = {"hydrogens": 6, "charge": 0, "by": "Open Babel -h"}
PROTONATED = {"ph": 7.4, "hydrogens": 7, "charge": 1, "by": "Open Babel -p 7.4"}


def test_compare_forms_names_a_ph_form_that_differs_from_neutral_valences():
    found = compare_forms(NEUTRAL_BASE, FILLED, 4, PROTONATED)
    assert found["forms"] == [
        {"hydrogens": 6, "charge": 0, "modes": ["from_dictionary", "add_by_valence"]},
        {"hydrogens": 7, "charge": 1, "modes": ["add_at_ph"]}]


def test_compare_forms_states_when_valence_and_ph_agree_against_the_dictionary():
    charged = {"formula": "C2 H7 N2", "hydrogens": 7, "reference_charge": 1}
    found = compare_forms(charged, FILLED, 4, {**FILLED, "ph": 7.4})
    assert found["forms"] == [
        {"hydrogens": 7, "charge": 1, "modes": ["from_dictionary"]},
        {"hydrogens": 6, "charge": 0, "modes": ["add_by_valence", "add_at_ph"]}]


def test_compare_forms_reports_an_uncomputed_ph_form_instead_of_agreement():
    unread = {"ph": 7.4, "hydrogens": None, "charge": None, "reason": "Open Babel failed"}
    found = compare_forms(NEUTRAL_BASE, FILLED, 4, unread)
    assert (found["distinct_forms"], found["not_computed"]) == (
        1, {"add_at_ph": "Open Babel failed"})
