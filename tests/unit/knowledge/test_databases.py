from pathlib import Path

import pytest

from myrmidon.knowledge.databases import (
    atom_charges_account,
    candidate_states,
    ccd_table,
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


#: three and two deposited heavy atoms, by name
CCN = {"C1": "C", "C2": "C", "N1": "N"}
CN = {"C1": "C", "N1": "N"}

# (the reference form, the filled valences, the deposited heavy atoms, the keys of the
# states): one proton more at +1; agreeing; two hydrogens more at charge 0; the filled form
# not computed; a deposit missing a heavy atom of the dictionary's molecule
FORMS = [
    ({"formula": "C2 H8 N", "hydrogens": 8, "reference_charge": 1},
     {"hydrogens": 7, "charge": 0}, CCN, ["C2H8N charge +1", "C2H7N charge 0"]),
    ({"formula": "C2 H7 N", "hydrogens": 7, "reference_charge": 0},
     {"hydrogens": 7, "charge": 0}, CCN, ["C2H7N charge 0"]),
    ({"formula": "C2 H9 N", "hydrogens": 9, "reference_charge": 0},
     {"hydrogens": 7, "charge": 0}, CCN, ["C2H9N charge 0", "C2H7N charge 0"]),
    ({"formula": "C2 H8 N", "hydrogens": 8, "reference_charge": 1}, None, CCN,
     ["C2H8N charge +1"]),
    ({"formula": "C2 H8 N", "hydrogens": 8, "reference_charge": 1},
     {"hydrogens": 5, "charge": 0}, CN, ["CH5N charge 0"]),
]


@pytest.mark.parametrize("reference,valence,heavy,keys", FORMS)
def test_the_states_of_a_molecule_are_its_distinct_formulas_and_charges(reference, valence,
                                                                         heavy, keys):
    assert [c.key for c in candidate_states(heavy, reference, valence)["candidates"]] == keys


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
#: valence filled, and a pH model protonating it at the reference pH
CCNN = {"C1": "C", "C2": "C", "N1": "N", "N2": "N"}
NEUTRAL_BASE = {"formula": "C2 H6 N2", "hydrogens": 6, "reference_charge": 0}
FILLED = {"hydrogens": 6, "charge": 0}
PROTONATED = {"ph": 7.4, "hydrogens": 7, "charge": 1}


def test_a_way_that_gives_another_state_is_a_candidate_of_its_own():
    found = candidate_states(CCNN, NEUTRAL_BASE, FILLED, PROTONATED)["candidates"]
    assert [(c.key, len(c.obtained_by)) for c in found] == [
        ("C2H6N2 charge 0", 2), ("C2H7N2 charge +1", 1)]


def test_a_state_holds_the_parameters_of_every_way_that_gives_it():
    found = candidate_states(CCNN, NEUTRAL_BASE, FILLED, PROTONATED)["candidates"]
    assert [len(c.ways) for c in found] == [2, 1]


def test_a_state_is_realised_by_a_way_computed_on_the_file_itself():
    found = candidate_states(CCNN, NEUTRAL_BASE, FILLED, PROTONATED)["candidates"]
    assert [c.realised_by for c in found] == [
        {"hydrogens": "add_by_valence", "net_charge": 0},
        {"hydrogens": "add_at_ph", "net_charge": 1, "ph": 7.4}]


def test_a_way_that_was_not_computed_is_said_and_gives_no_state():
    unread = {"ph": 7.4, "hydrogens": None, "charge": None, "reason": "Open Babel failed"}
    found = candidate_states(CCNN, NEUTRAL_BASE, FILLED, unread)
    assert (len(found["candidates"]), len(found["not_computed"])) == (1, 1)


def test_an_unknown_dictionary_form_is_said_and_leaves_the_choice_complete():
    found = candidate_states(CCNN, None, FILLED, PROTONATED)
    assert (len(found["not_computed"]), found["complete"]) == (1, True)


def test_a_ph_form_that_was_not_computed_leaves_the_choice_incomplete():
    unread = {"ph": 7.4, "hydrogens": None, "charge": None, "reason": "Open Babel failed"}
    assert not candidate_states(CCNN, NEUTRAL_BASE, FILLED, unread)["complete"]


def test_a_state_two_hydrogens_from_the_filled_form_on_one_atom_says_how_many():
    from myrmidon.knowledge.databases import state_key

    assert state_key("CH6N2", 2, {"N1": 2}) == "CH6N2 charge +2, H on N1 (2)"


class _Answer:
    """What PubChem answers: a status and, for 200, its property rows."""

    def __init__(self, status: int, rows: list | None = None):
        self.status_code, self._rows = status, rows

    def raise_for_status(self):
        import httpx

        if self.status_code != 200:
            request = httpx.Request("GET", "https://pubchem.ncbi.nlm.nih.gov")
            raise httpx.HTTPStatusError("not found", request=request,
                                        response=httpx.Response(self.status_code))

    def json(self):
        return {"PropertyTable": {"Properties": self._rows}}


_JQ1_ROWS = [
    {"CID": 66577024, "MolecularFormula": "C23H25ClN4O2S", "Charge": 0, "SMILES": "C"},
    {"CID": 46907787, "MolecularFormula": "C23H25ClN4O2S", "Charge": 0,
     "SMILES": "CC1=C(SC2=C1C(=N[C@H](C3=NN=C(N32)C)CC(=O)OC(C)(C)C)C4=CC=C(C=C4)Cl)C",
     "InChIKey": "DNVXATUJJDPFDM-KRWDZBQOSA-N", "IUPACName": "tert-butyl ..."}]


@pytest.mark.parametrize("inchikey, answer, record, asked", [
    ("DNVXATUJJDPFDM-KRWDZBQOSA-O", _Answer(200, _JQ1_ROWS),
     (46907787, _JQ1_ROWS[1]["SMILES"], 0, []), ["DNVXATUJJDPFDM-KRWDZBQOSA-N"]),
    ("DNVXATUJJDPFDM-KRWDZBQOSA-O", _Answer(404), (None, None, None, ["compound_record"]),
     ["DNVXATUJJDPFDM-KRWDZBQOSA-N"]),
    ("DNVXATUJJDPFDM-KRWDZBQOSA-O", "offline", (None, None, None, ["compound_record"]),
     ["DNVXATUJJDPFDM-KRWDZBQOSA-N"]),
    (None, _Answer(200, _JQ1_ROWS), (None, None, None, ["compound_record"]), []),
])
def test_compound_record_resolves_stereo_smiles_or_reports_unread(monkeypatch, inchikey,
                                                                  answer, record, asked):
    import httpx

    from myrmidon.knowledge.databases import compound_record

    queried = []

    def get(url, **kw):
        queried.append(url.split("/inchikey/")[1].split("/")[0])
        if answer == "offline":
            raise httpx.ConnectError("no network")
        return answer

    monkeypatch.setattr(httpx, "get", get)
    read = compound_record({"inchikey": inchikey})
    found = read.value or {}
    assert ((found.get("cid"), found.get("smiles"), found.get("charge"),
             [u.section for u in read.unread]), queried) == (record, asked)
