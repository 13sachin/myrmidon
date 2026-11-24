from pathlib import Path

import pytest

from myrmidon.knowledge.databases import candidate_states, ccd_table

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


#: methylamine's deposited heavy atoms, and its states laid on them
CN = {"C1": "C", "N1": "N"}
NEUTRAL = {"hydrogens": 5, "charge": 0, "attached": {"C1": 3, "N1": 2}, "smiles": "CN"}
CATION = {"hydrogens": 6, "charge": 1, "attached": {"C1": 3, "N1": 3}, "smiles": "C[NH3+]"}

# (the forms laid on the deposit, each candidate's key, provenance and the parameters that
# realise it, whether the pH model's states are complete): the record neutral, the drawing
# and the pH model's one state cationic; no record and two states at the pH, each given by
# its SMILES; the pH model unread
FORMS = [
    ({"from_record": {**NEUTRAL, "cid": 6329}, "from_dictionary": CATION,
      "add_at_ph": {"ph": 7.4, "started_from": "compound_record", "unread": [],
                    "states": [{**CATION, "started_from": "compound_record"}]}},
     [("CH5N charge 0", ("supplied_state",), {"hydrogens": "from_record", "net_charge": 0}),
      ("CH6N charge +1, H on N1", ("reference_drawing", "method_generated"),
       {"hydrogens": "add_at_ph", "net_charge": 1, "ph": 7.4})], True),
    ({"from_record": {"reason": "no compound record"}, "from_dictionary": CATION,
      "add_at_ph": {"ph": 7.4, "started_from": "reference_drawing", "unread": [],
                    "states": [{**NEUTRAL, "started_from": "reference_drawing"},
                               {**CATION, "started_from": "reference_drawing"}]}},
     [("CH6N charge +1", ("reference_drawing", "method_generated"),
       {"hydrogens": "from_smiles", "smiles": "C[NH3+]", "net_charge": 1}),
      ("CH5N charge 0, H off N1", ("method_generated",),
       {"hydrogens": "from_smiles", "smiles": "CN", "net_charge": 0})], True),
    ({"from_record": {**NEUTRAL, "cid": 6329}, "from_dictionary": {"reason": "no entry"},
      "add_at_ph": {"ph": 7.4, "states": [], "unread": ["the state lies on no atoms"]}},
     [("CH5N charge 0", ("supplied_state",), {"hydrogens": "from_record", "net_charge": 0})],
     False),
]


@pytest.mark.parametrize("forms, candidates, complete", FORMS)
def test_candidate_states_merges_equivalent_signatures_with_provenance(forms, candidates,
                                                                       complete):
    found = candidate_states(CN, forms)
    assert ([(c.key, c.provenance, c.realised_by) for c in found["candidates"]],
            found["complete"]) == (candidates, complete)


def test_a_state_two_hydrogens_from_the_reference_state_on_one_atom_says_how_many():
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


def _candidate(key: str, protocol: str | None = None, started_from: str | None = None):
    from myrmidon.core.validation import Candidate

    return Candidate(key=key, label=key, protocol=protocol, started_from=started_from)


def _choice(candidates, complete=True):
    from myrmidon.core.validation import ModelingChoice

    return ModelingChoice(id="ligand_state:LIG", kind="ligand_state", subject="LIG",
                          candidates=tuple(candidates), complete=complete)


def test_a_delegation_takes_dimorphite_dls_one_state_by_its_own_way():
    from myrmidon.core.validation import CHOICE_KINDS, Candidate

    state = Candidate(key="B", label="B", protocol="dimorphite_dl",
                      started_from="compound_record",
                      realised_by={"hydrogens": "from_record", "net_charge": 0},
                      ways=({"hydrogens": "from_record", "net_charge": 0},
                            {"hydrogens": "add_at_ph", "net_charge": 0, "ph": 7.4}))
    got = CHOICE_KINDS["ligand_state"].delegated(_choice([_candidate("A"), state]),
                                                 "dimorphite_dl")
    assert (got.key, got.realised_by) == (
        "B", {"hydrogens": "add_at_ph", "net_charge": 0, "ph": 7.4})


# (the states a selection stated, whether every pH state was laid on the deposit): none of
# the protocol's own; two of its own; one started from the dictionary's drawing; one, with
# another the protocol gave that was not laid on the deposit
REFUSED = [
    ([_candidate("A")], True),
    ([_candidate("A", "dimorphite_dl", "compound_record"),
      _candidate("B", "dimorphite_dl", "compound_record")], True),
    ([_candidate("A"), _candidate("B", "dimorphite_dl", "reference_drawing")], True),
    ([_candidate("A"), _candidate("B", "dimorphite_dl", "compound_record")], False),
]


@pytest.mark.parametrize("candidates, complete", REFUSED)
def test_ligand_state_delegated_accepts_single_record_ph_state_or_refuses(candidates, complete):
    from myrmidon.core.validation import CHOICE_KINDS

    got = CHOICE_KINDS["ligand_state"].delegated(_choice(candidates, complete), "dimorphite_dl")
    assert got.id == "LIGAND_STATE_NEEDS_RESEARCHER"
