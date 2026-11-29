from pathlib import Path

import pytest

from myrmidon.knowledge.databases import ccd_table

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


#: the dictionary's summary of JZ4, as RCSB's chemical component service answers it
JZ4_SUMMARY = {"chem_comp": {"id": "JZ4", "name": "2-propylphenol", "formula": "C9 H12 O",
                             "pdbx_formal_charge": 0},
               "rcsb_chem_comp_descriptor": {"SMILES": "CCCc1ccccc1O"}}


# (whether the dictionary serves the entry's CIF, its atoms read, whether the source is
# hashed): the summary holds without the CIF, its source then the summary's URL unhashed
SERVED = [(True, 22, True), (False, None, False)]


@pytest.mark.parametrize("cif,atoms,hashed", SERVED)
def test_a_residue_codes_facts_are_the_dictionarys(monkeypatch, cif, atoms, hashed):
    import httpx

    from myrmidon.knowledge.databases import ccd_facts

    text = (Path(__file__).parents[2] / "fixtures" / "ccd" / "JZ4.cif").read_text()

    class Answer:
        def __init__(self, url):
            self.url, self.text = url, text

        def raise_for_status(self):
            if self.url.endswith(".cif") and not cif:
                raise httpx.HTTPStatusError("not found", request=httpx.Request("GET", self.url),
                                            response=httpx.Response(404))

        def json(self):
            return JZ4_SUMMARY

    monkeypatch.setattr(httpx, "get", lambda url, **kw: Answer(url))
    facts = ccd_facts("jz4")
    assert ({key: facts[key] for key in ("name", "formula", "reference_charge", "smiles")},
            len(facts["atoms"]) if "atoms" in facts else None,
            facts["source"]["sha256"] is not None) == (
        {"name": "2-propylphenol", "formula": "C9 H12 O", "reference_charge": 0,
         "smiles": "CCCc1ccccc1O"}, atoms, hashed)


class _Answer:
    """What the service answered, as httpx returns it."""

    def __init__(self, json_data):
        self._json = json_data

    def raise_for_status(self):
        pass

    def json(self):
        return self._json


# (the source, the query, what the service is asked, what it answers, the fields the
# lookup returns): a compound's identity, citable, from PubChem by name or from the PDB by
# residue code, whose charge is the dictionary's reference form's
COMPOUNDS = [
    ("pubchem", "acetate", "acetate", {"PropertyTable": {"Properties": [{
        "CID": 175, "MolecularFormula": "C2H3O2-", "MolecularWeight": "59.04", "Charge": -1,
        "CanonicalSMILES": "CC(=O)[O-]", "IUPACName": "acetate"}]}},
     {"source": "pubchem", "cid": 175, "charge": -1, "formula": "C2H3O2-"}),
    ("ligand", "jz4", "/chemcomp/JZ4", {"chem_comp": {"id": "JZ4", "name": "2-propylphenol",
                                     "formula": "C9 H12 O", "formula_weight": 136.191,
                                     "pdbx_formal_charge": 0},
                       "rcsb_chem_comp_descriptor": {"SMILES": "CCCc1ccccc1O"}},
     {"source": "rcsb-chemcomp", "name": "2-propylphenol", "reference_charge": 0,
      "smiles": "CCCc1ccccc1O"}),
    ("ligand", "JZ4 ligand", None, None, {"source": None}),  # no residue code: not asked
]


@pytest.mark.parametrize("source,query,asked,answer,fields", COMPOUNDS)
def test_a_compound_is_looked_up_by_what_names_it(ctx, monkeypatch, source, query, asked,
                                                  answer, fields):
    import httpx

    from myrmidon.knowledge.databases import LookupRequest, lookup_external

    def fake_get(url, **kw):
        assert asked is not None and asked in url
        return _Answer(answer)

    monkeypatch.setattr(httpx, "get", fake_get)
    obs = lookup_external(ctx, LookupRequest(source=source, query=query))
    assert obs.ok is (asked is not None) and obs.failure is None  # refused, never raised
    assert {k: getattr(obs, k, None) for k in fields} == fields
