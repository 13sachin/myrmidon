"""Knowledge tools with mocked HTTP — no network in unit tests."""

import httpx
import pytest

from myrmidon.core.tool import REGISTRY


class FakeResponse:
    def __init__(self, json_data=None, text=""):
        self._json = json_data
        self.text = text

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
    def fake_get(url, **kw):
        assert asked is not None and asked in url
        return FakeResponse(json_data=answer)

    monkeypatch.setattr(httpx, "get", fake_get)
    obs = REGISTRY.call("lookup", ctx, {"source": source, "query": query})
    assert obs.ok is (asked is not None) and obs.failure is None  # refused, never raised
    assert {k: getattr(obs, k, None) for k in fields} == fields


def test_every_engine_check_carries_a_source():
    """A check of what an engine does silently is knowledge a reviewer audits: one id each,
    each says where it was learned, and one learned from a run names a fixture that exists
    with the hash it states."""
    import hashlib
    from pathlib import Path

    from myrmidon.engines.registry import adapters

    checks = [c for a in adapters() for c in a.checks]
    ids = [c.id for c in checks]
    assert checks and len(ids) == len(set(ids))
    assert [c.id for c in checks if not c.sources] == []
    root = Path(__file__).parents[3]
    for check in (c for c in checks if c.sha256):
        fixture = root / check.sources[0]
        assert hashlib.sha256(fixture.read_bytes()).hexdigest() == check.sha256, check.id


