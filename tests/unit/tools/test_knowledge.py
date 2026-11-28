"""The knowledge tools and the lab's catalog.

Knowledge tools with mocked HTTP — no network in unit tests.

catalog_lookup: each kind of the lab's catalog, by id, exact version or listing."""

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


def _named(obs) -> set[str]:
    """Every id or name a lookup returned, whatever its kind."""
    return ({h.id for h in obs.protocols or []} | {h.id for h in obs.inputsets or []}
            | {m["id"] for m in (obs.method_context or {}).get("methods", [])}
            | {c["name"] for c in obs.observables or []})


# (kind, query, refusal code or None, ids the answer names at least)
LOOKUPS = [
    ("method", "blyp_mt@v5", None, {"blyp_mt"}),
    ("method", "method:blyp_mt@v5", None, {"blyp_mt"}),
    ("inputset", "method:blyp_mt@v5", None, {"blyp_mt"}),
    ("method", "nonexistentxyz", None, set()),
    ("method", "blyp_mt@v999", "METHOD_OTHER_VERSION", set()),
    ("method", "", None, {"amber", "blyp_mt", "mimic"}),
    ("protocol", "qmmm_solvated_solute", None, {"qmmm_solvated_solute"}),
    ("protocol", "", None, {"qmmm_solvated_solute"}),
    ("inputset", "cpmd.molecular_dynamics", None, {"cpmd.molecular_dynamics"}),
    ("inputset", "", None, {"cpmd.molecular_dynamics", "box_qmmm_solute"}),
    ("observable", "density", None, {"density"}),
    ("observable", "", None, {"temperature", "density"}),
    ("observable", "absent", "OBSERVABLE_UNKNOWN", set()),
]


@pytest.mark.parametrize("kind,query,code,ids", LOOKUPS)
def test_a_catalog_lookup_answers_each_kind(ctx, kind, query, code, ids):
    obs = REGISTRY.call("catalog_lookup", ctx, {"kind": kind, "query": query})
    assert (obs.error.code if obs.error else None) == code, obs.summary
    assert ids <= _named(obs)


def test_a_tool_whose_engine_is_missing_is_named_with_it(ctx):
    del ctx.engines["acpype"]
    obs = REGISTRY.call("catalog_lookup", ctx, {"kind": "tool",
                                                "query": "parametrize a ligand acpype"})
    assert "ligand_parametrize" in obs.hidden


def test_a_stage_templates_ramp_start_is_derivable_never_the_researchers(ctx):
    listing = REGISTRY.call("catalog_lookup", ctx, {"kind": "inputset", "query": ""})
    dyn = next(h for h in listing.inputsets if h.id == "cpmd.molecular_dynamics")
    assert "&CPMD/MAXSTEP" in dyn.required_from_user
    assert {"&CPMD/TEMPERATURE RAMP", "&CPMD/BERENDSEN IONS"} <= set(dyn.derivable)
    assert not {"&CPMD/TEMPERATURE RAMP", "&CPMD/BERENDSEN IONS"} & set(dyn.required_from_user)
