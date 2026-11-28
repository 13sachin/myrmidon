"""catalog_lookup: each kind of the lab's catalog, by id, exact version or listing."""

import pytest

from myrmidon.core.tool import REGISTRY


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
