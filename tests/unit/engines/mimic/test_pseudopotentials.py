import pytest

PRESET = {"functional": "GGA_XC_BLYP", "pseudopotentials": "MT_BLYP",
          "pseudopotential_lmax": {"H": "S", "C": "P", "N": "P", "O": "P"},
          "pseudopotential_boundaries": {"C": "C_CAP_BLYP_KOMIN"}}


def _plan(library, core, caps=None, accepted=(), **over):
    from myrmidon.engines.mimic.pp_library import index_library
    from myrmidon.engines.mimic.pseudopotentials import plan_species

    index = index_library(library).value if library is not None else None
    return plan_species({**PRESET, **over}, core, caps or {}, index, set(accepted))


def test_a_regions_species_resolve_from_the_qm_values_in_the_presets_order(pp_potentials):
    from myrmidon.engines.mimic.pseudopotentials import chosen_elements, pp_table

    qm = {**PRESET, "pseudopotential_species": {"Mg": "Mg_MT_BLYP_SEMI.psp"},
          "pseudopotential_lmax": {**PRESET["pseudopotential_lmax"], "Mg": "P"}}
    core, caps = chosen_elements(qm)
    core.update({"C": 2, "H": 6, "Mg": 1, "O": 1})
    caps["C"] = 1
    plan = _plan(pp_potentials, core, caps, **qm)
    assert [(r.role, r.element, r.name, r.lmax, r.valence, r.hard) for r in plan.rows] == [
        ("core", "H", "H_MT_BLYP", "S", 1, None), ("core", "C", "C_MT_BLYP", "P", 4, None),
        ("core", "N", "N_MT_BLYP", "P", 5, None), ("core", "O", "O_MT_BLYP", "P", 6, None),
        ("core", "Mg", "Mg_MT_BLYP_SEMI.psp", "P", 10, "semicore"),
        ("boundary", "C", "C_CAP_BLYP_KOMIN", "P", 1, "goedecker")]
    assert (not plan.refusals, plan.valence(core, caps)) == (True, 31)
    # the table a partition of the preset was recorded with, row for row, Mg appended
    assert pp_table(plan).splitlines() == [
        "H H_MT_BLYP - KLEINMAN-BYLANDER S -", "C C_MT_BLYP C_CAP_BLYP_KOMIN KLEINMAN-BYLANDER P -",
        "N N_MT_BLYP - KLEINMAN-BYLANDER P -", "O O_MT_BLYP - KLEINMAN-BYLANDER P -",
        "Mg Mg_MT_BLYP_SEMI.psp - KLEINMAN-BYLANDER P -"]


# (core and cap elements, counted 0 when only chosen; the values over the preset; the XC a
# researcher's decision accepts) -> what refuses the plan, and a finding it says
@pytest.mark.parametrize("core,caps,over,accepted,refused,said", [
    ({"H": 1}, {}, {"pseudopotential_species": {"H": "H_MT_BLYP.psp"},
                    "pseudopotential_lmax": {"H": "P"}}, None, [], None),
    ({"C": 1}, {}, {"pseudopotential_species": {"C": "C_MT_BLYP.psp"},
                    "pseudopotential_lmax": {"C": "F"}}, None,
     ["QM_PP_LMAX_EXCEEDS_CHANNELS"], None),
    ({"H": 1}, {}, {"pseudopotential_species": {"H": "H_MT_BLYP.psp"},
                    "pseudopotential_lmax": {"H": "D"}}, None,
     ["QM_PP_LMAX_EXCEEDS_CHANNELS"], None),
    ({"Mg": 1}, {}, {"pseudopotential_species": {"Mg": "Mg_MT_BLYP_SEMI.psp"}}, None,
     ["QM_PP_LMAX_REQUIRED"], None),
    ({"S": 1}, {}, {"pseudopotential_lmax": {"S": "P"}}, None, ["QM_PP_MISSING"], None),
    ({"C": 1}, {}, {"pseudopotential_species": {"C": "C_" + "X" * 39}}, None,
     ["QM_PP_NAME_TOO_LONG"], None),
    ({"C": 1}, {}, {"pseudopotential_species": {"C": "C_GIA_DUM_AN_BLYP"}}, None,
     ["QM_PP_UNREAD"], None),
    ({"N": 1}, {}, {"pseudopotential_species": {"N": "C_MT_BLYP.psp"}}, None,
     ["QM_PP_ELEMENT_MISMATCH"], None),
    ({"C": 1}, {"N": 1}, {}, None, ["QM_PP_BOUNDARY_UNCHOSEN"], None),
    ({"C": 1}, {}, {"pseudopotentials": None}, None, ["QM_PP_SPECIES_UNCHOSEN"], None),
    ({"S": 0, "C": 1}, {}, {"pseudopotential_lmax": {"S": "P", "C": "P"}}, None, [],
     "QM_PP_UNUSED_CHOICE_UNAVAILABLE"),
    ({"C": 1}, {}, {"pseudopotential_loc": {"C": "D"}}, None, [], "QM_PP_LOC_IGNORED"),
    ({"C": 0}, {"C": 1}, {"pseudopotential_lmax": {"C": "F"}}, None, [],
     "QM_PP_GOEDECKER_HEADER"),
    ({"C": 1}, {}, {"functional": "GGA_XC_PBE"}, None, ["QM_PP_XC_MISMATCH"], None),
    ({"C": 1}, {}, {"functional": "GGA_XC_PBE"}, "GGA_XC_PBE", [], "QM_PP_XC_ACCEPTED"),
    ({"C": 1}, {}, {"functional": "GGA_XC_PBE"}, "GGA_XC_BLYP", ["QM_PP_XC_MISMATCH"], None),
    ({"C": 1}, {}, {"functional": "GGA_XC_PBE"}, "earlier bytes", ["QM_PP_XC_MISMATCH"], None),
])
def test_a_species_cpmd_cannot_run_as_chosen_is_refused_before_spend(
        pp_potentials, core, caps, over, accepted, refused, said):
    from myrmidon.engines.mimic.pp_library import read_potential

    sha = read_potential(pp_potentials / "C_MT_BLYP").value["sha256"]
    decided = {None: (), "earlier bytes": [("GGA_XC_PBE", "C_MT_BLYP", "0" * 64)]}.get(
        accepted, [(accepted, "C_MT_BLYP", sha)])
    plan = _plan(pp_potentials, core, caps, decided, **over)
    assert [f.id for f in plan.refusals] == refused
    assert said is None or said in {f.id for f in plan.findings}


def test_an_unknown_library_keeps_the_chosen_channels_and_still_needs_an_lmax():
    plan = _plan(None, {"C": 1, "Mg": 1}, pseudopotential_species={"Mg": "Mg_MT_BLYP_SEMI.psp"})
    assert [(r.element, r.lmax) for r in plan.rows] == [("C", "P")]
    assert [f.id for f in plan.refusals] == ["QM_PP_LMAX_REQUIRED"]


@pytest.mark.parametrize("functional,code", [
    ("GGA_XC_BLYP", 12), ("GGA_X_B88 GGA_C_LYP", 12), ("GGA_XC_PBE", 34),
    ("GGA_XC_REVPBE", 44), ("HYB_GGA_XC_PBEH", 0), ("GGA_X_B88 GGA_X_PBE", -10),
])
def test_a_functional_is_compared_by_the_code_cpmd_computes_for_it(functional, code):
    from myrmidon.engines.mimic.pseudopotentials import pseudo_code

    assert pseudo_code(functional) == code


def test_a_researchers_decision_accepts_the_mismatch_it_names_by_functional_and_bytes():
    from myrmidon.core.mandate import Mandate
    from myrmidon.engines.mimic.pseudopotentials import xc_accepted

    mandate = Mandate.model_validate({"question": "q", "decisions": {"yours": [
        {"said": "PBE over the BLYP carbon, as in the comparison", "target": "QM_PP_XC_MISMATCH",
         "keys": {"functional": "GGA_XC_PBE", "C_MT_BLYP": "a" * 64}},
        {"said": "a lock", "target": "*", "keys": {"functional": "x"}}]}})
    assert xc_accepted(mandate) == {("GGA_XC_PBE", "C_MT_BLYP", "a" * 64)}
