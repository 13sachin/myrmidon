import pytest

PRESET = {"functional": "GGA_XC_BLYP",
          "pseudopotential_species": {"H": "H_MT_BLYP", "C": "C_MT_BLYP", "N": "N_MT_BLYP",
                                      "O": "O_MT_BLYP"},
          "pseudopotential_lmax": {"H": "S", "C": "P", "N": "P", "O": "P"},
          "pseudopotential_boundaries": {"C": "C_CAP_BLYP_KOMIN"}}


def test_the_presets_table_is_unchanged_and_a_semicore_override_counts_its_valence(
        pp_potentials):
    from myrmidon.engines.mimic.pseudopotentials import plan_species, pp_table

    assert pp_table(PRESET).splitlines() == [
        "H H_MT_BLYP - KLEINMAN-BYLANDER S -", "C C_MT_BLYP C_CAP_BLYP_KOMIN KLEINMAN-BYLANDER P -",
        "N N_MT_BLYP - KLEINMAN-BYLANDER P -", "O O_MT_BLYP - KLEINMAN-BYLANDER P -"]
    qm = {**PRESET, "pseudopotential_species": {**PRESET["pseudopotential_species"],
                                                "Mg": "Mg_MT_BLYP_SEMI.psp"},
          "pseudopotential_lmax": {**PRESET["pseudopotential_lmax"], "Mg": "P"}}
    core, caps = {"C": 2, "H": 6, "Mg": 1, "O": 1}, {"C": 1}
    plan = plan_species(qm, core, caps, pp_potentials)
    assert not plan.refusals and plan.valence(core, caps) == 31
    assert pp_table(qm).splitlines()[-1] == "Mg Mg_MT_BLYP_SEMI.psp - KLEINMAN-BYLANDER P -"


# (core and cap elements; the values over the preset; the XC a researcher's decision accepts
# for C_MT_BLYP: none, this functional, another, this functional for earlier bytes)
@pytest.mark.parametrize("core,caps,over,accepted,refused", [
    ({"H": 1}, {}, {"pseudopotential_species": {"H": "H_MT_BLYP.psp"},
                    "pseudopotential_lmax": {"H": "P"}}, None, []),
    ({"C": 1}, {}, {"pseudopotential_species": {"C": "C_MT_BLYP.psp"},
                    "pseudopotential_lmax": {"C": "F"}}, None, ["QM_PP_LMAX_EXCEEDS_CHANNELS"]),
    ({"Mg": 1}, {}, {"pseudopotential_species": {"Mg": "Mg_MT_BLYP_SEMI.psp"}}, None,
     ["QM_PP_LMAX_REQUIRED"]),
    ({"S": 1}, {}, {"pseudopotential_species": {"S": "S_MT_BLYP"},
                    "pseudopotential_lmax": {"S": "P"}}, None, ["QM_PP_MISSING"]),
    ({"S": 1}, {}, {}, None, ["QM_PP_SPECIES_UNCHOSEN"]),
    ({"C": 1}, {"N": 1}, {}, None, ["QM_PP_BOUNDARY_UNCHOSEN"]),
    ({"C": 1}, {}, {"pseudopotential_species": {"C": "C_" + "X" * 39}}, None,
     ["QM_PP_NAME_TOO_LONG"]),
    ({"C": 1}, {}, {"pseudopotential_species": {"C": "C_GIA_DUM_AN_BLYP"}}, None,
     ["QM_PP_UNREAD"]),
    ({"N": 1}, {}, {"pseudopotential_species": {"N": "C_MT_BLYP"}}, None,
     ["QM_PP_ELEMENT_MISMATCH"]),
    ({"C": 1}, {"C": 1}, {"pseudopotential_lmax": {"C": "P"}}, None, []),
    ({"C": 1}, {}, {"functional": "GGA_XC_PBE"}, None, ["QM_PP_XC_MISMATCH"]),
    ({"C": 1}, {}, {"functional": "GGA_XC_PBE"}, "GGA_XC_PBE", []),
    ({"C": 1}, {}, {"functional": "GGA_XC_PBE"}, "GGA_XC_BLYP", ["QM_PP_XC_MISMATCH"]),
    ({"C": 1}, {}, {"functional": "GGA_XC_PBE"}, "earlier bytes", ["QM_PP_XC_MISMATCH"]),
])
def test_a_species_cpmd_cannot_run_as_chosen_is_refused_before_spend(
        pp_potentials, core, caps, over, accepted, refused):
    from myrmidon.engines.mimic.pp_library import read_potential
    from myrmidon.engines.mimic.pseudopotentials import plan_species

    sha = read_potential(pp_potentials / "C_MT_BLYP").value["sha256"]
    decided = {None: set(), "earlier bytes": {("GGA_XC_PBE", "C_MT_BLYP", "0" * 64)}}.get(
        accepted, {(accepted, "C_MT_BLYP", sha)})
    plan = plan_species({**PRESET, **over}, core, caps, pp_potentials, decided)
    assert [f.id for f in plan.refusals] == refused


@pytest.mark.parametrize("functional,code", [
    ("GGA_XC_BLYP", 12), ("GGA_X_B88 GGA_C_LYP", 12), ("GGA_XC_PBE", 34),
    ("HYB_GGA_XC_PBEH", 0), ("GGA_X_B88 GGA_X_PBE", -10),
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
