import pytest

from myrmidon.engines.mimic.cpmd_input import parse_cpmd


@pytest.mark.parametrize("functional,code", [
    ("GGA_XC_BLYP", 12), ("GGA_X_B88 GGA_C_LYP", 12), ("GGA_XC_PBE", 34),
    ("GGA_XC_REVPBE", 44), ("HYB_GGA_XC_PBEH", 0), ("GGA_X_B88 GGA_X_PBE", -10),
])
def test_a_functional_is_compared_by_the_code_cpmd_computes_for_it(functional, code):
    from myrmidon.engines.mimic.pp_checks import pseudo_code

    assert pseudo_code(functional) == code


# (the species line a deck states; its LMAX line) -> whether it refuses before submission
@pytest.mark.parametrize("species,channel,refused", [
    ("C_MT_BLYP.psp", "LMAX=P", False),
    ("C_MT_BLYP.psp", "LMAX=F", True),
    ("C_MT_BLYP.psp", "LMAX=P LOC=D", False),
    ("H_MT_BLYP.psp", "LMAX=D", True),
    ("C_MT_BLYP.psp", "3 -1 -1", True),
    ("C_CAP_BLYP_KOMIN", "LMAX=F", False),
])
def test_a_deck_s_lmax_beyond_its_file_s_columns_refuses_before_submission(
        pp_potentials, species, channel, refused):
    from myrmidon.engines.mimic.pp_checks import deck_channel_findings

    sections = parse_cpmd(f"&ATOMS\n*{species} KLEINMAN-BYLANDER\n {channel}\n 1\n"
                          " 0.0 0.0 0.0\n&END\n")
    found = deck_channel_findings(sections, None, pp_potentials)
    assert [f.id for f in found] == (["QM_PP_LMAX_EXCEEDS_CHANNELS"] if refused else [])
