import pytest

from myrmidon.engines.qm import QMChoices

PRESET = {"functional": "GGA_XC_BLYP", "family": "MT_BLYP",
          "lmax": {"H": "S", "C": "P", "N": "P", "O": "P"},
          "boundaries": {"C": "C_CAP_BLYP_KOMIN"}}


def _plan(pp_potentials, core, caps=None, regions_known=True, **over):
    from myrmidon.engines.mimic.pp_library import index_library
    from myrmidon.engines.mimic.pp_select import plan_species

    fields = {**PRESET, **over}
    choices = QMChoices(**fields)
    index = index_library(pp_potentials).value if pp_potentials is not None else None
    return plan_species(choices, core, caps or {}, index, regions_known=regions_known)


def test_a_region_s_species_resolve_from_the_qm_choices(pp_potentials):
    from myrmidon.engines.mimic.pp_select import pp_table

    plan = _plan(pp_potentials, {"C": 2, "H": 6, "Mg": 1, "O": 1}, {"C": 1},
                 species={"Mg": "Mg_MT_BLYP_SEMI.psp"},
                 lmax={**PRESET["lmax"], "Mg": "P"})
    assert not plan.refusals
    assert [(r.role, r.element, r.name, r.lmax, r.valence) for r in plan.rows] == [
        ("core", "C", "C_MT_BLYP", "P", 4), ("core", "H", "H_MT_BLYP", "S", 1),
        ("core", "Mg", "Mg_MT_BLYP_SEMI.psp", "P", 10), ("core", "O", "O_MT_BLYP", "P", 6),
        ("boundary", "C", "C_CAP_BLYP_KOMIN", "P", 1)]
    assert plan.valence({"C": 2, "H": 6, "Mg": 1, "O": 1}, {"C": 1}) == 31
    assert [r.hard for r in plan.rows] == [None, None, "semicore", None, "goedecker"]
    assert {f.id for f in plan.findings} == {"QM_PP_NAME_AMBIGUOUS",
                                            "QM_PP_PROJECTOR_LINES_UNREAD"}
    assert pp_table(plan).splitlines() == [
        "C C_MT_BLYP C_CAP_BLYP_KOMIN KLEINMAN-BYLANDER P -",
        "H H_MT_BLYP - KLEINMAN-BYLANDER S -",
        "Mg Mg_MT_BLYP_SEMI.psp - KLEINMAN-BYLANDER P -",
        "O O_MT_BLYP - KLEINMAN-BYLANDER P -"]


@pytest.mark.parametrize("core,caps,over,code", [
    ({"H": 1}, {}, {"species": {"H": "H_MT_BLYP.psp"}, "lmax": {"H": "P"}}, None),
    ({"C": 1}, {}, {"species": {"C": "C_MT_BLYP.psp"}, "lmax": {"C": "D"}}, None),
    ({"C": 1}, {}, {"species": {"C": "C_MT_BLYP.psp"}, "lmax": {"C": "F"}},
     "QM_PP_LMAX_EXCEEDS_CHANNELS"),
    ({"H": 1}, {}, {"species": {"H": "H_MT_BLYP.psp"}, "lmax": {"H": "D"}},
     "QM_PP_LMAX_EXCEEDS_CHANNELS"),
    ({"Mg": 1}, {}, {"species": {"Mg": "Mg_MT_BLYP_SEMI.psp"}}, "QM_PP_LMAX_REQUIRED"),
    ({"S": 1}, {}, {"lmax": {"S": "P"}}, "QM_PP_MISSING"),
    ({"C": 1}, {}, {"species": {"C": "C_" + "X" * 39}}, "QM_PP_NAME_TOO_LONG"),
    ({"C": 1}, {}, {"species": {"C": "C_GIA_DUM_AN_BLYP"}}, "QM_PP_UNREAD"),
    ({"N": 1}, {}, {"species": {"N": "C_MT_BLYP.psp"}}, "QM_PP_ELEMENT_MISMATCH"),
    ({"C": 1}, {"N": 1}, {}, "QM_PP_BOUNDARY_UNCHOSEN"),
    ({"C": 1}, {}, {"family": None}, "QM_PP_SPECIES_UNCHOSEN"),
])
def test_a_species_cpmd_cannot_run_is_refused_before_spend(pp_potentials, core, caps, over,
                                                           code):
    plan = _plan(pp_potentials, core, caps, **over)
    assert [f.id for f in plan.refusals] == ([code] if code else [])


# (functional; the acknowledgement held: none, of this file, of another functional, of the
# file's earlier bytes) -> what refuses the plan
@pytest.mark.parametrize("functional,ack,codes", [
    ("GGA_XC_BLYP", None, []),
    ("GGA_XC_PBE", None, ["QM_PP_XC_MISMATCH"]),
    ("GGA_XC_PBE", "exact", []),
    ("GGA_XC_PBE", "other_functional", ["QM_PP_XC_MISMATCH"]),
    ("GGA_XC_PBE", "other_bytes", ["QM_PP_XC_MISMATCH"]),
])
def test_a_functional_and_a_potential_of_another_xc_refuse_unless_acknowledged(
        pp_potentials, functional, ack, codes):
    from myrmidon.engines.mimic.pp_library import read_potential
    from myrmidon.engines.qm import XCAck

    sha = read_potential(pp_potentials / "C_MT_BLYP.psp").value["sha256"]
    acks = {None: (), "exact": (XCAck("GGA_XC_PBE", "C_MT_BLYP.psp", sha),),
            "other_functional": (XCAck("GGA_XC_BLYP", "C_MT_BLYP.psp", sha),),
            "other_bytes": (XCAck("GGA_XC_PBE", "C_MT_BLYP.psp", "0" * 64),)}[ack]
    plan = _plan(pp_potentials, {"C": 1}, functional=functional, acknowledgements=acks,
                 species={"C": "C_MT_BLYP.psp"})
    assert [f.id for f in plan.refusals] == codes
    assert ("QM_PP_XC_ACKNOWLEDGED" in {f.id for f in plan.findings}) is (ack == "exact")


# (the regions are known; the library) -> what the preset's elements no region holds give:
# a site with only H and C files refuses nothing for a C/H region, but says what it lacks;
# with the regions unknown every chosen element is required
@pytest.mark.parametrize("known,refused", [(True, []), (False, ["QM_PP_MISSING"] * 3)])
def test_a_preset_element_no_region_holds_is_said_not_refused(pp_potentials, tmp_path, known,
                                                              refused):
    import shutil

    for name in ("C_MT_BLYP", "H_MT_BLYP"):
        shutil.copyfile(pp_potentials / name, tmp_path / name)
    choices = QMChoices(**PRESET)
    core, caps = choices.elements()
    core.update({"C": 3, "H": 6})
    plan = _plan(tmp_path, core, caps, regions_known=known)
    assert [f.id for f in plan.refusals] == refused
    unused = [f.details["file"] for f in plan.findings if f.id == "QM_PP_UNUSED_CHOICE_UNAVAILABLE"]
    assert unused == ([] if refused else ["N_MT_BLYP", "O_MT_BLYP", "C_CAP_BLYP_KOMIN"])


def test_the_presets_table_is_the_one_its_partitions_were_recorded_with(pp_potentials):
    """Unchanged choices give prepqm the same table, row for row, so recorded partitions of
    the preset are reused."""
    from myrmidon.engines.mimic.pp_select import pp_table

    choices = QMChoices(**PRESET)
    core, caps = choices.elements()
    core.update({"C": 3, "H": 6, "O": 1})
    assert pp_table(_plan(pp_potentials, core, caps)) == "".join(
        f"{el} {el}_MT_BLYP {'C_CAP_BLYP_KOMIN' if el == 'C' else '-'} KLEINMAN-BYLANDER "
        f"{lmax} -\n" for el, lmax in PRESET["lmax"].items())


def test_an_unknown_library_keeps_the_chosen_channels_and_still_needs_an_lmax():
    plan = _plan(None, {"C": 1, "Mg": 1}, species={"Mg": "Mg_MT_BLYP_SEMI.psp"})
    assert [(r.element, r.lmax) for r in plan.rows] == [("C", "P")]
    assert [f.id for f in plan.refusals] == ["QM_PP_LMAX_REQUIRED"]


def test_a_loc_above_lmax_is_dropped_as_cpmd_drops_it(pp_potentials):
    plan = _plan(pp_potentials, {"C": 1}, loc={"C": "D"})
    assert not plan.refusals and plan.rows[0].loc is None
    assert "QM_PP_LOC_IGNORED" in {f.id for f in plan.findings}
