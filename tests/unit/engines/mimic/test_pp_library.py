import pytest

from myrmidon.engines.mimic.cpmd_input import parse_cpmd


# (a recorded file) -> what CPMD reads of it: Z, ZV, XC code, its channels or Goedecker LMAX;
# None: a file it cannot read as a supported potential
@pytest.mark.parametrize("name,expected", [
    ("H_MT_BLYP.psp", (1, 1, 12, "numeric", ["S", "P"], None)),
    ("C_MT_BLYP", (6, 4, 12, "numeric", ["S", "P", "D", "F"], None)),
    ("Mg_MT_BLYP_SEMI.psp", (12, 10, 12, "numeric", ["S", "P", "D"], None)),
    ("C_CAP_BLYP_KOMIN", (6, 1, 12, "goedecker", [], "P")),
    ("C_GIA_DUM_AN_BLYP", None),
    ("README.md", None),
])
def test_a_potential_is_read_as_cpmd_reads_it(pp_potentials, name, expected):
    from myrmidon.engines.mimic.pp_library import read_potential

    record = read_potential(pp_potentials / name).value
    assert (record and (record["atomic_number"], record["valence"], record["xc_code"],
                        record["potential"]["format"], record["potential"]["channels"],
                        record["potential"]["lmax"])) == expected


def test_an_inputs_species_are_counted_with_normal_and_capped_carbon_apart(pp_potentials):
    from myrmidon.engines.mimic.partition_record import pp_facts
    from myrmidon.engines.mimic.pp_library import pseudopotential_species

    sections = parse_cpmd("&ATOMS\n*C_MT_BLYP KLEINMAN-BYLANDER\nLMAX=P\n2\n"
                          "0 0 0\n1 0 0\n*C_CAP_BLYP_KOMIN KLEINMAN-BYLANDER\n"
                          "LMAX=P\n1\n2 0 0\n&END\n")
    read = pseudopotential_species(sections, library=pp_potentials)
    assert [(s["count"], s["metadata"]["valence"]) for s in read.value["species"]] == [
        (2, 4), (1, 1)]
    assert pp_facts(read.value, 1)["electrons"] == 8


def test_a_species_is_found_in_one_library_then_the_run_directory(tmp_path, pp_potentials):
    from myrmidon.engines.mimic.pp_library import pseudopotential_metadata

    chosen, lower, run = (tmp_path / n for n in ("chosen", "lower", "run"))
    for directory in (chosen, lower, run):
        directory.mkdir()
    normal = (pp_potentials / "C_MT_BLYP").read_bytes()
    (lower / "species").write_bytes(normal)
    (run / "species").write_bytes((pp_potentials / "C_CAP_BLYP_KOMIN").read_bytes())
    env = {"CPMD_PP_LIBRARY_PATH": str(chosen), "PP_LIBRARY_PATH": str(lower)}
    local = pseudopotential_metadata("species", run, environ=env).value
    assert (local["valence"], local["resolution"]) == (1, "local")
    (chosen / "species").write_bytes(normal)
    first = pseudopotential_metadata("species", run, environ=env).value
    assert (first["path"], first["valence"], first["resolution"]) == (
        str(chosen / "species"), 4, "library")
    assert pseudopotential_metadata("x" * 41, run, environ=env).value is None


def test_multi_element_p_s_f_cl_zn_indexing_and_valence(pp_potentials):
    """Every installed file as its header states it: element, valence, format, the
    functional its XC code runs, its channels and the LMAX it runs or its report recommends;
    a file CPMD cannot read as a supported potential is listed unread."""
    from myrmidon.engines.mimic.pp_library import describe_library

    listed = describe_library(pp_potentials)
    found = {e["filename"]: (e["element"], e["zv"], e["format"], e["functional"],
                             e["channels"], e["recommended_lmax"], e["semicore"])
             for e in listed["entries"]}
    blyp, pbe = ["GGA_XC_BLYP"], ["GGA_XC_PBE"]
    assert {name: found[name] for name in ("P_GTH_BLYP", "S_GTH_PBE", "F_MT_BLYP.psp",
                                           "Cl_MT_BLYP.psp", "Zn_GTH_BLYP_Q12",
                                           "Mg_MT_BLYP_SEMI.psp", "C_MT_BLYP")} == {
        "P_GTH_BLYP": ("P", 5, "goedecker", blyp, [], "P", False),
        "S_GTH_PBE": ("S", 6, "goedecker", pbe, [], "P", False),
        "F_MT_BLYP.psp": ("F", 7, "numeric", blyp, ["S", "P", "D"], None, False),
        "Cl_MT_BLYP.psp": ("Cl", 7, "numeric", blyp, ["S", "P", "D"], None, False),
        "Zn_GTH_BLYP_Q12": ("Zn", 12, "goedecker", blyp, [], "D", False),
        "Mg_MT_BLYP_SEMI.psp": ("Mg", 10, "numeric", blyp, ["S", "P", "D"], "P", True),
        "C_MT_BLYP": ("C", 4, "numeric", blyp, ["S", "P", "D", "F"], None, False),
    }
    assert sorted(u["file"] for u in listed["unread"]) == ["C_GIA_DUM_AN_BLYP", "README.md"]
