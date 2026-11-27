import pytest

from myrmidon.engines.mimic.cpmd_input import parse_cpmd

HEADER = "&ATOM\n Z = 6\n ZV = 4\n XC = 1312 .666667\n TYPE = NORMCONSERVING NUMERIC\n&END\n"


# (a recorded file) -> what CPMD reads of it: Z, ZV, XC code, the LMAX &INFO states, the potential
@pytest.mark.parametrize("name,expected", [
    ("H_MT_BLYP.psp", (1, 1, 12, None, {"format": "numeric", "mesh": 5,
                                        "channels": ["S", "P"], "logscale": False})),
    ("C_MT_BLYP", (6, 4, 12, None, {"format": "numeric", "mesh": 5,
                                    "channels": ["S", "P", "D", "F"], "logscale": False})),
    ("Mg_MT_BLYP_SEMI.psp", (12, 10, 12, "P", {"format": "numeric", "mesh": 5,
                                               "channels": ["S", "P", "D"], "logscale": False})),
    ("O_MT_BLYP", (8, 6, 12, None, {"format": "numeric", "mesh": 5,
                                    "channels": ["S", "P", "D", "F"], "logscale": False})),
    ("C_CAP_BLYP_KOMIN", (6, 1, 12, None, {
        "format": "goedecker", "lmax": "P", "lines_unread": 1,
        "projectors": [{"channel": "S", "rcnl": 0.512, "npro": 1}]})),
])
def test_a_potential_is_read_as_cpmd_reads_it(pp_potentials, name, expected):
    from myrmidon.engines.mimic.pp_library import read_potential

    record = read_potential(pp_potentials / name).value
    assert (record["atomic_number"], record["valence"], record["xc_code"], record["info_lmax"],
            record["potential"]) == expected


# a file CPMD would stop on: no &POTENTIAL, fewer mesh rows than stated, ragged columns
@pytest.mark.parametrize("content", [
    HEADER, HEADER + "&POTENTIAL\n 3\n 0.1 1.0 2.0\n 0.2 1.0 2.0\n&END\n",
    HEADER + "&POTENTIAL\n 2\n 0.1 1.0 2.0\n 0.2 1.0\n&END\n",
])
def test_a_potential_cpmd_stops_on_is_unread_with_its_file(tmp_path, content):
    from myrmidon.engines.mimic.pp_library import read_potential

    (tmp_path / "X").write_text(content)
    read = read_potential(tmp_path / "X")
    assert read.value is None and read.unread[0].file == str((tmp_path / "X").resolve())


def test_the_index_lists_every_file_in_order_and_says_which_it_cannot_read(pp_potentials):
    from myrmidon.engines.mimic.pp_library import index_library

    index = index_library(pp_potentials).value
    assert list(index["records"]) == sorted(index["records"])
    assert {"C_GIA_DUM_AN_BLYP", "README.md"} == set(index["unread"])


def test_an_inputs_species_are_counted_with_normal_and_capped_carbon_apart(pp_potentials):
    from myrmidon.engines.mimic.partition_record import pp_facts
    from myrmidon.engines.mimic.pp_library import pseudopotential_species

    sections = parse_cpmd("&ATOMS\n*C_MT_BLYP KLEINMAN-BYLANDER\nLMAX=P\n2\n"
                          "0 0 0\n1 0 0\n*C_CAP_BLYP_KOMIN KLEINMAN-BYLANDER\n"
                          "LMAX=P\n1\n2 0 0\n&END\n")
    read = pseudopotential_species(sections, library=pp_potentials)
    assert [(s["count"], s["metadata"]["valence"]) for s in read.value["species"]] == [
        (2, 4), (1, 1)]
    assert (read.value["valence_sum"], read.value["atomic_number_sum"]) == (9, 18)
    assert pp_facts(read.value, 1)["electrons"] == 8


@pytest.mark.parametrize("name,content", [("missing", None), ("unread", b"not a header"),
                                         ("x" * 41, None)])
def test_a_missing_or_unread_species_has_no_valence(tmp_path, name, content):
    from myrmidon.engines.mimic.pp_library import pseudopotential_metadata

    if content is not None:
        (tmp_path / name).write_bytes(content)
    read = pseudopotential_metadata(name, library=tmp_path)
    assert read.value is None and read.unread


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
    (chosen / "species").write_bytes(normal + b"\n")
    assert pseudopotential_metadata("species", run, environ=env).value["sha256"] != first["sha256"]
