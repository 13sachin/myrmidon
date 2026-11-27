import pytest

from myrmidon.engines.mimic.cpmd_input import parse_cpmd


@pytest.mark.parametrize("name,z,valence,kind", [
    ("C_MT_BLYP", 6, 4, "NUMERIC"), ("C_CAP_BLYP_KOMIN", 6, 1, "GOEDECKER"),
    ("Mg_MT_BLYP_SEMI.psp", 12, 10, "NUMERIC"),
    ("O_MT_BLYP", 8, 6, "NUMERICAL MT"),
])
def test_actual_pseudopotential_valences_include_cap_and_semicore(
        pp_headers, name, z, valence, kind):
    from myrmidon.engines.mimic.pseudopotentials import pseudopotential_metadata

    read = pseudopotential_metadata(name, library=pp_headers)
    assert not read.unread
    assert (read.value["atomic_number"], read.value["valence"]) == (z, valence)
    assert read.value["type"] == f"NORMCONSERVING {kind}"
    assert read.value["xc"].split()[0] == "1312"


def test_actual_species_count_does_not_merge_normal_and_capped_carbon(
        pp_headers, monkeypatch, tmp_path):
    from myrmidon.engines.mimic.pseudopotentials import (
        pp_facts,
        pseudopotential_species,
        valence_electrons,
    )

    sections = parse_cpmd("&ATOMS\n*C_MT_BLYP KLEINMAN-BYLANDER\nLMAX=P\n2\n"
                          "0 0 0\n1 0 0\n*C_CAP_BLYP_KOMIN KLEINMAN-BYLANDER\n"
                          "LMAX=P\n1\n2 0 0\n&END\n")
    monkeypatch.setenv("PP_LIBRARY_PATH", str(tmp_path))
    read = pseudopotential_species(sections, library=pp_headers)
    assert not read.unread
    assert [(s["count"], s["metadata"]["valence"])
            for s in read.value["species"]] == [(2, 4), (1, 1)]
    assert read.value["valence_sum"] == 9 and read.value["atomic_number_sum"] == 18
    assert valence_electrons(sections, 1, library=pp_headers) == 8
    assert pp_facts(read.value, 1)["pseudopotential_library"] == str(pp_headers)


@pytest.mark.parametrize("name,content", [("missing", None), ("unread", b"not a header"),
                                         ("x" * 41, None)])
def test_pseudopotential_metadata_never_guesses_missing_or_unread_valence(tmp_path, name, content):
    from myrmidon.engines.mimic.pseudopotentials import pseudopotential_metadata

    if content is not None:
        (tmp_path / name).write_bytes(content)
    read = pseudopotential_metadata(name, library=tmp_path)
    assert read.value is None and read.unread


def test_pp_resolution_uses_one_library_then_actual_local_file_and_refreshes_hash(
        tmp_path, pp_headers):
    from myrmidon.engines.mimic.pseudopotentials import pseudopotential_metadata

    chosen, lower, run = (tmp_path / n for n in ("chosen", "lower", "run"))
    for directory in (chosen, lower, run):
        directory.mkdir()
    normal = (pp_headers / "C_MT_BLYP").read_bytes()
    cap = (pp_headers / "C_CAP_BLYP_KOMIN").read_bytes()
    (lower / "species").write_bytes(normal)
    (run / "species").write_bytes(cap)
    env = {"CPMD_PP_LIBRARY_PATH": str(chosen), "PP_LIBRARY_PATH": str(lower)}
    local = pseudopotential_metadata("species", run, environ=env).value
    assert (local["path"], local["valence"], local["resolution"]) == (
        str(run / "species"), 1, "local")
    (chosen / "species").write_bytes(normal)
    first = pseudopotential_metadata("species", run, environ=env).value
    assert (first["path"], first["valence"], first["resolution"]) == (
        str(chosen / "species"), 4, "library")
    (chosen / "species").write_bytes(normal + b"\n")
    fresh = pseudopotential_metadata("species", run, environ=env).value
    assert fresh["sha256"] != first["sha256"] and fresh["valence"] == first["valence"]


@pytest.mark.parametrize("boundaries,carbon", [({}, "-"), ({"C": "C_CAP_BLYP_KOMIN"},
                                                         "C_CAP_BLYP_KOMIN")])
def test_boundary_table_preserves_native_species_forms(boundaries, carbon):
    from myrmidon.engines.mimic.pseudopotentials import pp_table

    table = pp_table({"pseudopotentials": "MT_BLYP", "pseudopotential_lmax": {"H": "S", "C": "P"},
                      "pseudopotential_boundaries": boundaries})
    assert table.splitlines() == ["H H_MT_BLYP - KLEINMAN-BYLANDER S -",
                                 f"C C_MT_BLYP {carbon} KLEINMAN-BYLANDER P -"]
