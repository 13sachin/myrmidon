import pytest


@pytest.mark.parametrize("name,z,valence,code,potential,hint", [
    ("H_MT_BLYP.psp", 1, 1, 12, {"format": "numeric", "mesh": 511, "channels": ["S", "P"],
                                 "logscale": False}, None),
    ("H_MT_BLYP", 1, 1, 12, {"format": "numeric", "mesh": 511,
                             "channels": ["S", "P", "D", "F"], "logscale": False}, None),
    ("C_MT_BLYP.psp", 6, 4, 12, {"format": "numeric", "mesh": 615,
                                 "channels": ["S", "P", "D"], "logscale": False}, None),
    ("Mg_MT_BLYP_SEMI.psp", 12, 10, 12, {"format": "numeric", "mesh": 655,
                                         "channels": ["S", "P", "D"], "logscale": False}, "P"),
    ("O_MT_BLYP", 8, 6, 12, {"format": "numeric", "mesh": 146,
                             "channels": ["S", "P", "D", "F"], "logscale": False}, None),
    ("C_CAP_BLYP_KOMIN", 6, 1, 12, {"format": "goedecker", "lmax": "P", "lines_unread": 1,
                                    "projectors": [{"channel": "S", "rcnl": 0.512, "npro": 1}]},
     None),
])
def test_a_recorded_potential_is_read_as_cpmd_reads_it(pp_potentials, name, z, valence, code,
                                                       potential, hint):
    from myrmidon.engines.mimic.pp_library import read_potential

    read = read_potential(pp_potentials / name)
    assert not read.unread
    record = read.value
    assert (record["atomic_number"], record["valence"], record["xc_code"]) == (z, valence, code)
    assert record["xc_alpha"] == pytest.approx(2 / 3, abs=1e-5)
    assert record["potential"] == potential and record["info_lmax"] == hint


def test_the_index_lists_every_file_in_order_and_says_why_one_is_unread(pp_potentials):
    from myrmidon.engines.mimic.pp_library import index_library, name_variants

    index = index_library(pp_potentials).value
    assert list(index["records"]) == sorted(index["records"])
    assert "NORMCONSERVING CAR" in index["unread"]["C_GIA_DUM_AN_BLYP"]
    assert "README.md" in index["unread"]
    assert name_variants(index, "C_MT_BLYP") == ["C_MT_BLYP", "C_MT_BLYP.psp"]
    assert name_variants(index, "Mg_MT_BLYP_SEMI") == ["Mg_MT_BLYP_SEMI.psp"]
    assert (index["records"]["C_MT_BLYP"]["sha256"]
            != index["records"]["C_MT_BLYP.psp"]["sha256"])


@pytest.mark.parametrize("content,reason", [
    ("&ATOM\n Z = 6\n ZV = 4\n XC = 1312 .666667\n TYPE = NORMCONSERVING NUMERIC\n&END\n",
     "no &ATOM and &POTENTIAL"),
    ("&ATOM\n Z = 6\n ZV = 4\n XC = 1312 .666667\n TYPE = NORMCONSERVING NUMERIC\n&END\n"
     "&POTENTIAL\n 3\n 0.1 1.0 2.0\n 0.2 1.0 2.0\n&END\n", "mesh states 3 rows, 2 present"),
    ("&ATOM\n Z = 6\n ZV = 4\n XC = 1312 .666667\n TYPE = NORMCONSERVING NUMERIC\n&END\n"
     "&POTENTIAL\n 2\n 0.1 1.0 2.0\n 0.2 1.0\n&END\n", "different or too few columns"),
])
def test_a_potential_cpmd_would_stop_on_is_unread_with_its_reason(tmp_path, content, reason):
    from myrmidon.engines.mimic.pp_library import read_potential

    (tmp_path / "X").write_text(content)
    read = read_potential(tmp_path / "X")
    assert read.value is None and reason in read.unread[0].reason
