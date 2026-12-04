from pathlib import Path

import pytest

from myrmidon.engines.mimic.cpmd_deck import keyword_value, set_keyword, value_line
from myrmidon.engines.mimic.cpmd_input import (
    apply_method,
    parse_cpmd,
    qm_geometry,
    render_cpmd,
    set_spin,
)

FIXTURES = Path(__file__).parents[3] / "fixtures"
SECTIONS = {"CPMD": [" TEMPERATURE RAMP", "  500. 300. 30.", " MAXSTEP", "  1000"]}


# (a keyword, the value its line carries): a keyword is read by its whole words
@pytest.mark.parametrize("keyword,value", [("&CPMD/TEMPERATURE RAMP", "500. 300. 30."),
                                           ("&CPMD/TEMPERATURE", None),
                                           ("&CPMD/MAXSTEP", "1000")])
def test_a_cpmd_keyword_is_read_by_its_whole_words(keyword, value):
    assert keyword_value(SECTIONS, keyword) == value


CPMD_SAMPLE = """\
&CPMD
MIMIC
MOLECULAR DYNAMICS BO
&END

&MIMIC
PATHS
1
/tmp/run
BOX
  30.0 30.0 30.0
&END

&SYSTEM
CHARGE
  0
&END
"""


@pytest.mark.parametrize("section,keyword,value", [("SYSTEM", "CHARGE", "0"),
                                                   ("MIMIC", "PATHS", "1"),
                                                   ("CPMD", "MAXSTEP", None)])
def test_a_keywords_value_is_read_from_its_section(section, keyword, value):
    assert value_line(parse_cpmd(CPMD_SAMPLE), section, keyword) == value


def test_a_keyword_set_and_rendered_reads_back_as_set():
    sections = set_keyword(parse_cpmd(CPMD_SAMPLE), "SYSTEM", "CHARGE", "-1")
    sections = set_keyword(sections, "SYSTEM", "MULTIPLICITY", "2")
    again = parse_cpmd(render_cpmd(sections))
    assert (value_line(again, "SYSTEM", "CHARGE"), value_line(again, "SYSTEM", "MULTIPLICITY")
            ) == ("-1", "2")


TIGHT_CELL_INPUT = """\
&MIMIC
PATHS
1
/tmp/x
BOX
 30 30 30
&END
&CPMD
MIMIC
MAXSTEP
 5
&END
&SYSTEM
CELL
 5.3 1.5 0.8 0.0 0.0 0.0
CHARGE
 0
&END
&ATOMS
*C_MT_BLYP KLEINMAN-BYLANDER
 LMAX=P
 2
 20.98 19.77 21.52
 26.32 27.53 25.79
&END
"""


def test_a_relative_qm_cell_is_read_against_its_first_edge():
    geom = qm_geometry(parse_cpmd(TIGHT_CELL_INPUT)).value
    assert (geom["n_atoms"], geom["cell_bohr"], geom["min_vacuum_bohr"] < 0.1) == (
        2, [5.3, 7.95, 4.24], True)


ABSOLUTE = TIGHT_CELL_INPUT.replace("CELL\n 5.3 1.5 0.8", "CELL ABSOLUTE\n 20.0 20.0 20.0")


# (the input, the first cell edge in bohr): an absolute cell as written, in angstrom converted
@pytest.mark.parametrize("text,edge", [(ABSOLUTE, 20.0),
                                       (ABSOLUTE.replace("&SYSTEM\n", "&SYSTEM\nANGSTROM\n"),
                                        37.79)])
def test_an_absolute_qm_cell_is_read_in_its_unit(text, edge):
    assert qm_geometry(parse_cpmd(text)).value["cell_bohr"][0] == pytest.approx(edge, abs=0.01)


#: a real staged MiMiC run: the system input the QM selection made, each stage's method and
#: the input it ran with
STAGES = FIXTURES / "mimic_stages"


def _lines(text):
    return {k: [x.strip() for x in v if x.strip()] for k, v in parse_cpmd(text).items()}


@pytest.mark.parametrize("stage", ["nve_test", "heating", "production"])
def test_a_stage_input_is_its_method_on_the_system_made_once(stage):
    """What a staged run changes between stages is the method, never the system."""
    made = set_spin(apply_method(parse_cpmd((STAGES / "system_from_prepqm.inp").read_text()),
                                 parse_cpmd((STAGES / f"{stage}_method.inp").read_text())), 0, 1)
    assert _lines(render_cpmd(made)) == _lines((STAGES / f"{stage}_run_real.inp").read_text())


CPMD_FM_BASE = """\
&MIMIC
PATHS
    1
/tmp/original
BOX
 30 30 30
OVERLAPS
    1
    2 5 1 1
&END
&CPMD
MIMIC
MOLECULAR DYNAMICS BO
&END
&SYSTEM
CUTOFF
 70.
&END
&ATOMS
*C_MT_BLYP KLEINMAN-BYLANDER
 LMAX=P
 1
 1.0 1.0 1.0
&END
"""


def test_a_coupled_input_is_pointed_at_its_run_directory():
    from myrmidon.engines.mimic.cpmd_input import set_paths

    moved = render_cpmd(set_paths(parse_cpmd(CPMD_FM_BASE), "/scratch/window1"))
    assert ("/scratch/window1" in moved, "/tmp/original" in moved) == (True, False)


def test_the_path_row_is_written_from_its_first_column():
    """CPMD reads the PATHS row whole and MiMiC trims it only on the right: an indented row is
    a path that does not exist (recorded prepqm input, tests/fixtures/mimicpy)."""
    from myrmidon.engines.mimic.cpmd_input import set_paths

    text = (FIXTURES / "mimicpy" / "prepqm_acetone.inp").read_text()
    rows = render_cpmd(set_paths(parse_cpmd(text), "/scratch/run")).splitlines()
    at = next(i for i, row in enumerate(rows) if row.strip() == "PATHS")
    assert rows[at + 1:at + 3] == ["  1", "/scratch/run"]


@pytest.mark.parametrize("value", ["bad", "", "nan", "inf"])
def test_unread_first_number_retains_the_maxstep_row(value):
    from myrmidon.engines.mimic.cpmd_input import _first_number

    reading = _first_number(value)
    assert reading.value is None
    assert reading.unread[0].first_row == value
    assert reading.unread[0].section == "&CPMD/MAXSTEP"


@pytest.mark.parametrize("value", ["bad", ""])
def test_unread_scf_limit_is_visible_in_input_findings(value):
    from myrmidon.core.observation import Observation, model_view
    from myrmidon.engines.mimic.cpmd_input import cpmd_findings
    from myrmidon.knowledge.catalog import load

    sections = parse_cpmd(f"&CPMD\n WAVEFUNCTION OPTIMIZATION\n MAXSTEP\n {value}\n&END\n")
    findings = cpmd_findings(sections, load("cpmd"), source="run.inp")
    shown = model_view(Observation(ok=True, summary="checked", findings=findings))
    unread = next(f for f in shown["findings"] if f["id"] == "READER_DATA_UNREAD")
    assert unread["details"]["file"] == "run.inp"
    assert unread["details"].get("first_row", "") == value
    assert unread["details"]["reason"] == "expected a finite number"
    assert unread["details"]["count"] == 1
    assert "CPMD_SCF_LIMIT_TOO_LOW" not in {f.id for f in findings}


@pytest.mark.parametrize("cell", ["bad 20 20", "20 20", "nan 20 20"])
def test_unread_qm_cell_is_distinct_from_absent_geometry(cell):
    sections = parse_cpmd("&SYSTEM\n CELL ABSOLUTE\n " + cell + "\n&END\n"
                          "&ATOMS\n*C_MT.psp\n LMAX=P\n 1\n 0.0 0.0 0.0\n&END\n")
    reading = qm_geometry(sections, source="run.inp")
    assert reading.value is None
    assert reading.unread[0].section == "&SYSTEM/CELL"
    assert reading.findings("system")[0].details["file"] == "run.inp"
    assert not qm_geometry({}).unread


@pytest.mark.parametrize("rows,count", [
    (["1 2 3", "bad 4 5"], 2),
    (["1 2 3"], 2),
    (["1 2 3", "4 5 6"], 1),
    (["1 2 nan"], 1),
])
def test_incomplete_coordinates_cannot_understate_qm_extent(rows, count):
    sections = {"SYSTEM": ["CELL ABSOLUTE", "20 20 20"],
                "ATOMS": ["*C.psp", " LMAX=P", str(count), *rows]}
    read = qm_geometry(sections, source="run.inp")
    assert read.value is None
    assert read.unread
    assert all(f.details["file"] == "run.inp" for f in read.findings("inputs"))


def test_coordinate_numbers_are_read_by_declared_atom_count():
    sections = {"SYSTEM": ["CELL ABSOLUTE", "20 20 20"],
                "ATOMS": ["*C.psp", " LMAX=P", "2 # atoms", "# coordinates",
                          "1 +2 3e0", "4 5 6 # final"]}
    read = qm_geometry(sections)
    assert not read.unread
    assert read.value["n_atoms"] == 2
    assert read.value["extent_bohr"] == [3, 3, 3]


@pytest.mark.parametrize("block", [
    ["*C.psp", "LMAX=P", "bad", "0 0 0"],
    ["*C.psp", "LMAX=P", "-1"],
    ["*C.psp", "unknown option", "1", "0 0 0"],
])
def test_unread_species_header_is_not_checked_empty_geometry(block):
    read = qm_geometry({"SYSTEM": ["CELL ABSOLUTE", "20 20 20"], "ATOMS": block})
    assert read.value is None
    assert read.unread


def test_coordinates_are_counted_separately_for_each_species():
    read = qm_geometry({"SYSTEM": ["CELL ABSOLUTE", "20 20 20"],
                        "ATOMS": ["*C.psp", "LMAX=P", "1", "0 0 0", "",
                                  "*H.psp", "LMAX=S", "1", "2 3 4"]})
    assert not read.unread
    assert read.value["n_atoms"] == 2
    assert read.value["extent_bohr"] == [2, 3, 4]


@pytest.mark.parametrize("cell,symmetry,extra,valid", [
    ("20.512345 1.1 0.9 0 0 0", "0", [], True),
    ("20.5 1.1 0.9 0.1 0 0", "0", [], False),
    ("20.5 1.1 0.9 0 0 0", "1", [], False),
    ("20.5 1.1 0.9 0 0 0", "6", [], False),
    ("20.5 1.1 0.9 0 0 0", "8", [], False),
    ("20.5 1.1 0.9 0 0 0", "", [], False),
    ("20.5 1.1 0.9 0 0 0", "0", ["CELL", "30 1 1 0 0 0"], False),
    ("20.5 1.1 0.9 0 0 0", "0", ["SYMMETRY", "0"], False),
])
def test_exact_native_cell_preserves_dimensions_and_refuses_cosines(cell, symmetry, extra, valid):
    from pathlib import Path

    from myrmidon.engines.mimic.cpmd_input import parse_cpmd, qm_geometry

    path = Path(__file__).parents[3] / "fixtures/cpmd/native_state.inp"
    text = path.read_text().replace("20.5 1.1 0.9 0.0 0.0 0.0", cell)
    text = text.replace(" SYMMETRY\n  0", " SYMMETRY\n  " + symmetry)
    sections = parse_cpmd(text)
    sections["SYSTEM"].extend(extra)
    result = qm_geometry(sections, exact=True)
    assert (result.value is not None, bool(result.unread)) == (valid, not valid)
    assert ((result.value or {}).get("cell_bohr") or []) == [
        20.512345, 20.512345 * 1.1, 20.512345 * .9] * valid


@pytest.mark.parametrize("text,valid", [
    ("&CPMD\nMIMIC\n&END\n", True),
    ("&CPMD\nMIMIC\n&END\n&CPMD\n&END\n", False),
    ("&MIMIC\n&CPMD\n&END\n", False),
    ("&SYSTEM\nCELL\n1 1 1\n", False),
    ("&END\n", False),
])
def test_native_state_sections_refuse_ambiguous_structure(text, valid):
    from contextlib import nullcontext

    with nullcontext() if valid else pytest.raises(ValueError):
        assert parse_cpmd(text, unique=True)["CPMD"] == ["MIMIC"]


# (a section of a CPMD input; the catalog statuses of its keywords). A block's body and a
# keyword's value lines are its own, never keywords of the section.
@pytest.mark.parametrize("text, statuses", [
    ("&VDW\n EMPIRICAL CORRECTION\n  VDW PARAMETERS\n   ALL DFT-D2\n END EMPIRICAL CORRECTION\n"
     "&END\n", ["out_of_scope"]),
    ("&CPMD\n NOSE IONS LOCAL\n  2\n  300. 3000. 1 10\n  300. 3000. 11 20\n&END\n",
     ["known"]),
    ("&CPMD\n TIMESTEPS IONS\n  4\n&END\n", ["unknown"]),
    ("&EXTE\n ANY KEYWORD\n  1\n&END\n", ["unverified"]),
    ("&ATOMS\n*C_MT_BLYP.psp\n LMAX=P\n 1\n 0. 0. 0.\n&END\n", []),
], ids=["vdw_block", "multi_line_value", "parsed_section_unknown", "unindexed_section",
        "atoms_species"])
def test_every_section_is_checked_against_the_catalog_keyword_by_keyword(text, statuses):
    from myrmidon.engines.mimic.cpmd_input import keyword_status
    from myrmidon.knowledge.catalog import load

    assert [k["status"] for k in keyword_status(parse_cpmd(text), load("cpmd"))] == statuses


CHECKED = ("&MIMIC\nPATHS\n1\n/tmp/x\nBOX\n 30 30 30\n&END\n&CPMD\nMIMIC\nMAXSTEP\n 5\n&END\n"
           "&SYSTEM\nCELL\n 20.0 1.0 1.0 0.0 0.0 0.0\nCHARGE\n 0\n&END\n"
           "&ATOMS\n*C_MT_BLYP KLEINMAN-BYLANDER\n LMAX=P\n 2\n 10.0 10.0 10.0\n"
           " 12.0 12.0 12.0\n&END\n")


# (a coupled CPMD input, the restart a call names; the findings it raises). The first row
# raises none. QM atoms with no vacuum around them segfault in the short-range coupling with
# nothing that names the cause (tests/fixtures/cpmd/segfault_tight_cell.err); a keyword CPMD
# does not read is run without, one no owner decides is outside the checks. A wavefunction
# optimisation, by either spelling, and a PROPERTIES run take no MD step: neither is told
# its MAXSTEP is unset, and the first is held to the SCF iterations a MAXSTEP leaves it.
@pytest.mark.parametrize("text, restart_from, found", [
    (CHECKED, None, []),
    (TIGHT_CELL_INPUT, None, ["QM_CELL_NO_VACUUM"]),
    (CHECKED.replace(" 20.0 1.0", " 8.0 1.0"), None, ["QM_CELL_TIGHT"]),
    (CHECKED.replace("BOX\n 30 30 30\n", ""), None, ["MIMIC_BOX_MISSING"]),
    (CHECKED, "01_qmmm/RESTART.1", ["CPMD_RESTART_FILE_UNUSED"]),
    (CHECKED.replace(" 12.0 12.0 12.0\n", " 12.0 12.0 12.0\n CONSTRAINTS\n  RESTRAINTS\n"
                     "   1\n   DIST 1 2 3.0 0.1\n END CONSTRAINTS\n"), None,
     ["CPMD_RESTRAINTS_UNDER_MIMIC"]),
    (CHECKED.replace("MAXSTEP\n 5\n", ""), None, ["CPMD_MAXSTEP_UNSET"]),
    (CHECKED.replace("MAXSTEP\n 5\n", "MAXSTEP\n 5\nTIMESTEPS IONS\n 4\n"), None,
     ["CPMD_KEYWORD_UNKNOWN"]),
    (CHECKED.replace("&SYSTEM\n", "&SYSTEM\nSTRESS TENSOR\n 1\n"), None,
     ["CPMD_KEYWORD_OUT_OF_SCOPE"]),
    (CHECKED + "&EXTE\n ANY KEYWORD\n  1\n&END\n", None, ["CPMD_KEYWORD_UNVERIFIED"]),
    (CHECKED.replace("MAXSTEP\n 5\n", "OPTIMIZE WAVEFUNCTION\n"), None, []),
    (CHECKED.replace("MAXSTEP\n 5\n", "WAVEFUNCTION OPTIMIZATION\n"), None, []),
    (CHECKED.replace("MAXSTEP\n", "OPTIMIZE WAVEFUNCTION\nMAXSTEP\n"), None,
     ["CPMD_SCF_LIMIT_TOO_LOW"]),
    (CHECKED.replace("MAXSTEP\n 5\n", "PROPERTIES\n"), None, ["CPMD_KEYWORD_OUT_OF_SCOPE"]),
], ids=["clean", "no_vacuum", "tight_cell", "no_box", "restart_unused", "restraints",
        "maxstep_unset", "unknown_keyword", "out_of_scope_keyword", "unverified_section",
        "optimisation_without_maxstep", "optimisation_by_its_alias", "optimisation_scf_limit",
        "properties_without_maxstep"])
def test_what_cpmd_does_silently_with_an_input_is_said_before_it_runs(text, restart_from, found):
    from myrmidon.engines.mimic.cpmd_input import cpmd_findings
    from myrmidon.knowledge.catalog import load

    assert [f.id for f in cpmd_findings(parse_cpmd(text), load("cpmd"), restart_from)] == found
