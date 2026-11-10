from pathlib import Path

import pytest

from myrmidon.engines.mimic.cpmd_input import (
    apply_method,
    get_keyword,
    keyword_value,
    parse_cpmd,
    qm_geometry,
    render_cpmd,
    set_keyword,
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
    assert get_keyword(parse_cpmd(CPMD_SAMPLE)[section], keyword) == value


def test_a_keyword_set_and_rendered_reads_back_as_set():
    sections = parse_cpmd(CPMD_SAMPLE)
    sections["SYSTEM"] = set_keyword(sections["SYSTEM"], "CHARGE", "-1")
    sections["SYSTEM"] = set_keyword(sections["SYSTEM"], "MULTIPLICITY", "2")
    again = parse_cpmd(render_cpmd(sections))["SYSTEM"]
    assert (get_keyword(again, "CHARGE"), get_keyword(again, "MULTIPLICITY")) == ("-1", "2")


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
    geom = qm_geometry(parse_cpmd(TIGHT_CELL_INPUT))
    assert (geom["n_atoms"], geom["cell_bohr"], geom["min_vacuum_bohr"] < 0.1) == (
        2, [5.3, 7.95, 4.24], True)


ABSOLUTE = TIGHT_CELL_INPUT.replace("CELL\n 5.3 1.5 0.8", "CELL ABSOLUTE\n 20.0 20.0 20.0")


# (the input, the first cell edge in bohr): an absolute cell as written, in angstrom converted
@pytest.mark.parametrize("text,edge", [(ABSOLUTE, 20.0),
                                       (ABSOLUTE.replace("&SYSTEM\n", "&SYSTEM\nANGSTROM\n"),
                                        37.79)])
def test_an_absolute_qm_cell_is_read_in_its_unit(text, edge):
    assert qm_geometry(parse_cpmd(text))["cell_bohr"][0] == pytest.approx(edge, abs=0.01)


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
