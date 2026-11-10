from pathlib import Path

import pytest

from myrmidon.core.tool import REGISTRY

FIXTURES = Path(__file__).parents[2] / "fixtures"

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


COUPLED = ("&MIMIC\nPATHS\n1\n/tmp/x\nBOX\n 30 30 30\n&END\n"
           "&CPMD\nMIMIC\nMAXSTEP\n 5\n&END\n&SYSTEM\nCHARGE\n 0\n&END\n")

# (a CPMD input as written, the check that ran, the finding it raises, the group it lands
# in). What CPMD's own reader refuses (MULTIPLICITY without LSD) is CPMD's to say.
CPMD_GATES = [
    # QM atoms with no vacuum around them segfault in the short-range coupling, silently
    (TIGHT_CELL_INPUT, "qm_cell", "QM_CELL_NO_VACUUM", "blocking"),
    # a keyword CPMD does not read is run without; one no owner decides is outside the checks
    (COUPLED.replace("MAXSTEP", "MAXSTPE"), "keywords", "CPMD_KEYWORD_UNKNOWN", "advisory"),
    (COUPLED.replace("&SYSTEM\n", "&SYSTEM\nSTRESS TENSOR\n 1\n"), "keywords",
     "CPMD_KEYWORD_OUT_OF_SCOPE", "advisory"),
    # sulfur under a library of light elements: CPMD would stop with ECPFILE NOT FOUND
    (COUPLED + "&ATOMS\n*S_MT_BLYP.psp KLEINMAN-BYLANDER\n LMAX=P\n 1\n 0.0 0.0 0.0\n&END\n",
     "pseudopotentials", "QM_ELEMENT_NOT_COVERED", "blocking"),
]




@pytest.mark.parametrize("text,check,finding,group", CPMD_GATES)
def test_a_cpmd_input_cpmd_would_reject_is_said_before_it_runs(ws_ctx, monkeypatch, text,
                                                              check, finding, group):
    monkeypatch.setenv("PP_LIBRARY_PATH", str(FIXTURES / "cpmd" / "pp_library"))
    stage = ws_ctx.workspace.stage("qmmm")
    (stage / "run.inp").write_text(text)
    (stage / "run.inp.myrmidon.json").write_text('{"multiplicity": 1}')
    report = REGISTRY.call("file_check", ws_ctx, {"path": "01_qmmm/run.inp"})
    assert (report.file_kind, finding in {w.id for w in report.findings},
            report.ok) == ("cpmd", True, group != "blocking")
