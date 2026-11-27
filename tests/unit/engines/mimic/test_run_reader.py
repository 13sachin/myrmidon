from pathlib import Path

import pytest

from myrmidon.engines.mimic.run_reader import diagnose_log

FIXTURES = Path(__file__).parents[3] / "fixtures"


DIAGNOSED = [
    ("cpmd/multiplicity_without_lsd.out", "cpmd/multiplicity_without_lsd.LocalError.log",
     "CPMD_ABORTED"),
    ("cpmd_singlepoint/unconverged.out", None, "CPMD_WAVEFUNCTION_NOT_CONVERGED"),
    ("cpmd/acetone_bomd_running.out", None, "CPMD_NOT_FINISHED"),
]


@pytest.mark.parametrize("log,local_error,code", DIAGNOSED)
def test_a_run_that_did_not_work_is_coded_by_what_stopped_it(ws_ctx, log, local_error, code):
    stage = ws_ctx.workspace.stage("qmmm")
    (stage / "cpmd.out").write_text((FIXTURES / log).read_text())
    if local_error:
        (stage / "LocalError-0-0-0.log").write_text((FIXTURES / local_error).read_text())
    assert diagnose_log(ws_ctx, stage / "cpmd.out").error.code == code
