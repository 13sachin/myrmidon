"""The MM partner of a coupled run, as a compiled seed's tpr states it."""

from pathlib import Path

import pytest

GROMACS = Path(__file__).parents[3] / "fixtures" / "gromacs"


# (the dump of the classical compiled seed's tpr, recorded; the refusal)
@pytest.mark.parametrize("dump, codes", [("dump_s_solvated.out", ["SEED_INTEGRATOR_COUPLED"]),
                                         ("dump_s_acetone.out", [])],
                         ids=["compiled_for_mimic", "compiled_for_md"])
def test_a_classical_compiled_seed_refuses_a_tpr_compiled_for_mimic(ws_ctx, dump, codes):
    from myrmidon.core.simulation import Stage, pin_file
    from myrmidon.engines.gromacs.partner import seed_findings

    ws_ctx.process.answer("gromacs", "dump", stdout=(GROMACS / dump).read_text())
    pin = pin_file(ws_ctx.workspace, "run.tpr", b"compiled")
    stage = Stage(name="supplied", kind="task", seed={"files": [
        {"source": "run.tpr", "destination": "run.tpr", "role": "tpr", "pin": pin.model_dump()}]})
    assert [f.id for f in seed_findings(ws_ctx, None, stage, None)
            if f.severity == "block"] == codes
