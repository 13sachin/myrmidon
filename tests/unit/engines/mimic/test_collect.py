from dataclasses import replace
from pathlib import Path

from myrmidon.engines.mimic.collect import coupled_findings

PREPQM = Path(__file__).parents[3] / "fixtures" / "mimicpy"


def test_what_a_selection_wrote_is_no_stages_input_until_its_spin_is_settled(ws_ctx, engine):
    """prepqm's input carries no confirmed multiplicity: a run on it is refused."""
    stage = ws_ctx.workspace.stage("qmmm")
    (stage / "cpmd.inp").write_text((PREPQM / "prepqm_sel_act.inp").read_text())
    (stage / "mimic.tpr").write_text("run input\n")
    found, _ = coupled_findings(replace(ws_ctx, process=engine), "01_qmmm/cpmd.inp",
                                "01_qmmm/mimic.tpr", None, None)
    assert "QM_MULTIPLICITY_UNCONFIRMED" in {w.id for w in found if w.severity == "block"}
