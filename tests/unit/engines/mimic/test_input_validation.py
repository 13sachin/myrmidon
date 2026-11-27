from dataclasses import replace
from pathlib import Path

import pytest

from myrmidon.engines.mimic.input_validation import coupled_findings

FIXTURES = Path(__file__).parents[3] / "fixtures"
PREPQM = FIXTURES / "mimicpy"



def test_what_a_selection_wrote_is_no_stages_input_until_its_spin_is_settled(ws_ctx, engine):
    """prepqm's input carries no confirmed multiplicity: a run on it is refused."""
    stage = ws_ctx.workspace.stage("qmmm")
    (stage / "cpmd.inp").write_text((PREPQM / "prepqm_sel_act.inp").read_text())
    (stage / "mimic.tpr").write_text("run input\n")
    found, _ = coupled_findings(replace(ws_ctx, process=engine), "01_qmmm/cpmd.inp",
                                "01_qmmm/mimic.tpr", None, None)
    assert "QM_MULTIPLICITY_UNCONFIRMED" in {w.id for w in found if w.severity == "block"}



@pytest.mark.parametrize("text", ["{", "[]"])
def test_unread_spin_review_is_visible_in_coupled_prechecks(ws_ctx, engine, text):
    from myrmidon.core.observation import Observation, model_view
    from myrmidon.engines.mimic.input_validation import _reviewed

    stage = ws_ctx.workspace.stage("qmmm")
    (stage / "cpmd.inp").write_text((PREPQM / "prepqm_sel_act.inp").read_text())
    (stage / "mimic.tpr").write_text("run input\n")
    side = stage / "cpmd.inp.myrmidon.json"
    side.write_text(text)
    reading = _reviewed(side)
    assert reading.value is False
    assert reading.unread[0].first_row == text
    found, _ = coupled_findings(replace(ws_ctx, process=engine), "01_qmmm/cpmd.inp",
                                "01_qmmm/mimic.tpr", None, None)
    view = model_view(Observation(ok=False, summary="checked", findings=found))
    unread = [f for f in view["findings"] if f["id"] == "READER_DATA_UNREAD"]
    assert unread[0]["details"]["file"] == "01_qmmm/cpmd.inp.myrmidon.json"



def test_absent_spin_review_is_unconfirmed_without_parse_failure(tmp_path):
    from myrmidon.engines.mimic.input_validation import _reviewed

    reading = _reviewed(tmp_path / "absent.json")
    assert reading.value is False and not reading.unread
