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


# (the deck's species, its LMAX line, its FUNCTIONAL under the XC driver; whether a decision
# accepts the mismatch) -> what refuses it before submission. CPMD's lread reads the one letter
# after LMAX's '=' and ignores a LOC above LMAX; a Goedecker header's LMAX is the one run.
@pytest.mark.parametrize("species,channel,functional,accepted,refused", [
    ("C_MT_BLYP.psp", "LMAX=P", "GGA_XC_BLYP", False, []),
    ("C_MT_BLYP.psp", "LMAX=F", "GGA_XC_BLYP", False, ["QM_PP_LMAX_EXCEEDS_CHANNELS"]),
    ("C_MT_BLYP.psp", "3 -1 -1", "GGA_XC_BLYP", False, ["QM_PP_LMAX_EXCEEDS_CHANNELS"]),
    ("H_MT_BLYP.psp", "LMAX=D", "GGA_XC_BLYP", False, ["QM_PP_LMAX_EXCEEDS_CHANNELS"]),
    ("C_MT_BLYP.psp", "LMAX = F", "GGA_XC_BLYP", False, ["QM_PP_LMAX_REQUIRED"]),
    ("C_MT_BLYP.psp", "LMAX=p", "GGA_XC_BLYP", False, ["QM_PP_LMAX_REQUIRED"]),
    ("C_MT_BLYP.psp", "LMAX=P LOC=F", "GGA_XC_BLYP", False, []),
    ("C_CAP_BLYP_KOMIN", "LMAX=F", "GGA_XC_BLYP", False, []),
    ("C_MT_BLYP.psp", "LMAX=P", "GGA_XC_PBE", False, ["QM_PP_XC_MISMATCH"]),
    ("C_MT_BLYP.psp", "LMAX=P", "GGA_XC_PBE", True, []),
])
def test_a_decks_species_cpmd_cannot_run_refuse_before_submission(
        pp_potentials, species, channel, functional, accepted, refused):
    from myrmidon.engines.mimic.cpmd_input import parse_cpmd
    from myrmidon.engines.mimic.input_validation import deck_findings
    from myrmidon.engines.mimic.pp_library import read_potential

    sha = read_potential(pp_potentials / species).value["sha256"]
    sections = parse_cpmd(f"&DFT\n XC_DRIVER\n FUNCTIONAL {functional}\n&END\n&ATOMS\n"
                          f"*{species} KLEINMAN-BYLANDER\n {channel}\n 1\n 0.0 0.0 0.0\n&END\n")
    decided = {(functional, species, sha)} if accepted else set()
    assert [f.id for f in deck_findings(sections, None, pp_potentials, decided)] == refused
