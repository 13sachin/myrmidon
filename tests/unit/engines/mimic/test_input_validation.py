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


COUPLED = ("&MIMIC\nPATHS\n1\n/tmp/x\nBOX\n 30 30 30\n&END\n&CPMD\nMIMIC\nMAXSTEP\n 5\n&END\n"
           "&SYSTEM\nCHARGE\n 0\n&END\n")
#: what a coupled input lacks that CPMD or MiMiC stops on, or runs otherwise than meant
COUPLED_GATES = {"CPMD_NO_MIMIC_SECTION", "MIMIC_PATHS_MISSING", "QM_CHARGE_MISSING",
                 "CPMD_GEOFILE_WITHOUT_GEOMETRY", "QM_ELEMENT_NOT_COVERED"}


# (a coupled run's CPMD input, whether a restart is named; what stops it). A RESTART ... GEOFILE
# run with no GEOMETRY to read stops in GEOFILE with DO NOT READ OLD COORDINATES
# (tests/fixtures/cpmd/geofile_without_geometry.LocalError.log); a species no library or run
# directory holds stops it with ECPFILE NOT FOUND.
@pytest.mark.parametrize("text, restart, refused", [
    (COUPLED, False, set()),
    (COUPLED.replace("&MIMIC\nPATHS\n1\n/tmp/x\nBOX\n 30 30 30\n&END\n", ""), False,
     {"CPMD_NO_MIMIC_SECTION"}),
    (COUPLED.replace("PATHS\n1\n/tmp/x\n", ""), False, {"MIMIC_PATHS_MISSING"}),
    (COUPLED.replace("CHARGE\n 0\n", ""), False, {"QM_CHARGE_MISSING"}),
    (COUPLED.replace("MAXSTEP", "RESTART COORDINATES WAVEFUNCTION GEOFILE\nMAXSTEP"), True,
     {"CPMD_GEOFILE_WITHOUT_GEOMETRY"}),
    (COUPLED + "&ATOMS\n*S_MT_BLYP.psp KLEINMAN-BYLANDER\n LMAX=P\n 1\n 0.0 0.0 0.0\n&END\n",
     False, {"QM_ELEMENT_NOT_COVERED"}),
], ids=["coupled", "no_mimic_section", "no_paths", "no_charge", "geofile_without_geometry",
        "species_not_in_library"])
def test_a_coupled_input_cpmd_would_stop_on_is_refused_before_submission(
        ws_ctx, engine, text, restart, refused):
    stage = ws_ctx.workspace.stage("qmmm")
    (stage / "cpmd.inp").write_text(text)
    (stage / "cpmd.inp.myrmidon.json").write_text('{"multiplicity": 1}')
    (stage / "mimic.tpr").write_text("run input\n")
    (stage / "RESTART.1").write_text("wavefunction\n")
    found, _ = coupled_findings(replace(ws_ctx, process=engine), "01_qmmm/cpmd.inp",
                                "01_qmmm/mimic.tpr", "01_qmmm/RESTART.1" if restart else None,
                                None)
    assert {f.id for f in found if f.severity == "block"} & COUPLED_GATES == refused


# (the reference pace the CPMD input states, the partner's compiled nstxout and nstfout) ->
# the finding a reference-force run is refused or told with
@pytest.mark.parametrize("pace,frames,forces,found", [
    ("10", "10", "0", []),
    ("10", "10", "10", []),
    ("10", "5", "0", ["FM_PACE_MISMATCH"]),
    ("10", "10", "1", ["FM_PACE_MISMATCH"]),
    (None, "5", "0", []),
    ("10", None, None, ["FM_PACE_UNREAD"]),
])
def test_reference_forces_fall_on_the_partners_frames(tmp_path, ctx, pace, frames, forces,
                                                      found):
    from myrmidon.engines.gromacs.run import sha256_cached, write_sidecar
    from myrmidon.engines.mimic.cpmd_input import parse_cpmd
    from myrmidon.engines.mimic.input_validation import reference_pace_findings

    tpr = tmp_path / "production.tpr"
    tpr.write_text("run input\n")
    compiled = {"integrator": "mimic", "nsteps": "1000", "dt": "0.001", "init-step": "0",
                "natoms": "10", "nstxout": frames, "nstfout": forces}
    write_sidecar(tpr, run_input={"sha256": sha256_cached(tpr),
                                  **{k: v for k, v in compiled.items() if v is not None}})
    deck = "&CPMD\n MIMIC\n" + (f" FORCE_MATCHING\n  {pace}\n" if pace else "") + "&END\n"

    assert [f.id for f in reference_pace_findings(ctx, parse_cpmd(deck), tpr)] == found
