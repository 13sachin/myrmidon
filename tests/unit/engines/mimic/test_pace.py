"""Pace readers retain unavailable or malformed source data."""

import pytest

from myrmidon.engines.mimic.pace import cpmd_pace
from myrmidon.execution.backend import Resources


def test_missing_output_has_unread_evidence(tmp_path):
    log = tmp_path / "missing.out"
    pace, findings = cpmd_pace(log, tmp_path / "run.inp", Resources(), "here")
    assert pace is None
    assert findings[0].id == "READER_DATA_UNREAD"
    assert findings[0].details["file"] == str(log)


def test_missing_input_preserves_timing_and_file_evidence(tmp_path):
    log, inp = tmp_path / "run.out", tmp_path / "missing.inp"
    log.write_text("1 300.0 -10.0 -9.0 0.0 bad\n")
    pace, findings = cpmd_pace(log, inp, Resources(), "here")
    assert pace is None
    assert {f.details["file"] for f in findings} == {str(log), str(inp)}


def test_malformed_cutoff_has_unread_evidence_on_retained_pace(tmp_path):
    log, inp = tmp_path / "run.out", tmp_path / "run.inp"
    log.write_text("1 300.0 -10.0 -9.0 0.0 2.0\n")
    inp.write_text("&SYSTEM\n CELL ABSOLUTE\n 20 20 20\n CUTOFF\n 8.0.0\n&END\n"
                   "&ATOMS\n*H_MT_BLYP.psp\n LMAX=S\n 2\n 0.0 0.0 0.0\n 1.0 0.0 0.0\n&END\n")
    pace, findings = cpmd_pace(log, inp, Resources(), "here")
    assert pace.cutoff_ry is None
    assert pace.findings == findings
    assert findings[0].details["first_row"] == "8.0.0"
    assert findings[0].details["file"] == str(inp)


@pytest.fixture
def timed_input(tmp_path):
    log, inp = tmp_path / "cpmd.out", tmp_path / "run.inp"
    inp.write_text("&SYSTEM\n CELL ABSOLUTE\n 20 20 20\n CUTOFF\n 80\n&END\n"
                   "&ATOMS\n*H_MT_BLYP.psp\n LMAX=S\n 2\n 0.0 0.0 0.0\n 1.0 0.0 0.0\n&END\n")
    return log, inp


@pytest.mark.parametrize("suffix", ["", "2 300.0 -10.0 -9.0 0.0 2.0"])
def test_cpmd_pace_retains_unread_timing_with_or_without_a_rate(timed_input, suffix):
    log, inp = timed_input
    log.write_text("1 300.0 -10.0 -9.0 0.0 bad\n" + suffix)
    _, findings = cpmd_pace(log, inp, Resources(ntasks=1), "here")
    assert findings[0].details["file"] == str(log)


def test_cpmd_pace_uses_the_readable_time_per_step(timed_input):
    log, inp = timed_input
    log.write_text("1 300.0 -10.0 -9.0 0.0 bad\n2 300.0 -10.0 -9.0 0.0 2.0")
    pace, _ = cpmd_pace(log, inp, Resources(ntasks=1), "here")
    assert pace.s_per_step == 2.0


def test_cpmd_pace_is_unavailable_when_every_timing_is_unread(timed_input):
    log, inp = timed_input
    log.write_text("1 300.0 -10.0 -9.0 0.0 bad\n")
    pace, _ = cpmd_pace(log, inp, Resources(ntasks=1), "here")
    assert pace is None


def test_timing_evidence_survives_an_unread_run_input(tmp_path):
    from myrmidon.engines.mimic.pace import cpmd_pace

    log = tmp_path / "cpmd.out"
    log.write_text("1 300.0 -10.0 -9.0 0.0 bad\n")
    pace, findings = cpmd_pace(log, tmp_path / "missing.inp", Resources(), "here")
    assert pace is None
    assert any(f.details.get("section") == "MD step timing" for f in findings)




# (the species the launch checked, kept beside the run input; the charge it states) -> the
# electrons the measured step is keyed on; no checked species, none
@pytest.mark.parametrize("species,charge,electrons", [
    ([{"name": "H_MT_BLYP.psp", "count": 2, "metadata": {"valence": 1}}], "", 2),
    ([{"name": "H_MT_BLYP.psp", "count": 2, "metadata": {"valence": 1}}], " CHARGE\n 1\n", 1),
    (None, "", None),
])
def test_a_measured_step_is_keyed_on_its_runs_electrons_cell_and_cutoff(timed_input, species,
                                                                        charge, electrons):
    import json

    log, inp = timed_input
    inp.write_text(inp.read_text().replace("&END\n&ATOMS", f"{charge}&END\n&DFT\n FUNCTIONAL "
                                           "GGA_XC_BLYP\n&END\n&ATOMS", 1))
    if species is not None:
        (inp.parent / (inp.name + ".myrmidon.json")).write_text(
            json.dumps({"written_by": "inputset_apply", "inputset": "cpmd.dynamics",
                        "pseudopotentials": species}))
    log.write_text("1 300.0 -10.0 -9.0 0.0 2.0\n")
    pace, _ = cpmd_pace(log, inp, Resources(ntasks=1), "here")
    assert (pace.functional, pace.n_electrons, pace.qm_box_volume_bohr3, pace.cutoff_ry) == (
        "GGA_XC_BLYP", electrons, 8000.0, 80.0)
