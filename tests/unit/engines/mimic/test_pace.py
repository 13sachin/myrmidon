"""Pace readers retain unavailable or malformed source data."""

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
