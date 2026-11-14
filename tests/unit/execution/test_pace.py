import pytest

from myrmidon.execution.backend import Resources
from myrmidon.execution.pace import stopped_pace

BLOCK = "           Step           Time\n          {:d}       {:.5f}\n"


def _log(tmp_path, text):
    log = tmp_path / "md.log"
    log.write_text(text)
    return log


# (the log of a run stopped at its 10-minute walltime on 48 cores): a fresh run's segment from
# zero; a continuation appended after its parent's log, its own segment only
PACES = [
    "There are: 33506 Atoms\n" + BLOCK.format(0, 0.0) + BLOCK.format(25000, 50.0),
    "There are: 33506 Atoms\n" + BLOCK.format(0, 0.0) + BLOCK.format(5000000, 10000.0)
    + "Reading checkpoint file md.cpt\n" + BLOCK.format(5000000, 10000.0)
    + BLOCK.format(5025000, 10050.0),
]


@pytest.mark.parametrize("text", PACES)
def test_a_run_stopped_at_its_walltime_measures_the_pace_its_retry_is_sized_from(
        tmp_path, text):
    pace, findings = stopped_pace(
        _log(tmp_path, text), Resources(ntasks=48, walltime_min=10), "here")
    assert (pace.atoms, pace.cores, round(pace.ns_per_day, 2)) == (33506, 48, 7.2)


def test_a_minimisation_stopped_at_its_walltime_has_no_pace(tmp_path):
    """Its "Time" counts steps."""
    text = ("There are: 33506 Atoms\nInput Parameters:\n   integrator                     = steep\n"
            + BLOCK.format(0, 0.0) + BLOCK.format(10995, 10995.0))
    assert stopped_pace(_log(tmp_path, text), Resources(ntasks=48, walltime_min=10),
                        "here") == (None, [])


@pytest.mark.parametrize("valid", [False, True])
def test_cpmd_pace_retains_unread_timing_with_or_without_a_rate(tmp_path, valid):
    from myrmidon.execution.pace import cpmd_pace, read_paces, record_pace
    from myrmidon.knowledge.stage import qm_walltime

    log, inp = tmp_path / "cpmd.out", tmp_path / "run.inp"
    log.write_text("1 300.0 -10.0 -9.0 0.0 bad\n" + (
        "2 300.0 -10.0 -9.0 0.0 2.0" if valid else ""))
    inp.write_text("&SYSTEM\n CELL ABSOLUTE\n 20 20 20\n CUTOFF\n 80\n&END\n"
                   "&ATOMS\n*H_MT_BLYP.psp\n LMAX=S\n 2\n 0.0 0.0 0.0\n 1.0 0.0 0.0\n&END\n")
    pace, findings = cpmd_pace(log, inp, Resources(ntasks=1), "here")
    assert findings[0].details["file"] == str(log)
    if not valid:
        assert pace is None
        return
    assert pace.s_per_step == 2.0
    record_pace(tmp_path, pace)
    cached = read_paces(tmp_path)
    assert cached[0].findings[0].details == findings[0].details
    _, why = qm_walltime(steps=10, qm_atoms=2, cutoff_ry=80, cores=1, paces=cached)
    assert "bad" in why


def test_timing_evidence_survives_an_unread_run_input(tmp_path):
    from myrmidon.execution.pace import cpmd_pace

    log = tmp_path / "cpmd.out"
    log.write_text("1 300.0 -10.0 -9.0 0.0 bad\n")
    pace, findings = cpmd_pace(log, tmp_path / "missing.inp", Resources(), "here")
    assert pace is None
    assert any(f.details.get("section") == "MD step timing" for f in findings)


@pytest.mark.parametrize("has_rate", [False, True])
def test_classical_pace_retains_unread_log_averages(tmp_path, has_rate):
    from myrmidon.execution.pace import gromacs_pace

    text = ("There are: 1000 Atoms\nA V E R A G E S\nEnergies (kJ/mol)\n"
            f"{'Temperature':>15}\n{'bad':>15}\n\n")
    if has_rate:
        text += "Performance: 100\n"
    log = _log(tmp_path, text)
    pace, findings = gromacs_pace(log, Resources(ntasks=2, walltime_min=10), "here")
    assert (pace is not None) is has_rate
    assert findings[0].details["file"] == str(log)
    if pace is not None:
        assert pace.findings == findings
