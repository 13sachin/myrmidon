"""Unread log evidence accompanies unavailable rates."""

import pytest

from myrmidon.engines.gromacs.pace import gromacs_pace, stopped_pace
from myrmidon.execution.backend import Resources


@pytest.mark.parametrize("reader", [gromacs_pace, stopped_pace])
def test_missing_log_has_unread_evidence(tmp_path, reader):
    log = tmp_path / "missing.log"
    pace, findings = reader(log, Resources(), "here")
    assert pace is None
    assert findings[0].id == "READER_DATA_UNREAD"
    assert findings[0].details["file"] == str(log)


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




@pytest.mark.parametrize("suffix", ["", "Performance: 100\n"])
def test_classical_pace_retains_unread_log_averages(tmp_path, suffix):
    text = ("There are: 1000 Atoms\nA V E R A G E S\nEnergies (kJ/mol)\n"
            f"{'Temperature':>15}\n{'bad':>15}\n\n")
    log = _log(tmp_path, text + suffix)
    _, findings = gromacs_pace(log, Resources(ntasks=2, walltime_min=10), "here")
    assert findings[0].details["file"] == str(log)


def test_a_classical_rate_carries_its_unread_averages(tmp_path):
    text = ("There are: 1000 Atoms\nA V E R A G E S\nEnergies (kJ/mol)\n"
            f"{'Temperature':>15}\n{'bad':>15}\n\nPerformance: 100\n")
    pace, findings = gromacs_pace(_log(tmp_path, text), Resources(ntasks=2), "here")
    assert pace.findings == findings


def test_classical_averages_without_performance_have_no_rate(tmp_path):
    text = ("There are: 1000 Atoms\nA V E R A G E S\nEnergies (kJ/mol)\n"
            f"{'Temperature':>15}\n{'bad':>15}\n\n")
    pace, _ = gromacs_pace(_log(tmp_path, text), Resources(), "here")
    assert pace is None
