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
    pace = stopped_pace(_log(tmp_path, text), Resources(ntasks=48, walltime_min=10), "here")
    assert (pace.atoms, pace.cores, round(pace.ns_per_day, 2)) == (33506, 48, 7.2)


def test_a_minimisation_stopped_at_its_walltime_has_no_pace(tmp_path):
    """Its "Time" counts steps."""
    text = ("There are: 33506 Atoms\nInput Parameters:\n   integrator                     = steep\n"
            + BLOCK.format(0, 0.0) + BLOCK.format(10995, 10995.0))
    assert stopped_pace(_log(tmp_path, text), Resources(ntasks=48, walltime_min=10),
                        "here") is None
