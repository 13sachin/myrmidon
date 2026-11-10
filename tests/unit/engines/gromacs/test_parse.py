import pytest

from myrmidon.engines.gromacs.parse import walltime_diagnosis


# (the run's integrator, what the walltime kill advises): a minimisation has no checkpoint
@pytest.mark.parametrize("integrator,advice", [("md", "continue_run"),
                                               ("steep", "writes no checkpoint")])
def test_a_run_killed_at_its_walltime_is_told_how_to_go_on(tmp_path, integrator, advice):
    text = f"   integrator                     = {integrator}\n   nsteps = 50000\n"
    log = tmp_path / "run.log"
    log.write_text(text)
    assert advice in walltime_diagnosis(log, text)
