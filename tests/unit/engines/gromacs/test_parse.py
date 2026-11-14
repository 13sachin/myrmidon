import pytest

from myrmidon.engines.gromacs.parse import parse_averages, run_facts, walltime_diagnosis


# (the run's integrator, what the walltime kill advises): a minimisation has no checkpoint
@pytest.mark.parametrize("integrator,advice", [("md", "continue_run"),
                                               ("steep", "writes no checkpoint")])
def test_a_run_killed_at_its_walltime_is_told_how_to_go_on(tmp_path, integrator, advice):
    text = f"   integrator                     = {integrator}\n   nsteps = 50000\n"
    log = tmp_path / "run.log"
    log.write_text(text)
    assert advice in walltime_diagnosis(log, text)


def _averages(values):
    return ("A V E R A G E S\nEnergies (kJ/mol)\n"
            + f"{'Temperature':>15}{'Pressure':>15}\n" + values + "\n\n")


@pytest.mark.parametrize("value", ["bad", "nan", "inf", ""])
def test_unread_average_preserves_other_columns_and_evidence(value):
    text = _averages(f"{'300':>15}{value:>15}")
    read = parse_averages(text)
    assert read.value == {"Temperature": 300}
    assert read.unread
    assert run_facts(text).unread == read.unread


def test_truncated_average_labels_are_not_checked_empty():
    read = parse_averages("A V E R A G E S\nEnergies (kJ/mol)\nTemperature")
    assert read.value == {}
    assert read.unread[0].first_row == "Temperature"
    assert not parse_averages("run in progress").unread


def test_failed_collection_keeps_unread_averages(ws_ctx):
    from types import SimpleNamespace

    from myrmidon.core.observation import JobState
    from myrmidon.engines.gromacs.collect import collect_run

    stage = ws_ctx.workspace.stage("run")
    log = stage / "md.log"
    log.write_text(_averages(f"{'300':>15}{'bad':>15}"))
    record = SimpleNamespace(job_id="job", label="run", meta={"deffnm": "md"},
                             spec=SimpleNamespace(cwd=str(stage), stderr="stderr"))
    obs = collect_run(ws_ctx, record, JobState.FAILED, 1)
    assert not obs.ok
    assert obs.findings[0].details["file"] == str(log)
