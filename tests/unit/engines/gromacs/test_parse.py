from pathlib import Path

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
    from myrmidon.execution.backend import JobSpec

    stage = ws_ctx.workspace.stage("run")
    log = stage / "md.log"
    log.write_text(_averages(f"{'300':>15}{'bad':>15}"))
    record = SimpleNamespace(job_id="job", label="run", meta={"deffnm": "md"},
                             spec=JobSpec(argv=["gmx", "mdrun"], cwd=str(stage), stderr="stderr"))
    obs = collect_run(ws_ctx, record, JobState.FAILED, 1)
    assert not obs.ok
    assert obs.findings[0].details["file"] == str(log)


GMX = Path(__file__).parents[3] / "fixtures" / "gromacs"


def test_lincs_and_pressure_scaling_warnings_are_counted():
    from myrmidon.engines.gromacs.parse import warning_counts

    text = (GMX / "mdrun_settle_crash.err").read_text() + (
        GMX / "mdrun_pressure_scaling.log").read_text()
    assert warning_counts(text) == {"lincs_warnings": 2, "pressure_scaling_warnings": 3}


# (a fact of the parameters mdrun dumped into its log, its value): the step, the thermostat's
# reference temperature of its two groups, the barostat's reference pressure
INPUT_PARAMETERS = [("dt_ps", 0.002), ("ref_t_k", 300.0), ("ref_p_bar", 1.0)]


@pytest.mark.parametrize("fact,value", INPUT_PARAMETERS)
def test_the_run_parameters_are_read_from_mdruns_dump(fact, value):
    facts = run_facts((GMX / "mdrun_npt_input_parameters.log").read_text()).value
    assert facts[fact] == value


def test_a_run_without_a_barostat_states_no_reference_pressure():
    facts = run_facts((GMX / "mdrun_settle_crash.log").read_text()).value
    assert ("dt_ps" in facts, "ref_p_bar" in facts) == (True, False)


def test_the_log_alone_states_no_lincs_count():
    facts = run_facts((GMX / "mdrun_pressure_scaling.log").read_text()).value
    assert "lincs_warnings" not in facts


@pytest.mark.parametrize("old,new,valid", [
    ("unchanged", "unchanged", True),
    ("#molecules                     = 506", "#molecules                     = 0", False),
    ("#molecules                     = 506", "#molecules                     = 505", False),
    ("moltype              = 1", "moltype              = 7", False),
    ("atom[     1]={type=  5", "atom[     0]={type=  5", False),
    ("atom[     1]={type=  5", "atom[     1]={type=bad", False),
    ("moltype (1):", "moltype (0):", False),
    ("box[    1]", "box[    0]", False),
])
def test_compiled_atom_identity_expands_recorded_molecule_blocks(old, new, valid):
    from myrmidon.engines.gromacs.parse import parse_tpr_atom_identity

    path = Path(__file__).parents[3] / "fixtures/gromacs/dump_s_solvated.out"
    result = parse_tpr_atom_identity(path.read_text().replace(old, new))
    assert (result.value is not None, bool(result.unread)) == (valid, not valid)
    expected = ([0, 1, 1, 2, 3, 3, 3, 3, 3, 3] + [4, 5, 5] * 506) * valid
    assert ((result.value or {}).get("types") or []) == expected
