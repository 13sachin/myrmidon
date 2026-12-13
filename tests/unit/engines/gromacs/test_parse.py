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


def test_a_restart_counts_new_steps_and_repeated_samples_age(tmp_path, monkeypatch):
    from datetime import UTC, datetime, timedelta

    from myrmidon.core.mandate import WatchTerms
    from myrmidon.core.observation import JobState
    from myrmidon.engines.gromacs.collect import run_progress
    from myrmidon.execution import collect
    from myrmidon.execution.backend import JobSpec, JobStatus
    from myrmidon.execution.jobstore import JobRecord
    from myrmidon.execution.watch import evaluate_watch

    time = datetime(2000, 1, 1, tzinfo=UTC)

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return time.astimezone(tz)

    monkeypatch.setattr(collect, "datetime", Clock)
    log = tmp_path / "md.log"
    log.write_text("Input Parameters:\n  init-step = 0\n   nsteps = 500\n"
                   "           Step           Time\n          500        1.00000\n"
                   "Performance: 50.0\n")
    record = JobRecord(job_id="job", backend="local", handle="h",
                       spec=JobSpec(argv=["gmx", "mdrun"], cwd=tmp_path),
                       state=JobState.RUNNING, submitted_at=time.isoformat(),
                       meta={"kind": "gromacs", "refresh_status": "observed"})
    stderr = tmp_path / record.spec.stderr
    stderr.write_text("continuing from step 100\n")
    record.meta["progress_origin"] = collect.progress_origin(record)
    unread, _ = run_progress(record)
    assert unread.availability == "unavailable"
    assert unread.step is unread.ns_per_day is None

    def append(fragment, elapsed, limit=None):
        nonlocal time
        time += timedelta(seconds=1)
        with log.open("a") as stream:
            stream.write(fragment)
        record.meta["progress_clock"] = {"execution_s": elapsed, "effective_limit_s": limit}
        return run_progress(record)

    with stderr.open("a") as stream:
        stream.write("continuing from step 500\n")
    initial, _ = append(
        "Reading checkpoint file md.cpt\nInput Parameters:\n   init-step = 0\n"
        "   nsteps = 525\n   nstlog = 10\n"
        "           Step           Time\n          500        1.00000", 5)
    assert initial.step is initial.steps_completed is None
    restarted, line = append("\n", 10)
    assert (restarted.initial_step, restarted.step, restarted.steps_completed) == (500, 500, 0)
    assert restarted.steps_requested == 25
    assert restarted.seconds_per_step is restarted.ns_per_day is None
    assert "step 500 · 0 of 25 steps this attempt" in line

    # Rereading the log cannot reveal work between consecutive output steps.
    sparse, line = append("", 25)
    assert sparse.observed_at > restarted.observed_at
    assert (sparse.initial_step, sparse.step, sparse.steps_completed) == (500, 500, 0)
    status = JobStatus(state=JobState.RUNNING, observed_at=time.isoformat(),
                       execution_s=25, requested_limit_s=100, effective_limit_s=100)
    decision = evaluate_watch(
        WatchTerms(cancel_no_step_share=0.25), job_id=record.job_id, status=status,
        progress=sparse, previous=None, claimed=set(), now=time, max_age_s=1,
        continuous=False, pending_stop=False,
    )
    assert decision.action is None
    reason = sparse.facts["current_step"].unavailable_reason
    assert reason and reason in line
    assert decision.unavailable["cancel_no_step_share"] == reason
    assert decision.evidence["progress"]["current_step_unavailable_reason"] == reason

    advanced, _ = append("           Step           Time\n          510        1.02000\n", 30, 95)
    assert advanced.steps_completed == 10 and advanced.steps_remaining == 15
    assert advanced.seconds_per_step == 2
    assert advanced.projected_additional_steps == 15
    repeated, _ = append(
        "Report unrelated to integration\n           Step           Time\n"
        "          510        1.02000\n", 36, 45)
    assert repeated.observed_at > advanced.observed_at
    assert repeated.last_progress_change_at == advanced.last_progress_change_at
    assert repeated.projected_additional_steps == 4

    missing, _ = append("", 40)
    assert missing.seconds_per_step == 2 and missing.projected_additional_steps is None
    assert missing.last_source_change_at == repeated.last_source_change_at

    log.write_text(log.read_text().split("Reading checkpoint file")[0])
    reset, _ = run_progress(record)
    assert reset.availability == "unavailable" and reset.sample_gap
    assert reset.step is reset.seconds_per_step is None
    assert reset.previous.availability == "historical" and reset.previous.step == 510

    resumed, _ = append("Input Parameters:\n  init-step = 0\n"
                        "           Step           Time\n            0        0.00000\n", 45)
    assert resumed.steps_completed == 0 and resumed.steps_requested is None
    assert resumed.facts["current_step"].unavailable_reason
    assert resumed.seconds_per_step is None and resumed.previous.step == 510
    assert resumed.segment != resumed.previous.segment

    gap, _ = append(
        "Unrelated engine output\n" * 4000 + "           Step           Time\n"
        "            5        0.01000\n", 50)
    assert gap.sample_gap == "log bytes omitted before the sampled tail"
    assert gap.step is gap.seconds_per_step is None
    assert gap.previous.step == 0

    fresh = record.model_copy(update={"job_id": "late-poll", "meta": {"kind": "gromacs"}})
    fresh.meta["progress_origin"] = collect.progress_origin(fresh)
    with log.open("a") as stream:
        stream.write("\nInput Parameters:\n   init-step = 500\n   nsteps = 100\n"
                     + "Unrelated engine output\n" * 4000
                     + "           Step           Time\n          520        1.04000\n")
    late, _ = run_progress(fresh)
    assert late.sample_gap == "log bytes omitted before the sampled tail"
    assert (late.initial_step, late.step, late.steps_completed, late.steps_remaining) == (
        500, 520, 20, 80)
