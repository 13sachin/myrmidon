"""`study_report`: the report is the product of a study.

Every value in it is parsed from a run's own output and names the ledger event and file it
came from; the model writes prose around the values and never a value of its own.
"""

import json
from pathlib import Path

import pytest
from tests.unit.findings_catalog import blocking

from myrmidon.core.tool import REGISTRY
from myrmidon.engines.facts import run_values

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures"
CPMD = FIXTURES / "cpmd"

# What a run's log states, from real CPMD 4.3 and GROMACS 2021.6 logs, told apart by the
# log itself. (log, label -> value)
LOGS = [
    ("cpmd/mimic_nve_test.out", {"ionic temperature control": "none (energy conserved)",
                                 "MD steps completed": 1000, "simulated time": 0.2416,
                                 "conserved-energy drift": -3.025e-4,
                                 "finished normally": True}),
    ("cpmd/mimic_heating_berendsen.out", {
        "ionic temperature control": "Berendsen-style thermostat",
        "MD steps completed": 30, "final ionic temperature": 95.5,
        # the last 3 of 30 steps: 94.7, 95.3, 95.5 K
        "mean ionic temperature over the last 10 % of steps": 95.1667,
        "finished normally": False}),
    ("cpmd/acetone_bomd_running.out", {"MD steps completed": 2, "final ionic temperature": 0.4}),
    # a completed classical NPT run: mdrun's own averages over the run, and its last line
    ("gromacs/mdrun_npt_completed.log", {
        "MD steps completed": 100000, "simulated time": 200.0,
        "mean temperature over the run (mdrun's average)": 299.701,
        "mean pressure over the run (mdrun's average)": 2.1228,
        "mean potential energy over the run (mdrun's average)": -52550.7,
        "energy frames the averages are over": 1001,
        "performance": 390.119, "finished normally": True}),
    # a completed steepest-descent minimisation: its own closing lines, no simulated time
    ("gromacs/mdrun_em_completed.log", {
        "minimisation steps": 312, "minimisation converged to its force tolerance": True,
        "final potential energy": -122544.34, "final maximum force": 997.66,
        "finished normally": True}),
]


def _read(log: str) -> dict:
    return {label: value for label, value, _ in run_values((FIXTURES / log).read_text())}


@pytest.mark.parametrize("log,expected", LOGS)
def test_a_runs_values_are_read_from_its_log(log, expected):
    found = _read(log)
    assert {label: found.get(label) for label in expected} == {
        label: pytest.approx(value, rel=1e-3) if isinstance(value, float) else value
        for label, value in expected.items()}


# only an unthermostatted run states a conserved-energy drift
@pytest.mark.parametrize("log,expected", LOGS)
def test_a_drift_is_read_only_from_a_run_that_conserves_its_energy(log, expected):
    assert ("conserved-energy drift" in _read(log)) is ("conserved-energy drift" in expected)


@pytest.fixture
def ran(ws_ctx):
    """A coupled production stage, thermostatted so it writes its dipole, run to its end."""
    from tests.conftest import REGION, coupled_study, wait_for

    coupled_study(ws_ctx, [{"name": "production", "kind": "dynamics", "regime": "qmmm",
                            "ensemble": "NVT", "temperature_k": 300, "steps": 5,
                            "qm_region": REGION}])
    assert REGISTRY.call("stage_prepare", ws_ctx, {"stage": "production"}).ok
    job = REGISTRY.call("stage_run", ws_ctx, {"stage": "production", "cores": 2,
                                              "walltime_min": 10})
    assert job.ok, job.summary
    wait_for(ws_ctx, job.job_id)
    return ws_ctx


def _reported(ctx, narrative):
    obs = REGISTRY.call("study_report", ctx, {"narrative": narrative, "output": "report.md"})
    assert obs.ok, obs.summary
    return obs, (ctx.workspace.root / "report.md").read_text()


# the prose a report is given: none; the model's, standing as written whatever value it
# names; a fixed section under any case and spacing of its key, another name a section of
# its own
NARRATED = [
    {},
    {"results": "The run is the production segment the mandate asked for."},
    {"question": "The question is about 100 ps of dynamics."},
    {"results": "It sampled 4242 MD steps."},
    {"Results ": "Read as the results.", "What_ran": "Four stages.", "summary": "All went well.",
     "SUMMARY": "Said twice."},
]


@pytest.mark.parametrize("narrative", NARRATED)
def test_every_value_a_report_states_is_read_from_a_run(ran, narrative):
    obs, _ = _reported(ran, narrative)
    ledger = {ev.event_id: ev for ev in ran.workspace.ledger.events()}
    assert (bool(obs.values), {ledger[v.event].tool for v in obs.values},
            [v.value for v in obs.values if v.label == "finished normally"],
            [v.file.endswith("/DIPOLE") for v in obs.values
             if v.label == "mean magnitude of the QM dipole"]) == (
        True, {"stage_run"}, [True], [True])


@pytest.mark.parametrize("narrative", NARRATED)
def test_the_prose_stands_as_written_once_under_each_heading(ran, narrative):
    _, written = _reported(ran, narrative)
    headings = [line for line in written.splitlines() if line.startswith("## ")]
    assert ([text in written for text in narrative.values()], len(set(headings))) == (
        [True] * len(narrative), len(headings))


def test_the_reports_record_states_its_stages_and_values(ran):
    obs, _ = _reported(ran, {})
    record = json.loads((ran.workspace.root / "report.json").read_text())
    assert (bool(record["mandate_digest"]), record["rounds"],
            [row["stage"] for row in record["stages"]],
            record["stages"][0]["reached"] != "not run", record["deviations"],
            len(record["values"])) == (True, [], ["production"], True, [], len(obs.values))


def test_a_summary_follows_the_record_and_named_results_precede_the_deviations(ran):
    _, written = _reported(ran, NARRATED[-1])
    assert (written.index("## Summary") > written.index("## Record"),
            written.index("Read as the results.") < written.index("## Deviations")) == (
        True, True)


def test_a_report_written_outside_the_study_is_refused(ran):
    obs = REGISTRY.call("study_report", ran, {"narrative": {}, "output": "../report.md"})
    assert [w.id for w in blocking(obs)] == ["REPORT_OUTPUT_NOT_IN_STUDY"]

# (the extractor, the property, what its observation states, the statistics the deliverable
# asks for) -> the quantity the ledger keeps, and the statistics the report states of it
MEASURED = [
    ("trajectory", "rmsd", {"metric": "rmsd", "unit": "Å", "mean": 1.5, "sd": 0.2,
                            "minimum": 0.0, "largest": 2.0, "final": 1.9}, ["mean", "max"],
     ("rmsd", "Å", {"mean": 1.5, "max": 2.0})),
    ("energy", "thermodynamics", {"terms": {"Temperature": {
        "unit": "K", "mean": 300.2, "std": 2.1, "drift_per_ns": 0.4, "n_points": 9}}},
     ["mean"], ("Temperature", "K", {"mean": 300.2})),
    ("run_log", "energy_drift", {"eclassic_drift_ha_per_ps": -3.0e-4}, [],
     ("conserved-energy drift", "Ha/ps", {"value": -3.0e-4})),
    ("run_log", "dipole", {"dipole_debye_mean": 2.8, "dipole_debye_sd": 0.3,
                           "dipole_debye_last": 2.9}, ["mean", "sd"],
     ("QM dipole magnitude", "D", {"mean": 2.8, "sd": 0.3})),
    ("forces", "force_rmse", {"units": "Ha/bohr", "rmse": 0.012, "ref_rms": 0.05}, [],
     ("force RMSE", "Ha/bohr", {"value": 0.012})),
]


@pytest.mark.parametrize("extractor,prop,stated,asked,expected", MEASURED)
def test_a_deliverable_is_reported_as_its_measurement_read_it(extractor, prop, stated, asked,
                                                              expected):
    """The measuring call states each quantity it read with its statistics; the ledger keeps
    them and the report's row is them, whatever the property; unmeasured reads so."""
    from myrmidon.core.mandate import Mandate
    from myrmidon.core.observation import Observation
    from myrmidon.core.provenance import ProvenanceEvent
    from myrmidon.orchestration.report import deliverable_rows
    from myrmidon.tools.measure import MeasureParams, _asked, _quantities

    quantities = _asked(_quantities(extractor, MeasureParams(property=prop),
                                    Observation(ok=True, summary="", **stated)), asked)
    name, unit, statistics = expected
    assert (quantities[0]["name"], quantities[0]["unit"]) == (name, unit)
    assert quantities[0]["statistics"] == pytest.approx(statistics)

    mandate = Mandate.model_validate({"question": "q", "deliverables": [
        {"name": "it", "property": prop, "over": "production", "statistics": asked},
        {"name": "never", "property": prop, "over": "production"}]})
    event = ProvenanceEvent(tool="observable_measure", mandate="d" * 64, measured={
        "deliverable": "it", "file": "07_analysis/x", "quantities": quantities})
    stale = event.model_copy(update={"mandate": "", "event_id": "ev-unbound"})
    _, values, record = deliverable_rows(mandate, [event, stale], {"d" * 64}, None)
    assert {(v.quantity, v.label, v.unit, v.event) for v in values if v.quantity == name} == {
        (name, k, unit, event.event_id) for k in statistics}
    assert record["it"]["event"] == event.event_id and not record["never"]["measured"]
