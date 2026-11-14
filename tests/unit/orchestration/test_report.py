"""`study_report`: the report is the product of a study.

Every value in it is parsed from a run's own output and names the ledger event and file it
came from; the model writes prose around the values and never a value of its own.
"""

import json
from pathlib import Path

import pytest
from tests.conftest import (
    COMPLEX_LOCKS,
    COMPLEX_STAGES,
    GROMACS_FIXTURES,
    REGION,
    approved_study,
    compiles,
    coupled_study,
    planted_complex,
    wait_for,
)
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
    return {label: value for label, value, _ in run_values((FIXTURES / log).read_text()).value}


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

# (the property, the quantity its measurement states: name, unit, statistics)
MEASURED = [
    ("rmsd", ("rmsd", "Å", {"mean": 1.5, "max": 2.0})),
    ("thermodynamics", ("Temperature", "K", {"mean": 300.2})),
    ("energy_drift", ("conserved-energy drift", "Ha/ps", {"value": -3.0e-4})),
    ("force_rmse", ("force RMSE", "Ha/bohr", {"value": 0.012})),
]


def _measured_once(prop, quantity, frames=None):
    """(the report's values, its record of each deliverable, the measuring event, the
    measurement): a deliverable measured under an approved mandate and once outside any,
    and one never measured."""
    from myrmidon.core.mandate import Mandate
    from myrmidon.core.observable import Measurement, Observable, Quantity
    from myrmidon.core.provenance import ProvenanceEvent
    from myrmidon.orchestration.report import deliverable_rows

    name, unit, statistics = quantity
    mandate = Mandate.model_validate({"question": "q", "deliverables": [
        {"name": "it", "property": prop, "over": "production"},
        {"name": "never", "property": prop, "over": "production"}]})
    measurement = Measurement.of(
        Observable(property=prop, over="production"), deliverable="it", file="07_analysis/x",
        quantities=[Quantity(name=name, unit=unit, statistics=statistics)], frames=frames)
    event = ProvenanceEvent(tool="observable_measure", mandate="d" * 64,
                            measured=measurement.measured(), result=measurement)
    stale = event.model_copy(update={"mandate": "", "event_id": "ev-unbound"})
    _, values, record = deliverable_rows(mandate, [event, stale], {"d" * 64}, None)
    return values, record, event, measurement


@pytest.mark.parametrize("prop,quantity", MEASURED)
def test_a_deliverable_is_reported_as_its_measurement_states_it(prop, quantity):
    name, unit, statistics = quantity
    values, _, event, _ = _measured_once(prop, quantity)
    assert {(v.quantity, v.label, v.unit, v.event) for v in values} == {
        (name, k, unit, event.event_id) for k in statistics}


def test_a_deliverable_is_the_measurement_made_under_the_approved_mandate():
    _, record, event, _ = _measured_once(*MEASURED[0])
    assert record["it"]["event"] == event.event_id


def test_a_deliverable_nothing_measured_reads_as_not_measured():
    assert not _measured_once(*MEASURED[0])[1]["never"]["measured"]


def test_a_reported_deliverable_carries_its_observables_digest_and_frames():
    _, record, _, measurement = _measured_once(*MEASURED[0], frames=101)
    assert (record["it"]["observable_digest"], record["it"]["frames"]) == (
        measurement.observable_digest, 101)


FM = Path(__file__).parents[2] / "fixtures" / "fm"


def _dataset_files(ws, stage="prep"):
    s = ws.stage(stage)
    for name in ("ref.h5", "traj.trr", "topol.top", "conf.gro", "sele.dat", "index.ndx"):
        (s / name).write_text(f"planted {name}\n")
    return {k: ws.relpath(s / v) for k, v in {
        "fmdata": "ref.h5", "trajectory": "traj.trr", "topology": "topol.top",
        "coords": "conf.gro", "selection": "sele.dat", "index": "index.ndx"}.items()}


def _collected(ws_ctx):
    engine = ws_ctx.process
    engine.answer("mimicpy", "h5info", stdout=(FM / "h5info_three_frames.txt").read_text())
    engine.answer("mimicpy", "fmcheck", stdout=(FM / "fmcheck_aligned.txt").read_text())
    files = _dataset_files(ws_ctx.workspace)
    collected = REGISTRY.call("dataset_collect", ws_ctx, {
        "fmdata": files["fmdata"], "trajectory": files["trajectory"],
        "topology": files["topology"], "coords": files["coords"],
        "selection": files["selection"]})
    assert collected.ok, collected.summary


def _fit_reported(ws_ctx, prop, over):
    """A fit study with one deliverable, its fit run and its report written; the rerun on the
    fitted parameters prepared and never run."""
    coupled_study(ws_ctx, [{"name": "fit", "kind": "parameter_fit", "qm_region": REGION},
                           {"name": "rerun", "kind": "single_point", "regime": "mm",
                            "parameters_from": "fit"}],
                  deliverables=[{"name": "it", "property": prop, "over": over}])
    _collected(ws_ctx)
    coords = _dataset_files(ws_ctx.workspace)["coords"]
    assert REGISTRY.call("stage_prepare", ws_ctx, {"stage": "rerun", "structure": coords}).ok
    assert REGISTRY.call("stage_prepare", ws_ctx, {"stage": "fit",
                                                   "overrides": {"stride": "[0,3,1]"}}).ok
    job = REGISTRY.call("stage_run", ws_ctx, {"stage": "fit", "cores": 2,
                                              "fit_mode": "charges"})
    assert wait_for(ws_ctx, job.job_id).ok
    assert REGISTRY.call("study_report", ws_ctx, {}).ok
    return json.loads((ws_ctx.workspace.root / "report.json").read_text())


# a fit study's deliverables, one row per property kind it states: (property, the stage it is
# measured over, the parameter set that stage runs on, whether it can be measured here: the
# rerun never runs, the QM region is held)
FIT_DELIVERABLES = [("force_rmse", "rerun", "fit", False), ("qm_forces", "rerun", "fit", False),
                    ("boundary_bonds", "fit", "", True)]


@pytest.mark.parametrize("prop,over,parameters,measurable", FIT_DELIVERABLES)
def test_a_fit_studys_report_states_its_rounds_stages_and_deliverables(
        ws_ctx, prop, over, parameters, measurable):
    """Whatever its property, a deliverable is stated beside the fit's rounds and the stages,
    unmeasured until something measures it."""
    record = _fit_reported(ws_ctx, prop, over)
    it = record["deliverables"]["it"]
    assert ([r["stage"] for r in record["rounds"]],
            {row["stage"]: row["reached"] != "not run" for row in record["stages"]},
            it["property"], it["parameters_from"], it["measured"]) == (
        ["fit"], {"rerun": False, "fit": True}, prop, parameters, False)


@pytest.mark.parametrize("prop,over,parameters,measurable", FIT_DELIVERABLES)
def test_a_deliverable_is_reported_measured_once_it_can_be(ws_ctx, prop, over, parameters,
                                                          measurable):
    _fit_reported(ws_ctx, prop, over)
    measure = REGISTRY.call("observable_measure", ws_ctx, {"deliverable": "it"})
    assert REGISTRY.call("study_report", ws_ctx, {}).ok
    it = json.loads((ws_ctx.workspace.root / "report.json").read_text())["deliverables"]["it"]
    assert (measure.ok, it["measured"]) == (measurable, measurable)


def test_a_measured_deliverable_is_reported_from_its_event(ws_ctx):
    _fit_reported(ws_ctx, "boundary_bonds", "fit")
    measure = REGISTRY.call("observable_measure", ws_ctx, {"deliverable": "it"})
    assert REGISTRY.call("study_report", ws_ctx, {}).ok
    it = json.loads((ws_ctx.workspace.root / "report.json").read_text())["deliverables"]["it"]
    assert (it["event"], bool(it["quantities"])) == (measure.provenance_id, True)






def test_a_report_of_simulated_runs_says_its_numbers_are_invented(ws_ctx, nvt_ran_once):
    """Nothing ran: the study's record, the stage read from its run, and the run's
    collection on the ledger each say so."""
    import json

    assert REGISTRY.call("study_report", ws_ctx, {}).ok
    record = json.loads((ws_ctx.workspace.root / "report.json").read_text())
    collected = [e for e in ws_ctx.workspace.ledger.events()
                 if e.tool == "job_status" and e.kind == "call"]
    assert (record["synthetic"], [row["synthetic"] for row in record["stages"]],
            [e.synthetic for e in collected]) == (True, [True], [True])


@pytest.fixture
def complex_system(ws_ctx):
    """The protein and ligand in the study; grompp answering each compile with the -pp it
    wrote for a stage that turns no restraint on."""
    system = planted_complex(ws_ctx)
    compiles(ws_ctx.process, GROMACS_FIXTURES / "grompp_pp_complex_none.top")
    return system


def _approved(ws_ctx, nvt_system, **extra):
    return approved_study(ws_ctx, nvt_system["structure"], nvt_system["topology"], COMPLEX_STAGES,
                          decisions_yours=COMPLEX_LOCKS, **extra)


def _prepared(ws_ctx, stage, nvt_system):
    """The stage prepared on the nvt_system as planted, whatever stage it starts from."""
    prepared = REGISTRY.call("stage_prepare", ws_ctx, {"stage": stage, **nvt_system})
    assert prepared.ok, prepared.summary
    return prepared


def test_a_run_of_another_stage_stands_in_for_no_deliverable_and_no_stage(
        ws_ctx, complex_system):
    from myrmidon.core.mandate import deliverable_findings

    ws = ws_ctx.workspace
    _approved(ws_ctx, complex_system, deliverables=[
        {"name": "potential energy", "tool": "observable_measure", "over": "production",
         "params": {"terms": ["Potential"]}}])
    _prepared(ws_ctx, "em", complex_system)
    job = REGISTRY.call("stage_run", ws_ctx, {"stage": "em"})
    assert job.ok, job.summary
    done = REGISTRY.call("job_status", ws_ctx, {"job_id": job.job_id, "wait_seconds": 30})
    assert done.ok, done.summary
    edr = next(a.path for a in done.artifacts if a.path.endswith(".edr"))

    said = deliverable_findings(ws, "observable_measure", {"edr": edr, "terms": ["Potential"]})
    assert [f.id for f in said] == ["DELIVERABLE_STAGE_MISMATCH"]
    report = REGISTRY.call("study_report", ws_ctx, {})
    # every locked stage that never ran is said; one nothing locks (em) is not
    assert {v.step for v in report.values if v.label == "never ran"} == {
        "stage:nvt", "stage:npt", "stage:production"}



def test_a_call_run_under_another_session_envelope_is_a_deviation():
    from types import SimpleNamespace as NS

    from myrmidon.config import SessionEnvelope
    from myrmidon.orchestration.report import other_envelopes

    widened = NS(kind="call", tool="ligand_parametrize",
                 knowledge_refs=[SessionEnvelope(max_cores=4, max_minutes=20).ref()])
    kept = NS(kind="call", tool="ligand_parametrize",
              knowledge_refs=[SessionEnvelope().ref()])
    assert [d["envelope"] for d in other_envelopes([widened, kept], SessionEnvelope())] == [
        "4x20"]


def test_the_report_prints_the_choice_as_the_mandate_holds_it():
    from myrmidon.core.evidence import Reference
    from myrmidon.core.mandate import Decisions, Mandate, Proposal, proposal_lines
    from myrmidon.orchestration.report import method_lines

    choice = Proposal(what="the ligand prepared at net charge 0", event="ev-1",
                      source="neutral at the study's pH", references=[
                          Reference(kind="source", ref="a paper", claim="its pKa")])
    lines = method_lines(Mandate(question="q", decisions=Decisions(proposed=[choice])))
    assert {line.strip() for line in proposal_lines(choice)} <= {line.strip() for line in lines}


def test_the_report_keeps_the_preparation_under_the_researcher_decision():
    from myrmidon.core.mandate import Decision, Decisions, Mandate, Proposal, proposal_lines
    from myrmidon.orchestration.report import method_lines

    prepared = Proposal(what="LIG prepared with 12 hydrogens", event="ev-prepared",
                        source="the supplied form")
    mandate = Mandate(question="q", decisions=Decisions(yours=[
        Decision(said="use this form", preparations=[prepared])]))
    assert {line.strip() for line in proposal_lines(prepared)} <= {
        line.strip() for line in method_lines(mandate)}


def test_report_preserves_unread_dipole_rows_in_text_and_data(ran):
    import json

    dipoles = list(ran.workspace.root.rglob("DIPOLE"))
    assert dipoles
    for dipole in dipoles:
        with dipole.open("a") as stream:
            stream.write("\nunread dipole row\n")
    obs, written = _reported(ran, {})
    assert "unread dipole row" in written
    record = json.loads((ran.workspace.root / "report.json").read_text())
    assert any(f["details"]["first_row"] == "unread dipole row"
               for f in record["reader_findings"])
    assert any(v.label == "mean magnitude of the QM dipole" for v in obs.values)
