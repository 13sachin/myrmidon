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
    coupled_study(ws_ctx, [{"name": "production", "kind": "molecular_dynamics", "regime": "qmmm",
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
    return obs


def test_every_value_a_report_states_is_read_from_a_run(ran):
    """A number in the model's prose is no value of the study's."""
    obs = _reported(ran, {"results": "It sampled 4242 MD steps."})
    ledger = {ev.event_id: ev for ev in ran.workspace.ledger.events()}
    assert (bool(obs.values), {ledger[v.event].tool for v in obs.values},
            [v.value for v in obs.values if v.label == "finished normally"],
            [v.file.endswith("/DIPOLE") for v in obs.values
             if v.label == "mean magnitude of the QM dipole"],
            4242 in [v.value for v in obs.values]) == (
        True, {"stage_run"}, [True], [True], False)


def test_the_reports_record_states_its_stages_and_values(ran):
    obs = _reported(ran, {})
    record = json.loads((ran.workspace.root / "report.json").read_text())
    assert (bool(record["mandate_digest"]), [row["stage"] for row in record["stages"]],
            record["stages"][0]["reached"] != "not run", record["deviations"],
            len(record["values"])) == (True, ["production"], True, [], len(obs.values))


def test_a_report_written_outside_the_study_is_refused(ws_ctx, nvt_system):
    obs = REGISTRY.call("study_report", ws_ctx, {"narrative": {}, "output": "../report.md"})
    assert [w.id for w in blocking(obs)] == ["REPORT_OUTPUT_NOT_IN_STUDY"]

DECISION = {"category": "modeling", "subject": "A:HIS57", "choice": "HIE",
            "basis": {"says": "its NE2 donates to the ligand's carbonyl"}}

# (what a decision states beyond DECISION, the refusal; None: recorded): a researcher's is
# in their words; a basis cites only what the study holds
DECISIONS = [
    ({"by": "researcher"}, "INVALID_PARAMS"),
    ({"basis": {"says": "as logged", "references": [
        {"kind": "event", "ref": "ev-none", "claim": "the run"}]}}, "BASIS_REFERENCE_UNRESOLVED"),
    ({"by": "researcher", "said": "keep it HIE, as in our earlier runs"}, None),
]


@pytest.mark.parametrize("stated,code", DECISIONS)
def test_a_decision_is_recorded_on_the_ledger_only_as_stated(ws_ctx, stated, code):
    from myrmidon.core.evidence import study_decisions

    obs = REGISTRY.call("decision_record", ws_ctx, {**DECISION, **stated})
    recorded = study_decisions(ws_ctx.workspace.ledger.events())
    assert (obs.error.code if obs.error else None,
            [d.subject for _, d in recorded]) == (code, [] if code else ["A:HIS57"])


def test_a_study_without_a_mandate_reports_its_measurements_and_decisions(ws_ctx):
    """A trajectory analysed with no mandate: the report states each measurement as its
    event does and each decision recorded, the one a later decision of its subject
    replaced marked as superseded."""
    from myrmidon.core.observable import Measurement, Observable, Quantity
    from myrmidon.core.provenance import ProvenanceEvent

    measurement = Measurement.of(
        Observable(property="rmsd", over="production"), file="workspace/rmsd.xvg",
        quantities=[Quantity(name="rmsd", unit="Å", statistics={"mean": 1.5})])
    ws_ctx.workspace.ledger.append(ProvenanceEvent(
        tool="observable_measure", measured=measurement.measured(), result=measurement))
    for choice in ("HID", "HIE"):
        assert REGISTRY.call("decision_record", ws_ctx, {**DECISION, "choice": choice}).ok
    obs = REGISTRY.call("study_report", ws_ctx, {})
    record = json.loads((ws_ctx.workspace.root / "report.json").read_text())
    assert (obs.ok, [(v.quantity, v.label, v.value) for v in obs.values],
            [(d["subject"], d["choice"], d.get("superseded", False))
             for d in record["decisions"]], record["mandate_digest"]) == (
        True, [("rmsd", "mean", 1.5)],
        [("A:HIS57", "HID", True), ("A:HIS57", "HIE", False)], "")


# (the property, the quantity its measurement states: name, unit, statistics)
MEASURED = [
    ("rmsd", ("rmsd", "Å", {"mean": 1.5, "max": 2.0})),
    ("temperature", ("temperature", "K", {"mean": 300.2})),
    ("conserved_energy", ("conserved_energy", "Ha", {"drift": -3.0e-4})),
]


def _measured_once(prop, quantity, frames=None, units=None, sampled=None):
    """(the report's values, its record of each deliverable, the measuring event, the
    measurement): a deliverable measured under an approved mandate and once outside any,
    and one never measured; the measurement over the ``sampled`` (first, last) times."""
    from myrmidon.core.evidence import CoverageSpan
    from myrmidon.core.observable import Measurement, MeasurementContext, Observable, Quantity
    from myrmidon.core.provenance import ProvenanceEvent
    from myrmidon.core.simulation import SimulationSpec
    from myrmidon.orchestration.report import deliverable_rows

    name, unit, statistics = quantity
    spec = SimulationSpec(observables={
        "it": Observable(property=prop, over="production"),
        "never": Observable(property=prop, over="production")})
    measurement = Measurement.of(
        Observable(property=prop, over="production"), deliverable="it", file="07_analysis/x",
        quantities=[Quantity(name=name, unit=unit, statistics=statistics, units=units or {})],
        frames=frames, context=MeasurementContext(coverage=CoverageSpan(
            observed_start_ps=sampled[0], observed_end_ps=sampled[1])) if sampled else None)
    event = ProvenanceEvent(tool="observable_measure", mandate="d" * 64,
                            measured=measurement.measured(), result=measurement)
    stale = event.model_copy(update={"mandate": "", "event_id": "ev-unbound"})
    _, values, record = deliverable_rows(spec, [event, stale], {"d" * 64}, None)
    return values, record, event, measurement


@pytest.mark.parametrize("prop,quantity", MEASURED)
def test_a_deliverable_is_reported_as_its_measurement_states_it(prop, quantity):
    name, unit, statistics = quantity
    values, _, event, _ = _measured_once(prop, quantity)
    assert {(v.quantity, v.label, v.unit, v.event) for v in values} == {
        (name, k, unit, event.event_id) for k in statistics}


def test_a_statistic_stated_in_its_own_unit_is_reported_in_it():
    """The drift of a conserved energy in Ha is per ps."""
    values, _, _, _ = _measured_once("conserved_energy", ("conserved_energy", "Ha",
                                                          {"drift": -3.0e-4}),
                                     units={"drift": "Ha/ps"})
    assert [(v.label, v.unit) for v in values] == [("drift", "Ha/ps")]


def test_a_deliverable_is_the_measurement_made_under_the_approved_mandate():
    _, record, event, _ = _measured_once(*MEASURED[0])
    assert record["it"]["event"] == event.event_id


def test_a_deliverable_nothing_measured_reads_as_not_measured():
    assert not _measured_once(*MEASURED[0])[1]["never"]["measured"]


def test_a_reported_deliverable_carries_its_observables_digest_frames_and_sampled_window():
    _, record, _, measurement = _measured_once(*MEASURED[0], frames=101, sampled=(50.0, 250.0))
    assert (record["it"]["observable_digest"], record["it"]["frames"],
            record["it"]["window"]) == (
        measurement.observable_digest, 101,
        {"start_ps": 50.0, "end_ps": 250.0, "sampled_ps": 200.0})


def test_a_reports_methods_hold_every_pin_and_the_methods_whole_evidence():
    """The record states what the approval signed whole, however a person's screen shows it."""
    from myrmidon.core.mandate import Mandate
    from myrmidon.core.simulation import Pin, SimulationSpec
    from myrmidon.orchestration.report import method_lines

    pins = [f"system/{n}.itp" for n in "abcde"]
    evidence = ["blyp_mt: compatible for C,H; cutoff 70 Ry (tutorial)",
                "protocol:qmmm_solvated_solute@v1", "Validation:", "functional: not stated"]
    lines = [line.strip() for line in method_lines(
        Mandate(question="q", system_pins=[Pin(path=p, sha256="0" * 64) for p in pins]),
        SimulationSpec(hamiltonian={"mm": "amber", "evidence": evidence}))]
    assert (lines[0], [line for line in evidence if line in lines]) == (
        "system: " + "  ".join(pins), evidence)


def test_a_report_of_simulated_runs_says_its_numbers_are_invented(ws_ctx, nvt_ran_once):
    """Nothing ran: the study's record, the stage read from its run, and the run's
    collection on the ledger each say so."""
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
                          locks=COMPLEX_LOCKS, **extra)


def _prepared(ws_ctx, stage, nvt_system):
    """The stage prepared on the nvt_system as planted, whatever stage it starts from."""
    prepared = REGISTRY.call("stage_prepare", ws_ctx, {"stage": stage, **nvt_system})
    assert prepared.ok, prepared.summary
    return prepared


def test_a_run_of_another_stage_stands_in_for_no_deliverable_and_no_stage(
        ws_ctx, complex_system):
    from myrmidon.core.mandate import deliverable_findings

    ws = ws_ctx.workspace
    _approved(ws_ctx, complex_system, observables={
        "potential energy": {"tool": "observable_measure", "over": "production",
                             "params": {"property": "potential_energy"}}})
    _prepared(ws_ctx, "em", complex_system)
    job = REGISTRY.call("stage_run", ws_ctx, {"stage": "em"})
    assert job.ok, job.summary
    done = REGISTRY.call("job_status", ws_ctx, {"job_id": job.job_id, "wait_seconds": 30})
    assert done.ok, done.summary
    edr = next(a.path for a in done.artifacts if a.path.endswith(".edr"))

    said = deliverable_findings(ws, "observable_measure", {"property": "potential_energy",
                                                           "energy_file": edr})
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


# (the jobs booked for stages, the calls made under the approval): a job that failed or timed
# out with no later completed run of its stage departs from the mandate, and a call the gate
# refused or that failed does until a later call of its tool for its stage succeeds
FAILED, TIMEOUT, COMPLETED = "FAILED", "TIMEOUT", "COMPLETED"
REFUSED = ("gate_refused", False, "nvt_again", ["MANDATE_DECISION"])
DEPARTURES = [
    ([("nvt", FAILED)], [], [("failed_job", "nvt", None)]),
    ([("nvt", TIMEOUT)], [], [("failed_job", "nvt", None)]),
    ([("nvt", FAILED), ("nvt", COMPLETED)], [], []),
    ([], [REFUSED], [("refused", "nvt_again", "MANDATE_DECISION")]),
    ([], [REFUSED, ("call", True, "nvt_again", [])], []),
    ([], [("call", False, "nvt", [])], [("failed_call", "nvt", "")]),
]


@pytest.mark.parametrize("jobs,calls,departed", DEPARTURES)
def test_a_failed_run_and_a_refusal_depart_from_the_mandate_until_made_good(jobs, calls,
                                                                          departed):
    from types import SimpleNamespace as NS

    from myrmidon.execution.backend import JobState
    from myrmidon.orchestration.report import departures

    staged = [(stage, NS(state=JobState[state], label=f"stage:{stage}", job_id=str(at),
                         exit_code=None)) for at, (stage, state) in enumerate(jobs)]
    events = [NS(kind=kind, ok=ok, timestamp=1, mandate="approved", tool="stage_run",
                 params={"stage": stage}, knowledge_refs=refs, event_id=str(at))
              for at, (kind, ok, stage, refs) in enumerate(calls)]
    signed = [NS(digest="approved", approver="researcher", event_id="a")]
    out, _ = departures(NS(revision=1), NS(stages=[]), events, staged, signed, 0, signed[0],
                        set())
    assert [(d["kind"], d["stage"], d.get("finding")) for d in out] == departed


# (the prose given, the fixed sections and the model's own sections it is read into)
NARRATIVES = [
    ({}, {}, {}),
    ({"results": "R."}, {"results": "R."}, {}),
    ({"Results ": "R.", "What_ran": "W."}, {"results": "R.", "stages": "W."}, {}),
    ({"summary": "S.", "SUMMARY": "T."}, {}, {"Summary": "S.\n\nT."}),
    ({"methods": "  "}, {}, {}),
]


@pytest.mark.parametrize("narrative,fixed,own", NARRATIVES)
def test_each_piece_of_prose_is_read_into_one_section(narrative, fixed, own):
    from myrmidon.orchestration.report import narrative_sections

    assert narrative_sections(narrative) == (fixed, own)


def test_report_preserves_unread_dipole_rows_in_record(ran):
    dipoles = list(ran.workspace.root.rglob("DIPOLE"))
    assert dipoles
    for dipole in dipoles:
        with dipole.open("a") as stream:
            stream.write("\nunread dipole row\n")
    obs = _reported(ran, {})
    record = json.loads((ran.workspace.root / "report.json").read_text())
    assert any(f["details"]["first_row"] == "unread dipole row"
               for f in record["reader_findings"])
    assert any(v.label == "mean magnitude of the QM dipole" for v in obs.values)


def test_a_fresh_report_separates_requested_confirmed_and_unsettled_outcomes(
        ws_ctx, cli_env, monkeypatch):
    from dataclasses import replace
    from datetime import UTC, datetime

    from tests.unit.analysis.test_inspection import plant_live_attempt
    from typer.testing import CliRunner

    from myrmidon.analysis.series import series_progress
    from myrmidon.cli import app
    from myrmidon.cli import loop as cli_loop
    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.observable import (
        Measurement,
        MeasurementContext,
        Observable,
        Quantity,
        Series,
    )
    from myrmidon.core.observation import JobState
    from myrmidon.core.provenance import ProvenanceEvent, collection_event_id
    from myrmidon.core.workspace import Workspace
    from myrmidon.execution.backend import CancelResult
    from myrmidon.execution.jobstore import CancelIntent
    from myrmidon.execution.local import LocalBackend
    from myrmidon.orchestration.report import StudyReportRequest, write_study_report

    ws = ws_ctx.workspace
    fixture = plant_live_attempt(ws_ctx)
    stage, job_id, store = fixture.stage, fixture.job_id, fixture.store
    fixture.log.write_text(fixture.fixture)
    live = REGISTRY.call("observable_measure", ws_ctx, {"job_id": job_id,
                                                      "property": "qm_temperature"}).result
    assert live.available and live.evidence["unit"] == "K"
    submission = live.segment
    at = datetime(2026, 1, 1, tzinfo=UTC)
    terms = ["wake_qm_temperature"]
    store.observe(job_id, JobState.RUNNING, None, refresh_status="observed")
    store.set_meta(job_id, mandate="test-revision", core_h_estimate=1.5, watch={
        "digest": "test-revision",
        "events": [{"delivered_at": None, "event": {
            "event_id": ident, "job_id": job_id, "digest": "test-revision",
            "action": "wake", "terms": terms,
            "summary": "QM temperature 302 K at step 2.",
            "evidence": {"temperature": {"measured_k": 302, "reference_k": None},
                         "unavailable": {"wake_on_inner_limit": "no_current_inner_iteration"}},
        }} for ident in ("wait-event", "refused-event", "pending-event")],
    })
    wait = {"action": "wait", "reason": "Inspect another sample.",
            "observations": [live.observation_id]}
    cancel = {"action": "cancel", "reason": "Stop this attempt.",
              "observations": [live.observation_id]}
    assert store.ack_watch(job_id, "wait-event", decision=wait)
    assert store.ack_watch(job_id, "refused-event", decision=cancel)
    intent = CancelIntent(request_key="stop", actor="lead", reason=cancel["reason"],
                          observation_ref="refused-event", requested_at=at)
    assert store.claim_cancel(store.get(job_id), intent)[1]
    store.finish_cancel(job_id, "stop", CancelResult(disposition="refused",
                                                    message="Scheduler denied this request."))

    def unexpected_backend(*args, **kwargs):
        pytest.fail("readback queried the backend")

    for backend in (ws_ctx.backend, LocalBackend):
        monkeypatch.setattr(backend, "poll", unexpected_backend)
        monkeypatch.setattr(backend, "elapsed_s", unexpected_backend)

    def read_from_disk():
        fresh = replace(ws_ctx, workspace=Workspace.open(ws.root))
        monkeypatch.setattr(cli_loop, "loop_context", lambda *args, **kwargs: fresh)
        store_before = store.path.read_bytes()
        report = write_study_report(fresh, StudyReportRequest(), drafted=True)
        data = json.loads((ws.root / report.data_path).read_text())
        ledger_before = ws.ledger.path.read_bytes()
        status = CliRunner().invoke(app, ["status", "--study", str(ws.root), "--json"])
        assert status.exit_code == 0, status.exception
        assert json.loads(status.output)["watch_events"] == data["watch_events"]
        assert ledger_before == ws.ledger.path.read_bytes()
        assert store_before == store.path.read_bytes()
        return data

    def measure(run_id, inputs, observable, quantity):
        result = Measurement.of(observable, inputs=inputs, quantities=[quantity],
                                context=MeasurementContext(run_id=run_id))
        return ws.ledger.append(ProvenanceEvent(
            tool="observable_measure", inputs=inputs, result=result, measured=result.measured(),
            params=observable.model_dump(mode="json", exclude_none=True)))

    temperature = Observable(over=stage, property="qm_temperature")
    series = Series(time_ps=live.evidence["times_ps"], values=live.evidence["values"])
    sample = Quantity(name="QM temperature", unit="K", statistics={"mean": 2.81},
                      progress=series_progress(series))
    earlier_log = ArtifactRef.from_path(ws.root / "collected/cpmd.out", "qm_log", ws.root)
    measure(f"{stage}@{fixture.earlier}", [earlier_log], temperature, sample)
    initial = read_from_disk()
    waited, refused, pending = initial["watch_events"]
    assert waited["decision"] == wait
    assert refused["decision"] == cancel
    assert refused["cancellation"]["requested"] and not refused["cancellation"]["confirmed"]
    assert refused["cancellation"]["status"] == "refused"
    assert refused["cancellation"]["message"] == "Scheduler denied this request."
    assert refused["charge"]["status"] == "estimated" and refused["charge"]["core_h"] == 1.5
    assert pending["event_id"] == "pending-event" and pending["state"] == "pending"
    assert pending["evidence"]["unavailable"] == {
        "wake_on_inner_limit": "no_current_inner_iteration"}
    provisional, = initial["provisional_observations"]
    assert provisional["observation_id"] == live.observation_id
    assert provisional["evidence"]["unit"] == "K" and provisional["final_measurement"] is None

    store.observe(job_id, JobState.COMPLETED, 0)
    store.set_meta(job_id, core_h_billed=0.25)
    final_log = ArtifactRef.from_path(fixture.log, "qm_log", ws.root)
    first = ArtifactRef(path="first.trr", role="trajectory", sha256="a" * 64, size_bytes=128)
    collection = ws.ledger.append(ProvenanceEvent(
        event_id=collection_event_id(job_id), tool="job_status", exit_code=0,
        knowledge_refs=[f"collects:{submission}"],
        outputs=[final_log, first],
    ))
    run = f"{stage}@{submission}"
    measurement = measure(run, [final_log], temperature, sample)
    # A run context can identify the latest collection even when a call names an older source.
    measure(run, [earlier_log], temperature, sample)
    measure(run, [final_log], Observable(over=stage, property="qm_temperature",
                                         window={"last_ps": 1.0}), sample)
    measure(run, [final_log], temperature, sample.model_copy(update={
        "progress": series_progress(Series(time_ps=[0.0, 1.0], values=[2.81, 3.0]))}))

    # A continuation shares the run ID. Even equal clocks and selectors cannot make a
    # measurement joined across both trajectories local to the second attempt.
    continuation = ws.ledger.append(ProvenanceEvent(
        tool="stage_run", params={"stage": stage, "continue_run": True},
        knowledge_refs=[f"stage:{stage}"]))
    pair = Observable(over=stage, property="pair_distance", pairs={"d": (1, 2)})
    distance = Quantity(name="d", unit="Å", statistics={"mean": 2.0},
                        progress=series_progress(Series(time_ps=[0.0], values=[2.0])))
    second = first.model_copy(update={"path": "second.trr", "sha256": "b" * 64})
    ws.ledger.append(ProvenanceEvent(
        tool="observable_measure", kind="observe", event_id="distance",
        params=pair.model_dump(mode="json", exclude_none=True),
        result=live.model_copy(update={
            "segment": continuation, "attempt_id": "continuation", "observation_id": "distance",
            "property": "pair_distance", "evidence": {
                "unit": "Å", "pairs": {"d": [{"ordinal": 1}, {"ordinal": 2}]},
                "coverage": {"requested": {}, "sample_count": 1, "first_time_ps": 0.0,
                             "last_time_ps": 0.0}}})))
    ws.ledger.append(ProvenanceEvent(tool="job_status", outputs=[second],
                                     knowledge_refs=[f"collects:{continuation}"]))
    measure(run, [second], Observable(over=stage, property="pair_distance",
                                      pairs={"d": (1, 3)}), distance)
    measure(run, [first, second], pair, distance)
    settled = read_from_disk()
    waited, refused, pending = settled["watch_events"]
    assert waited["evidence"] == initial["watch_events"][0]["evidence"]
    assert refused["cancellation"]["status"] == "refused"
    assert refused["charge"]["status"] == "settled" and refused["charge"]["core_h"] == 0.25
    assert pending["state"] == "superseded" and pending["delivered_at"] is None
    observed, continued = settled["provisional_observations"]
    assert continued["final_measurement"] is None
    assert observed["evidence"] == provisional["evidence"]
    assert observed["terminal_collection_event"] == collection
    assert observed["final_measurement"]["event"] == measurement
    matched = measure(run, [second], pair, distance)
    assert read_from_disk()["provisional_observations"][1]["final_measurement"]["event"] == matched


def _fitting_study(ws):
    """A study that fitted a topology: its dataset, a kept and a failed revision, and the
    same pair distance measured over its coupled reference and two classical arms."""
    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.fitting import DatasetSummary, FitSummary, ForceErrors
    from myrmidon.core.observable import Measurement, Observable, Quantity
    from myrmidon.core.observation import ToolError
    from myrmidon.core.provenance import ProvenanceEvent
    from myrmidon.core.simulation import SimulationSpec, write_protocol

    fitted = ws.root / "fit" / "fit_001.r0.top"
    fitted.parent.mkdir()
    fitted.write_text("; fitted\n")
    (ws.root / "parent.top").write_text("; parent\n")
    md = {"kind": "molecular_dynamics", "ensemble": "NVT", "temperature_k": 300, "steps": 10}
    write_protocol(ws, SimulationSpec.model_validate({"system": {"files": [
        {"path": "parent.top", "kind": "topology"},
        {"path": "fit/fit_001.r0.top", "kind": "topology"}]}, "stages": [
        {"name": "reference", "regime": "qmmm", "qm_region": {"components": ["ligand"]}, **md},
        {"name": "parent_md", **md},
        {"name": "fitted_md", "parameters_from": "fit/fit_001.r0.top", **md}]}))
    errors = ForceErrors(frames=2, force_rmse=900.0, relative_force_rmse=0.7)
    ws.ledger.append(ProvenanceEvent(tool="force_matching_dataset", result=DatasetSummary(
        name="d", reference="r.h5", trajectory="r.trr", topology="parent.top", coords="c",
        selection="s", index="i", parameters="m", frames=3, training_frames=[0, 1],
        held_out_frames=[2], esp_relative_error=0.29, training=errors, held_out=errors)))
    kept = FitSummary(fit="fit_001.r0", dataset="d", stage="bonded",
                      topology="fit/fit_001.r0.top", force_closure_error=0.001,
                      training=errors.model_copy(update={"relative_force_rmse": 0.3}))
    ws.ledger.append(ProvenanceEvent(tool="force_matching_fit", result=kept, outputs=[
        ArtifactRef.from_path(fitted, "topology", root=ws.root)]))
    ws.ledger.append(ProvenanceEvent(
        tool="force_matching_fit", ok=False, error=ToolError(code="FM_CLOSURE_FAILED",
                                                             message="x"),
        result=kept.model_copy(update={"fit": "fit_002.r0", "force_closure_error": 0.2})))
    for stage, mean in (("reference", 2.0), ("parent_md", 2.4), ("fitted_md", 2.1)):
        m = Measurement.of(Observable(property="pair_distance", over=stage), quantities=[
            Quantity(name="d1", unit="Å", statistics={"mean": mean, "sd": 0.1})])
        ws.ledger.append(ProvenanceEvent(tool="observable_measure", measured=m.measured(),
                                         result=m))


def test_a_fitting_study_reports_its_dataset_revisions_and_ensembles_from_their_results(
        ws_ctx):
    """Every number of the force-matching section is a typed result's: the dataset's split
    and parent errors, each revision kept or failed, and each classical arm against the
    reference, a fitted arm named by the revision that wrote its topology."""
    _fitting_study(ws_ctx.workspace)
    assert REGISTRY.call("study_report", ws_ctx, {}).ok
    record = json.loads((ws_ctx.workspace.root / "report.json").read_text())["force_matching"]

    assert [(d["name"], d["training_frames"], d["held_out_frames"]) for d in
            record["datasets"]] == [("d", 2, 1)]
    assert [(r["fit"], r["kept"], r["error"]) for r in record["revisions"]] == [
        ("fit_001.r0", True, ""), ("fit_002.r0", False, "FM_CLOSURE_FAILED")]
    assert sorted((r["arm"], r["revision"], round(r["mean_deviation"], 6))
                  for r in record["ensemble_comparison"]) == [
        ("fit/fit_001.r0.top", "fit_001.r0", 0.1), ("parent", "", 0.4)]


PRODUCTION = {"name": "production", "kind": "molecular_dynamics", "ensemble": "NVT",
              "temperature_k": 300, "steps": 10}


def _claimed_study(ws, effective_samples: float, finding: str | None,
                   stages: list[dict] | None = None, on: str = "production",
                   clean_inspected: tuple[str, ...] = ()):
    """A study with no mandate whose protocol names three deliverables over its production
    stage: one measured from ``effective_samples`` uncorrelated samples, one never measured
    and one stated as a script's call, which ran and recorded a measurement of its own over
    production from as many samples; its production run inspected
    with a finding left for a person (``finding`` 'open'), the same accepted by the
    researcher's decision citing that inspection ('accepted'), with a note
    ('note'), or with nothing found; ``stages`` replaces the protocol's one stage and
    ``on`` names the stage inspected and each stage of ``clean_inspected`` is
    inspected with nothing found."""
    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.evidence import Basis, Reference, StudyDecision
    from myrmidon.core.observable import (
        Measurement,
        Observable,
        Quantity,
        ScriptMeasurements,
    )
    from myrmidon.core.provenance import ProvenanceEvent
    from myrmidon.core.simulation import SimulationSpec, write_protocol
    from myrmidon.core.validation import Finding, Theirs

    write_protocol(ws, SimulationSpec.model_validate({
        "stages": stages or [PRODUCTION],
        "observables": {"rmsd": {"property": "rmsd", "over": "production"},
                        "never": {"property": "rmsd", "over": "production"},
                        "contacts": {"tool": "script_run", "over": "production"}}}))
    m = Measurement.of(Observable(property="rmsd", over="production"), deliverable="rmsd",
                       quantities=[Quantity(name="rmsd", unit="Å", statistics={
                           "mean": 1.5, "effective_samples": effective_samples})])
    ws.ledger.append(ProvenanceEvent(tool="observable_measure", measured=m.measured(),
                                     result=m))
    ws.ledger.append(ProvenanceEvent(tool="script_run", result=ScriptMeasurements(
        measurements=[{"name": "proton_delta", "stage": "production", "unit": "Å",
                       "statistics": {"mean": -0.54,
                                      "effective_samples": effective_samples}},
                      {"name": "stageless", "statistics": {"mean": 1.0}}])))
    for name in clean_inspected:
        (ws.root / f"{name}.inspect.json").write_text("{}")
        ws.ledger.append(ProvenanceEvent(
            tool="stage_inspect", params={"stage": name}, findings=[],
            outputs=[ArtifactRef.from_path(ws.root / f"{name}.inspect.json", "inspection",
                                           ws.root)]))
    if finding is None:
        return
    (ws.root / f"{on}.inspect.json").write_text("{}")
    noted = Finding(id="NOTE", message="a note")
    left = Theirs(id="LEFT_FOR_A_PERSON", message="a finding a person decides on")
    inspected = ProvenanceEvent(tool="stage_inspect", params={"stage": on},
                                outputs=[ArtifactRef.from_path(ws.root / f"{on}.inspect.json",
                                                               "inspection", ws.root)],
                                findings=[noted if finding == "note" else left])
    ws.ledger.append(inspected)
    if finding == "accepted":
        ws.ledger.append(ProvenanceEvent(tool="decision_record", result=StudyDecision(
            category="protocol", subject="production", choice="sample as it stands",
            by="researcher", said="go on as it stands",
            basis=Basis(says="the finding does not bear on the claim", references=[
                Reference(kind="event", ref=inspected.event_id, claim="the inspection")]))))


# (the claim, the effective samples its deliverable was measured from, the production run's
# finding, what the gate refuses it with: (id, reason)); a measurement a script recorded is
# cited by its name or after its stage, and held as a deliverable is; an observation of a
# quantity its deliverable does not state binds no number
CLAIMS = [
    ({"status": "supported", "deliverables": ["rmsd"]}, 42.0, None, []),
    ({"status": "supported", "deliverables": ["contacts"]}, 42.0, None, []),
    ({"status": "inconclusive", "deliverables": ["rmsf"]}, 42.0, None,
     [("CLAIM_UNKNOWN_DELIVERABLE", "unknown")]),
    ({"status": "supported", "deliverables": ["never"]}, 42.0, None,
     [("CLAIM_EVIDENCE_INCOMPLETE", "unmeasured")]),
    ({"status": "refuted", "deliverables": []}, 42.0, None,
     [("CLAIM_EVIDENCE_INCOMPLETE", "no_deliverable")]),
    ({"status": "supported", "deliverables": ["rmsd"]}, 4.2, None, []),
    ({"status": "supported", "deliverables": ["rmsd"]}, 42.0, "open",
     [("CLAIM_EVIDENCE_INCOMPLETE", "open_finding")]),
    ({"status": "supported", "deliverables": ["rmsd"]}, 42.0, "accepted", []),
    ({"status": "under_sampled", "deliverables": ["rmsd"]}, 4.2, "open", []),
    ({"status": "supported", "deliverables": ["proton_delta"]}, 42.0, None, []),
    ({"status": "supported", "deliverables": ["production:proton_delta"]}, 4.2, None, []),
    ({"status": "supported", "deliverables": ["proton_delta"]}, 42.0, "open",
     [("CLAIM_EVIDENCE_INCOMPLETE", "open_finding")]),
    ({"status": "supported", "deliverables": ["stageless"]}, 42.0, None, []),
    ({"status": "supported", "deliverables": ["stageless"]}, 42.0, "open",
     [("CLAIM_EVIDENCE_INCOMPLETE", "open_finding")]),
    ({"status": "supported", "deliverables": ["rmsd"], "evidence": {
        "kind": "within_state", "state": "bound", "stage": "production",
        "deliverable": "rmsd", "quantity": "min"}}, 42.0, None,
     [("CLAIM_EVIDENCE_INCOMPLETE", "quantity_unbound")]),
]


def _stage(name: str, ensemble: str, **more) -> dict:
    return {"name": name, "kind": "molecular_dynamics", "ensemble": ensemble,
            "temperature_k": 300, "steps": 10, **more}


QM_REGION = {"components": ["ligand"]}

# (the protocol's stages, the stage inspected, its finding, the stages inspected with nothing
# found, the findings open over the production stage: (stage, id, severity))
PROVENANCE = [
    ([_stage("production", "NVT")], "production", "open", (),
     [("production", "LEFT_FOR_A_PERSON", "warn")]),
    ([_stage("nvt_equil", "NVT"), _stage("production", "NVE", starts_from="nvt_equil")],
     "nvt_equil", "open", (), [("nvt_equil", "LEFT_FOR_A_PERSON", "warn")]),
    ([_stage("nvt_equil", "NVT"), _stage("production", "NVT", starts_from="nvt_equil")],
     "nvt_equil", "open", (), [("nvt_equil", "LEFT_FOR_A_PERSON", "warn")]),
    ([_stage("nvt_1", "NVT"), _stage("nvt_2", "NVT"),
      _stage("production", "NVE", starts_from="nvt_2")], "nvt_1", "open", ("nvt_2",), []),
    ([_stage("nvt_1", "NVT"), _stage("nvt_2", "NVT"),
      _stage("production", "NVT", starts_from="nvt_2")], "nvt_1", "open", ("nvt_2",), []),
    ([_stage("nvt_1", "NVT"), _stage("nvt_2", "NVT"),
      _stage("production", "NVT", starts_from="nvt_2")], "nvt_1", "open", (),
     [("nvt_1", "LEFT_FOR_A_PERSON", "warn")]),
    ([_stage("nvt_1", "NVT", regime="qmmm", qm_region=QM_REGION),
      _stage("nvt_2", "NVT", regime="mm", starts_from="nvt_1"),
      _stage("production", "NVT", regime="qmmm", qm_region=QM_REGION,
             starts_from="nvt_2")], "nvt_1", "open", ("nvt_2",),
     [("nvt_1", "LEFT_FOR_A_PERSON", "warn")]),
    ([_stage("production", "NVE", starts_from="production")], "production", "open", (),
     [("production", "LEFT_FOR_A_PERSON", "warn")]),
    ([_stage("production", "NVT")], "production", "accepted", (), []),
    ([_stage("production", "NVT")], "production", "note", (), []),
]


@pytest.mark.parametrize("stages,on,finding,clean,open_over_production", PROVENANCE)
def test_the_findings_open_over_a_stage_are_those_of_its_provenance_to_the_nearest_thermostat(
        ws_ctx, stages, on, finding, clean, open_over_production):
    from myrmidon.core.simulation import read_protocol
    from myrmidon.orchestration.position import LedgerView
    from myrmidon.orchestration.report import open_findings

    ws = ws_ctx.workspace
    _claimed_study(ws, 42.0, finding, stages, on, clean)
    found = open_findings(LedgerView.read(ws), read_protocol(ws), "production")
    assert [(st, f.id, f.severity) for st, f in found] == open_over_production


@pytest.mark.parametrize("stages,on,raised_at", [
    ([_stage("nvt_equil", "NVT"), _stage("production", "NVE", starts_from="nvt_equil")],
     "nvt_equil", "nvt_equil"),
    ([_stage("production", "NVT")], "production", "production"),
])
def test_a_claim_refused_for_an_open_finding_names_the_stage_that_raised_it(
        ws_ctx, stages, on, raised_at):
    from myrmidon.orchestration.report import StudyReportRequest, study_report_gate

    _claimed_study(ws_ctx.workspace, 42.0, "open", stages, on)
    found, _ = study_report_gate(ws_ctx, StudyReportRequest(
        claims=[{"claim": "the ligand stays bound", "status": "supported",
                 "deliverables": ["rmsd"]}]))
    assert [(f.details["reason"], f.details["stage"]) for f in found] == [
        ("open_finding", raised_at)]


@pytest.mark.parametrize("claim,effective_samples,finding,refused", CLAIMS)
def test_a_claim_is_called_supported_or_refuted_only_as_far_as_its_evidence_goes(
        ws_ctx, claim, effective_samples, finding, refused):
    from myrmidon.orchestration.report import StudyReportRequest, study_report_gate

    _claimed_study(ws_ctx.workspace, effective_samples, finding)
    found, _ = study_report_gate(ws_ctx, StudyReportRequest(
        claims=[{"claim": "the ligand stays bound", **claim}]))
    assert [(f.id, f.severity, f.needs, f.details["reason"]) for f in found] == [
        (code, "block", ["claims"], reason) for code, reason in refused]
    assert all('topic="study-review"' in f.suggestion for f in found
               if f.id == "CLAIM_EVIDENCE_INCOMPLETE")
    # an observation that binds no one number states the quantity named and those measured
    assert [(f.details["quantity"], f.details["quantities"]) for f in found
            if f.details["reason"] == "quantity_unbound"] == [
        ("min", ["rmsd"]) for _, reason in refused if reason == "quantity_unbound"]


NOTED = [("DELIVERABLE_UNMEASURED", "info")]
# (an approved mandate, what befell the stage's run in order: collected, measured, a
# measurement that failed, continued; the findings the gate notes: (id, severity)). A
# measurement taken before the run was continued, or a failure before then, reads fewer
# segments than the run holds
UNMEASURED = [
    (True, ["collected"], NOTED),
    (True, [], []),
    (True, ["collected", "measured"], []),
    (True, ["collected", "failed"], []),
    (False, ["collected"], []),
    (True, ["collected", "measured", "continued"], NOTED),
    (True, ["collected", "failed", "continued"], NOTED),
    (True, ["collected", "measured", "continued", "measured"], []),
    (True, ["collected", "measured", "continued", "failed"], []),
]


@pytest.mark.parametrize("approved,befell,noted", UNMEASURED)
def test_a_report_notes_a_deliverable_of_a_run_stage_nothing_measured(
        ws_ctx, approved, befell, noted):
    from tests.conftest import planted_segments

    from myrmidon.core.mandate import APPROVE_EVENT
    from myrmidon.core.observable import Measurement, MeasurementContext, Observable, Quantity
    from myrmidon.core.provenance import ProvenanceEvent
    from myrmidon.core.simulation import SimulationSpec, write_protocol
    from myrmidon.core.stage_run import StageRun
    from myrmidon.orchestration.report import StudyReportRequest, study_report_gate

    ws = ws_ctx.workspace
    write_protocol(ws, SimulationSpec.model_validate({
        "stages": [{"name": "production", "kind": "molecular_dynamics", "ensemble": "NVT",
                    "temperature_k": 300, "steps": 10}],
        "observables": {"rmsd": {"property": "rmsd", "over": "production"}}}))
    digest = "d" * 64
    if approved:
        ws.ledger.append(ProvenanceEvent(tool=APPROVE_EVENT, params={"digest": digest},
                                         mandate=digest))
    for n, step in enumerate(befell):
        if step in ("collected", "continued"):
            planted_segments(ws_ctx, "production",
                             [{"trajectory": (f"production.part{n}.xtc", "frames")}],
                             [{"continue_run": step == "continued"}])
            continue
        m = Measurement.of(
            Observable(property="rmsd", over="production"), deliverable="rmsd",
            quantities=[Quantity(name="rmsd", unit="Å", statistics={"mean": 1.5})],
            context=MeasurementContext(run_id=StageRun.of(ws, "production").run_id))
        ws.ledger.append(ProvenanceEvent(
            tool="observable_measure", mandate=digest, ok=step == "measured",
            params={"deliverable": "rmsd"}, **({"measured": m.measured(), "result": m}
                                               if step == "measured" else {})))
    found, _ = study_report_gate(ws_ctx, StudyReportRequest())
    assert [(f.id, f.severity) for f in found] == noted


def test_a_report_under_a_mandate_states_the_measurements_that_name_no_deliverable(
        ws_ctx, complex_system):
    """A measurement of a deliverable's own definition over its stage stands for it though
    it names none, the latest of them; a script's measurement follows the deliverables,
    unless its call failed, preceded the approval or was made under another mandate."""
    from datetime import UTC, datetime

    from myrmidon.core.observable import Measurement, Quantity, ScriptMeasurements
    from myrmidon.core.provenance import ProvenanceEvent
    from myrmidon.core.simulation import read_protocol

    ws = ws_ctx.workspace
    held = _approved(ws_ctx, complex_system,
                     observables={"energy": {"property": "potential_energy",
                                             "over": "production"}})
    unnamed = Measurement.of(read_protocol(ws).observables["energy"], quantities=[
        Quantity(name="potential_energy", unit="kJ/mol", statistics={"mean": -1.5e5})])
    ws.ledger.append(ProvenanceEvent(tool="observable_measure", mandate=held.digest,
                                     result=unnamed))  # the earlier one of two: superseded
    measured = ws.ledger.append(ProvenanceEvent(tool="observable_measure", mandate=held.digest,
                                                result=unnamed))

    def script(name, **event):
        return ws.ledger.append(ProvenanceEvent(tool="script_run", result=ScriptMeasurements(
            measurements=[{"name": name, "stage": "production", "unit": "Å",
                           "statistics": {"mean": -0.54}}]), **event))

    kept = script("kept", mandate=held.digest)
    script("failed", mandate=held.digest, ok=False)
    script("early", timestamp=datetime.min.replace(tzinfo=UTC))
    script("elsewhere", mandate="e" * 64)
    obs = _reported(ws_ctx, {})
    record = json.loads((ws.root / "report.json").read_text())
    cells = {cell.strip() for line in (ws.root / "report.md").read_text().splitlines()
             for cell in line.split("|")}
    assert (record["deliverables"]["energy"]["event"],
            [(m["event"], m["property"], m["quantities"][0]["statistics"])
             for m in record["additional_measurements"]],
            [(v.step, v.label, v.value, v.event) for v in obs.values
             if v.step.startswith("measurement:")],
            cells & {"kept", "failed", "early", "elsewhere"}) == (
        measured, [(kept, "kept", {"mean": -0.54})],
        [("measurement:kept", "mean", -0.54, kept)], {"kept"})


def test_the_reports_record_states_its_claims(ws_ctx):
    _claimed_study(ws_ctx.workspace, 42.0, None)
    claim = {"claim": "the ligand stays bound", "status": "supported",
             "deliverables": ["rmsd"], "caveats": ["one replica"]}
    assert REGISTRY.call("study_report", ws_ctx, {"claims": [claim]}).ok
    record = json.loads((ws_ctx.workspace.root / "report.json").read_text())
    assert record["claims"] == [claim]


def test_a_standing_reports_claims_are_given_as_the_report_call_takes_them(ws_ctx):
    """What a request to correct a report carries of it is what the call that wrote it gave:
    read back, it is that call's parameters. A report no call wrote, and the harness's
    draft, state none."""
    from myrmidon.orchestration.report import (
        StudyReportRequest,
        draft_report,
        standing_request,
    )

    ws = ws_ctx.workspace
    _claimed_study(ws, 42.0, None)
    assert standing_request(ws, "report.md") is None
    request = StudyReportRequest(
        claims=[{"claim": "the ligand stays bound", "status": "supported",
                 "deliverables": ["rmsd"], "caveats": ["one replica"],
                 "scope": "one start at 300 K", "kind": "exploratory"}],
        narrative={"results": "The RMSD stays under 2 Å.", "limits": "one start"})
    assert REGISTRY.call("study_report", ws_ctx, request.model_dump(mode="json")).ok
    given = standing_request(ws, "report.md")
    assert StudyReportRequest(**json.loads(json.dumps(given))) == request
    assert standing_request(ws, "other.md") is None
    assert draft_report(ws_ctx).ok
    assert standing_request(ws, "report.md") is None


def test_the_reports_record_states_the_chemical_state_the_ledger_holds(ws_ctx):
    from myrmidon.core.provenance import ProvenanceEvent

    ws = ws_ctx.workspace
    ws.ledger.append(ProvenanceEvent(event_id="sel", tool="structure_select", ok=True,
                                     params={"chains": ["A"], "mutations": ["A:ASP25->ASH"]}))
    assert REGISTRY.call("study_report", ws_ctx, {}).ok
    record = json.loads((ws.root / "report.json").read_text())
    assert record["chemical_state"]["residue_states"] == [
        {"label": "A:ASP25", "target_state": "ASH", "source_tool": "structure_select",
         "event_id": "sel"}]


def _start(name: str, prot: float, deprot: float, independence="independent_conformer",
           failed: str = "", unrun: str = "", deprot_unit: str = "fraction") -> dict:
    return {"id": name, "independence": independence, "prot": prot, "deprot": deprot,
            "failed": failed, "unrun": unrun,
            "units": {"prot": "fraction", "deprot": deprot_unit}}


def _compared_study(ws, starts: list[dict], effective_samples: float):
    """A study with no mandate comparing two arms from each of ``starts``: each arm of a
    start a stage of its own, run and collected, and measured by a script as
    ``nac_<arm>_<start>`` from ``effective_samples`` uncorrelated samples; the run of a
    start's ``failed`` arm collected as failed, and its ``unrun`` arm never submitted.
    Returns each start's measuring event."""
    from myrmidon.core.observable import ScriptMeasurements
    from myrmidon.core.provenance import ProvenanceEvent
    from myrmidon.core.simulation import SimulationSpec, write_protocol

    arms = ("prot", "deprot")
    write_protocol(ws, SimulationSpec.model_validate({
        "stages": [_stage(f"{arm}_{s['id']}", "NVT") for s in starts for arm in arms],
        "comparisons": {"state": {
            "hypothesis": "the protonated arm holds the near-attack geometry more often",
            "competing_explanation": "the arms differ by the conformer each started from",
            "observable": "nac", "arms": list(arms),
            "matched_starts": [{"id": s["id"], "independence": s["independence"],
                                "stages": {arm: f"{arm}_{s['id']}" for arm in arms}}
                               for s in starts]}}}))
    measured = {}
    for s in starts:
        for arm in arms:
            if arm == s["unrun"]:
                continue
            submitted = ws.ledger.append(ProvenanceEvent(
                tool="stage_run", knowledge_refs=[f"stage:{arm}_{s['id']}"]))
            ws.ledger.append(ProvenanceEvent(tool="job_collect", ok=arm != s["failed"],
                                             knowledge_refs=[f"collects:{submitted}"]))
        measured[s["id"]] = ws.ledger.append(ProvenanceEvent(
            tool="script_run", result=ScriptMeasurements(
                measurements=[{"name": f"nac_{arm}_{s['id']}", "stage": f"{arm}_{s['id']}",
                               "unit": s["units"][arm],
                               "statistics": {"mean": s[arm],
                                              "effective_samples": effective_samples}}
                              for arm in arms])))
    return measured


SEEDS = [_start(name, 0.6, 0.2, "velocity_seed") for name in "abc"]
AGREEING = [_start("a", 0.6, 0.2), _start("b", 0.5, 0.2), _start("c", 0.7, 0.1)]

THREE = (3, 3, [], [], [])
#: the signed summary of AGREEING: each start's prot minus deprot, and their mean
SIGNED = ([0.4, 0.3, 0.6], 0.433333)
UNBOUND = [("CLAIM_EVIDENCE_INCOMPLETE", "unbound_cross_arm")]

# (the matched starts with each arm's value, the effective samples each was measured from,
# the claim on the comparison, what the gate refuses it with: (id, reason); the comparison's
# evidence as report.json states it: starts attempted and completed, the incomplete ones,
# the stages whose run failed, the starts whose arms state different units; its signed
# summary: each completed start's prot minus deprot and their mean, and whether the starts
# give an interval). A claim that calls itself exploratory is held to the starts as any
# other. A claim that draws no comparison (``comparison`` ""), called supported on
# measurements of both arms, compares them unbound, whether it cites them by name, by
# stage:name or by the event that recorded both (cited as its start's id); on one arm it
# is an observation of that arm
COMPARED = [
    ([_start("a", 0.6, 0.2)], 42.0, {"status": "supported"}, [], (1, 1, [], [], []),
     ([0.4], 0.4), False),
    ([_start("a", 0.6, 0.2, failed="deprot")], 42.0,
     {"status": "supported", "kind": "exploratory"},
     [("CLAIM_EVIDENCE_INCOMPLETE", "incomplete_comparison")],
     (1, 0, ["a"], ["deprot_a"], []), ([], None), False),
    (SEEDS, 42.0, {"status": "supported"}, [], THREE, ([0.4, 0.4, 0.4], 0.4), False),
    ([_start("a", 0.6, 0.2), _start("b", 0.2, 0.6)], 4.2, {"status": "refuted"}, [],
     (2, 2, [], [], []), ([0.4, -0.4], 0.0), True),
    ([*AGREEING[:2], _start("c", 0.7, 0.1, failed="deprot")], 42.0, {"status": "supported"},
     [("CLAIM_EVIDENCE_INCOMPLETE", "incomplete_comparison")],
     (3, 2, ["c"], ["deprot_c"], []), ([0.4, 0.3], 0.35), True),
    ([*AGREEING, _start("d", 0.7, 10.0, deprot_unit="percent")], 42.0,
     {"status": "supported"}, [("CLAIM_EVIDENCE_INCOMPLETE", "incomplete_comparison")],
     (4, 3, ["d"], [], ["d"]), SIGNED, True),
    ([*AGREEING, _start("d", 0.7, 0.1, unrun="deprot")], 42.0, {"status": "supported"},
     [("CLAIM_EVIDENCE_INCOMPLETE", "incomplete_comparison")], (4, 3, ["d"], [], []),
     SIGNED, True),
    (AGREEING, 42.0, {"status": "supported"}, [], THREE, SIGNED, True),
    (AGREEING, 42.0, {"status": "inconclusive", "comparison": "pocket"},
     [("CLAIM_UNKNOWN_DELIVERABLE", "unknown_comparison")], THREE, SIGNED, True),
    (AGREEING, 42.0, {"status": "supported", "comparison": "",
                      "deliverables": ["nac_prot_a", "nac_deprot_a"]}, UNBOUND, THREE,
     SIGNED, True),
    (AGREEING, 42.0, {"status": "supported", "comparison": "",
                      "deliverables": ["prot_b:nac_prot_b", "nac_deprot_c"]}, UNBOUND, THREE,
     SIGNED, True),
    (AGREEING, 42.0, {"status": "supported", "comparison": "", "deliverables": ["a"]},
     UNBOUND, THREE, SIGNED, True),
    (AGREEING, 42.0, {"status": "supported", "comparison": "",
                      "deliverables": ["nac_prot_a", "prot_b:nac_prot_b"]}, [], THREE, SIGNED,
     True),
    (AGREEING, 42.0, {"status": "inconclusive", "comparison": "",
                      "deliverables": ["nac_prot_a", "nac_deprot_a"]}, [], THREE, SIGNED,
     True),
]


@pytest.mark.parametrize("starts,effective_samples,claim,refused,evidence,signed,interval",
                         COMPARED)
def test_a_claim_on_a_comparison_goes_as_far_as_its_matched_starts_carry_it(
        ws_ctx, starts, effective_samples, claim, refused, evidence, signed, interval):
    """The record states each start's recorded arm values, their signed difference and the
    mean of the differences, with an interval only where the independent starts give one."""
    from myrmidon.orchestration.report import StudyReportRequest, study_report_gate

    ws = ws_ctx.workspace
    measured = _compared_study(ws, starts, effective_samples)
    stated_claim = {"claim": "protonation favours the near-attack geometry",
                    "comparison": "state", **claim}
    found, _ = study_report_gate(ws_ctx, StudyReportRequest(claims=[{
        **stated_claim, "deliverables": [measured.get(name, name) for name in
                                         stated_claim.get("deliverables", [])]}]))
    assert REGISTRY.call("study_report", ws_ctx, {}).ok
    stated = json.loads((ws.root / "report.json").read_text())["claim_evidence"]["state"]
    assert ([(f.id, f.details["reason"]) for f in found],
            (stated["attempted_starts"], stated["completed_starts"],
             stated["incomplete_starts"], stated["failed_runs"],
             stated["mixed_unit_starts"]),
            ([round(p["contrast"], 6) for p in stated["per_start"]],
             round(stated["mean_contrast"], 6) if stated["per_start"] else None),
            stated["across_start_interval"] is not None) == (
        refused, evidence, signed, interval)


# (the matched starts, each completed start's arm values as the Answer states them): a
# start whose arm's run failed states no number, though a script measured it
ANSWERED = [
    (AGREEING, [("a", 0.6, 0.2), ("b", 0.5, 0.2), ("c", 0.7, 0.1)]),
    ([*AGREEING[:2], _start("c", 0.7, 0.1, failed="deprot")],
     [("a", 0.6, 0.2), ("b", 0.5, 0.2)]),
]


@pytest.mark.parametrize("starts,per_start", ANSWERED)
def test_each_number_the_answer_states_of_a_comparison_is_its_evidences(
        ws_ctx, starts, per_start):
    """Each arm's value under its own arm and start, in its measurement's unit and from its
    measuring event; no number that no measurement recorded. A second claim on the same
    comparison names the first and repeats none of its rows or values."""
    from myrmidon.orchestration.report import comparison_rows

    ws = ws_ctx.workspace
    measured = _compared_study(ws, starts, 42.0)
    obs = REGISTRY.call("study_report", ws_ctx, {"claims": [
        {"claim": "protonation favours the near-attack geometry", "comparison": "state",
         "status": "under_sampled"},
        {"claim": "the two states differ at each start", "comparison": "state",
         "status": "under_sampled", "kind": "exploratory"}]})
    assert obs.ok, obs.summary
    record = json.loads((ws.root / "report.json").read_text())
    written = (ws.root / "report.md").read_text()
    head = comparison_rows("state", record["claim_evidence"]["state"])[0][0]
    assert written.count(head) == 1
    assert [c["comparison"] for c in record["claims"]] == ["state", "state"]
    answered = [v for v in obs.values if v.step == "comparison:state"]
    assert ({v.unit for v in answered},
            sorted((v.quantity, v.label, v.value, v.event) for v in answered)) == (
        {"fraction"},
        sorted((start, arm, value, measured[start]) for start, prot, deprot in per_start
               for arm, value in (("prot", prot), ("deprot", deprot))))


@pytest.mark.parametrize("mandated", [False, True])
def test_a_report_lists_each_figure_a_call_saved_with_the_evidence_kept_for_it(
        ws_ctx, complex_system, mandated):
    """With a mandate or without: a figure of a successful call, the sidecar that call kept
    for it, and none of a call that failed."""
    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.provenance import ProvenanceEvent

    ws = ws_ctx.workspace
    if mandated:
        _approved(ws_ctx, complex_system)

    def left(path, role):
        return ArtifactRef(path=path, role=role, sha256="0" * 64, size_bytes=1)

    saved = ws.ledger.append(ProvenanceEvent(tool="script_run", outputs=[
        left("scripts/a.png", "figure"), left("scripts/a.png.myrmidon.json", "figure_evidence"),
        left("scripts/b.png", "figure")]))
    ws.ledger.append(ProvenanceEvent(tool="script_run", ok=False,
                                     outputs=[left("scripts/c.png", "figure")]))
    assert REGISTRY.call("study_report", ws_ctx, {}).ok
    record = json.loads((ws.root / "report.json").read_text())
    assert (bool(record["mandate_digest"]),
            [(f["path"], f["event"], f["evidence"]) for f in record["figures"]]) == (
        mandated, [("scripts/a.png", saved, "scripts/a.png.myrmidon.json"),
                   ("scripts/b.png", saved, "")])


#: the distance the thiol-state comparison reads each arm by, and its two starts
REACH = {"property": "pair_distance", "pairs": {"reach": [1, 2]}}
TWO = [{"id": "a", "values": {"thiolate": 2.1, "thiol": 2.6}},
       {"id": "b", "values": {"thiolate": 2.0, "thiol": 2.7}}]
THIRD = {"id": "c", "values": {"thiolate": 2.2, "thiol": 2.6}}
CONTRAST = {"status": "supported", "evidence": {"kind": "contrast",
                                                "comparison": "thiol_state"}}
INCOMPLETE = "CLAIM_EVIDENCE_INCOMPLETE"


def _designed_study(ws, starts, arms=("thiolate", "thiol"),
                    kind: str | None = "chemical_state_comparison", matched_on="sample",
                    classical: tuple[str, ...] = (), approved=False, classical_settle=(),
                    criteria=None, before=None, **design):
    """A study comparing two chemical states (``arms``, the first minus the
    second) from each of ``starts``: per start and arm a conditioning stage ``settle_…`` and
    the production stage ``sample_…`` continued from it, each coupled unless its arm is in
    ``classical``; the distance ``reach_<arm>_<start>`` declared over the production stage,
    run, collected and measured there as the start's ``values`` give it (an arm with none
    stays unmeasured), in its ``units`` (Å) over its ``windows`` (0 to 2 ps), with the
    standard error its ``errors`` give an arm. Comparison
    ``thiol_state`` matches the arms on their ``matched_on`` stages. A guided design of
    ``kind`` binds each arm's deliverable over its production stage (a start's ``bound``
    names another stage for an arm), with ``design``'s expectation; ``kind`` None states
    the comparison alone. With ``approved``, bind the recorded evidence to an approval. An
    arm in ``classical_settle`` conditions classically before its coupled production; the
    protocol holds the ``criteria`` set; ``before`` runs on the study before any
    production stage is run."""
    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.evidence import CoverageSpan
    from myrmidon.core.observable import Measurement, MeasurementContext, Quantity
    from myrmidon.core.provenance import ProvenanceEvent
    from myrmidon.core.simulation import SimulationSpec, read_protocol, write_protocol

    cells = [(s, arm, f"{arm}_{s['id']}") for s in starts for arm in arms]
    write_protocol(ws, SimulationSpec.model_validate({
        "stages": [_stage(f"{step}_{of}", "NVT", **(
            {} if arm in classical or (step == "settle" and arm in classical_settle)
            else {"regime": "qmmm", "qm_region": QM_REGION}), **(
            {"starts_from": f"settle_{of}"} if step == "sample" else {}))
            for _, arm, of in cells for step in ("settle", "sample")],
        "observables": {f"reach_{of}": {**REACH, "over": f"sample_{of}"}
                        for _, _, of in cells},
        "comparisons": {"thiol_state": {
            "hypothesis": "the thiolate sits nearer the carbon it attacks",
            "competing_explanation": "the arms differ by the conformer each started from",
            "observable": "reach", "arms": list(arms), "matched_starts": [
                {"id": s["id"], "independence": s.get("independence", "independent_conformer"),
                 "stages": {arm: f"{matched_on}_{arm}_{s['id']}" for arm in arms}}
                for s in starts]}},
        **({"active_site": {"kind": kind, "comparison": "thiol_state", **design, "bindings": {
            s["id"]: {arm: {"stage": s.get("bound", {}).get(arm, f"sample_{arm}_{s['id']}"),
                            "deliverable": f"reach_{arm}_{s['id']}"} for arm in arms}
            for s in starts}}} if kind else {}),
        **({"criteria": criteria} if criteria else {})}))
    if before is not None:
        before(ws)
    mandate = ""
    if approved:
        from myrmidon.core import mandate as mandates

        held = mandates.write_mandate(ws, mandates.Mandate(
            question="Does the thiolate stay closer?", ceiling_core_h=50, status="ready"))
        mandates.record_approval(ws, held, approver="researcher", via="terminal")
        mandate = held.digest
    declared = read_protocol(ws).observables
    for s, arm, of in cells:
        stage = f"sample_{of}"
        submitted = ws.ledger.append(ProvenanceEvent(tool="stage_run", mandate=mandate,
                                                     knowledge_refs=[f"stage:{stage}"]))
        path = ws.stage(stage) / "sample.trr"
        path.write_text(f"recorded trajectory for {stage}")
        outputs = [ArtifactRef.from_path(path, "trajectory", ws.root)]
        ws.ledger.append(ProvenanceEvent(tool="job_collect", mandate=mandate,
                                         outputs=outputs, knowledge_refs=[f"collects:{submitted}"]))
        if s["values"].get(arm) is None:
            continue
        m = Measurement.of(
            declared[f"reach_{of}"], deliverable=f"reach_{of}", frames=5,
            quantities=[Quantity(name="reach", unit=s.get("units", {}).get(arm, "Å"),
                                 statistics={"mean": s["values"][arm],
                                             "effective_samples": 40.0,
                                             **({"standard_error": s["errors"][arm]}
                                                if arm in s.get("errors", {}) else {})})],
            context=MeasurementContext(run_id=f"{stage}@{submitted}", coverage=CoverageSpan(
                observed_start_ps=0.0, observed_end_ps=s.get("windows", {}).get(arm, 2.0))))
        ws.ledger.append(ProvenanceEvent(tool="observable_measure", mandate=mandate,
                                         measured=m.measured(), result=m))


# (how the study differs from two coupled states measured from the starts given, the starts,
# the claim, what refuses it: (id, reason); the comparison as its design bears it out: each
# completed start's signed difference, their mean, its sign, whether it reaches the smallest
# effect that matters, the starts whose arms sample windows of different lengths, and why the
# design does not resolve). The difference follows the declared order and reverses with it;
# the sign and size are stated beside the ones expected, never read from the claim's words.
# Missing data, mixed units, a binding on another stage and a comparison named two ways give
# no supported effect; how many starts, and how matched their windows, a claim needs is the
# approved criteria's, never the gate's. A corrected baseline design subtracts its two bound
# runs and states their windows. One
# arm's observation stands beside the comparison, under that arm's own label. A comparison
# matched on the conditioning stages, with no design, binds nothing measured over the
# production stages continued from them, and a claim on those two measurements compares the
# arms unbound
DESIGNED = [
    ({"expected_sign": "negative", "meaningful_effect": 0.3}, TWO, CONTRAST, [],
     ([-0.5, -0.7], -0.6, "negative", True, [], [])),
    ({"arms": ("thiol", "thiolate"), "expected_sign": "negative"}, TWO, CONTRAST, [],
     ([0.5, 0.7], 0.6, "positive", None, [], [])),
    ({}, [*TWO, {**THIRD, "values": {"thiolate": 2.2}}], CONTRAST,
     [(INCOMPLETE, "incomplete_comparison")], ([-0.5, -0.7], -0.6, "negative", None, [], [])),
    ({}, [*TWO, {**THIRD, "units": {"thiol": "nm"}}], CONTRAST,
     [(INCOMPLETE, "incomplete_comparison")], ([-0.5, -0.7], -0.6, "negative", None, [], [])),
    ({}, [*TWO, {**THIRD, "bound": {"thiol": "settle_thiol_c"}}], CONTRAST,
     [(INCOMPLETE, "unresolved_design"), (INCOMPLETE, "incomplete_comparison")],
     ([-0.5, -0.7], -0.6, "negative", None, [], ["stage_mismatch"])),
    ({}, [{**TWO[0], "independence": "shared_start"}], CONTRAST, [],
     ([-0.5], -0.5, "negative", None, [], [])),
    ({}, TWO, {"status": "supported", "comparison": "thiol_state",
               "evidence": {"kind": "contrast", "comparison": "pocket"}},
     [("CLAIM_UNKNOWN_DELIVERABLE", "comparison_mismatch")],
     ([-0.5, -0.7], -0.6, "negative", None, [], [])),
    ({"kind": "classical_baseline_comparison", "arms": ("coupled", "classical"),
      "classical": ("classical",)},
     [{"id": "a", "independence": "shared_start",
       "values": {"coupled": 3.41, "classical": 3.05},
       "windows": {"coupled": 0.3, "classical": 800.0}}], CONTRAST, [],
     ([0.36], 0.36, "positive", None, ["a"], [])),
    ({}, TWO, {"status": "supported", "evidence": {
        "kind": "within_state", "state": "thiolate", "stage": "sample_thiolate_a",
        "deliverable": "reach_thiolate_a"}}, [],
     ([-0.5, -0.7], -0.6, "negative", None, [], [])),
    ({}, TWO, {"status": "supported", "evidence": {
        "kind": "within_state", "state": "thiol", "stage": "sample_thiolate_a",
        "deliverable": "reach_thiolate_a"}}, [("CLAIM_UNKNOWN_DELIVERABLE", "state_unbound")],
     ([-0.5, -0.7], -0.6, "negative", None, [], [])),
    ({"kind": None, "matched_on": "settle"}, TWO[:1],
     {"status": "supported", "comparison": "thiol_state"},
     [(INCOMPLETE, "unresolved_design"), (INCOMPLETE, "incomplete_comparison")],
     ([], None, None, None, [], ["binding_missing", "binding_missing"])),
    ({"kind": None, "matched_on": "settle"}, TWO[:1],
     {"status": "supported", "deliverables": ["reach_thiolate_a", "reach_thiol_a"]},
     [(INCOMPLETE, "unbound_cross_arm")],
     ([], None, None, None, [], ["binding_missing", "binding_missing"])),
]


@pytest.mark.parametrize("study,starts,claim,refused,drawn", DESIGNED)
def test_a_designed_contrast_is_the_signed_difference_of_the_measurements_it_binds(
        ws_ctx, study, starts, claim, refused, drawn):
    from myrmidon.core.simulation import read_protocol
    from myrmidon.orchestration.position import LedgerView
    from myrmidon.orchestration.report import (
        ClaimVerdict,
        _counted,
        claim_findings,
        comparison_evidence,
    )

    ws = ws_ctx.workspace
    _designed_study(ws, starts, **study)
    found = claim_findings(ws, [ClaimVerdict(claim="the thiolate is held nearer", **claim)])
    stated = comparison_evidence(ws, read_protocol(ws), LedgerView.read(ws),
                                 *_counted(ws))["thiol_state"]
    assert ([(f.id, f.details["reason"]) for f in found],
            ([round(p["contrast"], 6) for p in stated["per_start"]],
             round(stated["mean_contrast"], 6) if stated["per_start"] else None,
             stated["measured_sign"], stated["exceeds_meaningful_effect"],
             [start for start, ratio in stated["window_ratio"].items() if ratio != 1],
             [u["reason"] for u in stated["unresolved"]])) == (refused, drawn)


def _pair(a: dict, b: dict, **start) -> list[dict]:
    """Two starts ``a`` and ``b`` of the thiol-state comparison with the arm values given."""
    return [{"id": "a", "values": a, **start}, {"id": "b", "values": b, **start}]


PLUS, ZERO, MINUS = {"thiolate": 3.0, "thiol": 2.0}, {"thiolate": 2.0, "thiol": 2.0}, {
    "thiolate": 2.0, "thiol": 3.0}


# (the starts, the arms; the comparison: completed of attempted starts, the positive, negative
# and zero differences, the mean, whether an interval is given, the unit, and per start
# without a difference the arms that lack a value, "" where its arms state different units).
# A missing arm is no zero and a zero no reversal; differences in several units have no mean,
# and a third arm's unit is no part of the two it does not enter
COUNTED = {
    "all missing": (_pair({}, {}), ("thiolate", "thiol"),
                    (0, 2, (0, 0, 0), None, False, "",
                     {"a": ["thiolate", "thiol"], "b": ["thiolate", "thiol"]})),
    "+1 and missing": (_pair(PLUS, {"thiolate": 3.0}), ("thiolate", "thiol"),
                       (1, 2, (1, 0, 0), 1.0, False, "Å", {"b": ["thiol"]})),
    "all zero": (_pair(ZERO, ZERO), ("thiolate", "thiol"),
                 (2, 2, (0, 0, 2), 0.0, True, "Å", {})),
    "+1 and zero": (_pair(PLUS, ZERO), ("thiolate", "thiol"),
                    (2, 2, (1, 0, 1), 0.5, True, "Å", {})),
    "-1 and zero": (_pair(MINUS, ZERO), ("thiolate", "thiol"),
                    (2, 2, (0, 1, 1), -0.5, True, "Å", {})),
    "+1 and -1": (_pair(PLUS, MINUS), ("thiolate", "thiol"),
                  (2, 2, (1, 1, 0), 0.0, True, "Å", {})),
    "units within a start": ([{"id": "a", "values": PLUS},
                              {"id": "b", "values": PLUS, "units": {"thiol": "nm"}}],
                             ("thiolate", "thiol"), (1, 2, (1, 0, 0), 1.0, False, "", {"b": [""]})),
    "units across starts": ([{"id": "a", "values": PLUS},
                             {"id": "b", "values": PLUS, "units": {"thiolate": "nm",
                                                                   "thiol": "nm"}}],
                            ("thiolate", "thiol"), (2, 2, (2, 0, 0), None, False, "", {})),
    "third arm": (_pair({**PLUS, "other": 0.1}, {**PLUS, "other": 0.1},
                        units={"other": "nm"}), ("thiolate", "thiol", "other"),
                  (2, 2, (2, 0, 0), 1.0, True, "Å", {})),
    "errors of both arms and of one": (
        [{"id": "a", "values": PLUS, "errors": {"thiolate": 0.3, "thiol": 0.4}},
         {"id": "b", "values": PLUS, "errors": {"thiol": 0.4}}],
        ("thiolate", "thiol"), (2, 2, (2, 0, 0), 1.0, True, "Å", {})),
}


@pytest.mark.parametrize(("starts", "arms", "drawn"), COUNTED.values(), ids=COUNTED)
def test_comparisons_distinguish_missing_zero_and_reversal(ws_ctx, starts, arms, drawn):
    from myrmidon.core.simulation import read_protocol
    from myrmidon.orchestration.position import LedgerView
    from myrmidon.orchestration.report import _counted, comparison_evidence

    ws = ws_ctx.workspace
    _designed_study(ws, starts, arms=arms)
    found = comparison_evidence(ws, read_protocol(ws), LedgerView.read(ws),
                                *_counted(ws))["thiol_state"]
    assert (found["completed_starts"], found["attempted_starts"],
            (found["positive_starts"], found["negative_starts"], found["zero_starts"]),
            found["mean_contrast"], found["across_start_interval"] is not None, found["unit"],
            {s: [m["arm"] for m in missing] for s, missing in found["unavailable"].items()}
            ) == drawn
    assert all(m["reason"] for missing in found["unavailable"].values() for m in missing)
    # a difference states its error within its two runs only where both arms state one:
    # 0.3 and 0.4 in quadrature; else the arms that state none
    errors = {s["id"]: s.get("errors", {}) for s in starts}
    assert [(p["within_run_standard_error"], p["without_standard_error"])
            for p in found["per_start"]] == [
        (pytest.approx(0.5) if len(errors[p["start"]]) == 2 else None,
         [arm for arm in arms[:2] if arm not in errors[p["start"]]])
        for p in found["per_start"]]


#: one state's shell, counted as the protocol states it, and the frames a run of it sampled
SHELL = {"property": "coordination_number", "target": "ion", "reference": "site",
         "cutoff_angstrom": 2.6}
SHELL_TIMES = [0.0, 1.0, 2.0, 3.0, 4.0]
SHELL_COUNTS = [6.0, 6.0, 5.0, 5.0, 6.0]
OBSERVED = {"kind": "within_state", "state": "resting", "stage": "sample",
            "deliverable": "shell"}
PRIMARY = {"claim": "six donors hold the ion", "status": "supported", "evidence": OBSERVED}


def _single_state_study(ctx, statistics=None, measured_as=SHELL, on_run="", finding=None,
                        extended=False, criteria=None) -> str:
    """A study with no mandate whose guided design characterizes one state (``resting``)
    over the coupled stage ``sample``, continued from the classical ``settle``: the shell
    count ``shell`` its primary deliverable, the same count declared over ``settle``
    (``settling``) and one never measured (``never``). Both stages ran and were collected;
    ``shell`` is measured over ``sample``'s run (or the run ``on_run`` names) as
    ``measured_as`` defines it, with ``statistics``, into the archive its extractor lays
    out, and ``settling`` over ``settle``'s; a script recorded ``donor_gap`` over
    ``sample``. ``finding`` is what an inspection of ``sample`` left (``_claimed_study``);
    with ``extended``, ``sample``'s run is continued after it was measured; ``criteria``, the
    criteria set the protocol holds. Returns ``sample``'s run."""
    import numpy as np
    from tests.conftest import planted_segments

    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.evidence import CoverageSpan
    from myrmidon.core.observable import (
        Measurement,
        MeasurementContext,
        Observable,
        Quantity,
        ScriptMeasurements,
    )
    from myrmidon.core.provenance import ProvenanceEvent
    from myrmidon.core.simulation import SimulationSpec, write_protocol
    from myrmidon.core.stage_run import StageRun
    from myrmidon.core.validation import Theirs

    ws = ctx.workspace
    write_protocol(ws, SimulationSpec.model_validate({
        "stages": [_stage("settle", "NVT"),
                   _stage("sample", "NVT", regime="qmmm", qm_region=QM_REGION,
                          starts_from="settle")],
        "observables": {"shell": {**SHELL, "over": "sample"},
                        "settling": {**SHELL, "over": "settle"},
                        "never": {**SHELL, "cutoff_angstrom": 3.0, "over": "sample"}},
        "active_site": {"kind": "single_state", "state": "resting", "production": ["sample"],
                        "primary": [{"stage": "sample", "deliverable": "shell"}]},
        **({"criteria": criteria} if criteria else {})}))
    runs = {}
    for stage in ("settle", "sample"):
        planted_segments(ctx, stage, [{"trajectory": (f"{stage}/{stage}.trr", stage)}])
        runs[stage] = StageRun.of(ws, stage).run_id
    for name, stage, stated, run in (("settling", "settle", SHELL, runs["settle"]),
                                     ("shell", "sample", measured_as,
                                      on_run or runs["sample"])):
        path = ws.stage("analysis") / f"{stage}_{name}.npz"
        np.savez(path, time_ps=SHELL_TIMES, coordination_number=SHELL_COUNTS,
                 first_serial=[11, 21, 31, 41, 51, 61], occupancy=[1.0] * 5 + [0.6])
        ws.ledger.append(ProvenanceEvent(
            tool="observable_measure",
            outputs=[ArtifactRef.from_path(path, "data", root=ws.root)],
            result=Measurement.of(
                Observable(**stated, over=stage), deliverable=name, file=ws.relpath(path),
                frames=5, data={"axis": "time_ps", "metric": "coordination_number"},
                quantities=[Quantity(name="coordination_number", statistics=statistics or {
                    "mean": 5.6, "effective_samples": 30.0})],
                context=MeasurementContext(run_id=run, coverage=CoverageSpan(
                    observed_start_ps=0.0, observed_end_ps=4.0, frames=5)))))
    ws.ledger.append(ProvenanceEvent(tool="script_run", result=ScriptMeasurements(
        measurements=[{"name": "donor_gap", "stage": "sample", "unit": "Å",
                       "statistics": {"mean": 2.1}}])))
    if finding:
        (ws.root / "sample.inspect.json").write_text("{}")
        ws.ledger.append(ProvenanceEvent(
            tool="stage_inspect", params={"stage": "sample"},
            outputs=[ArtifactRef.from_path(ws.root / "sample.inspect.json", "inspection",
                                           ws.root)],
            findings=[Theirs(id=finding, message="a finding a person decides on")]))
    if extended:
        planted_segments(ctx, "sample", [{"trajectory": ("sample/sample.part0002.trr", "")}],
                         [{"continue_run": True}])
    return runs["sample"]


# (how the study's primary measurement differs from a current one of thirty uncorrelated
# samples, the observation a supported claim rests on beyond OBSERVED, what refuses the
# claim: (id, reason, and the state and stage observed where they are what refuses it); what
# the harness states of it: the estimate, its uncertainty, the
# window and frames sampled, why it states no result, the findings it carries). The numbers
# are the measurement's; an uncertainty it did not estimate stays None. Conditioning is no
# evidence of the state, nor is another state's label, a deliverable nothing measured, a
# measurement of another definition, of an earlier run or of the run before it was extended,
# or a finding left open on its provenance; how many effective samples a claim needs is the
# approved criteria's, never the gate's
WITHIN = [
    ({}, {}, [], (5.6, None, (0.0, 4.0), 5, "", [])),
    ({"statistics": {"mean": 5.6, "standard_error": 0.2, "effective_samples": 30.0}}, {}, [],
     (5.6, 0.2, (0.0, 4.0), 5, "", [])),
    ({}, {"stage": "settle", "deliverable": "settling"},
     [("CLAIM_UNKNOWN_DELIVERABLE", "not_production", "resting", "settle")],
     (None, None, (0.0, 4.0), 5, "not_production", [])),
    ({}, {"state": "oxidised"},
     [("CLAIM_UNKNOWN_DELIVERABLE", "state_unbound", "oxidised", "sample")],
     (None, None, (0.0, 4.0), 5, "state_unbound", [])),
    ({}, {"deliverable": "never"}, [(INCOMPLETE, "unmeasured")],
     (None, None, None, None, "unmeasured", [])),
    ({"measured_as": {**SHELL, "cutoff_angstrom": 3.4}}, {},
     [(INCOMPLETE, "other_definition_or_run")],
     (None, None, (0.0, 4.0), 5, "other_definition_or_run", [])),
    ({"on_run": "sample@ev-earlier"}, {}, [(INCOMPLETE, "other_definition_or_run")],
     (None, None, (0.0, 4.0), 5, "other_definition_or_run", [])),
    ({"extended": True}, {}, [(INCOMPLETE, "other_definition_or_run")],
     (None, None, (0.0, 4.0), 5, "other_definition_or_run", [])),
    ({"statistics": {"mean": 5.6, "effective_samples": 4.0}}, {}, [],
     (5.6, None, (0.0, 4.0), 5, "", [])),
    ({"finding": "LEFT_FOR_A_PERSON"}, {}, [(INCOMPLETE, "open_finding")],
     (5.6, None, (0.0, 4.0), 5, "",
      [("LEFT_FOR_A_PERSON", "sample", "provenance")])),
]


# a claim resting on a deliverable it cites holds only as far as that deliverable's
# measurement reads its stage's latest collected run as it stands
@pytest.mark.parametrize("study,refused", [
    ({}, []),
    ({"on_run": "sample@ev-earlier"}, [(INCOMPLETE, "other_definition_or_run")]),
    ({"extended": True}, [(INCOMPLETE, "other_definition_or_run")]),
])
def test_a_claim_on_a_cited_deliverable_rests_on_its_measurement_of_the_run_that_stands(
        ws_ctx, study, refused):
    from myrmidon.orchestration.report import ClaimVerdict, claim_findings

    _single_state_study(ws_ctx, **study)
    found = claim_findings(ws_ctx.workspace, [ClaimVerdict(
        claim="six donors hold the ion", status="supported", kind="exploratory",
        deliverables=["shell"])])
    assert [(f.id, f.details["reason"]) for f in found] == refused


@pytest.mark.parametrize("study,observed,refused,stated", WITHIN)
def test_one_states_observation_is_its_measurement_over_the_interval_sampled(
        ws_ctx, study, observed, refused, stated):
    from myrmidon.orchestration.report import ClaimVerdict, claim_findings, claim_results

    ws = ws_ctx.workspace
    _single_state_study(ws_ctx, **study)
    claims = [ClaimVerdict(**{**PRIMARY, "evidence": {**OBSERVED, **observed}})]
    found = claim_findings(ws, claims)
    (result,) = claim_results(ws, claims, {})
    window = result["window"]
    assert ([(f.id, f.details["reason"],
              *(f.details[k] for k in ("state", "stage") if "state" in f.details))
             for f in found],
            (result["estimate"], result["uncertainty"],
             window and (window["start_ps"], window["end_ps"]), result["frames"],
             result["reason"], [(f["id"], f["stage"], f["source"])
                                for f in result["findings"]])) == (refused, stated)


#: a criteria set with one criterion for each scope: within-state claims, contrasts, a
#: thermostatted coupled stage, a classical stage
SCOPED = {"name": "scoped", "version": 1, "criteria": {name: {"value": 1, "governs": governs}
                                                       for name, governs in (
    ("of_state", {"claims": ["within_state"]}), ("of_contrast", {"claims": ["contrast"]}),
    ("of_coupled", {"stages": {"regime": ["qmmm"], "holds_temperature": [True]}}),
    ("of_classical", {"stages": {"regime": ["mm"]}}))}}


# (the study, the claim, the criteria and the measured facts stated beside it): an
# observation over a thermostatted coupled stage, and a contrast of two independent starts
BESIDE = [
    (lambda ctx: _single_state_study(ctx, criteria=SCOPED), PRIMARY,
     {"of_state": 1, "of_coupled": 1}, {"effective_samples": 30.0}),
    (lambda ctx: _designed_study(ctx.workspace, TWO),
     {"claim": "the thiolate is held nearer", **CONTRAST}, {},
     {"completed_starts": 2, "independent_starts": 2, "positive_starts": 0,
      "negative_starts": 2, "zero_starts": 0, "incomplete_starts": 0,
      "consistent_direction": True,
      "window_ratio": {"a": 1.0, "b": 1.0},
      "effective_samples": {f"{s}/{arm}": 40.0 for s in "ab" for arm in ("thiolate", "thiol")}}),
]


@pytest.mark.parametrize("study,claim,criteria,measured", BESIDE)
def test_a_claims_evidence_is_stated_beside_the_criteria_of_its_kind_and_stage(
        ws_ctx, study, claim, criteria, measured):
    from myrmidon.core.simulation import read_protocol
    from myrmidon.orchestration.position import LedgerView
    from myrmidon.orchestration.report import (
        ClaimVerdict,
        _counted,
        claim_results,
        comparison_evidence,
    )

    ws = ws_ctx.workspace
    study(ws_ctx)
    evidence = comparison_evidence(ws, read_protocol(ws), LedgerView.read(ws), *_counted(ws))
    (result,) = claim_results(ws, [ClaimVerdict(**claim)], evidence)
    assert (result["criteria"], result["measured"]) == (criteria, measured)


def _run_stage(ws, stage: str, qm_temperature: float | None = None, reads: str = "") -> str:
    """One run of ``stage``, submitted on the file ``reads`` names and collected; with
    ``qm_temperature``, inspected, the QM region's mean temperature over the closing window
    a criterion asks recorded in the run's own record. Its run id."""
    import json

    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.provenance import ProvenanceEvent

    submitted = ws.ledger.append(ProvenanceEvent(
        tool="stage_run", knowledge_refs=[f"stage:{stage}"],
        inputs=[ArtifactRef.from_path(ws.root / reads, "structure", ws.root)] if reads else []))
    path = ws.stage(stage) / f"{stage}.trr"
    path = path.with_name(f"{stage}_{len(list(path.parent.glob('*.trr')))}.trr")
    path.write_text(f"recorded trajectory of {submitted}")
    ws.ledger.append(ProvenanceEvent(tool="job_collect", knowledge_refs=[f"collects:{submitted}"],
                                     outputs=[ArtifactRef.from_path(path, "trajectory", ws.root)]))
    run = f"{stage}@{submitted}"
    if qm_temperature is not None:
        path = ws.stage(stage) / f"{run}.inspect.json"
        path.write_text(json.dumps({"over_requested_window": [{
            "quantity": "qm_temperature", "tail_fraction": 0.25, "from_ps": 1.5, "to_ps": 2.0,
            "mean": qm_temperature, "units": {"mean": "K"}, "run": run}]}))
        ws.ledger.append(ProvenanceEvent(tool="stage_inspect", params={"stage": stage}, outputs=[
            ArtifactRef.from_path(path, "inspection", ws.root)]))
    return run


def _trajectories(ws, stage: str) -> list[str]:
    """The trajectory each run of ``stage`` wrote, oldest first."""
    return sorted(ws.relpath(p) for p in ws.stage(stage).glob("*.trr"))


def _settled(*inspected: str):
    """Each conditioning stage run before any production; those of the arms ``inspected``
    inspected."""
    from myrmidon.core.simulation import read_protocol

    return lambda ws: [_run_stage(ws, st.name, 300.0 if st.name.split("_")[1] in inspected
                                  else None)
                       for st in read_protocol(ws).stages if st.name.startswith("settle_")]


ONE = [{"id": "a", "values": {"thiolate": 2.1, "thiol": 2.6}}]
#: per start and arm: the criteria governing its production stage; the stage holding its
#: temperature before it in the same regime, the criteria governing that one, which of its
#: runs and how it was traced, and why nothing is stated measured there; the stage of another
#: regime the walk stopped at
BY_TIME = (0, "inferred_by_time")
OWN = {"thiolate": (["of_coupled"], "settle_thiolate_a", ["of_coupled"], BY_TIME, "", ""),
       "thiol": (["of_coupled"], "settle_thiol_a", ["of_coupled"], BY_TIME, "", "")}

# (the study, what befalls it after its production ran, the upstream evidence of each arm):
# each arm's control is its own conditioning, never another arm's; a classical arm is held
# to no coupled criterion; a coupled arm conditioned classically names the runs followed
# and the stage it stopped at; a conditioning run again stands for the production run
# continued from it only once that production is run again from it, and its inspection
# leaves the earlier run's as it was; the run continued from is the one whose files the
# production read, and the latest before it in time only where it read none
LINEAGE = {
    "chemical states, one inspected": (
        {"starts": ONE, "before": _settled("thiolate")}, None,
        {"a/thiolate": OWN["thiolate"], "a/thiol": (*OWN["thiol"][:4], "not_inspected", "")}),
    "classical baseline": (
        {"starts": [{"id": "a", "independence": "shared_start",
                     "values": {"coupled": 3.41, "classical": 3.05}}],
         "arms": ("coupled", "classical"), "classical": ("classical",),
         "kind": "classical_baseline_comparison", "before": _settled("coupled", "classical")},
        None, {"a/coupled": (["of_coupled"], "settle_coupled_a", ["of_coupled"],
                             BY_TIME, "", ""),
               "a/classical": (["of_classical"], "settle_classical_a", ["of_classical"],
                               (0, "inferred_by_time"), "", "")}),
    "coupled after classical conditioning": (
        {"starts": ONE, "classical_settle": ("thiol",), "before": _settled("thiolate")},
        None, {"a/thiolate": OWN["thiolate"],
               "a/thiol": (["of_coupled"], None, None, None, None, "settle_thiol_a")}),
    "three arms": (
        {"starts": [{"id": "a", "values": {"thiolate": 2.1, "thiol": 2.6, "other": 2.4}}],
         "arms": ("thiolate", "thiol", "other"), "before": _settled("other")}, None,
        {"a/thiolate": (*OWN["thiolate"][:4], "not_inspected", ""),
         "a/thiol": (*OWN["thiol"][:4], "not_inspected", ""),
         "a/other": (["of_coupled"], "settle_other_a", ["of_coupled"],
                     (0, "inferred_by_time"), "", "")}),
    "conditioning run again": (
        {"starts": ONE, "before": _settled("thiolate", "thiol")},
        lambda ws: _run_stage(ws, "settle_thiol_a"), {f"a/{arm}": own for arm, own in OWN.items()}),
    "conditioning run again and inspected": (
        {"starts": ONE, "before": _settled("thiolate", "thiol")},
        lambda ws: _run_stage(ws, "settle_thiol_a", 310.0),
        {f"a/{arm}": own for arm, own in OWN.items()}),
    "production continued from the earlier of two conditioning runs": (
        {"starts": ONE, "before": lambda ws: [_settled("thiolate", "thiol")(ws),
                                              _run_stage(ws, "settle_thiol_a", 310.0)]},
        lambda ws: _run_stage(ws, "sample_thiol_a", reads=_trajectories(ws, "settle_thiol_a")[0]),
        {"a/thiolate": OWN["thiolate"],
         "a/thiol": (*OWN["thiol"][:3], (0, "input_hashes"), "", "")}),
    "conditioning and production run again": (
        {"starts": ONE, "before": _settled("thiolate", "thiol")},
        lambda ws: [_run_stage(ws, "settle_thiol_a"), _run_stage(ws, "sample_thiol_a")],
        {"a/thiolate": OWN["thiolate"],
         "a/thiol": (*OWN["thiol"][:3], (1, "inferred_by_time"), "not_inspected", "")}),
}


@pytest.mark.parametrize(("study", "then", "upstream"), LINEAGE.values(), ids=LINEAGE)
def test_claim_controls_follow_each_contrasted_arms_own_lineage(ws_ctx, study, then,
                                                                upstream):
    from myrmidon.core.simulation import read_protocol
    from myrmidon.core.stage_run import StageRun
    from myrmidon.orchestration.position import LedgerView
    from myrmidon.orchestration.report import (
        ClaimVerdict,
        _counted,
        claim_results,
        comparison_evidence,
    )

    ws = ws_ctx.workspace
    _designed_study(ws, criteria=SCOPED, **study)
    if then is not None:
        then(ws)
    view = LedgerView.read(ws)
    drawn = comparison_evidence(ws, read_protocol(ws), view, *_counted(ws))
    stated = {f"{a['start']}/{a['arm']}": a["controls"] for a in drawn["thiol_state"]["arms"]}
    runs = {name: [r.run_id for r in StageRun.all(ws, name)] for name in
            {c["control"]["stage"] for c in stated.values() if c["control"]}}
    (result,) = claim_results(ws, [ClaimVerdict(claim="the arms differ", **CONTRAST)], drawn)
    assert {key: (sorted(c["followed"][0]["criteria"]),
                  (k := c["control"]) and k["stage"], k and sorted(k["criteria"]),
                  k and (runs[k["stage"]].index(k["run"]), k["traced_by"]), k and k["reason"],
                  (c["stopped_at"] or {}).get("stage", "")) for key, c in stated.items()
            } == upstream
    assert all(view.by_id[k["inspection"]].tool == "stage_inspect" for c in stated.values()
               if (k := c["control"]) and k["inspection"])
    assert result["controls"] == {key: stated[key] for key in result["controls"]}


def _figure(ws, name: str, evidence: dict | None) -> str:
    """A figure a script's call saved in the study, with the ``evidence`` it kept for it;
    its path."""
    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.provenance import ProvenanceEvent

    path = ws.stage("analysis") / name
    path.write_bytes(name.encode())
    side = path.with_name(name + ".myrmidon.json")
    if evidence is not None:
        side.write_text(json.dumps({"evidence": evidence}))
    ws.ledger.append(ProvenanceEvent(tool="script_run", outputs=[
        ArtifactRef.from_path(path, "figure", ws.root),
        *([ArtifactRef.from_path(side, "figure_evidence", ws.root)] if evidence else [])]))
    return ws.relpath(path)


def _figures(ws, run: str, kinds: tuple[str, ...]) -> dict[str, str]:
    """Figures of the single state's study saved in order, by kind: the shell count
    against time (``trace``; ``trace_in_nm`` states it in a length unit), its donors'
    occupancy (``occupancy``), the script's own donor gap (``gap``), and one saved with no
    evidence (``raw``). Each one's path."""
    shell = {"measurements": ["shell"], "run": run, "frames": 5,
             "sources": [ws.relpath(ws.stage("analysis") / "sample_shell.npz")]}
    on_time = {"quantity": "time_ps", "unit": "ps", "range": [0.0, 4.0]}

    def counted(unit: str) -> dict:
        return {**shell, "plot": "state_trace", "axes": {"x": on_time, "y": {
            "quantity": "coordination_number", "unit": unit, "range": [5.0, 6.0]}}}

    evidence = {
        "trace": counted(""), "trace_in_nm": counted("nm"),
        "occupancy": {**shell, "plot": "occupancy", "axes": {"y": {
            "quantity": "occupancy", "unit": "", "range": [0.6, 1.0]}}},
        "gap": {"measurements": ["donor_gap"], "run": run, "sources": ["sample/sample.trr"]},
        "raw": None}
    return {kind: _figure(ws, f"{kind}.png", evidence[kind]) for kind in kinds}


THREE_FIGURES = ("trace", "occupancy", "gap")

# (the claims of a single state's report, the figures saved before it; what the report
# still owes: (id, the reason, or the figure roles missing)). A guided design's report rests
# on a primary claim whose typed evidence is the design's, and on three figures that stand:
# the first shows the primary measurement, and a figure with no evidence, or one that states
# the measured count in another unit, takes no role
OWED = [
    ([], (), [("WORKFLOW_PRIMARY_CLAIM_MISSING", "no_primary_claim"),
              ("WORKFLOW_FIGURES_MISSING", ["primary", "process", "motif"])]),
    ([PRIMARY], THREE_FIGURES, []),
    ([{**PRIMARY, "kind": "exploratory"}], THREE_FIGURES,
     [("WORKFLOW_PRIMARY_CLAIM_MISSING", "no_primary_claim")]),
    ([{"claim": "six donors hold the ion", "status": "supported", "deliverables": ["shell"]}],
     THREE_FIGURES, [("WORKFLOW_PRIMARY_CLAIM_MISSING", "primary_claim_unbound")]),
    ([PRIMARY], ("trace", "occupancy", "raw"), [("WORKFLOW_FIGURES_MISSING", ["motif"])]),
    ([PRIMARY], ("gap",), [("WORKFLOW_FIGURES_MISSING", ["primary", "motif"])]),
    ([PRIMARY], ("trace_in_nm", "occupancy", "gap"), [("WORKFLOW_FIGURES_MISSING", ["motif"])]),
]


@pytest.mark.parametrize("claims,saved,owed", OWED)
def test_a_guided_designs_report_owes_its_primary_claim_and_three_figures_that_stand(
        ws_ctx, claims, saved, owed):
    from myrmidon.orchestration.report import StudyReportRequest, study_report_gate

    _figures(ws_ctx.workspace, _single_state_study(ws_ctx), saved)
    found, _ = study_report_gate(ws_ctx, StudyReportRequest(claims=claims))
    assert [(f.id, f.severity, f.details.get("reason", f.details.get("missing")))
            for f in found] == [(code, "block", what) for code, what in owed]


def _study_read(ctx, paths):
    from myrmidon.core.provenance import ProvenanceEvent

    ctx.workspace.ledger.append(ProvenanceEvent(tool="file_read",
                                                params={"path": "report.md"}))


def _review_noted(ctx, paths):
    from myrmidon.core.provenance import ProvenanceEvent

    ctx.workspace.ledger.append(ProvenanceEvent(
        tool="workflow_review", params={"checkpoint": "post_analysis", "decision": "approve"}))


def _measured_again(ctx, paths):
    from myrmidon.core.observable import ScriptMeasurements
    from myrmidon.core.provenance import ProvenanceEvent

    ctx.workspace.ledger.append(ProvenanceEvent(tool="script_run", result=ScriptMeasurements(
        measurements=[{"name": "donor_gap", "stage": "sample", "unit": "Å",
                       "statistics": {"mean": 2.2}}])))


def _figure_replaced(ctx, paths):
    (ctx.workspace.root / paths["occupancy"]).write_bytes(b"drawn again")


def _report_edited(ctx, paths):
    (ctx.workspace.root / "report.md").write_text("another conclusion\n")


def _report_written_again(ctx, paths):
    assert REGISTRY.call("study_report", ctx, {
        "claims": [{**PRIMARY, "caveats": ["one run"]}]}).ok


# (what happens after a single state's report is written; whether a review of the study
# as it stood still stands, how the report stands then, the figures that still stand as
# artifacts). Reading the study and noting a review change nothing a review rests on; a
# measurement, a figure drawn again and a report edited or written again each do
REVIEWED = [
    (_study_read, True, "current", ["trace.png", "occupancy.png", "gap.png"]),
    (_review_noted, True, "current", ["trace.png", "occupancy.png", "gap.png"]),
    (_measured_again, False, "stale", ["trace.png", "occupancy.png", "gap.png"]),
    (_figure_replaced, False, "held", ["trace.png", "gap.png"]),
    (_report_edited, False, "changed", ["trace.png", "occupancy.png", "gap.png"]),
    (_report_written_again, False, "current", ["trace.png", "occupancy.png", "gap.png"]),
]


@pytest.mark.parametrize("then,stands,report,figures", REVIEWED)
def test_a_review_stands_until_the_evidence_it_read_changes(ws_ctx, then, stands, report,
                                                            figures):
    from myrmidon.core.artifacts import sha256_file
    from myrmidon.orchestration.report import review_snapshot

    ws = ws_ctx.workspace
    paths = _figures(ws, _single_state_study(ws_ctx), THREE_FIGURES)
    proposed = review_snapshot(ws_ctx, "pre_spend")
    assert REGISTRY.call("study_report", ws_ctx, {"claims": [PRIMARY]}).ok
    before = review_snapshot(ws_ctx, "post_analysis")
    then(ws_ctx, paths)
    after = review_snapshot(ws_ctx, "post_analysis")
    assert ((before["guided"], before["design"]["kind"], before["report"]["status"],
             [(f["path"], f["type"], f["role"]) for f in before["figures"]]),
            after["digest"] == before["digest"], after["report"]["status"],
            [(f["path"].rpartition("/")[2], f["sha256"]) for f in after["figures"]],
            review_snapshot(ws_ctx, "pre_spend")["digest"] == proposed["digest"],
            proposed["report"]["status"]) == (
        (True, "single_state", "current",
         [(paths[kind], "image/png", role)
          for kind, role in zip(THREE_FIGURES, ("primary", "process", "motif"), strict=True)]),
        stands, report, [(name, sha256_file(ws.stage("analysis") / name)) for name in figures],
        True, "absent")


# (how the protocol moved since the approval, as core/mandate.py::approval_deviations reads
# it, whether the protocol as it stands is priced above the ceiling; the departures the
# report lists: (kind, stage, adjustment)). A stage lengthened within the locks and the
# ceiling is a permitted adjustment, told apart from one a lock holds and one that breaks
# the ceiling; an approval that kept no baseline is reported as that
_LONGER = {"stage": "sample", "approved": {"steps": 100, "duration_ps": None},
           "current": {"steps": 400, "duration_ps": None}, "within_locks": True}
MOVED = [
    ({"baseline": "recorded", "design_changed": False, "stage_lengths": []}, False, []),
    ({"baseline": "recorded", "design_changed": False, "stage_lengths": [_LONGER]}, False,
     [("stage_length", "sample", "permitted")]),
    ({"baseline": "recorded", "design_changed": False, "stage_lengths": [_LONGER]}, True,
     [("stage_length", "sample", "ceiling_breach")]),
    ({"baseline": "recorded", "design_changed": True,
      "stage_lengths": [{**_LONGER, "within_locks": False}]}, True,
     [("design_changed", None, None), ("stage_length", "sample", "outside_locks")]),
    ({"baseline": "not_recorded", "design_changed": None, "stage_lengths": []}, False,
     [("baseline_not_recorded", None, None)]),
    ({"baseline": "not_approved", "design_changed": None, "stage_lengths": []}, False, []),
]


@pytest.mark.parametrize("moved,over_ceiling,listed", MOVED)
def test_a_changed_stage_length_is_listed_against_the_approval_it_departs_from(
        moved, over_ceiling, listed):
    from myrmidon.orchestration.report import approval_changes, deviation_line

    found = approval_changes({"approval": "ev-approval", **moved}, over_ceiling)
    assert ([(d["kind"], d.get("stage"), d.get("adjustment")) for d in found],
            {d["event"] for d in found} <= {"ev-approval"},
            all(deviation_line(d) for d in found)) == (listed, True, True)


#: the calibration design: the candidate must cut the heavy-atom force error by a tenth on
#: the selection groups, and a pocket contact may lengthen by 0.2 Å at most
CALIBRATION = {"targets": ["LIG"], "net_charge": 0, "applicability": "one ligand, unbound",
               "endpoint": {"atoms": "target_heavy", "metric": "force_rmse",
                            "required_improvement": 0.1},
               "stages": ["charges"],
               "non_regression": [{"observable": "contact", "max_change": 0.2,
                                   "direction": "gain", "unit": "Å"}]}
CONTACT = {"property": "pair_distance", "pairs": {"contact": [1, 2]}}
BUNDLE = "fm/final/bundle"


def _calibration_study(ctx, candidate=8.0, fitted=(2.05, 2.15), labelled=False,
                       evaluated=True, revision=None) -> str:
    """A guided calibration: a dataset, one charge revision moving one charge, frozen as a
    bundle and scored on the sealed final groups (heavy-atom force error 10.0 for the parent,
    ``candidate`` for it), and the contact measured over the coupled reference and over
    paired classical runs from reserved starts, the parent's 2.0 and 2.1 Å, the fitted arm's
    ``fitted`` (a start each). ``revision`` states the fitted revision otherwise (its stage,
    closure, identifiability); ``labelled`` records the evaluation as one written with a
    label per revision. The parent arm of the first start ran and was measured into
    its data file. Returns the evaluation's event ("" where ``evaluated`` is False)."""
    import numpy as np
    from tests.conftest import planted_segments

    from myrmidon.core.artifacts import ArtifactRef, sha256_file
    from myrmidon.core.evidence import CoverageSpan
    from myrmidon.core.fitting import (
        DatasetSummary,
        FinalComparison,
        FitSummary,
        ForceErrors,
        FrozenEvaluationSummary,
        ParameterShift,
        ResidualGroup,
    )
    from myrmidon.core.observable import Measurement, MeasurementContext, Observable, Quantity
    from myrmidon.core.provenance import ProvenanceEvent
    from myrmidon.core.simulation import SimulationSpec, write_protocol
    from myrmidon.core.stage_run import StageRun

    ws = ctx.workspace
    top = ws.root / BUNDLE / "cand.top"
    top.parent.mkdir(parents=True)
    top.write_text("; candidate\n")
    (ws.root / "fit").mkdir()
    (ws.root / "fit" / "fit_001.r0.top").write_text("; fitted\n")
    (ws.root / "parent.top").write_text("; parent\n")
    starts = "ab"[:len(fitted)]
    write_protocol(ws, SimulationSpec.model_validate({
        "system": {"files": [{"path": "parent.top", "kind": "topology"},
                             {"path": f"{BUNDLE}/cand.top", "kind": "topology"}]},
        "stages": [_stage("reference", "NVT", regime="qmmm", qm_region=QM_REGION),
                   *(_stage(f"reserve_{s}", "NVT") for s in starts),
                   *(_stage(f"{arm}_{s}", "NVT", starts_from=f"reserve_{s}",
                            parameters_from=f"{BUNDLE}/cand.top" if arm == "fitted" else "")
                     for s in starts for arm in ("parent", "fitted"))],
        "observables": {"contact": {**CONTACT, "over": "parent_a"}},
        "force_matching": CALIBRATION}))

    def errors(heavy: float) -> ForceErrors:
        return ForceErrors(frames=4, force_rmse=heavy + 2.0, relative_force_rmse=0.5, groups=[
            ResidualGroup(group="target_heavy", atoms=6, force_rmse=heavy,
                          relative_force_rmse=0.4)])

    ws.ledger.append(ProvenanceEvent(tool="force_matching_dataset", result=DatasetSummary(
        name="d", reference="r.h5", trajectory="r.trr", topology="parent.top", coords="c",
        selection="s", index="i", parameters="m", frames=6, training_frames=[0, 1],
        held_out_frames=[2, 3], held_out=errors(10.0), final_frames=2)))
    ws.ledger.append(ProvenanceEvent(tool="force_matching_fit", result=FitSummary(
        fit="fit_001.r0", dataset="d", topology="fit/fit_001.r0.top",
        **{"stage": "charges", **(revision or {})}, held_out=errors(8.5),
        shifts=[ParameterShift(term="charge", atoms=["C1"], quantity="q", parent=-0.1,
                               fitted=-0.2)]),
        outputs=[ArtifactRef.from_path(ws.root / "fit" / "fit_001.r0.top", "topology",
                                       root=ws.root)]))
    event = ""
    if evaluated:
        event = ws.ledger.append(ProvenanceEvent(
            tool="force_matching_evaluate", result=FrozenEvaluationSummary(
                dataset="d", final_sha256=["x"], selected_fit="fit_001.r0",
                parent_topology_sha256="p", topology=f"{BUNDLE}/cand.top", bundle=BUNDLE,
                bundle_files={"cand.top": sha256_file(top)}, bundle_manifest_sha256="m",
                final_frames=2, **({"verification": {"fit_001.r0": "underidentified"}}
                                   if labelled else {"revisions": ["fit_001.r0"]}),
                final=[FinalComparison(group="all", parent=errors(10.0),
                                       candidate=errors(candidate))]),
            outputs=[ArtifactRef.from_path(top, "topology", root=ws.root)]))
    planted_segments(ctx, "parent_a", [{"trajectory": ("parent_a/parent_a.trr", "md")}])
    data = ws.stage("analysis") / "parent_a_contact.npz"
    np.savez(data, time_ps=[0.0, 1.0, 2.0], pair_distance=[1.9, 2.0, 2.1])
    means = {"reference": 2.0, **{f"parent_{s}": 2.0 + 0.1 * n for n, s in enumerate(starts)},
             **{f"fitted_{s}": v for s, v in zip(starts, fitted, strict=True)}}
    for stage, mean in means.items():
        held = stage == "parent_a"
        ws.ledger.append(ProvenanceEvent(
            tool="observable_measure",
            outputs=[ArtifactRef.from_path(data, "data", root=ws.root)] if held else [],
            result=Measurement.of(
                Observable(**CONTACT, over=stage), quantities=[
                    Quantity(name="contact", unit="Å", statistics={"mean": mean, "sd": 0.1})],
                **({"deliverable": "contact", "file": ws.relpath(data), "frames": 3,
                    "data": {"axis": "time_ps", "metric": "pair_distance"},
                    "context": MeasurementContext(
                        run_id=StageRun.of(ws, "parent_a").run_id,
                        coverage=CoverageSpan(observed_start_ps=0.0, observed_end_ps=2.0,
                                              frames=3))} if held else {}))))
    return event


def _scored(ctx) -> dict:
    from myrmidon.core.simulation import read_protocol
    from myrmidon.orchestration.report import calibration_evidence

    ws = ctx.workspace
    return calibration_evidence(ws, read_protocol(ws), list(ws.ledger.events()))


def _bundle_edited(ws):
    (ws.root / BUNDLE / "cand.top").write_text("; edited by hand\n")


def _decided(ws):
    from myrmidon.core.evidence import Basis, StudyDecision
    from myrmidon.core.provenance import ProvenanceEvent
    from myrmidon.orchestration.report import RECOMMENDATION_DECISION

    category, subject = RECOMMENDATION_DECISION
    ws.ledger.append(ProvenanceEvent(tool="decision_record", result=StudyDecision(
        category=category, subject=subject, choice="keep the parent topology", by="model",
        basis=Basis(says="the contact lengthens in both paired starts"))))


def _decided_then_scored_again(ws):
    """A decision recorded on a candidate, then an evaluation recorded after it."""
    from myrmidon.core.fitting import FrozenEvaluationSummary
    from myrmidon.core.provenance import ProvenanceEvent

    _decided(ws)
    scored = next(ev for ev in ws.ledger.events()
                  if isinstance(ev.result, FrozenEvaluationSummary))
    ws.ledger.append(ProvenanceEvent(tool=scored.tool, result=scored.result))


ENDPOINT = "force_rmse over target_heavy"
ON_SELECTION = ("endpoint_reduction", f"selection groups, {ENDPOINT}", 0.15, 0.1, 0.05, None)
ON_FINAL = ("endpoint_reduction", f"sealed final groups, {ENDPOINT}", 0.2, 0.1, 0.1, None)
CONTACT_KEPT = ("paired_change", "contact", 0.05, 0.2, -0.15, 0.0)
# (the study; what is done after; each criterion's row (criterion, of, value, bound, value
# minus bound, uncertainty), the bundle files changed, the revisions fitted through, the
# decision recorded). Each row states its numbers whichever side of its bound they lie on,
# and nothing is concluded for the reader
SCORED = [
    ({}, None, [ON_SELECTION, ON_FINAL, CONTACT_KEPT], [], ["fit_001.r0"], None),
    # a 20 % sealed reduction beside a contact that lengthens past its bound in paired runs
    ({"fitted": (2.6, 2.75)}, _decided,
     [ON_SELECTION, ON_FINAL, ("paired_change", "contact", 0.625, 0.2, 0.425, 0.025)], [],
     ["fit_001.r0"], "keep the parent topology"),
    # a decision recorded before the evaluation that stands is not this candidate's
    ({}, _decided_then_scored_again, [ON_SELECTION, ON_FINAL, CONTACT_KEPT], [],
     ["fit_001.r0"], None),
    ({"candidate": 9.5}, None,
     [ON_SELECTION, (*ON_FINAL[:2], 0.05, 0.1, -0.05, None), CONTACT_KEPT], [],
     ["fit_001.r0"], None),
    # an evaluation recorded with a label per revision names its revisions, not the labels
    ({"labelled": True}, None, [ON_SELECTION, ON_FINAL, CONTACT_KEPT], [], ["fit_001.r0"],
     None),
    # one paired start has no spread across starts
    ({"fitted": (2.05,)}, None,
     [ON_SELECTION, ON_FINAL, ("paired_change", "contact", 0.05, 0.2, -0.15, None)], [],
     ["fit_001.r0"], None),
    ({"fitted": (2.1, 2.5)}, None,
     [ON_SELECTION, ON_FINAL, ("paired_change", "contact", 0.25, 0.2, 0.05, 0.15)], [],
     ["fit_001.r0"], None),
    ({}, _bundle_edited, [ON_SELECTION, ON_FINAL, CONTACT_KEPT], ["cand.top"], ["fit_001.r0"],
     None),
    # a bonded revision's closure beside the limit its method cites a source for
    ({"revision": {"stage": "bonded", "force_closure_error": 0.02}}, None,
     [ON_SELECTION, ON_FINAL, ("force_closure", "fit_001.r0", 0.02, 0.05, -0.03, None),
      CONTACT_KEPT], [], ["fit_001.r0"], None),
    # a Lennard-Jones revision's condition number has no declared bound
    ({"revision": {"stage": "lj", "identifiability": {
        "parameters": ["sigma", "epsilon"], "singular_values": [1.0, 0.002],
        "condition_number": 500.0}}}, None,
     [ON_SELECTION, ON_FINAL, ("condition_number", "fit_001.r0", 500.0, None, None, None),
      CONTACT_KEPT], [], ["fit_001.r0"], None),
    ({"evaluated": False}, None, [(*ON_FINAL[:2], None, 0.1, None, None)], None, None, None),
]


@pytest.mark.parametrize("study,then,criteria,changed,revisions,decision", SCORED)
def test_a_calibration_shows_each_measurement_beside_its_criterion(
        ws_ctx, study, then, criteria, changed, revisions, decision):
    _calibration_study(ws_ctx, **study)
    if then is not None:
        then(ws_ctx.workspace)
    scored = _scored(ws_ctx)
    final = scored["final_force_evaluation"]
    assert [(r["criterion"], r["subject"], r["value"], r["bound"], r["value_minus_bound"],
             r["uncertainty"]) for r in scored["criteria"]] == [
        (*row[:2], *(pytest.approx(v, abs=1e-9) for v in row[2:])) for row in criteria]
    assert [bool(r["missing"]) for r in scored["criteria"]] == [
        row[2] is None for row in criteria]
    assert (final.get("bundle_changed"), final.get("revisions"),
            (scored["decision"] or {}).get("choice")) == (changed, revisions, decision)


def _calibration_figures(ws, event: str, kinds: tuple[str, ...]) -> None:
    """Figures of the calibration study saved in order, by kind: its parameter shifts and
    its final force residuals as the evaluation states them (``shifts``, ``residuals``),
    the shifts with an array that is not the evaluation's (``shifts_redrawn``) or citing an
    evaluation that does not stand (``shifts_elsewhere``), and the contact's parent trace
    (``retention``)."""
    import myrmidon_study as study_sdk
    from myrmidon.core.stage_run import StageRun

    def drawn(plot: str, arrays: dict, of: str = event) -> dict:
        return {"plot": plot, "calibration": of, "sources": [f"{BUNDLE}/cand.top"],
                "axes": {name: {"quantity": name, "sha256": study_sdk.array_sha256(values)}
                         for name, values in arrays.items()}}

    evidence = {
        "shifts": drawn("parameter_shifts", {"parent": [-0.1], "fitted": [-0.2]}),
        "shifts_redrawn": drawn("parameter_shifts", {"parent": [-0.1], "fitted": [-0.3]}),
        "shifts_elsewhere": drawn("parameter_shifts", {"parent": [-0.1], "fitted": [-0.2]},
                                  "ev-other"),
        "residuals": drawn("final_force_residuals", {"parent": [12.0, 10.0],
                                                     "candidate": [10.0, 8.0]}),
        "retention": {"measurements": ["contact"], "run": StageRun.of(ws, "parent_a").run_id,
                      "frames": 3, "sources": [ws.relpath(ws.stage("analysis")
                                                          / "parent_a_contact.npz")],
                      "axes": {"y": {"quantity": "contact", "unit": "Å",
                                     "range": [1.9, 2.1]}}}}
    for kind in kinds:
        _figure(ws, f"{kind}.png", evidence[kind])


# (the figures saved; the calibration roles still owed). A calibration figure stands only
# where it draws the evaluation that stands, array by array
CALIBRATION_OWED = [
    (("shifts", "residuals", "retention"), []),
    ((), ["parameter_shifts", "final_force_residuals", "ensemble_retention"]),
    (("shifts_redrawn", "residuals", "retention"), ["parameter_shifts"]),
    (("shifts_elsewhere", "residuals", "retention"), ["parameter_shifts"]),
]


@pytest.mark.parametrize("saved,owed", CALIBRATION_OWED)
def test_a_calibrations_report_owes_its_three_figures_drawn_from_what_was_scored(
        ws_ctx, saved, owed):
    from myrmidon.orchestration.report import StudyReportRequest, study_report_gate

    _calibration_figures(ws_ctx.workspace, _calibration_study(ws_ctx), saved)
    found, _ = study_report_gate(ws_ctx, StudyReportRequest())
    assert [f.details["missing"] for f in found if f.id == "WORKFLOW_FIGURES_MISSING"] == (
        [owed] if owed else [])


def _refitted(ws):
    from myrmidon.core.fitting import FitSummary
    from myrmidon.core.provenance import ProvenanceEvent

    ws.ledger.append(ProvenanceEvent(tool="force_matching_fit", result=FitSummary(
        fit="fit_002.r0", dataset="d", stage="charges", topology="fit/fit_002.r0.top")))


@pytest.mark.parametrize("then,stands", [(lambda ws: None, True), (_refitted, False),
                                         (_bundle_edited, False)])
def test_a_calibration_review_stands_until_a_refit_or_its_bundle_changes(ws_ctx, then,
                                                                         stands):
    from myrmidon.orchestration.report import review_snapshot

    _calibration_study(ws_ctx)
    before = review_snapshot(ws_ctx, "post_analysis")
    then(ws_ctx.workspace)
    after = review_snapshot(ws_ctx, "post_analysis")
    assert (before["calibration"]["decision"],
            after["digest"] == before["digest"]) == (None, stands)


@pytest.mark.parametrize("designs", ["active_site", "force_matching", "combined"])
def test_combined_design_keeps_both_guides_and_evidence_requirements(ws_ctx, designs):
    from myrmidon.core.simulation import SimulationSpec, read_protocol, write_protocol
    from myrmidon.orchestration.report import (
        StudyReportRequest,
        review_snapshot,
        study_report_gate,
    )

    ws = ws_ctx.workspace
    active = designs != "force_matching"
    calibration = designs != "active_site"
    if active:
        run = _single_state_study(ws_ctx)
        active_spec = read_protocol(ws)
        paths = _figures(ws, run, THREE_FIGURES)
    if calibration:
        evaluation = _calibration_study(ws_ctx)
        fit_spec = read_protocol(ws)
        _calibration_figures(ws, evaluation, ("shifts", "retention"))
    if designs == "combined":
        write_protocol(ws, SimulationSpec.model_validate({
            **fit_spec.model_dump(mode="json"),
            "stages": [*active_spec.stages, *fit_spec.stages],
            "observables": {**active_spec.observables, **fit_spec.observables},
            "active_site": active_spec.design_of("qmmm"),
        }))

    guides = (['skill_lookup(topic="active-site-qmmm")'] if active else []) + (
        ['skill_lookup(skill="force-matching")'] if calibration else [])
    claims = StudyReportRequest(claims=[PRIMARY] if active else [])

    def missing():
        findings, _ = study_report_gate(ws_ctx, claims)
        return {f.details["source_design"]: f.details["missing"] for f in findings
                if f.id == "WORKFLOW_FIGURES_MISSING"}

    # A complete active-site figure set never substitutes for the sealed force residuals.
    assert missing() == ({"force_matching": ["final_force_residuals"]} if calibration else {})
    before_spend = review_snapshot(ws_ctx, "pre_spend")
    before = review_snapshot(ws_ctx, "post_analysis")
    assert before_spend["guides"] == before["guides"] == guides
    if calibration:
        assert before["calibration"]["criteria"]
        _calibration_figures(ws, evaluation, ("residuals",))
        after = review_snapshot(ws_ctx, "post_analysis")
        assert after["digest"] != before["digest"]
        assert review_snapshot(ws_ctx, "pre_spend")["digest"] == before_spend["digest"]
        assert missing() == {}
    else:
        after = before

    if active:
        by_path = {f["path"]: f for f in after["figures"]}
        assert [by_path[paths[k]]["roles_by_design"]["active_site"] for k in THREE_FIGURES] == [
            "primary", "process", "motif"]
        assert all("force_matching" not in by_path[path]["roles_by_design"]
                   for path in paths.values())
        (ws.root / paths["trace"]).write_bytes(b"edited outside the recorded figure call")
        changed = review_snapshot(ws_ctx, "post_analysis")
        assert changed["digest"] != after["digest"]
        if calibration:
            retained = next(f for f in changed["figures"] if f["path"].endswith("/retention.png"))
            assert retained["shows"] == ["contact"]
            assert retained["roles_by_design"] == {
                "active_site": "motif", "force_matching": "ensemble_retention"}
        (ws.root / paths["occupancy"]).write_bytes(b"edited outside the recorded figure call")
        owed = missing()
        assert owed.keys() == {"active_site"}
        assert "primary" in owed["active_site"]
    if calibration:
        roles = {f["path"].rpartition("/")[2]: f["roles_by_design"].get("force_matching")
                 for f in after["figures"]}
        assert {k: v for k, v in roles.items() if v} == {
            "shifts.png": "parameter_shifts", "residuals.png": "final_force_residuals",
            "retention.png": "ensemble_retention"}


def test_execution_digest_preserves_paired_sampling_limits(ws_ctx, monkeypatch):
    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.mandate import read_mandate
    from myrmidon.core.observation import JobState
    from myrmidon.core.provenance import ProvenanceEvent
    from myrmidon.core.validation import Theirs
    from myrmidon.execution.backend import JobSpec
    from myrmidon.execution.jobstore import open_jobstore
    from myrmidon.orchestration import report

    ws = ws_ctx.workspace
    starts = [
        {**TWO[0], "windows": {"thiolate": 0.3}, "independence": "velocity_seed"},
        {**TWO[1], "values": {"thiolate": 2.4, "thiol": 2.1},
         "independence": "velocity_seed"},
        {**THIRD, "values": {"thiolate": 2.2}, "independence": "velocity_seed"},
    ]
    _designed_study(ws, starts, approved=True, expected_sign="negative")
    held = read_mandate(ws)
    stage = "sample_thiolate_a"
    submitted = next(e.event_id for e in ws.ledger.events()
                     if e.tool == "stage_run" and f"stage:{stage}" in e.knowledge_refs)
    run_dir = ws.stage(stage)
    log = run_dir / "cpmd.out"
    log.write_bytes((FIXTURES / "cpmd" / "mimic_nve_test.out").read_bytes())
    store = open_jobstore(ws)
    job = store.add(ws_ctx.backend.name, "historical", JobSpec(
        argv=["cpmd"], cwd=run_dir, stdout=log.name), label=f"stage:{stage}", meta={
            "event_id": submitted, "mandate": held.digest, "core_h_billed": 0.1})
    store.update(job, JobState.COMPLETED, 0)

    inspection = run_dir / "inspection.json"
    inspection.write_text("{}")
    inspected = ws.ledger.append(ProvenanceEvent(tool="stage_inspect", params={"stage": stage},
        outputs=[ArtifactRef.from_path(inspection, "inspection", ws.root)],
        findings=[Theirs(id="LEFT_FOR_A_PERSON", message="a finding a person decides on")]))
    decision = REGISTRY.call("decision_record", ws_ctx, {
        "category": "protocol", "subject": stage, "choice": "Keep the limited sampling",
        "basis": {"says": "The inspection describes the sampling limit",
                  "references": [{"kind": "event", "ref": inspected, "claim": "as inspected"}]},
    })
    assert decision.ok, decision.summary
    figure = _figure(ws, "observed.png", None)
    event = next(e.event_id for e in ws.ledger.events() if any(a.path == figure for a in e.outputs))

    _, _, record = report.mandate_report(ws_ctx, held)
    computation = report.comparison_evidence
    calls = []

    def counted(*args, **kwargs):
        calls.append(True)
        return computation(*args, **kwargs)

    monkeypatch.setattr(report, "comparison_evidence", counted)
    digest = report.execution_digest(ws_ctx, operator_events=(decision.provenance_id,))
    assert len(calls) == 1
    assert digest["claim_evidence"] == record["claim_evidence"]
    assert digest["approval_event"] == record["approval_event"]
    assert digest["question"] == held.question
    sample_run = next(r for r in digest["runs"] if r["run_id"] == f"{stage}@{submitted}")
    assert sample_run["segments"][0]["submission"] == submitted
    assert ws.ledger.get(sample_run["segments"][0]["collection"]).ok
    assert digest["operator_events"] == [decision.provenance_id]
    assert any(d["event"] == decision.provenance_id and d["subject"] == stage
               for d in digest["decisions"])
    assert any(f["stage"] == stage and f["id"] == "LEFT_FOR_A_PERSON"
               for f in digest["open_findings"])
    assert any(f["path"] == figure and f["event"] == event for f in digest["figures"])

    comparison = digest["claim_evidence"]["thiol_state"]
    assert comparison["attempted_starts"] == 3
    assert comparison["completed_starts"] == 2
    assert comparison["incomplete_starts"] == ["c"]
    assert comparison["window_ratio"] == pytest.approx({"a": 0.15, "b": 1.0})
    assert comparison["independent_starts"] == 0
    assert comparison["across_start_interval"] is None
    assert not comparison["consistent_direction"]
    assert (comparison["positive_starts"], comparison["negative_starts"],
            comparison["zero_starts"]) == (1, 1, 0)
    assert [m["arm"] for m in comparison["unavailable"]["c"]] == ["thiol"]
    assert [row["contrast"] for row in comparison["per_start"]] == pytest.approx([-0.5, 0.3])
    assert {row["independence"] for row in comparison["per_start"]} == {"velocity_seed"}
    assert comparison["unit"] == "Å"
    first = next(a for a in comparison["arms"] if a["stage"] == stage)
    measurement = ws.ledger.get(first["event"])
    assert measurement.result.context.run_id == f"{stage}@{submitted}"
    assert (first["window"]["sampled_ps"], first["frames"], first["effective_samples"]) == (
        0.3, 5, 40.0)
    missing = next(a for a in comparison["arms"] if a["stage"] == "sample_thiol_c")
    assert missing["value"] is None and missing["reason"]
    sample = next(row for row in digest["stages"] if row["stage"] == stage)
    assert (sample["target"], sample["reached"]) == ("10 steps", "1000 steps")


def _screen(maps="half_maps", releases=2):
    from myrmidon.workflows.ligand_placement.spec import CryoEMPoseDesign

    return CryoEMPoseDesign.model_validate({
        "ligand": "ligand", "pocket": "pocket", "maps": maps, "work_map": "maps/half_1.mrc",
        "reserved_map": "maps/half_2.mrc" if maps == "half_maps" else "",
        "candidates": {pose: {"refine": f"{pose}_on",
                              "release": [f"{pose}_off{n}" for n in range(1, releases + 1)]}
                       for pose in ("A", "B")}})


def _pose_spec(design):
    """A protocol of ``design``'s stages alone, each release continuing its refinement."""
    from myrmidon.core.simulation import SimulationSpec

    md = {"kind": "molecular_dynamics", "ensemble": "NVT", "temperature_k": 300, "steps": 10}
    return SimulationSpec.model_validate({"cryoem_pose": design.model_dump(), "stages": [
        {"name": stage, **md, **({"starts_from": stage[0] + "_on"} if "off" in stage else {})}
        for stage in design.stages()]})


def _ran(ws, stage, ok=True) -> str:
    """A run of ``stage`` submitted and collected, its trajectory written, failed where not
    ``ok``; its run id."""
    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.provenance import ProvenanceEvent

    submitted = ws.ledger.append(ProvenanceEvent(tool="stage_run", params={"stage": stage},
                                                 knowledge_refs=[f"stage:{stage}"]))
    ws.ledger.append(ProvenanceEvent(
        tool="job_collect", ok=ok, knowledge_refs=[f"collects:{submitted}"],
        outputs=[ArtifactRef(path=f"{stage}/traj.xtc", role="trajectory", sha256="0" * 64,
                             size_bytes=1)]))
    return f"{stage}@{submitted}"


def large_digest(claims: int = 1) -> dict:
    """An execution digest as a long study leaves it: many stages with their headline
    checks, deliverables measured with their definitions' digests, ``claims`` comparisons
    each over many starts, many decisions and figures."""
    import hashlib

    def sha(*key) -> str:
        return hashlib.sha256(repr(key).encode()).hexdigest()

    stages = [{"stage": f"stage_{n}", "kind": "molecular_dynamics", "reached": f"{n * 500} steps",
               "target": f"{n * 500} steps", "core_h_booked": 1.5, "jobs": 1,
               "synthetic": False, "reader_findings": [],
               "checks": [{"label": label, "unit": unit, "value": 300.0 + n}
                          for label, unit in (("temperature", "K"), ("pressure", "bar"),
                                              ("density", "kg/m^3"))]} for n in range(60)]
    deliverables = {f"distance_{n}": {
        "event": f"ev-{n:012x}", "file": f"analysis/distance_{n}.npz", "frames": 501,
        "manifest": sha("manifest", n), "observable_digest": sha("definition", n),
        "of": {f"selection:{sha('selection', n, k)}": sha("atoms", n, k) for k in range(3)},
        "measured": True, "property": "distance", "stage": f"stage_{n}",
        "quantities": [{"name": "distance", "unit": "nm", "statistics": {
            "mean": 0.3 + n / 100, "standard_error": 0.01, "effective_samples": 40.0}}],
        "window": {"start_ps": 100.0, "end_ps": 1000.0}} for n in range(60)}
    arms = [{"start": f"start_{s}", "arm": arm, "stage": f"{arm}_{s}", "run": "completed",
             "value": 0.5, "unit": "nm", "uncertainty": 0.02, "event": f"ev-{s:012x}",
             "reason": "", "window": {"start_ps": 0.0, "end_ps": 500.0},
             "controls": {"control": None, "stopped_at": ""}}
            for s in range(80) for arm in ("bound", "apo")]
    comparison = {"arms": arms, "observable": "distance", "unit": "nm",
                  "contrast_arms": ["bound", "apo"], "completed_starts": 80,
                  "statement": "bound minus apo of distance: " + "0.01 nm, " * 80}
    decisions = [{"event": f"ev-{n:012x}", "category": "protocol", "subject": f"stage_{n}",
                  "choice": "continue from the annealed structure", "by": "model",
                  "basis": {"says": "the conserved energy drifts less than the kinetic energy "
                            "gained over the heating " * 4, "references": [
                                {"kind": "event", "ref": f"ev-{n:012x}"}]}} for n in range(40)]
    return {"question": "Does the ligand hold the pocket open?", "mandate_digest": sha("m"),
            "core_h_used": 120.0, "core_h_booked": 130.0, "core_h_ceiling": 200.0,
            "synthetic": False, "stages": stages, "deliverables": deliverables,
            "claim_evidence": {f"pocket_{n}" if n else "pocket": comparison
                               for n in range(claims)}, "decisions": decisions,
            "figures": [{"path": f"figures/f{n}.png", "sha256": sha("figure", n),
                         "role": "series", "shows": "distance over time"} for n in range(30)],
            "scripted_deliverables_owed": ["pocket_volume"], "open_findings": []}


@pytest.mark.parametrize("claims", [1, 60], ids=["one-claim", "many-claims"])
def test_the_digest_in_brief_stays_within_its_bound_and_each_section_reads_whole(
        ws_ctx, monkeypatch, tmp_path, claims):
    """A long study's execution digest, with one claim or many, is given in brief within its
    bound, each section's size stated and the claims beyond those it shows counted; the
    ledger query returns any one section whole, read from the digest the workflow
    summarises: the same operator events, compacted alike."""
    from myrmidon.orchestration import report
    from myrmidon.orchestration.lab import LedgerQueryRequest, query_ledger
    from myrmidon.server.agent import workflow

    record = large_digest(claims)
    brief = report.digest_summary(record)
    assert len(json.dumps(record)) > 5 * report.DIGEST_SUMMARY_CHARS
    assert len(json.dumps(brief)) <= report.DIGEST_SUMMARY_CHARS
    assert brief["section_chars"] == {name: len(json.dumps(value))
                                      for name, value in record.items()}
    assert {name: brief[name] for name in ("question", "core_h_used",
                                           "scripted_deliverables_owed")} == {
        name: record[name] for name in ("question", "core_h_used", "scripted_deliverables_owed")}
    named = [key for key in brief["claim_evidence"] if key != "more"]
    assert named and named == list(record["claim_evidence"])[:len(named)]
    assert (brief["claim_evidence"].get("more") is None) == (len(named) == claims)
    if len(named) < claims:
        assert brief["claim_evidence"]["more"] == f"{claims - len(named)} more entries"
    read = []

    def digest(ctx, operator_events=(), **kwargs):
        read.append((list(operator_events), kwargs))
        return record

    monkeypatch.setattr(report, "execution_digest", digest)
    monkeypatch.setattr(workflow, "execution_digest", digest)
    runner = workflow.WorkflowRunner("fake", ws_ctx, transcript_dir=tmp_path / "eps")
    monkeypatch.setattr(runner, "_operator_events", lambda: ["ev-operator"])
    runner.ctx.operator_events = runner._operator_events
    runner._digest()
    for section in ("deliverables", "claim_evidence"):
        got = query_ledger(runner.ctx, LedgerQueryRequest(what="digest", section=section))
        assert json.loads(got.summary) == record[section]
        assert len(got.summary) == brief["section_chars"][section]
    assert read == [(["ev-operator"], {})] * 3


def test_a_draft_over_the_request_bound_is_sent_as_its_head_and_the_offsets_of_its_sections():
    """A report within the bound is shown without the sections that restate the record,
    which are given by offset; a longer one is its first page and every section. Each
    offset is the start of the heading it names, the sizes covering the report from the
    first heading to its end."""
    from myrmidon.execution.files import PAGE_CHARS
    from myrmidon.orchestration.report import (
        RECORD_SECTIONS,
        SECTIONS,
        render_sections,
        report_for_request,
    )

    rows = {key: [f"| {key} {n} | {n * 1.5:.2f} |" for n in range(400)] for key in SECTIONS}
    text = render_sections(rows, {"limits": "one start per arm"})

    def bodies(sections):
        return [text[s["offset"]:s["offset"] + s["chars"]] for s in sections]

    shown, aside = report_for_request(text, len(text))
    assert len(aside) == len(RECORD_SECTIONS)
    assert len(shown) + sum(s["chars"] for s in aside) == len(text)
    assert [body in shown for body in bodies(aside)] == [False] * len(aside)
    head, sections = report_for_request(text, len(shown) - 1)
    assert head == text[:PAGE_CHARS]
    assert len(sections) == len(SECTIONS) + 1
    assert [body in shown for body in bodies(sections)] == [
        s not in aside for s in sections]
    assert [body.startswith(s["heading"]) for s, body in zip(sections, bodies(sections),
                                                             strict=True)] == [True] * len(sections)
    assert [s["offset"] + s["chars"] for s in sections] == [
        *(s["offset"] for s in sections[1:]), len(text)]
