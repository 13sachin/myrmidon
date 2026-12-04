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
    event does and each decision recorded."""
    from myrmidon.core.observable import Measurement, Observable, Quantity
    from myrmidon.core.provenance import ProvenanceEvent

    measurement = Measurement.of(
        Observable(property="rmsd", over="production"), file="workspace/rmsd.xvg",
        quantities=[Quantity(name="rmsd", unit="Å", statistics={"mean": 1.5})])
    ws_ctx.workspace.ledger.append(ProvenanceEvent(
        tool="observable_measure", measured=measurement.measured(), result=measurement))
    assert REGISTRY.call("decision_record", ws_ctx, DECISION).ok
    obs = REGISTRY.call("study_report", ws_ctx, {})
    record = json.loads((ws_ctx.workspace.root / "report.json").read_text())
    assert (obs.ok, [(v.quantity, v.label, v.value) for v in obs.values],
            [d["subject"] for d in record["decisions"]], record["mandate_digest"]) == (
        True, [("rmsd", "mean", 1.5)], ["A:HIS57"], "")


# (the property, the quantity its measurement states: name, unit, statistics)
MEASURED = [
    ("rmsd", ("rmsd", "Å", {"mean": 1.5, "max": 2.0})),
    ("temperature", ("temperature", "K", {"mean": 300.2})),
    ("conserved_energy", ("conserved_energy", "Ha", {"drift": -3.0e-4})),
]


def _measured_once(prop, quantity, frames=None, units=None):
    """(the report's values, its record of each deliverable, the measuring event, the
    measurement): a deliverable measured under an approved mandate and once outside any,
    and one never measured."""
    from myrmidon.core.observable import Measurement, Observable, Quantity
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
        frames=frames)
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


def test_a_reported_deliverable_carries_its_observables_digest_and_frames():
    _, record, _, measurement = _measured_once(*MEASURED[0], frames=101)
    assert (record["it"]["observable_digest"], record["it"]["frames"]) == (
        measurement.observable_digest, 101)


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


def test_a_topology_changed_since_its_fit_stands_on_no_revision(ws_ctx):
    from myrmidon.core.lineage import fit_chain

    ws = ws_ctx.workspace
    _fitting_study(ws)
    assert [getattr(r, "fit", getattr(r, "name", "")) for r in
            fit_chain(ws, "fit/fit_001.r0.top")] == ["fit_001.r0", "d"]
    (ws.root / "fit" / "fit_001.r0.top").write_text("; edited by hand\n")
    assert fit_chain(ws, "fit/fit_001.r0.top") == []


PRODUCTION = {"name": "production", "kind": "molecular_dynamics", "ensemble": "NVT",
              "temperature_k": 300, "steps": 10}


def _claimed_study(ws, effective_samples: float, finding: str | None,
                   stages: list[dict] | None = None, on: str = "production",
                   clean_inspected: tuple[str, ...] = ()):
    """A study with no mandate whose protocol names three deliverables over its production
    stage: one measured from ``effective_samples`` uncorrelated samples, one never measured
    and one stated as a script's call, which ran and recorded a measurement of its own over
    production from as many samples; its production run inspected
    with an unthermalised QM subsystem (``finding`` 'open'), the same accepted by the
    researcher's decision citing that inspection ('accepted'), with a note that holds no
    claim ('note'), or with nothing found; ``stages`` replaces the protocol's one stage and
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
    from myrmidon.core.validation import Finding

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
    noted = Finding(id="NOTE", message="a note that holds no claim", holds_claims=False)
    unthermalised = Finding(id="QM_SUBSYSTEM_UNTHERMALISED", message="T(QM) below its target",
                            holds_claims=True)
    inspected = ProvenanceEvent(tool="stage_inspect", params={"stage": on},
                                outputs=[ArtifactRef.from_path(ws.root / f"{on}.inspect.json",
                                                               "inspection", ws.root)],
                                findings=[noted if finding == "note" else unthermalised])
    ws.ledger.append(inspected)
    if finding == "accepted":
        ws.ledger.append(ProvenanceEvent(tool="decision_record", result=StudyDecision(
            category="protocol", subject="production", choice="sample as it stands",
            by="researcher", said="the QM temperature is close enough",
            basis=Basis(says="T(QM) within the spread we accept", references=[
                Reference(kind="event", ref=inspected.event_id, claim="the inspection")]))))


# (the claim, the effective samples its deliverable was measured from, the production run's
# finding, what the gate refuses it with: (id, reason)); a measurement a script recorded is
# cited by its name or after its stage, and held as a deliverable is
CLAIMS = [
    ({"status": "supported", "deliverables": ["rmsd"]}, 42.0, None, []),
    ({"status": "supported", "deliverables": ["contacts"]}, 42.0, None, []),
    ({"status": "inconclusive", "deliverables": ["rmsf"]}, 42.0, None,
     [("CLAIM_UNKNOWN_DELIVERABLE", "unknown")]),
    ({"status": "supported", "deliverables": ["never"]}, 42.0, None,
     [("CLAIM_OVERSTATES_EVIDENCE", "unmeasured")]),
    ({"status": "refuted", "deliverables": []}, 42.0, None,
     [("CLAIM_OVERSTATES_EVIDENCE", "no_deliverable")]),
    ({"status": "supported", "deliverables": ["rmsd"]}, 4.2, None,
     [("CLAIM_OVERSTATES_EVIDENCE", "under_sampled")]),
    ({"status": "supported", "deliverables": ["rmsd"]}, 42.0, "open",
     [("CLAIM_OVERSTATES_EVIDENCE", "open_finding")]),
    ({"status": "supported", "deliverables": ["rmsd"]}, 42.0, "accepted", []),
    ({"status": "under_sampled", "deliverables": ["rmsd"]}, 4.2, "open", []),
    ({"status": "supported", "deliverables": ["proton_delta"]}, 42.0, None, []),
    ({"status": "supported", "deliverables": ["production:proton_delta"]}, 4.2, None,
     [("CLAIM_OVERSTATES_EVIDENCE", "under_sampled")]),
    ({"status": "supported", "deliverables": ["proton_delta"]}, 42.0, "open",
     [("CLAIM_OVERSTATES_EVIDENCE", "open_finding")]),
    ({"status": "supported", "deliverables": ["stageless"]}, 42.0, None, []),
    ({"status": "supported", "deliverables": ["stageless"]}, 42.0, "open",
     [("CLAIM_OVERSTATES_EVIDENCE", "open_finding")]),
]


def _stage(name: str, ensemble: str, **more) -> dict:
    return {"name": name, "kind": "molecular_dynamics", "ensemble": ensemble,
            "temperature_k": 300, "steps": 10, **more}


QM_REGION = {"components": ["ligand"]}

# (the protocol's stages, the stage inspected, its finding, the stages inspected with nothing
# found, the findings open over the production stage: (stage, id, severity))
PROVENANCE = [
    ([_stage("production", "NVT")], "production", "open", (),
     [("production", "QM_SUBSYSTEM_UNTHERMALISED", "info")]),
    ([_stage("nvt_equil", "NVT"), _stage("production", "NVE", starts_from="nvt_equil")],
     "nvt_equil", "open", (), [("nvt_equil", "QM_SUBSYSTEM_UNTHERMALISED", "info")]),
    ([_stage("nvt_equil", "NVT"), _stage("production", "NVT", starts_from="nvt_equil")],
     "nvt_equil", "open", (), [("nvt_equil", "QM_SUBSYSTEM_UNTHERMALISED", "info")]),
    ([_stage("nvt_1", "NVT"), _stage("nvt_2", "NVT"),
      _stage("production", "NVE", starts_from="nvt_2")], "nvt_1", "open", ("nvt_2",), []),
    ([_stage("nvt_1", "NVT"), _stage("nvt_2", "NVT"),
      _stage("production", "NVT", starts_from="nvt_2")], "nvt_1", "open", ("nvt_2",), []),
    ([_stage("nvt_1", "NVT"), _stage("nvt_2", "NVT"),
      _stage("production", "NVT", starts_from="nvt_2")], "nvt_1", "open", (),
     [("nvt_1", "QM_SUBSYSTEM_UNTHERMALISED", "info")]),
    ([_stage("nvt_1", "NVT", regime="qmmm", qm_region=QM_REGION),
      _stage("nvt_2", "NVT", regime="mm", starts_from="nvt_1"),
      _stage("production", "NVT", regime="qmmm", qm_region=QM_REGION,
             starts_from="nvt_2")], "nvt_1", "open", ("nvt_2",),
     [("nvt_1", "QM_SUBSYSTEM_UNTHERMALISED", "info")]),
    ([_stage("production", "NVE", starts_from="production")], "production", "open", (),
     [("production", "QM_SUBSYSTEM_UNTHERMALISED", "info")]),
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


# (an approved mandate, a collected run of the stage, a measurement of the deliverable,
# the findings the gate notes: (id, severity))
UNMEASURED = [
    (True, True, None, [("DELIVERABLE_UNMEASURED", "info")]),
    (True, False, None, []),
    (True, True, True, []),
    (True, True, False, []),
    (False, True, None, []),
]


@pytest.mark.parametrize("approved,ran,measured,noted", UNMEASURED)
def test_a_report_notes_a_deliverable_of_a_run_stage_nothing_measured(
        ws_ctx, approved, ran, measured, noted):
    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.mandate import APPROVE_EVENT
    from myrmidon.core.observable import Measurement, Observable, Quantity
    from myrmidon.core.provenance import ProvenanceEvent
    from myrmidon.core.simulation import SimulationSpec, write_protocol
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
    if ran:
        (ws.root / "production.xtc").write_text("frames")
        submitted = ws.ledger.append(ProvenanceEvent(tool="stage_run",
                                                     knowledge_refs=["stage:production"]))
        ws.ledger.append(ProvenanceEvent(
            tool="job_collect", knowledge_refs=[f"collects:{submitted}"],
            outputs=[ArtifactRef.from_path(ws.root / "production.xtc", "trajectory", ws.root)]))
    if measured is not None:
        m = Measurement.of(Observable(property="rmsd", over="production"), deliverable="rmsd",
                           quantities=[Quantity(name="rmsd", unit="Å", statistics={"mean": 1.5})])
        ws.ledger.append(ProvenanceEvent(
            tool="observable_measure", mandate=digest, ok=measured,
            params={"deliverable": "rmsd"}, **({"measured": m.measured(), "result": m}
                                               if measured else {})))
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
             for m in record["measurements"]],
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

# (the matched starts with each arm's value, the effective samples each was measured from,
# the claim on the comparison, what the gate refuses it with: (id, reason); the comparison's
# evidence as report.json states it: starts attempted and completed, the incomplete ones,
# the stages whose run failed, the starts whose arms state different units). A claim that
# calls itself exploratory is held to the starts as any other
COMPARED = [
    ([_start("a", 0.6, 0.2)], 42.0, {"status": "supported"},
     [("CLAIM_OVERSTATES_EVIDENCE", "single_paired_start")], (1, 1, [], [], [])),
    ([_start("a", 0.6, 0.2)], 42.0, {"status": "under_sampled"}, [], (1, 1, [], [], [])),
    ([_start("a", 0.6, 0.2)], 42.0, {"status": "supported", "kind": "exploratory"},
     [("CLAIM_OVERSTATES_EVIDENCE", "single_paired_start")], (1, 1, [], [], [])),
    ([_start("a", 0.6, 0.2, failed="deprot")], 42.0,
     {"status": "supported", "kind": "exploratory"},
     [("CLAIM_OVERSTATES_EVIDENCE", "incomplete_comparison")],
     (1, 0, ["a"], ["deprot_a"], [])),
    (SEEDS, 42.0, {"status": "supported"},
     [("CLAIM_OVERSTATES_EVIDENCE", "shared_or_velocity_starts_only")], (3, 3, [], [], [])),
    ([_start("a", 0.6, 0.2), _start("b", 0.2, 0.6)], 42.0, {"status": "refuted"},
     [("CLAIM_OVERSTATES_EVIDENCE", "start_dependent_direction")], (2, 2, [], [], [])),
    ([*AGREEING[:2], _start("c", 0.7, 0.1, failed="deprot")], 42.0, {"status": "supported"},
     [("CLAIM_OVERSTATES_EVIDENCE", "incomplete_comparison")],
     (3, 2, ["c"], ["deprot_c"], [])),
    ([*AGREEING, _start("d", 0.7, 10.0, deprot_unit="percent")], 42.0,
     {"status": "supported"}, [("CLAIM_OVERSTATES_EVIDENCE", "incomplete_comparison")],
     (4, 3, ["d"], [], ["d"])),
    ([*AGREEING, _start("d", 0.7, 0.1, unrun="deprot")], 42.0, {"status": "supported"},
     [("CLAIM_OVERSTATES_EVIDENCE", "incomplete_comparison")], (4, 3, ["d"], [], [])),
    (AGREEING, 42.0, {"status": "supported"}, [], (3, 3, [], [], [])),
    (AGREEING, 4.2, {"status": "supported", "kind": "exploratory"},
     [("CLAIM_OVERSTATES_EVIDENCE", "under_sampled")] * 6, (3, 3, [], [], [])),
    (AGREEING, 42.0, {"status": "inconclusive", "comparison": "pocket"},
     [("CLAIM_UNKNOWN_DELIVERABLE", "unknown_comparison")], (3, 3, [], [], [])),
]


@pytest.mark.parametrize("starts,effective_samples,claim,refused,evidence", COMPARED)
def test_a_claim_on_a_comparison_goes_as_far_as_its_matched_starts_carry_it(
        ws_ctx, starts, effective_samples, claim, refused, evidence):
    """The record states each start's recorded arm values, and no number computed of them."""
    from myrmidon.orchestration.report import StudyReportRequest, study_report_gate

    ws = ws_ctx.workspace
    _compared_study(ws, starts, effective_samples)
    found, _ = study_report_gate(ws_ctx, StudyReportRequest(claims=[{
        "claim": "protonation favours the near-attack geometry", "comparison": "state",
        **claim}]))
    assert REGISTRY.call("study_report", ws_ctx, {}).ok
    stated = json.loads((ws.root / "report.json").read_text())["claim_evidence"]["state"]
    assert ([(f.id, f.details["reason"]) for f in found],
            (stated["attempted_starts"], stated["completed_starts"],
             stated["incomplete_starts"], stated["failed_runs"],
             stated["mixed_unit_starts"])) == (refused, evidence)
    assert not {"mean_contrast", "across_start_interval"} & set(stated)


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
    measuring event; no number that no measurement recorded."""
    ws = ws_ctx.workspace
    measured = _compared_study(ws, starts, 42.0)
    obs = REGISTRY.call("study_report", ws_ctx, {"claims": [{
        "claim": "protonation favours the near-attack geometry", "comparison": "state",
        "status": "under_sampled"}]})
    assert obs.ok, obs.summary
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
