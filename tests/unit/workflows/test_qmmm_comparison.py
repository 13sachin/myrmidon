"""Comparison claims checked and reported from the measurements of their matched starts."""

import json

import pytest
from pydantic import ValidationError
from tests.conftest import FIXTURES
from tests.unit.orchestration.test_lab import no_backend as no_backend
from tests.unit.orchestration.test_protocol import (
    QMMM_WRITE,
    RMSD,
    A,
    _compared,
    _write,
    comparison_workflow,
)
from tests.unit.orchestration.test_protocol import study as study
from tests.unit.orchestration.test_report import (
    INCOMPLETE,
    PRIMARY,
    QM_REGION,
    _figure,
    _single_state_study,
    _stage,
)

from myrmidon.core.simulation import SimulationSpec, read_protocol
from myrmidon.core.tool import REGISTRY
from myrmidon.orchestration.protocol import ProtocolStatement
from myrmidon.workflows.qmmm.comparison import (
    claim_evidence,
    comparison_design,
    comparison_evidence,
    comparison_rows,
)


@pytest.mark.parametrize("model", [SimulationSpec, ProtocolStatement])
def test_comparisons_are_not_a_top_level_protocol_field(model):
    comparisons = _compared([A])["workflow"]["design"]["comparisons"]
    with pytest.raises(ValidationError) as exc:
        model.model_validate({"comparisons": comparisons})
    assert [(e["loc"], e["type"]) for e in exc.value.errors()] == [
        (("comparisons",), "extra_forbidden")]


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
        "workflow": comparison_workflow({"state": {
            "hypothesis": "the protonated arm holds the near-attack geometry more often",
            "competing_explanation": "the arms differ by the conformer each started from",
            "observable": "nac", "arms": list(arms),
            "matched_starts": [{"id": s["id"], "independence": s["independence"],
                                "stages": {arm: f"{arm}_{s['id']}" for arm in arms}}
                               for s in starts]}})}))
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


#: the distance the thiol-state comparison reads each arm by, and its two starts
REACH = {"property": "pair_distance", "pairs": {"reach": [1, 2]}}
TWO = [{"id": "a", "values": {"thiolate": 2.1, "thiol": 2.6}},
       {"id": "b", "values": {"thiolate": 2.0, "thiol": 2.7}}]
THIRD = {"id": "c", "values": {"thiolate": 2.2, "thiol": 2.6}}
CONTRAST = {"status": "supported", "evidence": {"kind": "contrast",
                                                "comparison": "thiol_state"}}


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
        "workflow": comparison_workflow({"thiol_state": {
            "hypothesis": "the thiolate sits nearer the carbon it attacks",
            "competing_explanation": "the arms differ by the conformer each started from",
            "observable": "reach", "arms": list(arms), "matched_starts": [
                {"id": s["id"], "independence": s.get("independence", "independent_conformer"),
                 "stages": {arm: f"{matched_on}_{arm}_{s['id']}" for arm in arms}}
                for s in starts]}},
            **({"kind": kind, "comparison": "thiol_state", **design, "bindings": {
                s["id"]: {arm: {"stage": s.get("bound", {}).get(arm, f"sample_{arm}_{s['id']}"),
                                "deliverable": f"reach_{arm}_{s['id']}"} for arm in arms}
                for s in starts}} if kind else {})),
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
    from myrmidon.orchestration.report import ClaimVerdict, _counted, claim_findings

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
    from myrmidon.orchestration.report import _counted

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
    from myrmidon.orchestration.report import ClaimVerdict, _counted, claim_results

    ws = ws_ctx.workspace
    study(ws_ctx)
    evidence = claim_evidence(ws, read_protocol(ws), LedgerView.read(ws), *_counted(ws))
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
    from myrmidon.orchestration.report import ClaimVerdict, _counted, claim_results

    ws = ws_ctx.workspace
    _designed_study(ws, criteria=SCOPED, **study)
    if then is not None:
        then(ws)
    view = LedgerView.read(ws)
    drawn = claim_evidence(ws, read_protocol(ws), view, *_counted(ws))
    stated = {f"{a['start']}/{a['arm']}": a["controls"]
              for a in drawn["thiol_state"]["record"]["arms"]}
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


def test_board_preserves_missing_arms_and_window_ratio(ws_ctx, no_backend, monkeypatch):
    from myrmidon.orchestration import report
    from myrmidon.orchestration.lab import study_board

    _compared_study(ws_ctx.workspace, AGREEING, 42.0)
    arms = [{"start": "a", "arm": "wild", "stage": "wild_a", "run": "completed", "value": 1.0,
             "unit": "Å", "window": {"sampled_ps": 100.0}, "reason": "", "event": "ev-1"},
            {"start": "a", "arm": "mutant", "stage": "mutant_a", "run": "completed",
             "value": 1.4, "unit": "Å", "window": {"sampled_ps": 40.0}, "reason": "",
             "event": "ev-2"},
            {"start": "b", "arm": "mutant", "stage": "mutant_b", "run": "not run",
             "value": None, "unit": "", "window": None, "reason": "run_not_run", "event": ""}]
    digest = report.execution_digest
    monkeypatch.setattr(report, "execution_digest", lambda ctx, *a, **k: {
        **digest(ctx, *a, **k), "claim_evidence": {"mutation": {
            "arms": arms, "window_ratio": {"a": 0.4}}}})
    compared = study_board(ws_ctx, ws_ctx.workspace.root.parent)
    assert [(c.name, [a["arm"] for a in c.arms], c.window_ratio) for c in
            compared.comparisons] == [("mutation", ["wild", "mutant", "mutant"], {"a": 0.4})]
    assert len(compared.comparisons[0].missing) == 1


def test_execution_digest_preserves_paired_sampling_limits(ws_ctx, monkeypatch):
    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.mandate import read_mandate
    from myrmidon.core.observation import JobState
    from myrmidon.core.provenance import ProvenanceEvent
    from myrmidon.core.validation import Theirs
    from myrmidon.execution.backend import JobSpec
    from myrmidon.execution.jobstore import open_jobstore
    from myrmidon.orchestration import report
    from myrmidon.workflows.qmmm import comparison as reporting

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

    _, _, record, _ = report.mandate_report(ws_ctx, held)
    computation = reporting.comparison_evidence
    calls = []

    def counted(*args, **kwargs):
        calls.append(True)
        return computation(*args, **kwargs)

    monkeypatch.setattr(reporting, "comparison_evidence", counted)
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


ARMS = ("prot", "deprot")
PAIRS = {"property": "pair_distance", "pairs": {
    "near": [{"of": "protein", "name": "CB"}, {"of": "ligand", "name": "C1"}],
    "far": [{"of": "protein", "name": "CA"}, {"of": "ligand", "name": "C1"}]}}
SCRIPTED = {"tool": "script_run"}
#: the pairs one arm names as its own, under the same labels: another atom for the first end
SHIFTED = {**PAIRS, "pairs": {**PAIRS["pairs"], "near": [
    {"of": "protein", "name": "CA"}, {"of": "ligand", "name": "C1"}]}}


def _effect(kind: str = "chemical_state_comparison", **stated) -> dict:
    """A design of the effect between the two arms of ``_compared([A])``, each arm read by
    the deliverable named after it over its stage of start a."""
    return {"kind": kind, "comparison": "state", "bindings": {"a": {
        arm: {"stage": f"{arm}_a", "deliverable": f"primary_{arm}"} for arm in ARMS}}, **stated}


def _one_state(*primary: dict, **stated) -> dict:
    """A design of the protonated state alone, read over its one production stage."""
    return {"kind": "single_state", "state": "prot", "production": ["prot_a"],
            "primary": list(primary) or [{"stage": "prot_a", "deliverable": "primary_prot"}],
            **stated}


def _workflow(design: dict, comparisons=None) -> dict:
    if design["kind"] == "single_state":
        return {"kind": "qmmm", "design": design}
    if comparisons is None:
        comparisons = {"state": COMPARED_PROTOCOL}
    return comparison_workflow(comparisons, **design)


def _designed(design: dict | None, coupled: tuple = ("prot_a", "deprot_a"),
              measured: dict = RMSD, comparisons=None, **stated) -> dict:
    """A protocol_write call of ``_compared([A])`` stating ``design``: classical
    conditioning, then each arm's stage, those in ``coupled`` sampled with the coupled
    Hamiltonian, and ``measured`` declared over each arm's stage as ``primary_<arm>``."""
    call = _compared([A])
    return {**call, "hamiltonian": QMMM_WRITE["hamiltonian"],
            "workflow": _workflow(design, comparisons) if design is not None else None,
            "stages": [{**QMMM_WRITE["stages"][0], "name": s["name"], "starts_from": "npt"}
                       if s["name"] in coupled else s for s in call["stages"]],
            "observables": {f"primary_{arm}": {**measured, "over": f"{arm}_a"}
                            for arm in ARMS}, **stated}


def _bindings(**arms) -> dict:
    """Start a's bindings, each arm's stated otherwise by ``arms``."""
    stated = _effect()["bindings"]["a"]
    return {"a": {arm: {**stated[arm], **arms.get(arm, {})} for arm in ARMS}}


def _observables(**arms) -> dict:
    """The RMSD each arm is read by, each arm's stated otherwise by ``arms``."""
    return {f"primary_{arm}": {**RMSD, "over": f"{arm}_a", **arms.get(arm, {})}
            for arm in ARMS}


COMPARED_PROTOCOL = _compared([A])["workflow"]["design"]["comparisons"]["state"]

# (a protocol_write call stating a guided design; why the design is refused, by reason; the
# quantity and unit each primary binding resolved to where it is written). One state needs
# coupled production and no classical arm; an effect needs each arm of each matched start
# bound to one declared measurement of one observable on the stage that start runs it on,
# and arms whose Hamiltonians are the ones its kind compares
DESIGNS = [
    (_designed(_effect()), [], [("rmsd", "Å")] * 2),
    (_designed(_effect("classical_baseline_comparison"), coupled=("prot_a",)), [],
     [("rmsd", "Å")] * 2),
    (_designed(_one_state(), coupled=("prot_a",), comparisons={}), [], [("rmsd", "Å")]),
    (_designed(_effect(bindings=_bindings(prot={"quantity": "near"},
                                          deprot={"quantity": "near"})), measured=PAIRS),
     [], [("near", "Å")] * 2),
    (_designed(_effect(bindings=_bindings(prot={"quantity": "gap", "unit": "Å"},
                                          deprot={"quantity": "gap", "unit": "Å"})),
               measured=SCRIPTED), [], [("gap", "Å")] * 2),
    (_designed(_effect(bindings=_bindings(prot={"quantity": "near"},
                                          deprot={"quantity": "near"})),
               observables={**_observables(), "primary_prot": {**PAIRS, "over": "prot_a"},
                            "primary_deprot": {**SHIFTED, "over": "deprot_a"}}),
     [], [("near", "Å")] * 2),
    (_designed(_effect("classical_baseline_comparison", bindings=_bindings(
        prot={"quantity": "near"}, deprot={"quantity": "near"})), coupled=("prot_a",),
        observables={**_observables(), "primary_prot": {**PAIRS, "over": "prot_a"},
                     "primary_deprot": {**SHIFTED, "over": "deprot_a"}}),
     ["definition_mismatch"], []),
    (_designed(_effect(), measured=SCRIPTED), ["measurement_undeclared"], []),
    (_designed(_effect(), coupled=("prot_a",)), ["regime_mismatch"], []),
    (_designed(_effect("classical_baseline_comparison")), ["regime_mismatch"], []),
    (_designed(_one_state(), coupled=("deprot_a",), comparisons={}), ["regime_mismatch"], []),
    (_designed(_effect(), comparisons={}), ["comparison_unknown"], []),
    (_designed(_effect(bindings={"a": {"prot": _bindings()["a"]["prot"]}})),
     ["binding_missing"], []),
    (_designed(_effect(bindings={**_bindings(), "z": _bindings()["a"]})),
     ["binding_unmatched"], []),
    (_designed(_one_state(production=["prot_a", "deprot_a"]), comparisons={}),
     ["binding_missing"], []),
    (_designed(_effect(bindings=_bindings(prot={"stage": "npt"}))), ["stage_mismatch"], []),
    (_designed(_effect(), observables=_observables(prot={"over": "npt"})),
     ["stage_mismatch"], []),
    (_designed(_one_state({"stage": "npt", "deliverable": "primary_prot"}), comparisons={}),
     ["binding_missing", "stage_mismatch"], []),
    (_designed(_effect(bindings=_bindings(prot={"deliverable": "primary_prot, pocket"}))),
     ["prose_list"], []),
    (_designed(_effect(), comparisons={"state": {**COMPARED_PROTOCOL, "observable": "nac, rmsd"}}),
     ["prose_list"], []),
    (_designed(_effect(bindings=_bindings(prot={"deliverable": "pocket"}))),
     ["deliverable_unknown"], []),
    (_designed(_one_state(*[{"stage": "prot_a", "deliverable": "primary_prot"}] * 2),
               comparisons={}), ["ambiguous_binding"], []),
    (_designed(_effect(), measured=PAIRS), ["quantity_ambiguous"], []),
    (_designed(_effect(bindings=_bindings(prot={"quantity": "gap"}))),
     ["quantity_unknown"], []),
    (_designed(_effect(bindings=_bindings(prot={"unit": "nm"}))), ["unit_mismatch"], []),
    (_designed(_effect(), observables=_observables(deprot={"target": "protein"})),
     ["definition_mismatch"], []),
    (_designed(_effect(meaningful_effect=0.2),
               comparisons={"state": {**COMPARED_PROTOCOL, "meaningful_effect": 0.1}}),
     ["effect_mismatch"], []),
]


@pytest.mark.parametrize("call,reasons,bound", DESIGNS)
def test_a_guided_design_binds_each_primary_measurement_before_its_protocol_is_written(
        study, call, reasons, bound):
    ctx, system = study
    obs = _write(ctx, call, system)
    resolved = getattr(obs, "design", None) or {"bindings": []}
    assert (sorted({f.details["reason"] for f in obs.findings
                    if f.id == "QMMM_DESIGN_UNRESOLVED"}),
            [(b["quantity"], b["unit"]) for b in resolved["bindings"]],
            read_protocol(ctx.workspace) is None) == (reasons, bound, bool(reasons))


# (the design the study holds; whether a production run it reads was submitted; a later
# write; the refusal's fields, None where it is written; whether the protocol then states a
# design). A write that leaves the design out keeps it, as does one stating none under the
# field of another kind's design; stating none removes it only before a run; once a run
# was submitted the design and the primary bindings of that start stand,
# a stage's length and the same binding spelled out are still written
HELD_DESIGNS = [
    (_effect(), False, {"system_description": "the complex, restated"}, None, True),
    (_effect(), False, {"workflow": None}, None, False),
    (_effect(), True, {"system_description": "the complex, restated"}, None, True),
    (_effect(), True, {"stages": [{**s, "steps": 400} if s["name"] == "prot_a" else s
                                  for s in _designed(None)["stages"]]}, None, True),
    (_effect(), True, {"workflow": _workflow(_effect(bindings=_bindings(
        prot={"quantity": "rmsd", "unit": "Å"})))}, None, True),
    (_effect(), True, {"workflow": None},
     ["kind", "comparison", "bindings"], True),
    (_effect(), True, {"workflow": _workflow(_effect(expected_sign="negative"))},
     ["expected_sign"], True),
    (_effect(), True, {"workflow": _workflow(_effect(bindings=_bindings(
        prot={"deliverable": "other_prot"})))}, ["bindings"], True),
    (_one_state(), True, {"workflow": _workflow(_one_state(state="apo"))}, ["state", "bindings"],
     True),
    (_effect(), False, {"criteria": None}, None, True),
    (_effect(), True, {"criteria": None}, None, True),
]


@pytest.mark.parametrize("design,ran,write,frozen,designed", HELD_DESIGNS)
def test_a_guided_design_is_kept_by_a_partial_write_and_stands_once_production_ran(
        study, design, ran, write, frozen, designed):
    from myrmidon.core.provenance import ProvenanceEvent

    ctx, system = study
    ws = ctx.workspace
    held = _designed(design, observables={**_observables(),
                                          "other_prot": {**RMSD, "atoms": "all",
                                                         "over": "prot_a"}})
    assert _write(ctx, held, system).ok
    for _ in range(ran):
        submitted = ws.ledger.append(ProvenanceEvent(tool="stage_run",
                                                     knowledge_refs=["stage:prot_a"]))
        ws.ledger.append(ProvenanceEvent(tool="job_collect",
                                         knowledge_refs=[f"collects:{submitted}"]))

    obs = _write(ctx, write)

    assert ((obs.error.code, obs.findings[0].details["fields"]) if not obs.ok else None,
            read_protocol(ws).design_of("qmmm") is not None) == (
        ("QMMM_DESIGN_FROZEN", frozen) if frozen else None, designed)


def _comparison_protocol(observable: str, declared: dict[str, str], shared: bool = False
            ) -> SimulationSpec:
    """A protocol comparing two arms from starts a and b with no design stated, its
    measurements named ``declared`` (name -> stage); ``shared``: both starts run the
    protonated arm on one stage."""
    stage = {"kind": "molecular_dynamics", "ensemble": "NVE", "steps": 10}
    starts = [{"id": start, "independence": "independent_conformer",
               "stages": {"prot": "prot_a" if shared else f"prot_{start}",
                          "deprot": f"deprot_{start}"}} for start in "ab"]
    return SimulationSpec.model_validate({
        "stages": [{**stage, "name": f"{arm}_{start}"} for arm in ARMS for start in "ab"],
        "observables": {name: {"property": "potential_energy", "over": over}
                        for name, over in declared.items()},
        "workflow": comparison_workflow({"state": {**COMPARED_PROTOCOL, "observable": observable,
                                  "matched_starts": starts, "allowed_followups": []}})})


_FULL = {f"nac_{arm}_{start}": f"{arm}_{start}" for arm in ARMS for start in "ab"}

# (the comparison's observable, the deliverables declared by stage, the measurements only
# the ledger records, whether two starts share a stage; the deliverable each start and arm
# resolved to, why the rest did not). The fully qualified name is taken before the arm's,
# the arm's before the bare one, each only over the stage the start designates
MEASUREMENT_NAMES = [
    ("nac", _FULL, [], False, list(_FULL), []),
    ("nac", {**_FULL, "nac_prot": "prot_a"}, [("nac", "prot_a")], False, list(_FULL), []),
    ("nac", {k: v for k, v in _FULL.items() if k != "nac_prot_a"} | {"nac_prot": "prot_a"},
     [("nac", "prot_a")], False, ["nac_prot", *list(_FULL)[1:]], []),
    ("nac", {k: v for k, v in _FULL.items() if k != "nac_prot_a"}, [("nac", "prot_a")],
     False, ["nac", *list(_FULL)[1:]], []),
    ("nac", {**_FULL, "nac_prot_a": "deprot_a"}, [("nac", "deprot_b")], False,
     list(_FULL)[1:], ["binding_missing"]),
    ("nac, rmsd", _FULL, [], False, [], ["prose_list"] * 4),
    ("nac", {k: v for k, v in _FULL.items() if "deprot" in k}, [("nac", "prot_a")], True,
     ["nac", "nac", "nac_deprot_a", "nac_deprot_b"], ["ambiguous_binding"] * 2),
]


@pytest.mark.parametrize("observable,declared,measured,shared,bound,reasons", MEASUREMENT_NAMES)
def test_a_comparison_without_a_design_resolves_by_name_on_its_designated_stage_only(
        observable, declared, measured, shared, bound, reasons):
    spec = _comparison_protocol(observable, declared, shared)
    written = spec.model_dump(mode="json")
    design = comparison_design(spec, "state", measured)
    assert (design["guided"], sorted(b["deliverable"] for b in design["bindings"]),
            [u["reason"] for u in design["unresolved"]], spec.model_dump(mode="json")) == (
        False, sorted(bound), reasons, written)


ATTACK = {"kind": "nucleophilic_attack", "donor": "protein CB", "acceptor": "ligand C1"}
ATTACKING = {"kind": "nucleophilic_attack", "donor": 2, "acceptor": 3}


# (a call stating the atoms that react, of a comparison or of one state's design; what they
# are resolved under; the refusal, None where it is written with the atoms resolved)
@pytest.mark.parametrize("call,under,code,resolved", [
    (_compared([A], roles=ATTACK), "state", None, {"prot": ATTACKING, "deprot": ATTACKING}),
    (_compared([A], roles={**ATTACK, "acceptor": "ligand C9"}), "state",
     "REACTION_ROLE_UNRESOLVED", None),
    (_designed(_one_state(roles=ATTACK), coupled=("prot_a",), comparisons={}), "prot",
     None, {"prot": ATTACKING}),
    (_designed(_one_state(roles={**ATTACK, "acceptor": "ligand C9"}), coupled=("prot_a",),
               comparisons={}), "prot", "REACTION_ROLE_UNRESOLVED", None),
])
def test_the_reaction_roles_stated_are_resolved_before_the_protocol_is_written(
        study, call, under, code, resolved):
    ctx, system = study
    obs = _write(ctx, call, system)
    assert (obs.error.code if obs.error else None,
            (obs.design or {}).get("reaction_roles", {}).get(under),
            read_protocol(ctx.workspace) is None) == (code, resolved, code is not None)


@pytest.mark.parametrize("edit", [{"system_description": "the complex, restated"},
                                   {"hamiltonian": {"mm": "amber"}}])
def test_a_partial_write_keeps_the_protocols_workflow_section(study, edit):
    import yaml

    from myrmidon.core.workspace import PROTOCOL_FILE

    ctx, system = study
    first = _designed(_one_state(), observables=_observables())
    assert _write(ctx, first, system).ok
    assert _write(ctx, edit).ok
    on_file = yaml.safe_load((ctx.workspace.root / PROTOCOL_FILE).read_text())
    assert (on_file["schema"], on_file["workflow"]) == (2, first["workflow"])


_ARMS = [{"kind": "molecular_dynamics", "ensemble": "NVE", "name": name, "duration_ps": 1.0}
         for name in ("prot_a", "deprot_a")]
_COMPARISON = {"hypothesis": "the protonated arm holds the near-attack geometry more often",
               "competing_explanation": "the two arms sample different starting conformers",
               "observable": "nac", "arms": ["prot", "deprot"],
               "matched_starts": [{"id": "a", "independence": "independent_conformer",
                                   "stages": {"prot": "prot_a", "deprot": "deprot_a"}}]}

# (what a comparison states beyond _COMPARISON, whether a protocol of the two arm stages
# holds it): its arms and matched starts are each named once, every start runs each arm on a
# stage of the protocol and no two arms on one and states how independent it is, its
# contrast is between two of its arms, a start is of a follow-up it allows, and its roles
# name a proton only where one transfers
_START = _COMPARISON["matched_starts"][0]

COMPARISONS = [
    ({}, True),
    ({"contrast": "deprot_minus_prot"}, True),
    ({"contrast": "prot_minus_apo"}, False),
    ({"arms": ["prot", "prot"]}, False),
    ({"arms": ["prot", "deprot", "apo"]}, False),
    ({"matched_starts": [{**_START, "stages": {"prot": "prot_a"}}]}, False),
    ({"matched_starts": [{**_START, "stages": {"prot": "prot_a", "deprot": "prot_a"}}]},
     False),
    ({"matched_starts": [{**_START, "stages": {"prot": "prot_a", "deprot": "deprot_b"}}]},
     False),
    ({"matched_starts": [_START] * 2}, False),
    ({"matched_starts": [{**_START, "followup": "repeat"}]}, False),
    ({"roles": {"kind": "nucleophilic_attack", "donor": "protein A:195 OG", "acceptor": 12,
                "proton": "protein A:195 HG"}}, False),
]


@pytest.mark.parametrize("stated,valid", COMPARISONS)
def test_a_comparison_names_its_arms_once_and_a_stage_for_each_at_every_start(stated, valid):
    from contextlib import nullcontext

    from pydantic import ValidationError


    with nullcontext() if valid else pytest.raises(ValidationError):
        SimulationSpec.model_validate({"stages": _ARMS, "workflow": comparison_workflow(
            {"state": {**_COMPARISON, **stated}})})


# (the arm stages' lengths, the start's independence, what the comparison declares; the
# starts by independence, each arm's planned length and unit, the shorter over the longer
# length, the sign and smallest effect declared): a length in steps beside one in ps has
# no ratio, and what is not declared is None
DESIGNS = [
    ([{"duration_ps": 2.0}, {"duration_ps": 100.0}], "shared_start", {},
     {"shared_start": ["a"]}, [(2.0, "ps"), (100.0, "ps")], 0.02, (None, None)),
    ([{"duration_ps": 5.0}, {"duration_ps": 5.0}], "independent_conformer",
     {"expected_sign": "positive", "meaningful_effect": 0.1},
     {"independent_conformer": ["a"]}, [(5.0, "ps"), (5.0, "ps")], 1.0, ("positive", 0.1)),
    ([{"duration_ps": None, "steps": 500}, {"duration_ps": 1.0}], "velocity_seed", {},
     {"velocity_seed": ["a"]}, [(500, "steps"), (1.0, "ps")], None, (None, None)),
]


@pytest.mark.parametrize("lengths,independence,declared,starts,planned,ratio,effect", DESIGNS,
                         ids=["shared-unequal-undeclared", "independent-equal-declared",
                              "an-arm-in-steps"])
def test_a_comparison_states_its_planned_design_as_facts(lengths, independence, declared,
                                                         starts, planned, ratio, effect):
    from myrmidon.workflows.qmmm.spec import comparison_facts

    spec = SimulationSpec.model_validate({
        "stages": [{**arm, **length} for arm, length in zip(_ARMS, lengths, strict=True)],
        "workflow": comparison_workflow({"state": {**_COMPARISON, **declared, "matched_starts": [
            {**_START, "independence": independence}]}})})
    (facts,) = comparison_facts(spec)
    assert (facts["comparison"], facts["starts"],
            [(row["start"], row["arm"], row["stage"]) for row in facts["planned"]],
            [(row["length"], row["unit"]) for row in facts["planned"]],
            facts["shorter_over_longer"], (facts["expected_sign"], facts["meaningful_effect"]),
            facts["competing_explanation"]) == (
        "state", starts, [("a", "prot", "prot_a"), ("a", "deprot", "deprot_a")], planned,
        {"a": ratio}, effect, _COMPARISON["competing_explanation"])
