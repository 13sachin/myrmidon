"""A calibration holds its endpoint, fitted stages and bounds in one protocol design."""

import pytest
from pydantic import ValidationError
from tests.conftest import COMPLEX_STAGES as STAGES
from tests.conftest import NVT_STAGE
from tests.unit.orchestration.test_protocol import RMSD, _write
from tests.unit.orchestration.test_protocol import study as study

from myrmidon.core.simulation import read_protocol
from myrmidon.workflows.force_matching import WORKFLOW
from myrmidon.workflows.force_matching.spec import ForceMatchingDesign

CALIBRATION = {"targets": ["LIG"], "net_charge": -1,
               "applicability": "the ligand in its one bonding and coordination topology",
               "endpoint": {"atoms": "all_qm", "metric": "relative_force_rmse",
                            "required_improvement": 0.2},
               "stages": ["charges", "lj"],
               "split": {"groups": {"a": {"role": "training", "conformer": "c1"},
                                    "b": {"role": "selection", "conformer": "c2"},
                                    "c": {"role": "final", "conformer": "c3"}}}}
_BOUND = {"observable": "contact", "max_change": 0.1, "direction": "loss"}


# (the calibration design stated, whether it holds): each fit stage and each bounded
# observable is named once
@pytest.mark.parametrize("stated,valid", [
    ({}, True),
    ({"non_regression": [_BOUND]}, True),
    ({"stages": ["charges", "charges"]}, False),
    ({"non_regression": [_BOUND, {**_BOUND, "max_change": 0.2}]}, False),
])
def test_a_calibration_design_names_each_stage_and_bounded_observable_once(stated, valid):
    from contextlib import nullcontext

    with nullcontext() if valid else pytest.raises(ValidationError):
        ForceMatchingDesign.model_validate({**CALIBRATION, **stated})


BOUND_DESIGN = {"targets": ["LIG"], "net_charge": 0,
                "applicability": "the ligand in its one bound pose and protonation state",
                "endpoint": {"atoms": "target_heavy", "metric": "force_rmse",
                             "required_improvement": 0.1},
                "stages": ["charges", "bonded"],
                "non_regression": [{"observable": "pose", "max_change": 0.5, "unit": "Å",
                                    "direction": "gain"}]}
_RELATIVE = {**BOUND_DESIGN, "endpoint": {**BOUND_DESIGN["endpoint"],
                                          "metric": "relative_force_rmse"}}

# (dataset assembly succeeded, failed or was never attempted, a later write, its refusal
# with the affected fields or None, the design the study then holds). A
# write that leaves the design out keeps it; before a dataset it may change, once one was
# assembled it stands whole; a bound names an observable of the protocol
HELD_CALIBRATIONS = [
    (None, {"system_description": "the complex, restated"}, None, BOUND_DESIGN),
    (None, {"workflow": {"kind": "force_matching", "design": _RELATIVE}}, None, _RELATIVE),
    (False, {"workflow": {"kind": "force_matching", "design": _RELATIVE}}, None, _RELATIVE),
    (True, {"system_description": "the complex, restated"}, None, BOUND_DESIGN),
    (True, {"workflow": {"kind": "force_matching", "design": _RELATIVE}},
     ("FORCE_MATCHING_DESIGN_FROZEN", ["endpoint"]), BOUND_DESIGN),
    (True, {"workflow": None}, ("FORCE_MATCHING_DESIGN_FROZEN", [
        "targets", "net_charge", "multiplicity", "applicability", "endpoint", "stages",
        "non_regression", "split"]), BOUND_DESIGN),
    (None, {"workflow": {"kind": "force_matching", "design": {**BOUND_DESIGN, "non_regression": [
        {"observable": "contact", "max_change": 1.0}]}}}, ("MANDATE_STAGE", None), BOUND_DESIGN),
]


@pytest.mark.parametrize("assembled,write,refusal,held", HELD_CALIBRATIONS)
def test_a_calibration_design_is_kept_by_a_partial_write_and_stands_once_data_are_assembled(
        study, assembled, write, refusal, held):
    from myrmidon.core.fitting import DatasetSummary
    from myrmidon.core.provenance import ProvenanceEvent

    ctx, system = study
    ws = ctx.workspace
    assert _write(ctx, {"stages": STAGES,
                        "workflow": {"kind": "force_matching", "design": BOUND_DESIGN},
                        "observables": {"pose": {**RMSD, "over": "production"}}}, system).ok
    if assembled is not None:
        dataset = DatasetSummary(
            name="d", reference="r", trajectory="t", topology="p", coords="c", selection="s",
            index="i", parameters="m", frames=0, training_frames=[], held_out_frames=[])
        ws.ledger.append(ProvenanceEvent(tool="force_matching_dataset", ok=assembled,
                                         result=dataset))

    obs = _write(ctx, write)

    fields = (obs.findings[0].details or {}).get("fields") if not obs.ok else None
    assert ((obs.error.code, fields) if not obs.ok else None,
            read_protocol(ws).design_of("force_matching")) == (
        refusal, ForceMatchingDesign.model_validate(held))


# (the candidates frozen: (revision, the design it was frozen under: the protocol's or
# another), whether a bundled file was edited since) -> how the walk ends:
# one candidate, of this design, its bundle as frozen, is the one approved
@pytest.mark.parametrize("frozen,edited,status", [
    ([("fit_001.r0", "own")], False, None),
    ([("fit_001.r0", "")], False, None),
    ([], False, "needs_researcher"),
    ([("fit_001.r0", "own"), ("fit_002.r0", "own")], False, "needs_researcher"),
    ([("fit_001.r0", "another")], False, "needs_researcher"),
    ([("fit_001.r0", "own")], True, "needs_researcher"),
])
def test_a_sealed_evaluation_waits_on_the_researcher_when_its_candidate_is_not_the_one_approved(
        ws_ctx, frozen, edited, status):
    from myrmidon.core.artifacts import sha256_file
    from myrmidon.core.fitting import (
        FinalComparison,
        ForceErrors,
        FrozenEvaluationSummary,
        digest,
    )
    from myrmidon.core.provenance import ProvenanceEvent
    from myrmidon.core.simulation import SimulationSpec

    ws = ws_ctx.workspace
    spec = SimulationSpec.model_validate({
        "stages": [NVT_STAGE], "workflow": {"kind": "force_matching", "design": {
            "targets": ["LIG"], "net_charge": 0, "applicability": "one ligand, unbound",
            "endpoint": {"atoms": "target_heavy", "metric": "force_rmse",
                         "required_improvement": 0.1}, "stages": ["charges"]}}})
    designs = {"own": digest(spec.workflow.design.model_dump(mode="json")), "another": "0" * 64,
               "": ""}
    top = ws.root / "bundle" / "cand.top"
    top.parent.mkdir()
    top.write_text("; candidate\n")
    errors = ForceErrors(frames=1, force_rmse=1.0, relative_force_rmse=0.1)
    for fit, design in frozen:
        ws.ledger.append(ProvenanceEvent(
            tool="force_matching_evaluate", result=FrozenEvaluationSummary(
                dataset="d", final_sha256=["x"], design_digest=designs[design],
                selected_fit=fit, parent_topology_sha256="p", topology="bundle/cand.top",
                bundle="bundle", bundle_files={"cand.top": sha256_file(top)},
                bundle_manifest_sha256="m", final_frames=1,
                final=[FinalComparison(group="all", parent=errors, candidate=errors)])))
    if edited:
        top.write_text("; edited by hand\n")

    held = WORKFLOW.finish_study(ws_ctx, spec)
    assert (held.status if held else None) == status
