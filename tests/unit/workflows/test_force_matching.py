"""A calibration holds its endpoint, fitted stages and bounds in one protocol design."""

import json

import pytest
from pydantic import ValidationError
from tests.conftest import COMPLEX_STAGES as STAGES
from tests.conftest import NVT_STAGE
from tests.unit.execution.test_fitting import _sealed
from tests.unit.execution.test_scripts import CONFINED
from tests.unit.execution.test_scripts import confined_ctx as confined_ctx
from tests.unit.orchestration.test_protocol import RMSD, _write
from tests.unit.orchestration.test_protocol import study as study
from tests.unit.orchestration.test_report import QM_REGION, _figure, _stage

from myrmidon.core.fitting import FitSummary, FrozenEvaluationSummary
from myrmidon.core.provenance import ProvenanceEvent
from myrmidon.core.simulation import SimulationSpec, read_protocol
from myrmidon.core.tool import REGISTRY
from myrmidon.workflows.force_matching import WORKFLOW
from myrmidon.workflows.force_matching.spec import ForceMatchingDesign

# Minimal tool calls and the refusals that show they reached their recorded steps.
FITTING_DISPATCH = {
    "force_matching_dataset": ({"name": "reference", "sources": [{"stage": "nvt"}]}, "refused"),
    "force_matching_evaluate": ({"dataset": "absent", "selected_fit": "fit_001.r0"},
                                "gate_refused"),
    "force_matching_fit": ({"dataset": "absent", "stage": "charges"}, "gate_refused"),
}


def _spec(**overrides):
    from myrmidon.core.study_spec import StudySpec

    return StudySpec.model_validate({
        "schema": 2, "system": {"source": {"structure": "ligand.pdb"},
                                 "conditions": {"temperature_k": 300}},
        "design": {"kind": "force_matching", "primary": "contact"},
        "criteria": {"set": "force-matching@1", "overrides": overrides}})


def criteria(improvement, bounds=(), **settings):
    from myrmidon.orchestration.spec import resolved_criteria

    resolved, _, problems = resolved_criteria(_spec(
        required_improvement=improvement, non_regression=list(bounds), **settings))
    assert not problems
    return resolved


@pytest.mark.parametrize("overrides,fraction,shell", [
    ({}, 0.2, 0.5),
    ({"held_out_fraction": 0.3}, 0.3, 0.5),
    ({"lj_contact_shell_nm": 0.65}, 0.2, 0.65),
])
def test_the_criteria_set_resolves_with_the_specs_overrides(overrides, fraction, shell):
    from myrmidon.engines.fitting import DatasetInputs, FitRequest
    from myrmidon.orchestration.spec import resolved_criteria

    spec = _spec(required_improvement=0.15, non_regression=[_BOUND], **overrides)
    resolved, _, problems = resolved_criteria(spec)
    assert not problems
    assert {k: v.origin for k, v in resolved.criteria.items()} == {
        name: "researcher" if name in spec.criteria.overrides else "set"
        for name in resolved.criteria}
    assert {k: v.value for k, v in resolved.criteria.items()} == {
        "required_improvement": 0.15, "non_regression": [_BOUND],
        "held_out_fraction": fraction, "lj_contact_shell_nm": shell}
    protocol = SimulationSpec(workflow={"kind": "force_matching", "design": {
        **CALIBRATION, "split": None}}, criteria=resolved)
    dataset = DatasetInputs(name="d", topology="t", coords="c", selection="s", index="i",
                            sources=[{"stage": "reference", "study": "source"}])
    fit = FitRequest(dataset="d", stage="lj", lj_atoms=[1])
    assert WORKFLOW.step_inputs(protocol, dataset)["held_out_fraction"] == fraction
    assert WORKFLOW.step_inputs(protocol, fit)["contact_shell_nm"] == shell
    assert resolved.computed_digest() == resolved.digest
    assert protocol.guided_design()["criteria_digest"] == resolved.digest
    assert protocol.guided_design() != protocol.model_copy(
        update={"criteria": criteria(0.16, [_BOUND], **overrides)}).guided_design()


CALIBRATION = {"targets": ["LIG"], "net_charge": -1,
               "applicability": "the ligand in its one bonding and coordination topology",
               "endpoint": {"atoms": "all_qm", "metric": "relative_force_rmse"},
               "stages": ["charges", "lj"],
               "split": {"groups": {"a": {"role": "training", "conformer": "c1"},
                                    "b": {"role": "selection", "conformer": "c2"},
                                    "c": {"role": "final", "conformer": "c3"}}}}
_BOUND = {"observable": "contact", "max_change": 0.1, "direction": "loss"}


def calibration_spec():
    import yaml

    path = WORKFLOW.knowledge.root / "specs" / "force_matching.yaml"
    return yaml.safe_load(path.read_text())


@pytest.mark.parametrize("starts,stages", [
    (["a", "b"], ["charges"]),
    (["third"], ["charges", "bonded"]),
])
def test_a_calibration_spec_compiles_to_its_stage_graph_and_mandate(ws_ctx, starts, stages):
    import shutil

    from tests.conftest import GROMACS_FIXTURES, compiles
    from tests.unit.execution.test_fitting import FM

    from myrmidon.core.study_spec import spec_model
    from myrmidon.orchestration.mandate import MandateStatement, write_mandate
    from myrmidon.orchestration.protocol import ProtocolStatement, write_study_protocol
    from myrmidon.orchestration.spec import archive_spec, compile_spec, preview_spec, spec_problems

    stated = calibration_spec()
    stated["sampling"]["starts"] = starts
    stated["design"]["stages"] = stages
    spec = spec_model(stated).model_validate(stated)
    assert not spec_problems(spec, ws_ctx)
    ws = ws_ctx.workspace
    parent = spec.system.source.files
    shutil.copytree(FM, ws.root / "inputs")
    shutil.copytree(FM / "fit_charges", ws.root / "bundle")
    fitted = {"topology": "bundle/resp_acetone_equilibrated.top"}
    compiles(ws_ctx.process, GROMACS_FIXTURES / "grompp_pp_acetone_equilibrated.top")
    archived = archive_spec(ws, spec.model_dump_json(by_alias=True))
    out = compile_spec(ws_ctx, spec, {"": parent, "fitted": fitted}, archived)
    assert not out.problems

    plan, issues = preview_spec(ws_ctx, spec)
    assert not issues
    count = len(out.protocol["stages"])
    assert [row["stage"] for row in plan[:count]] == [s["name"] for s in out.protocol["stages"]]
    assert {row["stage"]: row["core_h"] for row in plan[count:]} == (
        out.protocol["workflow"]["design"]["estimates"])
    assert all(row["core_h"] and row["walltime_min"] and row["cores"] for row in plan)
    written = write_study_protocol(ws_ctx, ProtocolStatement.model_validate(out.protocol))
    assert written.ok, written.summary
    protocol = read_protocol(ws)
    design = protocol.workflow.design
    assert (protocol.schema_version, protocol.workflow.kind, design.stages) == (
        2, "force_matching", stages)
    assert [(s.study, s.stage, s.group) for s in design.sources] == [
        ("reference", f"sample_{k}", k) for k in "abc"]
    assert {g: v.role for g, v in design.split.groups.items()} == {
        "a": "training", "b": "selection", "c": "final"}
    assert set(design.estimates) == {*stages, "evaluation"}
    assert all(price > 0 for price in design.estimates.values())
    pairs = {f"{arm}_{s}": (f"reserve_{s}", f"pair_{s}",
                             fitted["topology"] if arm == "fitted" else "")
             for s in starts for arm in ("parent", "fitted")}
    assert {s.name: (s.starts_from, s.parallel_group, s.parameters_from)
            for s in protocol.stages if s.parallel_group} == pairs
    assert {s.name: s.steps for s in protocol.stages} == {
        **{f"reserve_{s}": 5000 for s in starts}, **{stage: 50000 for stage in pairs}}
    assert {o.over for o in protocol.observables.values()} == set(pairs)
    assert protocol.observables["contact"].pairs == {"carbonyl_water": (4, 11)}
    assert len({o.digest() for o in protocol.observables.values()}) == 1
    assert out.mandate["system_files"] == [archived]
    mandate = write_mandate(ws_ctx, MandateStatement.model_validate(out.mandate))
    assert mandate.ok, mandate.summary
    assert (mandate.status, mandate.ceiling_core_h) == ("ready", 10)
    assert set(mandate.stage_prices) == {*pairs, *(f"reserve_{s}" for s in starts)}
    assert all(row["core_h"] > 0 for row in mandate.stage_prices.values())
    for name, price in design.estimates.items():
        assert f"{name} estimate if booked: {price:g} core-h" in mandate.text


@pytest.mark.parametrize("field,value,missing", [
    ("design.endpoint", None, True),
    ("design.split", None, True),
    ("design.split.groups.c.role", None, True),
    ("criteria.overrides.non_regression", None, True),
    ("criteria.overrides.required_improvement", None, True),
    ("design.targets", ["OTHER"], False),
    ("sampling.starts", ["a", "a"], False),
    ("measure.contact.over", "reference", False),
    ("criteria.overrides.required_improvement", 1.5, False),
    ("design.sources", [{"study": "", "stage": "sample", "group": "a"}], False),
    ("design.split.groups", {"a": {"role": "training"}, "b": {"role": "selection"},
                             "c": {"role": "selection"}}, False),
    ("criteria.overrides.non_regression", [_BOUND | {"observable": "absent"}], False),
])
def test_a_calibration_spec_that_cannot_compile_says_which_field(field, value, missing):
    from myrmidon.core.study_spec import spec_model, undecided
    from myrmidon.orchestration.spec import spec_problems, spec_rows

    stated = calibration_spec()
    node = stated
    *path, key = field.split(".")
    for part in path:
        node = node[part]
    node[key] = value
    spec = spec_model(stated).model_validate(stated)
    problems = [problem.split(": ")[0] for problem in spec_problems(spec)]
    assert field in problems
    assert (field in undecided(spec)) == missing
    assert set(undecided(spec)) <= {row["field"] for row in spec_rows(None, spec)
                                    if row["origin"] == "undecided"}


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
        SimulationSpec(workflow={"kind": "force_matching", "design": {
            **CALIBRATION, "stages": stated.get("stages", CALIBRATION["stages"])}},
            criteria=criteria(0.2, stated.get("non_regression", [])))


BOUND_DESIGN = {"targets": ["LIG"], "net_charge": 0,
                "applicability": "the ligand in its one bound pose and protonation state",
                "endpoint": {"atoms": "target_heavy", "metric": "force_rmse"},
                "stages": ["charges", "bonded"]}
_POSE = {"observable": "pose", "max_change": 0.5, "unit": "Å", "direction": "gain"}
_RELATIVE = {**BOUND_DESIGN, "endpoint": {**BOUND_DESIGN["endpoint"],
                                          "metric": "relative_force_rmse"}}

_DATA = ProvenanceEvent(tool="force_matching_dataset", result=_sealed("d", "x"))
_FIT = ProvenanceEvent(tool="force_matching_fit", result=FitSummary(
    fit="fit_001.r0", dataset="d", stage="charges", topology="fit.top"))
_FROZEN = ProvenanceEvent(tool="force_matching_evaluate", result=FrozenEvaluationSummary(
    dataset="d", final_sha256=[], selected_fit="fit_001.r0", parent_topology_sha256="p",
    topology="b/t.top", bundle="b", bundle_files={}, bundle_manifest_sha256="m", final_frames=1))
_CHANGE = {"workflow": {"kind": "force_matching", "design": _RELATIVE}}
_PRICED = {**BOUND_DESIGN, "estimates": {"charges": 1.0}}
_REFUSAL = "FORCE_MATCHING_DESIGN_FROZEN"

# A partial write keeps the design. Once a result stands, only estimates may change.
HELD_CALIBRATIONS = [
    (None, {"system_description": "the complex, restated"}, None, BOUND_DESIGN),
    (None, _CHANGE, None, _RELATIVE),
    (_DATA.model_copy(update={"ok": False}), _CHANGE, None, _RELATIVE),
    (_DATA, {"system_description": "the complex, restated"}, None, BOUND_DESIGN),
    pytest.param(_DATA, _CHANGE, _REFUSAL, BOUND_DESIGN, id="endpoint-after-assembly"),
    pytest.param(_FIT, {"workflow": None}, _REFUSAL, BOUND_DESIGN, id="remove-after-fit"),
    (None, {"criteria": criteria(0.1, [{"observable": "contact", "max_change": 1.0}])},
     "MANDATE_STAGE", BOUND_DESIGN),
    pytest.param(_FROZEN, {"criteria": criteria(0.2, [_POSE])}, _REFUSAL, BOUND_DESIGN,
                 id="criteria-after-freeze"),
    (_FROZEN, {"workflow": {"kind": "force_matching", "design": _PRICED}}, None, _PRICED),
]


@pytest.mark.parametrize("record,write,refusal,held", HELD_CALIBRATIONS)
def test_a_calibration_design_is_kept_by_a_partial_write_and_stands_once_data_are_assembled(
        study, record, write, refusal, held):
    from myrmidon.core.artifacts import sha256_file

    ctx, system = study
    ws = ctx.workspace
    initial = criteria(0.1, [_POSE])
    assert _write(ctx, {"stages": STAGES, "criteria": initial,
                        "workflow": {"kind": "force_matching", "design": BOUND_DESIGN},
                        "observables": {"pose": {**RMSD, "over": "production"}}}, system).ok
    if record is not None:
        ws.ledger.append(record)

    obs = _write(ctx, write)

    protocol = read_protocol(ws)
    assert (obs.error.code if not obs.ok else None, protocol.design_of("force_matching")) == (
        refusal, ForceMatchingDesign.model_validate(held) if held else None)
    assert protocol.criteria == (initial if refusal else write.get("criteria", initial))
    writes = [ev for ev in ws.ledger.events() if ev.ok and ev.tool == "protocol_write"]
    assert len(writes) == (1 if refusal else 2)
    assert writes[-1].outputs[0].sha256 == sha256_file(ws.root / "protocol.yaml")


#: a calibration design of the four-atom molecule's charges
DESIGN = {"targets": ["MOL"], "net_charge": 0, "applicability": "four atoms",
          "endpoint": {"atoms": "all_qm", "metric": "force_rmse"},
          "stages": ["charges"]}


# (what differs from a candidate frozen after approval from the parent it was fitted from,
# pinned, under the approved design, its bundle as frozen) -> the protocol's files the
# approval does not hold: its fitted topology is held without a second approval only then.
# The parent is the one its first revision read, by the ledger: a parent overwritten after
# the fit and pinned as it is now is not it; a dataset's isolated copy of it is; and each
# revision is fitted from the topology its parent revision wrote
@pytest.mark.parametrize("differs,unpinned", [
    ("", []),
    ("isolated", []),
    ("parent", ["bundle/fit.top"]),
    # a revision fitted from its parent revision's topology edited by hand
    ("intermediate", ["bundle/fit.top"]),
    ("design", ["bundle/fit.top"]),
    ("bundle", ["bundle/fit.top"]),
])
def test_a_candidate_frozen_after_approval_is_held_by_its_lineage(ws_ctx, differs, unpinned):
    from tests.conftest import FOUR_ATOMS_TOP

    from myrmidon.core.artifacts import ArtifactRef, sha256_file
    from myrmidon.core.fitting import DatasetSummary, digest
    from myrmidon.core.mandate import Mandate, record_approval
    from myrmidon.core.mandate import unpinned as unpinned_by
    from myrmidon.core.simulation import Pin, write_protocol

    ws = ws_ctx.workspace
    (ws.root / "bundle").mkdir()
    for name, text in (("parent.top", FOUR_ATOMS_TOP), ("isolated.top", FOUR_ATOMS_TOP + ";"),
                       ("fit.top", FOUR_ATOMS_TOP + "; fit"),
                       ("bundle/fit.top", FOUR_ATOMS_TOP + "; fit")):
        (ws.root / name).write_text(text)

    def ref(name):
        return ArtifactRef.from_path(ws.root / name, "topology", root=ws.root)

    ws.ledger.append(ProvenanceEvent(
        tool="force_matching_dataset", inputs=[ref("parent.top")],
        outputs=[ref("isolated.top")], result=DatasetSummary(
            name="d", reference="r", trajectory="t", topology="isolated.top", coords="c",
            selection="s", index="i", parameters="m", frames=1, training_frames=[0],
            held_out_frames=[])))
    ws.ledger.append(ProvenanceEvent(
        tool="force_matching_fit",
        inputs=[ref("isolated.top" if differs == "isolated" else "parent.top")],
        outputs=[ref("fit.top")],
        result=FitSummary(fit="fit_001.r0", dataset="d", stage="charges", topology="fit.top")))
    selected = "fit_001.r0"
    if differs == "intermediate":
        (ws.root / "fit.top").write_text(FOUR_ATOMS_TOP + "; edited")
        (ws.root / "fit2.top").write_text(FOUR_ATOMS_TOP + "; fit2")
        ws.ledger.append(ProvenanceEvent(
            tool="force_matching_fit", inputs=[ref("fit.top")], outputs=[ref("fit2.top")],
            result=FitSummary(fit="fit_001.r1", dataset="d", stage="charges",
                              topology="fit2.top", parent_fit=selected)))
        selected = "fit_001.r1"
    if differs == "parent":  # overwritten after the fit, before the mandate pins it
        (ws.root / "parent.top").write_text(FOUR_ATOMS_TOP + "; another")
    spec = SimulationSpec.model_validate({"system": {"files": [
        {"path": "parent.top", "kind": "topology"}]},
        "criteria": criteria(0.1), "workflow": {"kind": "force_matching", "design": DESIGN}})
    write_protocol(ws, spec)
    held = Mandate(question="q", status="ready", digest="d",
                   system_pins=[Pin(path="parent.top",
                                    sha256=sha256_file(ws.root / "parent.top"))])
    (ws.root / "mandate.yaml").write_text("question: q\n")
    record_approval(ws, held, approver="researcher", via="terminal")
    stated = spec.model_copy(update={"criteria": criteria(0.2)}) if differs == "design" else spec
    ws.ledger.append(ProvenanceEvent(
        tool="force_matching_evaluate", outputs=[ref("bundle/fit.top")],
        result=FrozenEvaluationSummary(
            dataset="d", final_sha256=["x"], selected_fit=selected,
            design_digest=digest(stated.guided_design()),
            parent_topology_sha256=sha256_file(ws.root / "parent.top"),
            topology="bundle/fit.top", bundle="bundle",
            bundle_files={"fit.top": sha256_file(ws.root / "bundle/fit.top")},
            bundle_manifest_sha256="m", final_frames=1)))
    if differs == "bundle":
        (ws.root / "bundle/fit.top").write_text(FOUR_ATOMS_TOP + "; edited")
    fitted = spec.model_copy(update={"system": spec.system.model_copy(update={"files": [
        *spec.system.files, *SimulationSpec.model_validate({"system": {"files": [
            {"path": "bundle/fit.top", "kind": "topology"}]}}).system.files]})})
    assert unpinned_by(ws, fitted, held) == unpinned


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
        digest,
    )

    ws = ws_ctx.workspace
    spec = SimulationSpec.model_validate({
        "stages": [NVT_STAGE], "criteria": criteria(0.1),
        "workflow": {"kind": "force_matching", "design": {
            "targets": ["LIG"], "net_charge": 0, "applicability": "one ligand, unbound",
            "endpoint": {"atoms": "target_heavy", "metric": "force_rmse"}, "stages": ["charges"]}}})
    designs = {"own": digest(spec.guided_design()), "another": "0" * 64,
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


# (dataset, final references, scored, successful) for each evaluation on record.
# A freeze, a booking and a failed evaluation all leave the files closed to readers.
@CONFINED
@pytest.mark.parametrize("records,opened", [
    pytest.param([], False, id="assembled-sibling-source"),
    pytest.param([("d", [], False, True)], False, id="frozen"),
    pytest.param([("d", ["x"], False, True)], False, id="booked"),
    pytest.param([("d", ["x"], False, False)], False, id="failed"),
    pytest.param([("other", ["y"], True, True)], False, id="other-dataset"),
    pytest.param([("d", ["x"], True, True)], True, id="scored"),
])
def test_the_final_groups_are_read_by_nothing_before_the_evaluation(confined_ctx, records, opened):
    from dataclasses import replace

    from myrmidon.core.artifacts import sha256_file
    from myrmidon.core.fitting import FinalComparison, ForceErrors
    from myrmidon.core.simulation import write_protocol
    from myrmidon.core.workspace import Workspace
    from myrmidon.execution.files import FileReadRequest, read_file
    from myrmidon.execution.scripts import ScriptRequest, run_script

    ws = confined_ctx.workspace
    write_protocol(ws, SimulationSpec(stages=[NVT_STAGE], criteria=criteria(0.1),
                                      workflow={"kind": "force_matching", "design": CALIBRATION}))
    directory = ws.stage("data") / "d"
    directory.mkdir()
    reference, trajectory, training = [directory / name for name in ("f.h5", "f.trr", "t.h5")]
    sibling = Workspace.create(ws.root.parent / "source", "source", origin=ws.origin)
    third = Workspace.create(ws.root.parent / "reader", "reader", origin=ws.origin)
    source = sibling.stage("final") / "reference.json"
    public = source.with_name("training.json")
    for path in (reference, trajectory, training, source, public):
        path.write_text(path.name)
    alias = ws.root / "alias"
    alias.symlink_to(source)
    data = _sealed("d", "x")
    data.sealed_sources = [str(source)]
    data.sealed = {ws.relpath(p): sha256_file(p) for p in (reference, trajectory)}
    ws.ledger.append(ProvenanceEvent(tool="force_matching_dataset", result=data))
    readers = {reader.root.name: replace(confined_ctx, workspace=reader)
               for reader in (sibling, third)}
    source_request = FileReadRequest(path=str(source))
    before = {name: read_file(session, source_request) for name, session in readers.items()}
    errors = ForceErrors(frames=1, force_rmse=1.0, relative_force_rmse=0.1)
    for name, hashes, scored, ok in records:
        ws.ledger.append(ProvenanceEvent(
            tool="force_matching_evaluate", ok=ok, result=FrozenEvaluationSummary(
                dataset=name, final_sha256=hashes, selected_fit="fit_001.r0",
                parent_topology_sha256="p", topology="b/t.top", bundle="b", bundle_files={},
                bundle_manifest_sha256="m", final_frames=1,
                final=[FinalComparison(group="all", parent=errors, candidate=errors)] * scored)))

    # An overlapping read grant cannot reopen a file the study withholds.
    confined_ctx.config.sandbox.read = [str(directory), str(public)]
    paths = [reference, trajectory, source, alias, training]
    pages = [read_file(confined_ctx, FileReadRequest(path=str(p))) for p in paths]
    declared = run_script(confined_ctx, ScriptRequest(
        code="pass", inputs=[str(alias)], preview=True, walltime_min=2))
    script = run_script(confined_ctx, ScriptRequest(
        code="""import json, sys
read = {}
for path in sys.argv[1:]:
    try:
        read[path] = open(path).read()
    except PermissionError:
        read[path] = None
json.dump(read, open('read.json', 'w'))
""", args=list(map(str, paths)), results="read.json", walltime_min=2))
    assert script.ok, script.summary
    assert [obs.error.code if obs.error else None for obs in [declared, *pages]] == (
        [None if opened else "FILE_SEALED"] * 5 + [None])
    assert script.results == {str(p): p.read_text() if opened or p == training else None
                              for p in paths}
    after = {name: read_file(session, source_request) for name, session in readers.items()}
    assert {name: page.error.code if page.error else None for name, page in before.items()} == (
        dict.fromkeys(readers, "FILE_SEALED"))
    assert {name: page.error.code if page.error else None for name, page in after.items()} == (
        dict.fromkeys(readers, None if opened else "FILE_SEALED"))
    assert all(read_file(session, FileReadRequest(path=str(public))).ok
               for session in readers.values())


@pytest.mark.parametrize("protocol", [
    pytest.param("schema: old\n", id="old-schema"),
    pytest.param("schema: [\n", id="invalid-yaml"),
])
def test_an_unreadable_sibling_protocol_allows_a_plain_file_read(ctx, tmp_path, protocol):
    from myrmidon.core.workspace import PROTOCOL_FILE, Workspace
    from myrmidon.execution.files import FileReadRequest, read_file

    project = tmp_path / "project"
    project.mkdir()
    ctx.workspace = Workspace.create(ctx.config.studies_root / "a", "a", origin=project)
    sibling = Workspace.create(ctx.config.studies_root / "b", "b", origin=project)
    (sibling.root / PROTOCOL_FILE).write_text(protocol)
    (ctx.workspace.root / "plain.txt").write_text("plain text\n")

    page = read_file(ctx, FileReadRequest(path="plain.txt"))
    assert page.ok, page.summary


def _fitting_study(ws):
    """A study that fitted a topology: its dataset, a kept and a failed revision, and the
    same pair distance measured over its coupled reference and two classical arms."""
    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.fitting import DatasetSummary, ForceErrors
    from myrmidon.core.observable import Measurement, Observable, Quantity
    from myrmidon.core.observation import ToolError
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


#: the calibration design: the candidate must cut the heavy-atom force error by a tenth on
#: the selection groups, and a pocket contact may lengthen by 0.2 Å at most
PAIRED_DESIGN = {"targets": ["LIG"], "net_charge": 0, "applicability": "one ligand, unbound",
               "endpoint": {"atoms": "target_heavy", "metric": "force_rmse"},
                 "stages": ["charges"]}
_CONTACT = {"observable": "contact", "max_change": 0.2, "direction": "gain", "unit": "Å"}
CONTACT = {"property": "pair_distance", "pairs": {"contact": [1, 2]}}
BUNDLE = "fm/final/bundle"


def recorded_calibration(ctx, question):
    """Pin the specification of the already scored study for synthesis on resume."""
    from myrmidon.orchestration.mandate import MandateStatement, write_mandate
    from myrmidon.orchestration.spec import archive_spec

    stated = calibration_spec()
    stated["aim"] = question
    stated["design"].update(PAIRED_DESIGN, qm_region=["LIG"])
    stated["sampling"].update(reserve_steps=10, arm_steps=10)
    stated["measure"]["contact"] = {**CONTACT, "over": "each_arm"}
    stated["criteria"]["overrides"].update(required_improvement=0.1, non_regression=[_CONTACT])
    archived = archive_spec(ctx.workspace, json.dumps(stated))
    written = write_mandate(ctx, MandateStatement(
        question=question, system_files=[archived], **stated["budget"]))
    assert written.ok, written.summary
    return _calibration_study(ctx)


def _calibration_study(ctx, candidate=8.0, fitted=(2.05, 2.15), labelled=False,
                       evaluated=True, revision=None, freeze_only=False, findings=()) -> str:
    """A guided calibration: a dataset, one charge revision moving one charge, frozen as a
    bundle and scored on the sealed final groups (heavy-atom force error 10.0 for the parent,
    ``candidate`` for it), and the contact measured over the coupled reference and over
    paired classical runs from reserved starts, the parent's 2.0 and 2.1 Å, the fitted arm's
    ``fitted`` (a start each). ``revision`` states the fitted revision otherwise (its stage,
    closure, identifiability); ``labelled`` records the evaluation as one written with a
    label per revision. The parent arm of the first start ran and was measured into
    its data file. Returns the freeze or evaluation event ("" where neither is recorded)."""
    import numpy as np
    from tests.conftest import planted_segments

    from myrmidon.core.artifacts import ArtifactRef, sha256_file
    from myrmidon.core.evidence import CoverageSpan
    from myrmidon.core.fitting import (
        DatasetSummary,
        FinalComparison,
        ForceErrors,
        ParameterShift,
        ResidualGroup,
    )
    from myrmidon.core.observable import Measurement, MeasurementContext, Observable, Quantity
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
        "criteria": criteria(0.1, [_CONTACT]),
        "workflow": {"kind": "force_matching", "design": PAIRED_DESIGN}}))

    def errors(heavy: float) -> ForceErrors:
        return ForceErrors(frames=2, force_rmse=heavy + 2.0, relative_force_rmse=0.5, groups=[
            ResidualGroup(group="target_heavy", atoms=6, force_rmse=heavy,
                          relative_force_rmse=0.4)])

    ws.ledger.append(ProvenanceEvent(tool="force_matching_dataset", findings=findings,
                                     result=DatasetSummary(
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
                dataset="d", final_sha256=[] if freeze_only else ["x"], selected_fit="fit_001.r0",
                parent_topology_sha256="p", topology=f"{BUNDLE}/cand.top", bundle=BUNDLE,
                bundle_files={"cand.top": sha256_file(top)}, bundle_manifest_sha256="m",
                final_frames=2, **({"verification": {"fit_001.r0": "underidentified"}}
                                   if labelled else {"revisions": ["fit_001.r0"]}),
                final=[] if freeze_only else [FinalComparison(
                    group="all", parent=errors(10.0), candidate=errors(candidate))]),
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
    from myrmidon.workflows.force_matching.evidence import calibration_evidence

    ws = ctx.workspace
    return calibration_evidence(ws, read_protocol(ws), list(ws.ledger.events()))


def _bundle_edited(ws):
    (ws.root / BUNDLE / "cand.top").write_text("; edited by hand\n")


def _decided(ws):
    from myrmidon.core.evidence import Basis, StudyDecision
    from myrmidon.workflows.force_matching.evidence import RECOMMENDATION_DECISION

    category, subject = RECOMMENDATION_DECISION
    ws.ledger.append(ProvenanceEvent(tool="decision_record", result=StudyDecision(
        category=category, subject=subject, choice="keep the parent topology", by="model",
        basis=Basis(says="the contact lengthens in both paired starts"))))


def _decided_then_scored_again(ws):
    """A decision recorded on a candidate, then an evaluation recorded after it."""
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
    pytest.param({"labelled": True}, None, [ON_SELECTION, ON_FINAL, CONTACT_KEPT], [],
                 ["fit_001.r0"], None,
                 id="test_a_report_of_an_older_ledger_reads_its_verification_labels_"
                 "without_restating_them"),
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
    ({"candidate": 9.0}, None,
     [ON_SELECTION, (*ON_FINAL[:2], 0.1, 0.1, 0.0, None), CONTACT_KEPT], [], ["fit_001.r0"], None),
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
    for row in scored["criteria"]:
        assert row["formula"] and (row["inputs"] or row["missing"])
        expected = ("" if row["bound"] is None else
                    ">=" if row["criterion"] == "endpoint_reduction" else "<=")
        assert row["inequality"] == expected
        assert row["holds"] is (None if not expected or row["missing"] else
                                row["value"] >= row["bound"] if expected == ">=" else
                                row["value"] <= row["bound"])
    assert "underidentified" not in json.dumps(scored)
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
    ws.ledger.append(ProvenanceEvent(tool="force_matching_fit", result=FitSummary(
        fit="fit_002.r0", dataset="d", stage="charges", topology="fit/fit_002.r0.top")))


def _failed_refits(ws):
    from myrmidon.core.observation import ToolError

    for n in range(1, 10):
        ws.ledger.append(ProvenanceEvent(
            tool="force_matching_fit", ok=False, error=ToolError(code="FM_CLOSURE_FAILED",
                                                                 message="closure error"),
            result=FitSummary(fit=f"fit_001.r{n}", parent_fit="fit_001.r0", dataset="d",
                              stage="bonded", topology="", force_closure_error=0.2)))


@pytest.mark.parametrize("freeze_only", [False, True], ids=["scored", "frozen"])
@pytest.mark.parametrize("then,stands,earlier,latest,changed", [
    (lambda ws: None, True, 0, ("fit_001.r0", "", True, ""), []),
    (_refitted, False, 0, ("fit_002.r0", "", True, ""), []),
    (_bundle_edited, False, 0, ("fit_001.r0", "", True, ""), ["cand.top"]),
    (_failed_refits, False, 6, ("fit_001.r9", "fit_001.r0", False, "FM_CLOSURE_FAILED"), []),
])
def test_a_calibration_review_stands_until_a_refit_or_its_bundle_changes(
        ws_ctx, then, stands, earlier, latest, changed, freeze_only):
    from myrmidon.core.validation import Finding
    from myrmidon.orchestration.lab import handoff, study_board
    from myrmidon.orchestration.report import review_snapshot

    event = _calibration_study(ws_ctx, freeze_only=freeze_only, findings=[
        Finding(id="REFERENCE_GAP", message="one reference frame missing")])
    before = review_snapshot(ws_ctx, "post_analysis")
    proposal = review_snapshot(ws_ctx, "pre_spend")
    record = proposal["evidence"]["workflow_record"]
    assert study_board(ws_ctx, ws_ctx.workspace.root.parent).handoff["workflow"].source == event
    data, = record["datasets"]
    assert (data["name"], data["training_frames"], data["held_out_frames"],
            data["final_frames"], data["findings"]) == ("d", 2, 2, 2, ["REFERENCE_GAP"])
    fit, = record["revisions"]
    assert (fit["fit"], fit["parent_fit"], fit["training"], fit["held_out"]) == (
        "fit_001.r0", "", None, 8.5)
    frozen = record["frozen"]
    assert (frozen["event"], frozen["selected_fit"], frozen["bundle_manifest_sha256"],
            frozen["bundle_changed"], frozen["scored"]) == (
        event, fit["fit"], "m", [], not freeze_only)
    then(ws_ctx.workspace)
    after = review_snapshot(ws_ctx, "post_analysis")
    assert (before["calibration"]["decision"],
            after["digest"] == before["digest"]) == (None, stands)
    current = review_snapshot(ws_ctx, "pre_spend")
    assert (current["digest"] == proposal["digest"]) is stands
    lines = dict(line[2:].split(": ", 1) for line in handoff(ws_ctx).splitlines()
                 if line.startswith("- "))
    shown = json.loads(lines["workflow"])
    assert shown == current["evidence"]["workflow_record"]
    assert shown["earlier_revisions"] == earlier and len(shown["revisions"]) <= 4
    last = shown["revisions"][-1]
    assert (last["fit"], last["parent_fit"], last["kept"], last["error"]) == latest
    assert shown["frozen"]["bundle_changed"] == changed


#: a frozen candidate's evaluation as the study's context hands it to a script
EVALUATION = {"event": "ev-scored", "selected_fit": "fit_001.r0",
               "topology": "bundle/cand.top", "unit": "kJ/mol/nm", "arrays": {
                   "parameter_shifts": {"label": ["charge C1 q"], "parent": [-0.1],
                                        "fitted": [-0.2]},
                   "final_force_residuals": {"label": ["all/all", "all/target_heavy"],
                                             "parent": [12.0, 10.0],
                                             "candidate": [10.0, 8.0]}}}


# (what the context holds of the calibration, the plot asked; the code the figure is
# refused with, the calibration plot the harness holds it to draw). The standard figure of
# the evaluation names it, cites the candidate's topology and states each array it drew
@pytest.mark.parametrize(("held", "plot", "found"), [
    (EVALUATION, "parameter_shifts", ("", "parameter_shifts")),
    (EVALUATION, "final_force_residuals", ("", "final_force_residuals")),
    (None, "parameter_shifts", ("CALIBRATION_NOT_EVALUATED", "")),
])
def test_a_calibration_figure_draws_the_evaluation_the_harness_holds_it_to(
        tmp_path, monkeypatch, held, plot, found):
    from tests.unit.analysis.test_study_sdk import _refusal

    import myrmidon_study as study_sdk
    from myrmidon.core.artifacts import sha256_file
    from myrmidon.execution.scripts import figure_evidence

    monkeypatch.chdir(tmp_path)
    top = tmp_path / "bundle" / "cand.top"
    top.parent.mkdir()
    top.write_text("; candidate\n")
    calibration = {**held, "sha256": sha256_file(top)} if held else None
    (tmp_path / "_myrmidon_study.json").write_text(json.dumps(
        {"root": str(tmp_path), "study": "s", "calibration": calibration}))
    view = study_sdk.open(tmp_path / "_myrmidon_study.json")
    code = _refusal(lambda: view.plot_calibration(plot))
    drew = ""
    if not code:
        checked = figure_evidence(tmp_path, f"{plot}.png", {}, {"calibration": calibration})
        assert not checked.findings
        drew = checked.plot
    assert (code, drew) == found
