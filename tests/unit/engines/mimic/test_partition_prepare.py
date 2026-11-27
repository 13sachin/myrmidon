import pytest


@pytest.mark.parametrize("native_only", [False, True])
def test_native_selection_does_not_suppress_generated_partition(ws_ctx, native_only):
    from myrmidon.core.mandate import Mandate
    from myrmidon.engines.mimic.partition_prepare import prepare_partition
    from myrmidon.engines.qm import PartitionPreparation, QMSelection

    ws = ws_ctx.workspace
    (ws.root / "coords.gro").write_text("partition-request coordinate input")
    mandate = Mandate(question="q", system={"files": [{"path": "selection.json",
        "kind": "qm_selection", "native_only": native_only}]}, method={"stages": [{
            "name": "generated", "kind": "minimize", "regime": "qmmm", "steps": 10,
            "qm_region": {"components": ["solute"], "charge": 0}}]})
    planned = prepare_partition(ws_ctx, PartitionPreparation(
        mandate, mandate.method.stages[0], "coords.gro", "topology.top",
        QMSelection(commands=["add id is 1"])))
    assert (planned is not None) is native_only




@pytest.fixture
def recorded_partition(ws_ctx, request):
    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.mandate import Mandate
    from myrmidon.core.provenance import ProvenanceEvent
    from myrmidon.engines.qm import PartitionPreparation, QMSelection

    params, commands, mutation, reuse = request.param
    ws = ws_ctx.workspace
    coords, top, selection = (ws.root / name for name in ("coords.gro", "topology.top", "sele.dat"))
    coords.write_text("recorded coordinate source")
    top.write_text("recorded topology source")
    selection.write_text("\n".join(commands) + "\n")
    event = ProvenanceEvent(tool="qm_region", params={"stage": "generated",
        "components": ["solute"], "selections": params, "padding_nm": 0.4},
        inputs=[ArtifactRef.from_path(coords, "coords", root=ws.root),
                ArtifactRef.from_path(top, "topology", root=ws.root)],
        outputs=[ArtifactRef.from_path(selection, "qm_selection", root=ws.root)])
    ws.ledger.append(event)
    if mutation == "selection":
        selection.write_text("different selection")
    if mutation == "source":
        coords.write_text("different source coordinates")
    target = coords
    if mutation == "target":
        target = ws.root / "next-frame.gro"
        target.write_text("a different requested frame")
    mandate = Mandate(question="q", method={"stages": [{"name": "generated", "kind": "minimize",
        "regime": "qmmm", "steps": 10, "qm_region": {
            "components": ["solute"], "charge": 0, "padding_nm": 0.4}}]})
    resolved = QMSelection(commands=["add id is 1"])
    return PartitionPreparation(mandate, mandate.method.stages[0], target.name, top.name,
                                resolved, {event.event_id: resolved}), reuse


@pytest.mark.parametrize("recorded_partition", [
    (["add id is 1"], ["add id is 1"], "", True),  # historical expanded parameters
    ([], ["add id is 1"], "", True),  # semantic parameters, commands in verified artifact
    ([], ["add id is 1"], "selection", False),
    ([], ["add id is 1"], "source", False),
    (["add id is 2"], ["add id is 2"], "", True),  # preserve the expert's own commands
    (["add id is 2"], ["add id is 2"], "target", True),  # downstream owns target compatibility
], indirect=True)
def test_reuse_reads_verified_commands_for_historical_and_semantic_calls(
        ws_ctx, recorded_partition):
    from myrmidon.engines.mimic.partition_prepare import prepare_partition

    request, reuse = recorded_partition
    assert (prepare_partition(ws_ctx, request) is None) is reuse


@pytest.mark.parametrize("recorded_partition", [
    (["add id is 2"], ["add id is 2"], "selection", False),
    (["add id is 2"], ["add id is 2"], "source", False),
], indirect=True)
def test_unverified_expert_commands_cannot_be_replaced_by_stage_components(
        ws_ctx, recorded_partition):
    from myrmidon.core.tool import Refused
    from myrmidon.engines.mimic.partition_prepare import prepare_partition

    with pytest.raises(Refused) as caught:
        prepare_partition(ws_ctx, recorded_partition[0])
    assert caught.value.findings[0].id == "QM_SELECTION_NOT_AS_RECORDED"
