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
    import json
    from pathlib import Path

    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.mandate import Mandate
    from myrmidon.core.provenance import ProvenanceEvent
    from myrmidon.engines.mimic.cpmd_input import parse_cpmd
    from myrmidon.engines.mimic.pp_runtime import prepared_potentials
    from myrmidon.engines.mimic.pseudopotentials import pp_facts
    from myrmidon.engines.qm import PartitionPreparation, QMSelection

    params, commands, mutation, reuse = request.param
    ws = ws_ctx.workspace
    coords, top, selection = (ws.root / name for name in ("coords.gro", "topology.top", "sele.dat"))
    coords.write_text("recorded coordinate source")
    top.write_text("recorded topology source")
    selection.write_text("\n".join(commands) + "\n")
    inp = ws.root / "cpmd.inp"
    inp.write_text((Path(__file__).parents[3] / "fixtures/mimicpy/prepqm_acetone.inp").read_text())
    side = inp.with_name(inp.name + ".myrmidon.json")
    side.write_text(json.dumps(pp_facts(prepared_potentials(ws_ctx, parse_cpmd(inp.read_text()),
                                                         ws.root).value, 0)))
    event = ProvenanceEvent(tool="qm_region", params={"stage": "generated",
        "components": ["solute"], "selections": params, "padding_nm": 0.4},
        inputs=[ArtifactRef.from_path(coords, "coords", root=ws.root),
                ArtifactRef.from_path(top, "topology", root=ws.root)],
        outputs=[ArtifactRef.from_path(selection, "qm_selection", root=ws.root),
                 ArtifactRef.from_path(inp, "cpmd_input", root=ws.root),
                 ArtifactRef.from_path(side, "provenance", root=ws.root)])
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


@pytest.mark.parametrize("change", [
    {"charge": 1}, {"multiplicity": 3}, {"padding_nm": .5},
    {"boundaries": [{"core": {"of": "solute", "name": "CB"},
                      "cap": {"of": "solute", "name": "CA"}}]},
])
@pytest.mark.parametrize("recorded_partition", [([], ["add id is 1"], "", True)], indirect=True)
def test_reuse_identity_includes_explicit_partition_chemistry(ws_ctx, recorded_partition, change):
    from myrmidon.core.mandate import QMRegion
    from myrmidon.engines.mimic.partition_prepare import _same_chemistry

    request, _ = recorded_partition
    event = list(ws_ctx.workspace.ledger.events())[-1].model_copy(deep=True)
    event.params.update(charge=0, multiplicity=1, boundaries=[])
    region = QMRegion(components=["solute"], charge=0, multiplicity=1, padding_nm=.4)
    assert _same_chemistry(ws_ctx, event, region, "", .4)
    changed = QMRegion.model_validate({**region.model_dump(), **change})
    assert not _same_chemistry(ws_ctx, event, changed, "", changed.padding_nm)


@pytest.mark.parametrize("recorded_partition", [
    ([], ["add id is 1"], "", True),
    (["add id is 2"], ["add id is 2"], "target", True),
], indirect=True)
def test_changed_library_refreshes_without_replacing_manual_atoms_or_sources(
        ws_ctx, recorded_partition, monkeypatch, tmp_path):
    import shutil
    from pathlib import Path

    from myrmidon.engines.mimic.partition_prepare import prepare_partition

    request, _ = recorded_partition
    library = tmp_path / "new-library"
    shutil.copytree(Path(__file__).parents[3] / "fixtures/mimic_topology/pp_headers", library)
    monkeypatch.setenv("CPMD_PP_LIBRARY_PATH", str(library))
    prepared = prepare_partition(ws_ctx, request)
    assert prepared is not None
    event = list(ws_ctx.workspace.ledger.events())[-1]
    expected = event.params["selections"]
    assert prepared.parameters.get("selections", []) == expected
    assert prepared.parameters["coords"] == "coords.gro"
    assert prepared.parameters["topology"] == "topology.top"


def test_boundary_reuse_checks_included_bonds_when_root_inputs_are_unchanged(ws_ctx):
    import json
    import shutil
    from pathlib import Path

    from myrmidon.core.artifacts import ArtifactRef, sha256_file
    from myrmidon.core.mandate import Mandate
    from myrmidon.core.provenance import ProvenanceEvent
    from myrmidon.engines.mimic.partition_prepare import _boundary_source_current
    from myrmidon.engines.mimic.view import system_view
    from myrmidon.engines.qm import PartitionPreparation, QMSelection

    fixtures = Path(__file__).parents[3] / "fixtures/acetone"
    ws = ws_ctx.workspace
    for name in ("acetone_alone.top", "acetone_alone.gro", "acetone.itp"):
        shutil.copyfile(fixtures / name, ws.root / name)
    shutil.copytree(fixtures / "amber03.ff", ws.root / "amber03.ff")
    top, coords, included = (ws.root / name for name in (
        "acetone_alone.top", "acetone_alone.gro", "acetone.itp"))
    view = system_view(ws_ctx, {"topology": top, "structure": coords})
    side = ws.root / "partition.json"
    side.write_text(json.dumps({"boundary_source_sha256": sha256_file(view.record)}))
    event = ProvenanceEvent(tool="qm_region", outputs=[
        ArtifactRef.from_path(side, "provenance", root=ws.root)])
    mandate = Mandate(question="q", method={"stages": [{"name": "qm", "kind": "single_point",
        "regime": "qmmm", "qm_region": {"components": ["solute"], "boundaries": [{
            "core": {"of": "solute", "name": "C1"},
            "cap": {"of": "solute", "name": "C2"}}]}}]})
    request = PartitionPreparation(mandate, mandate.method.stages[0], coords.name, top.name,
                                   QMSelection())
    roots = (sha256_file(top), sha256_file(coords))
    assert _boundary_source_current(ws_ctx, event, request)
    text = included.read_text()
    old = "    1     2     1"
    assert old in text
    included.write_text(text.replace(old, "    1     3     1", 1))
    assert (sha256_file(top), sha256_file(coords)) == roots
    assert not _boundary_source_current(ws_ctx, event, request)

    # Context belongs to the closure identity even when it changes no atom labels.
    included.write_text(text)
    assert _boundary_source_current(ws_ctx, event, request)
    from myrmidon.core.manifest import Context, Manifest, manifest_location, write_atomically

    manifest = Manifest(context=Context(defines=["-DOTHER"]))
    manifest.digest = manifest.payload_digest()
    write_atomically(manifest_location(ws, top), manifest)
    assert not _boundary_source_current(ws_ctx, event, request)
