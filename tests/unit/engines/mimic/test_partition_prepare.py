import pytest

SEMANTIC = ["add id >= 1 and id <= 10"]
EXPERT = ["add resname is ACT"]


@pytest.fixture
def recorded_partition(ws_ctx, request):
    import json
    import shutil
    from pathlib import Path

    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.provenance import ProvenanceEvent
    from myrmidon.core.simulation import SimulationSpec
    from myrmidon.engines.mimic.cpmd_input import parse_cpmd, qm_geometry
    from myrmidon.engines.mimic.partition_record import pp_facts
    from myrmidon.engines.mimic.periodic import BOND_TOLERANCE_NM, qm_extent_nm, read_gro
    from myrmidon.engines.mimic.pp_runtime import prepared_potentials
    from myrmidon.engines.qm import PartitionPreparation, QMSelection

    params, commands, mutation, reuse = request.param
    ws = ws_ctx.workspace
    coords, top, selection = (ws.root / name for name in ("coords.gro", "topology.top", "sele.dat"))
    fixtures = Path(__file__).parents[3] / "fixtures"
    shutil.copyfile(fixtures / "acetone/acetone_equilibrated.gro", coords)
    shutil.copyfile(fixtures / "acetone/acetone_equilibrated.top", top)
    selection.write_text("\n".join(commands) + "\n")
    inp = ws.root / "cpmd.inp"
    deck = (fixtures / "mimicpy/prepqm_acetone.inp").read_text()
    if mutation == "split":
        # Wrap the same atom in the coordinate source and in the recorded deck.
        from myrmidon.engines.mimic.periodic import BOHR_PER_NM

        box = read_gro(coords).box[2, 2]
        rows = coords.read_text().splitlines()
        rows[2] = rows[2][:36] + f"{float(rows[2][36:44]) - box:8.3f}" + rows[2][44:]
        coords.write_text("\n".join(rows) + "\n")
        z = "22.695610758643"
        deck = deck.replace(z, str(float(z) - box * BOHR_PER_NM))
    inp.write_text(deck)
    sections = parse_cpmd(deck)
    geometry = qm_geometry(sections).value
    frame = read_gro(coords)
    extent = qm_extent_nm(frame.positions, range(1, 11))
    periodic = {"source": coords.name, "unwrapped": False,
                "bond_tolerance_nm": BOND_TOLERANCE_NM, "box_nm": frame.box.diagonal().tolist(),
                "qm_extent_given_nm": extent, "qm_extent_nm": extent,
                "qm_extent_bohr": geometry["extent_bohr"], "qm_cell_bohr": geometry["cell_bohr"]}
    if mutation == "stale":
        periodic["qm_extent_bohr"] = [0, 0, 0]
    if mutation == "unchecked":
        periodic["unread"] = "the topology's covalent graph is unread"
    record = pp_facts(prepared_potentials(ws_ctx, sections, ws.root).value, 0)
    if mutation == "oversized-box":
        periodic["box_nm"] = [10 ** 400] * 3
    if mutation != "legacy":
        record["periodic"] = periodic if mutation != "periodic-array" else []
    side = inp.with_name(inp.name + ".myrmidon.json")
    side.write_text(json.dumps(record if mutation != "record-array" else []))
    event = ProvenanceEvent(tool="qm_region", params={"stage": "generated",
        "components": ["solute"], "selections": params, "padding_nm": 0.4},
        inputs=[ArtifactRef.from_path(coords, "coords", root=ws.root),
                ArtifactRef.from_path(top, "topology", root=ws.root)],
        outputs=[ArtifactRef.from_path(selection, "qm_selection", root=ws.root),
                 ArtifactRef.from_path(inp, "cpmd_input", root=ws.root),
                 ArtifactRef.from_path(side, "provenance", root=ws.root)])
    if commands == EXPERT and mutation == "missing":
        event.params["atomtypes_map"] = {"c3": "C", "hc": "H"}
    ws.ledger.append(event)
    if mutation == "missing":
        side.unlink()
    if mutation == "changed":
        side.write_text(json.dumps(record | {"updated": True}))
    if mutation == "selection":
        selection.write_text("different selection")
    if mutation == "source":
        coords.write_text("different source coordinates")
    target = coords
    if mutation == "target" or (commands == EXPERT and mutation not in {"selection", "source"}):
        target = ws.root / "next-frame.gro"
        target.write_text(coords.read_text().replace("Acetone molecule in water", "Next frame"))
    mandate = SimulationSpec.model_validate({"stages": [{"name": "generated",
                                                        "kind": "energy_minimization",
        "regime": "qmmm", "steps": 10, "qm_region": {
            "components": ["solute"], "charge": 0, "padding_nm": 0.4}}]})
    resolved = QMSelection(commands=SEMANTIC)
    return PartitionPreparation(mandate, mandate.stages[0], target.name, top.name,
                                resolved, {event.event_id: resolved}), reuse


@pytest.mark.parametrize("recorded_partition", [
    (SEMANTIC, SEMANTIC, "", True),  # historical expanded parameters
    ([], SEMANTIC, "", True),  # semantic parameters, commands in verified artifact
    ([], SEMANTIC, "selection", False),
    ([], SEMANTIC, "source", False),
    (EXPERT, EXPERT, "", True),  # preserve the expert's own commands
    (EXPERT, EXPERT, "target", True),  # downstream owns target compatibility
    *((params, commands, mutation, False)
      for params, commands in [(SEMANTIC, SEMANTIC), ([], SEMANTIC), (EXPERT, EXPERT)]
      for mutation in ("missing", "legacy", "split", "unchecked", "stale", "changed")),
    *(([], SEMANTIC, mutation, False)
      for mutation in ("oversized-box", "periodic-array", "record-array")),
], indirect=True)
def test_reuse_reads_verified_commands_for_historical_and_semantic_calls(
        ws_ctx, recorded_partition):
    from myrmidon.core.artifacts import sha256_file
    from myrmidon.engines.mimic.partition_prepare import prepare_partition

    request, reuse = recorded_partition
    prepared = prepare_partition(ws_ctx, request)
    assert (prepared is None) is reuse
    if prepared is not None:
        ws = ws_ctx.workspace
        event = list(ws.ledger.events())[-1]
        expert = event.params["selections"] == EXPERT
        assert prepared.request.selections == (EXPERT if expert else [])
        assert prepared.request.components == ([] if expert else ["solute"])
        assert (prepared.request.coords, prepared.request.topology) == (
            event.inputs[0].path if expert else request.structure, request.topology)
        if expert:
            assert prepared.request.atomtypes_map == event.params.get("atomtypes_map", {})
            assert [sha256_file(ws.resolve(path)) for path in
                    (prepared.request.coords, prepared.request.topology)] == [
                ref.sha256 for ref in event.inputs]


@pytest.mark.parametrize("recorded_partition", [
    (EXPERT, EXPERT, "selection", False),
    (EXPERT, EXPERT, "source", False),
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
@pytest.mark.parametrize("recorded_partition", [([], SEMANTIC, "", True)], indirect=True)
def test_reuse_identity_includes_explicit_partition_chemistry(ws_ctx, recorded_partition, change):
    from myrmidon.core.simulation import QMRegion
    from myrmidon.engines.mimic.partition_prepare import _same_chemistry

    request, _ = recorded_partition
    event = list(ws_ctx.workspace.ledger.events())[-1].model_copy(deep=True)
    event.params.update(charge=0, multiplicity=1, boundaries=[])
    region = QMRegion(components=["solute"], charge=0, multiplicity=1, padding_nm=.4)
    assert _same_chemistry(ws_ctx, event, region, "", .4)
    changed = QMRegion.model_validate({**region.model_dump(), **change})
    assert not _same_chemistry(ws_ctx, event, changed, "", changed.padding_nm)


@pytest.mark.parametrize("recorded_partition", [
    ([], SEMANTIC, "", True),
    (EXPERT, EXPERT, "target", True),
], indirect=True)
def test_changed_library_refreshes_without_replacing_manual_atoms_or_sources(
        ws_ctx, recorded_partition, monkeypatch, tmp_path):
    import shutil
    from pathlib import Path

    from myrmidon.engines.mimic.partition_prepare import prepare_partition

    request, _ = recorded_partition
    library = tmp_path / "new-library"
    shutil.copytree(Path(__file__).parents[3] / "fixtures/mimic_topology/pp_potentials", library)
    monkeypatch.setenv("CPMD_PP_LIBRARY_PATH", str(library))
    prepared = prepare_partition(ws_ctx, request)
    assert prepared is not None
    event = list(ws_ctx.workspace.ledger.events())[-1]
    expected = event.params["selections"]
    assert prepared.request.selections == expected
    assert prepared.request.coords == "coords.gro"
    assert prepared.request.topology == "topology.top"


def test_boundary_reuse_checks_included_bonds_when_root_inputs_are_unchanged(ws_ctx):
    import json
    import shutil
    from pathlib import Path

    from myrmidon.core.artifacts import ArtifactRef, sha256_file
    from myrmidon.core.provenance import ProvenanceEvent
    from myrmidon.core.simulation import SimulationSpec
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
    mandate = SimulationSpec.model_validate({"stages": [{"name": "qm",
                                                        "kind": "single_point_calculation",
        "regime": "qmmm", "qm_region": {"components": ["solute"], "boundaries": [{
            "core": {"of": "solute", "name": "C1"},
            "cap": {"of": "solute", "name": "C2"}}]}}]})
    request = PartitionPreparation(mandate, mandate.stages[0], coords.name, top.name,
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
