import pytest

from myrmidon.core.simulation import SimulationSpec
from myrmidon.execution.qm_region import region_charges


def test_inline_qm_selection_is_sent_as_atom_ordinals(ws_ctx):
    from tests.conftest import planted_complex

    from myrmidon.core.manifest import SelectionDefinition
    from myrmidon.execution.qm_region import region_selections

    files = planted_complex(ws_ctx)
    resolution = region_selections(ws_ctx, files["topology"],
        files["structure"], [SelectionDefinition(of="ligand", atoms="heavy")])
    assert resolution.unresolved == []
    assert resolution.commands and all("id" in cmd and "resid" not in cmd
                                       for cmd in resolution.commands)


def test_explicit_boundary_resolves_original_atoms_without_adding_cap_to_core(ws_ctx):
    from tests.conftest import planted_complex

    from myrmidon.core.manifest import SelectionDefinition
    from myrmidon.core.simulation import QMBoundary
    from myrmidon.engines.qm import PartitionRequest, ResolvedBoundary
    from myrmidon.execution.qm_region import region_selections, resolved

    files = planted_complex(ws_ctx)
    pairs = [QMBoundary(core={"of": "protein", "name": "CB"},
                        cap={"of": "protein", "name": "CA"})]
    names = [SelectionDefinition(of="protein", names=["CB"])]
    selection = region_selections(ws_ctx, files["topology"], files["structure"], names, pairs)
    assert not selection.unresolved
    assert selection.atoms == (2,)
    assert selection.boundaries == (ResolvedBoundary(2, 1),)
    assert len(selection.evidence) == 2  # identical core selection shares its proof
    request = resolved(PartitionRequest(topology=files["topology"], coords=files["structure"],
                                        padding_nm=.4, components=names, boundaries=pairs,
                                        charge=1, multiplicity=1), selection)
    assert request.boundaries == pairs
    assert (request.charge, request.multiplicity) == (1, 1)
    assert request.selections == ["add id is 2"]


@pytest.mark.parametrize("charge,spin,questions", [
    (None, None, 2), (1, None, 1), (None, 1, 1), (1, 1, 0)])
def test_boundary_physical_choices_are_not_inferred_from_topology(ws_ctx, charge, spin, questions):
    from tests.conftest import planted_complex

    files = planted_complex(ws_ctx)
    spec = SimulationSpec.model_validate({"system": {"files": [
        {"path": files["structure"], "kind": "structure"},
        {"path": files["topology"], "kind": "topology"}]}, "stages": [{
        "name": "qm", "kind": "single_point_calculation", "regime": "qmmm", "qm_region": {
            "components": ["ligand"], "charge": charge, "multiplicity": spin,
            "boundaries": [{"core": {"of": "protein", "name": "CB"},
                            "cap": {"of": "protein", "name": "CA"}}]}}]})
    asked, derived = region_charges(ws_ctx, spec, [], {})
    assert (len(asked), spec.stages[0].qm_region.charge, derived) == (questions, charge, {})


@pytest.mark.parametrize("held", [True, False])
def test_a_topology_the_protocol_holds_beside_its_first_is_read_in_its_own_manifest(
        ws_ctx, held):
    """Another arm's system lays its atoms out differently; its region resolves in its own
    manifest where the protocol holds its topology, and is refused where it does not."""
    from tests.conftest import four_atoms_manifest, planted_complex, planted_system

    from myrmidon.core.manifest import SelectionDefinition
    from myrmidon.core.simulation import write_protocol
    from myrmidon.execution.qm_region import region_selections

    first = planted_complex(ws_ctx)
    other = planted_system(ws_ctx, four_atoms_manifest(), stage="other")
    files = [{"path": path, "kind": kind} for kind, path in first.items()]
    write_protocol(ws_ctx.workspace, SimulationSpec.model_validate({"system": {"files": [
        *files, *([{"path": other["topology"], "kind": "topology"}] if held else [])]},
        "stages": []}))
    found = region_selections(ws_ctx, other["topology"], other["structure"],
                              [SelectionDefinition(of="ligand", atoms="heavy")])
    assert [("does not lay its atoms out" in why) for why in found.unresolved] == (
        [] if held else [True])
