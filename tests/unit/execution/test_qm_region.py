import pytest

from myrmidon.core.mandate import Mandate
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

    from myrmidon.core.mandate import QMBoundary
    from myrmidon.core.manifest import SelectionDefinition
    from myrmidon.engines.qm import ResolvedBoundary
    from myrmidon.execution.qm_region import QMRegionParams, region_selections

    files = planted_complex(ws_ctx)
    pairs = [QMBoundary(core={"of": "protein", "name": "CB"},
                        cap={"of": "protein", "name": "CA"})]
    names = [SelectionDefinition(of="protein", names=["CB"])]
    resolved = region_selections(ws_ctx, files["topology"], files["structure"], names, pairs)
    assert not resolved.unresolved
    assert resolved.atoms == (2,)
    assert resolved.boundaries == (ResolvedBoundary(2, 1),)
    assert len(resolved.evidence) == 2  # identical core selection shares its proof
    request = QMRegionParams(topology=files["topology"], coords=files["structure"],
        components=names, boundaries=pairs, charge=1, multiplicity=1,
        padding_nm=.4).request(resolved)
    assert request.boundaries == pairs
    assert (request.charge, request.multiplicity) == (1, 1)
    assert request.selections == ["add id is 2"]


@pytest.mark.parametrize("charge,spin,questions", [
    (None, None, 2), (1, None, 1), (None, 1, 1), (1, 1, 0)])
def test_boundary_physical_choices_are_not_inferred_from_topology(ws_ctx, charge, spin, questions):
    from tests.conftest import planted_complex

    files = planted_complex(ws_ctx)
    mandate = Mandate(question="q", system={"files": [
        {"path": files["structure"], "kind": "structure"},
        {"path": files["topology"], "kind": "topology"}]}, method={"stages": [{
        "name": "qm", "kind": "single_point_calculation", "regime": "qmmm", "qm_region": {
            "components": ["ligand"], "charge": charge, "multiplicity": spin,
            "boundaries": [{"core": {"of": "protein", "name": "CB"},
                            "cap": {"of": "protein", "name": "CA"}}]}}]})
    assert len(region_charges(ws_ctx, mandate)) == questions
    assert mandate.method.stages[0].qm_region.charge == charge
    assert not mandate.decisions.proposed
