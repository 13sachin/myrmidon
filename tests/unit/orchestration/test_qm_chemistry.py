import pytest

from myrmidon.core.mandate import Mandate
from myrmidon.orchestration.qm_chemistry import region_charges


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
