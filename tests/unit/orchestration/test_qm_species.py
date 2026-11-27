import pytest

from myrmidon.core.mandate import Mandate
from myrmidon.engines.qm import SpeciesPlan, SpeciesRow

SEMICORE = SpeciesPlan("lib", (
    SpeciesRow(element="C", role="core", name="C_MT_BLYP", source="family", sha256="c" * 64),
    SpeciesRow(element="Mg", role="core", name="Mg_MT_BLYP_SEMI.psp", source="species",
               sha256="a" * 64, hard="semicore")))
REGION = {"components": ["site"], "charge": 0}
SCAN = {"name": "cutoff", "kind": "single_point", "regime": "qmmm", "qm_region": REGION,
        "scan": {"parameter": "hamiltonian.qm.cutoff_ry", "values": [70, 90, 110]}}


# (the mandate's stages; the stages with a collected run) -> the coverage said
@pytest.mark.parametrize("stages,collected,code,coverage", [
    ([], set(), "QM_CUTOFF_UNCALIBRATED", "none"),
    ([SCAN], set(), "QM_CUTOFF_PENDING", "pending"),
    ([SCAN], {"cutoff"}, "QM_CUTOFF_MEASURED", "measured"),
])
def test_a_hard_potential_s_cutoff_is_calibrated_only_by_a_scan_that_ran(stages, collected,
                                                                         code, coverage):
    from myrmidon.orchestration.qm_species import cutoff_coverage

    mandate = Mandate.model_validate({
        "question": "q", "system": {"hamiltonian": {"qm": {"method": "blyp_mt"}}},
        "method": {"stages": [{"name": "md", "kind": "dynamics", "regime": "qmmm",
                               "ensemble": "NVE", "steps": 10, "qm_region": REGION},
                              *stages]}})
    found = cutoff_coverage(mandate, SEMICORE, collected)
    assert [(f.id, f.details["coverage"]) for f in found] == [(code, coverage)]
    assert found[0].details["species"] == [{"element": "Mg", "file": "Mg_MT_BLYP_SEMI.psp",
                                            "sha256": "a" * 64, "hard": "semicore"}]
