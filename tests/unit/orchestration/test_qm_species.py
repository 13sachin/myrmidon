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


# (the mandate's stages; each collected scan run's potential bytes) -> the coverage said
@pytest.mark.parametrize("stages,collected,code,coverage", [
    ([], {}, "QM_CUTOFF_UNCALIBRATED", "none"),
    ([SCAN], {}, "QM_CUTOFF_PENDING", "pending"),
    ([SCAN], {"cutoff": {"a" * 64, "c" * 64}}, "QM_CUTOFF_MEASURED", "measured"),
    ([SCAN], {"cutoff": {"b" * 64}}, "QM_CUTOFF_STALE", "stale"),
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


CAPPED = SpeciesPlan("lib", (
    SpeciesRow(element="C", role="core", name="C_MT_BLYP", source="family", valence=4),
    SpeciesRow(element="H", role="core", name="H_MT_BLYP", source="family", valence=1),
    SpeciesRow(element="C", role="boundary", name="C_CAP_BLYP_KOMIN", source="cap", valence=1)))
#: five atoms 1.0, 0.5 and 0.2 nm apart at most along x, y and z
GRO = ("five\n 5\n" + "".join(
    f"    1MOL     C{i}{i:5d}{x:8.3f}{y:8.3f}{z:8.3f}\n" for i, (x, y, z) in enumerate(
        [(0, 0, 0), (1, 0, 0), (0, .5, 0), (0, 0, .2), (.5, .25, .1)], 1)) + "   3   3   3\n")


# (the stage's padding; whether its region resolved) -> the electrons (Σ core and cap
# valences less the charge) and the cell (extent plus twice the padding, in bohr)
@pytest.mark.parametrize("padding,resolved,electrons,padded_nm", [
    (0.3, True, 9, 0.3),
    (None, True, 9, 0.4),
    (0.3, False, None, None),
])
def test_a_stage_is_priced_on_its_regions_electrons_and_padded_cell(ws_ctx, padding, resolved,
                                                                   electrons, padded_nm):
    import math

    from myrmidon.execution.qm_pace import NM_BOHR
    from myrmidon.knowledge.methods import MethodStore, methods_for
    from myrmidon.orchestration.qm_species import Region, RegionSpecies, stage_science

    (ws_ctx.workspace.root / "five.gro").write_text(GRO)
    region = {**REGION, "charge": -1, **({"padding_nm": padding} if padding else {})}
    mandate = Mandate.model_validate({
        "question": "q", "system": {"files": [{"path": "five.gro", "kind": "structure"}],
                                    "hamiltonian": {"qm": {"method": "blyp_mt"}}},
        "method": {"stages": [{"name": "md", "kind": "dynamics", "regime": "qmmm",
                               "ensemble": "NVE", "steps": 10, "qm_region": region}]}})
    found = Region({"C": 1, "H": 3}, {"C": 1}, (1, 2, 3, 4, 5)) if resolved else None
    science = stage_science(ws_ctx, mandate, methods_for(mandate, MethodStore.builtin()), None,
                            RegionSpecies(CAPPED, {"md": found}))["md"]
    assert science.n_electrons == electrons
    expected = (math.prod((e + 2 * padded_nm) * 10 / 0.529177210903 for e in (1.0, .5, .2))
                if padded_nm else None)
    assert science.volume_bohr3 == (pytest.approx(expected, rel=1e-4) if expected else None)
    assert (science.functional, science.cutoff_ry) == ("GGA_XC_BLYP", 70.0)
    assert pytest.approx(10 / 0.529177210903, rel=1e-6) == NM_BOHR
