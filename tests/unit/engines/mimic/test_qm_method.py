import math

import pytest

from myrmidon.core.mandate import Mandate
from myrmidon.engines.mimic.pseudopotentials import Plan, Row

REGION = {"components": ["site"], "charge": 0}
MD = {"name": "md", "kind": "dynamics", "regime": "qmmm", "ensemble": "NVE", "steps": 10,
      "qm_region": REGION}
SCAN = {"name": "cutoff", "kind": "single_point", "regime": "qmmm", "qm_region": REGION,
        "scan": {"parameter": "hamiltonian.qm.cutoff_ry", "values": [70, 90, 110]}}
SEMICORE = Plan("lib", [Row("C", "core", "C_MT_BLYP", sha256="c" * 64),
                        Row("Mg", "core", "Mg_MT_BLYP_SEMI.psp", sha256="a" * 64,
                            hard="semicore")])


def _mandate(stages, files=(), region=None):
    return Mandate.model_validate({
        "question": "q", "system": {"files": list(files),
                                    "hamiltonian": {"qm": {"method": "blyp_mt"}}},
        "method": {"stages": [{**s, "qm_region": region or s["qm_region"]} for s in stages]}})


# (the mandate's stages; each collected scan run's potential bytes) -> the coverage said
@pytest.mark.parametrize("stages,ran,code,coverage", [
    ([MD], {}, "QM_CUTOFF_UNCALIBRATED", "none"),
    ([MD, SCAN], {}, "QM_CUTOFF_PENDING", "pending"),
    ([MD, SCAN], {"cutoff": {"a" * 64, "c" * 64}}, "QM_CUTOFF_MEASURED", "measured"),
    ([MD, SCAN], {"cutoff": {"b" * 64}}, "QM_CUTOFF_STALE", "stale"),
])
def test_a_hard_potentials_cutoff_is_calibrated_only_by_a_scan_run_on_its_bytes(
        stages, ran, code, coverage):
    from myrmidon.engines.mimic.qm_method import cutoff_coverage

    found = cutoff_coverage(_mandate(stages), SEMICORE, ran)
    assert [(f.id, f.details["coverage"]) for f in found] == [(code, coverage)]
    assert [s["file"] for s in found[0].details["species"]] == ["Mg_MT_BLYP_SEMI.psp"]


CAPPED = Plan("lib", [Row("C", "core", "C_MT_BLYP", valence=4),
                      Row("H", "core", "H_MT_BLYP", valence=1),
                      Row("C", "boundary", "C_CAP_BLYP_KOMIN", valence=1)])
#: five atoms 1.0, 0.5 and 0.2 nm apart at most along x, y and z
GRO = ("five\n 5\n" + "".join(
    f"    1MOL     C{i}{i:5d}{x:8.3f}{y:8.3f}{z:8.3f}\n" for i, (x, y, z) in enumerate(
        [(0, 0, 0), (1, 0, 0), (0, .5, 0), (0, 0, .2), (.5, .25, .1)], 1)) + "   3   3   3\n")


# (the stage's padding; whether its region resolved) -> its electrons (core and cap valences
# less the charge -1) and its cell (the atoms' extent plus twice the padding, in bohr)
@pytest.mark.parametrize("padding,resolved,electrons,padded_nm", [
    (0.3, True, 9, 0.3), (None, True, 9, 0.4), (0.3, False, None, None),
])
def test_a_stage_is_priced_on_its_regions_electrons_and_padded_cell(ws_ctx, padding, resolved,
                                                                   electrons, padded_nm):
    from myrmidon.engines.mimic.qm_method import _Atoms, _qm, stage_regions

    (ws_ctx.workspace.root / "five.gro").write_text(GRO)
    region = {**REGION, "charge": -1, **({"padding_nm": padding} if padding else {})}
    mandate = _mandate([MD], [{"path": "five.gro", "kind": "structure"}], region)
    atoms = _Atoms({"C": 1, "H": 3}, {"C": 1}, (1, 2, 3, 4, 5)) if resolved else None
    found = stage_regions(ws_ctx, mandate, _qm(mandate), CAPPED, {"md": atoms})["md"]
    volume = (math.prod((e + 2 * padded_nm) * 10 / 0.529177210903 for e in (1.0, .5, .2))
              if padded_nm else None)
    assert (found.functional, found.cutoff_ry, found.n_electrons) == (
        "GGA_XC_BLYP", 70.0, electrons)
    assert found.volume_bohr3 == (pytest.approx(volume, rel=1e-4) if volume else None)
