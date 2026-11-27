"""A CPMD step's price: measured on the same functional, electrons, cell and cutoff, else
the reference step scaled by the plane-wave model; each scan point at its own region."""

import json
from dataclasses import replace

import pytest
from tests.conftest import FIXTURES, QMMM, _qmmm_stage

from myrmidon.config import ComputeDefaults
from myrmidon.core.mandate import Mandate, Stage
from myrmidon.engines.mimic.diagnostics import seconds_per_step
from myrmidon.engines.mimic.qm_cost import NM_BOHR, MimicPricer, Region, scan_points
from myrmidon.execution.pace import PACE_FILE, Pace, price_stage, read_paces
from myrmidon.knowledge.methods import MethodStore, TemplateStore, methods_for

#: the real step lines of a CPMD log: 15.27 s and 14.46 s
SECONDS = seconds_per_step((FIXTURES / "cpmd" / "nose_steps.out").read_text()).value
#: the acetone region of the machine's reference step: BLYP, 24 electrons, 6370.5 bohr³, 70 Ry
ACETONE = Region("GGA_XC_BLYP", 24, 6370.5, 70.0)
COMPUTE = ComputeDefaults(cores_per_node=48, node_exclusive=True)


def _measured(**over):
    return Pace(**{"engine": "cpmd", "atoms": 10, "cores": 48, "s_per_step": SECONDS,
                   "cutoff_ry": 70.0, "functional": "GGA_XC_BLYP", "n_electrons": 24,
                   "qm_box_volume_bohr3": 6370.5, **over})


def _cached(tmp_path, row):
    (tmp_path / PACE_FILE).write_text(json.dumps([row]))
    return read_paces(tmp_path)


# (the paces measured here, whether the price is measured, the minutes booked on 48 cores):
# unmeasured, the reference step, 3.2 s on 5 cores, scaled to 48; measured, 1000 × 15.27 s
# × 1.5; a record of other electrons, or one cached before it stated electrons and a cell,
# prices nothing; a pace on 12 cores scales to 48, half the seconds
@pytest.mark.parametrize("paces,measured,minutes", [
    ([], False, 30),
    ([_measured()], True, 385),
    ([_measured(n_electrons=40)], False, 30),
    ("cached", False, 30),
    ([_measured(cores=12)], True, 195),
])
def test_a_coupled_stage_is_priced_from_the_seconds_a_step_took_here(tmp_path, paces, measured,
                                                                     minutes):
    kept = _cached(tmp_path, {"engine": "cpmd", "atoms": 10, "cores": 48, "s_per_step": SECONDS,
                              "cutoff_ry": 70.0})
    mandate = Mandate.model_validate({"question": "q", "system": QMMM,
                                      "method": {"stages": [_qmmm_stage(steps=1000)]}})
    stage = mandate.method.stages[0]
    priced = price_stage(mandate, stage, templates=TemplateStore.builtin(),
                         methods=methods_for(mandate, MethodStore.builtin()), atoms=None,
                         paces=[], compute=COMPUTE, qm=MimicPricer(
                             {stage.name: ACETONE}, kept if paces == "cached" else paces))
    assert (priced.measured, priced.walltime_min) == (measured, minutes)


EXTENT = (8.0, 6.0, 5.0)


def _padded(nm: float) -> float:
    return (EXTENT[0] + 2 * nm * NM_BOHR) * (EXTENT[1] + 2 * nm * NM_BOHR) * (
        EXTENT[2] + 2 * nm * NM_BOHR)


LIGHT = Region("GGA_XC_BLYP", 24, _padded(0.3), 70.0, EXTENT)


# regions in the order their steps cost: as many atoms with more valence electrons, more
# padding around the same atoms, a higher cutoff
@pytest.mark.parametrize("dearer", [
    replace(LIGHT, n_electrons=60), replace(LIGHT, volume_bohr3=_padded(0.6)),
    replace(LIGHT, cutoff_ry=110.0),
])
def test_a_step_costs_more_with_more_electrons_a_larger_cell_or_a_higher_cutoff(dearer):
    from myrmidon.engines.mimic.qm_cost import plausible_s_per_step

    assert plausible_s_per_step(COMPUTE, LIGHT, 48)[0] < plausible_s_per_step(
        COMPUTE, dearer, 48)[0]


@pytest.mark.parametrize("parameter,values,points", [
    ("hamiltonian.qm.cutoff_ry", [70, 110], [LIGHT, replace(LIGHT, cutoff_ry=110.0)]),
    ("points.qm_region.padding_nm", [0.3, 0.6], [LIGHT, replace(LIGHT, volume_bohr3=_padded(0.6))]),
])
def test_each_scan_point_is_priced_at_its_own_region(parameter, values, points):
    stage = Stage.model_validate({"name": "points", "kind": "single_point", "regime": "qmmm",
                                  "qm_region": {"components": ["solute"], "charge": 0},
                                  "scan": {"parameter": parameter, "values": values}})
    found = scan_points(stage, LIGHT)
    assert [p.cutoff_ry for p in found] == [p.cutoff_ry for p in points]
    assert [p.volume_bohr3 for p in found] == pytest.approx([p.volume_bohr3 for p in points])
    each = [MimicPricer({"points": point}, []).price(
        stage.model_copy(update={"scan": None}), 10, 48, COMPUTE, 1.0).minutes for point in points]
    assert MimicPricer({"points": LIGHT}, []).price(stage, 10, 48, COMPUTE, 1.0).minutes \
        == pytest.approx(sum(each))
