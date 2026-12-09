"""Pace readers retain unavailable or malformed source data, and a CPMD step is priced
measured on the same region, else by the plane-wave model."""

import json
from dataclasses import replace
from types import SimpleNamespace

import pytest
from tests.conftest import FIXTURES, QMMM, _qmmm_stage

from myrmidon.config import ComputeDefaults
from myrmidon.core.observation import JobState
from myrmidon.core.simulation import Stage, spec_of_mandate
from myrmidon.engines.mimic.diagnostics import seconds_per_step as log_seconds_per_step
from myrmidon.engines.mimic.pace import (
    NM_BOHR,
    MimicPricer,
    Region,
    cpmd_pace,
    job_pace,
    scan_points,
    seconds_per_step,
)
from myrmidon.execution.backend import Resources
from myrmidon.execution.pace import PACE_FILE, Pace, price_stage, read_paces
from myrmidon.knowledge.methods import MethodStore, TemplateStore, methods_for


def test_missing_output_has_unread_evidence(tmp_path):
    log = tmp_path / "missing.out"
    pace, findings = cpmd_pace(log, tmp_path / "run.inp", Resources(), "here")
    assert pace is None
    assert findings[0].id == "READER_DATA_UNREAD"
    assert findings[0].details["file"] == str(log)


def test_missing_input_preserves_timing_and_file_evidence(tmp_path):
    log, inp = tmp_path / "run.out", tmp_path / "missing.inp"
    log.write_text("1 300.0 -10.0 -9.0 0.0 bad\n")
    pace, findings = cpmd_pace(log, inp, Resources(), "here")
    assert pace is None
    assert {f.details["file"] for f in findings} == {str(log), str(inp)}


def test_malformed_cutoff_has_unread_evidence_on_retained_pace(tmp_path):
    log, inp = tmp_path / "run.out", tmp_path / "run.inp"
    log.write_text("1 300.0 -10.0 -9.0 0.0 2.0\n")
    inp.write_text("&SYSTEM\n CELL ABSOLUTE\n 20 20 20\n CUTOFF\n 8.0.0\n&END\n"
                   "&ATOMS\n*H_MT_BLYP.psp\n LMAX=S\n 2\n 0.0 0.0 0.0\n 1.0 0.0 0.0\n&END\n")
    pace, findings = cpmd_pace(log, inp, Resources(), "here")
    assert pace.cutoff_ry is None
    assert pace.findings == findings
    assert findings[0].details["first_row"] == "8.0.0"
    assert findings[0].details["file"] == str(inp)


@pytest.fixture
def timed_input(tmp_path):
    log, inp = tmp_path / "cpmd.out", tmp_path / "run.inp"
    inp.write_text("&SYSTEM\n CELL ABSOLUTE\n 20 20 20\n CUTOFF\n 80\n&END\n"
                   "&ATOMS\n*H_MT_BLYP.psp\n LMAX=S\n 2\n 0.0 0.0 0.0\n 1.0 0.0 0.0\n&END\n")
    return log, inp


def test_cpmd_pace_uses_the_readable_time_per_step(timed_input):
    log, inp = timed_input
    log.write_text("1 300.0 -10.0 -9.0 0.0 bad\n2 300.0 -10.0 -9.0 0.0 2.0")
    pace, _ = cpmd_pace(log, inp, Resources(ntasks=1), "here")
    assert pace.s_per_step == 2.0


def test_cpmd_pace_is_unavailable_when_every_timing_is_unread(timed_input):
    log, inp = timed_input
    log.write_text("1 300.0 -10.0 -9.0 0.0 bad\n")
    pace, _ = cpmd_pace(log, inp, Resources(ntasks=1), "here")
    assert pace is None


@pytest.mark.parametrize("state,measured", [
    (JobState.COMPLETED, True), (JobState.TIMEOUT, True), (JobState.CANCELLED, True),
    (JobState.FAILED, False)])
def test_a_run_stopped_at_its_walltime_or_cancelled_still_measures_its_steps(
        timed_input, state, measured):
    log, inp = timed_input
    log.write_text("1 300.0 -10.0 -9.0 0.0 2.0\n")
    record = SimpleNamespace(state=state, spec=SimpleNamespace(
        cwd=str(inp.parent), argv=["cpmd.x", inp.name], resources=Resources(ntasks=1)))
    pace, _ = job_pace(record, "here")
    assert (pace is not None and pace.s_per_step == 2.0) is measured


# (the species the launch checked, kept beside the run input; the charge it states) -> the
# electrons the measured step is keyed on; no checked species, none
@pytest.mark.parametrize("species,charge,electrons", [
    ([{"name": "H_MT_BLYP.psp", "count": 2, "metadata": {"valence": 1}}], "", 2),
    ([{"name": "H_MT_BLYP.psp", "count": 2, "metadata": {"valence": 1}}], " CHARGE\n 1\n", 1),
    (None, "", None),
])
def test_a_measured_step_is_keyed_on_its_runs_electrons_cell_and_cutoff(timed_input, species,
                                                                        charge, electrons):
    import json

    log, inp = timed_input
    inp.write_text(inp.read_text().replace("&END\n&ATOMS", f"{charge}&END\n&DFT\n FUNCTIONAL "
                                           "GGA_XC_BLYP\n&END\n&ATOMS", 1))
    if species is not None:
        (inp.parent / (inp.name + ".myrmidon.json")).write_text(
            json.dumps({"written_by": "inputset_apply", "inputset": "cpmd.molecular_dynamics",
                        "pseudopotentials": species}))
    log.write_text("1 300.0 -10.0 -9.0 0.0 2.0\n")
    pace, _ = cpmd_pace(log, inp, Resources(ntasks=1), "here")
    assert (pace.functional, pace.n_electrons, pace.qm_box_volume_bohr3, pace.cutoff_ry) == (
        "GGA_XC_BLYP", electrons, 8000.0, 80.0)


# A CPMD step's price: measured on the same functional, electrons, cell and cutoff, else
# the reference step scaled by the plane-wave model; each scan point at its own region.

#: the real step lines of a CPMD log: 15.27 s and 14.46 s
SECONDS = log_seconds_per_step((FIXTURES / "cpmd" / "nose_steps.out").read_text()).value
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
# × 1.5; a record of other electrons prices it scaled by the step work, the nearest measured;
# one cached before it stated electrons and a cell prices nothing; a pace on 12 cores scales
# to 48, half the seconds
@pytest.mark.parametrize("paces,measured,minutes", [
    ([], False, 30),
    ([_measured()], True, 385),
    ([_measured(n_electrons=40)], True, 160),
    ("cached", False, 30),
    ([_measured(cores=12)], True, 195),
])
def test_a_coupled_stage_is_priced_from_the_seconds_a_step_took_here(tmp_path, paces, measured,
                                                                     minutes):
    kept = _cached(tmp_path, {"engine": "cpmd", "atoms": 10, "cores": 48, "s_per_step": SECONDS,
                              "cutoff_ry": 70.0})
    mandate = spec_of_mandate({"question": "q", "system": QMMM,
                                      "method": {"stages": [_qmmm_stage(steps=1000)]}})
    stage = mandate.stages[0]
    priced = price_stage(mandate, stage, templates=TemplateStore.builtin(),
                         methods=methods_for(mandate, MethodStore.builtin()), atoms=None,
                         paces=[], compute=COMPUTE, qm=MimicPricer(
                             {stage.name: ACETONE}, kept if paces == "cached" else paces))
    assert (priced.measured, priced.walltime_min) == (measured, minutes)


# (how the region another study measured on this machine differs from the new one; whether
# its pace prices it). A region of the same functional and cutoff prices a new one, scaled
# by the step work, whether its cell is within VOLUME_TOLERANCE or not and whatever its
# electrons, and the estimate names the run it was measured on; one of another functional
# leaves the new region at the reference, which no study here measured
@pytest.mark.parametrize("measured_on,measured", [
    ({"qm_box_volume_bohr3": 6370.5 * 1.09}, True), ({"qm_box_volume_bohr3": 6370.5 * 2}, True),
    ({"n_electrons": 40}, True), ({"functional": "GGA_XC_PBE"}, False)])
def test_a_new_region_is_priced_from_the_nearest_region_measured_here(
        tmp_path, measured_on, measured):
    where = "earlier-study stage:production"
    paces = _cached(tmp_path, _measured(**measured_on, where=where).model_dump(
        exclude_none=True))
    seconds, why, matched = seconds_per_step(ACETONE, 48, paces, COMPUTE)
    assert (matched, where in why) == (measured, measured)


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
    assert seconds_per_step(LIGHT, 48, [], COMPUTE)[0] < seconds_per_step(
        dearer, 48, [], COMPUTE)[0]


@pytest.mark.parametrize("parameter,values,points", [
    ("hamiltonian.qm.cutoff_ry", [70, 110], [LIGHT, replace(LIGHT, cutoff_ry=110.0)]),
    ("points.qm_region.padding_nm", [0.3, 0.6], [LIGHT, replace(LIGHT, volume_bohr3=_padded(0.6))]),
])
def test_each_scan_point_is_priced_at_its_own_region(parameter, values, points):
    stage = Stage.model_validate({"name": "points", "kind": "single_point_calculation",
                                  "regime": "qmmm",
                                  "qm_region": {"components": ["solute"], "charge": 0},
                                  "scan": {"parameter": parameter, "values": values}})
    found = scan_points(stage, LIGHT)
    assert [p.cutoff_ry for p in found] == [p.cutoff_ry for p in points]
    assert [p.volume_bohr3 for p in found] == pytest.approx([p.volume_bohr3 for p in points])
    each = [MimicPricer({"points": point}, []).price(
        stage.model_copy(update={"scan": None}), 10, 48, COMPUTE, 1.0).minutes for point in points]
    assert MimicPricer({"points": LIGHT}, []).price(stage, 10, 48, COMPUTE, 1.0).minutes \
        == pytest.approx(sum(each))
