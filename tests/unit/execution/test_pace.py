"""Measured rates, their dispatch to the adapters and their cache, and the prices of a
stage and of a protocol's stages."""

from dataclasses import replace

import pytest
from tests.conftest import FIXTURES, NVT_100PS, QMMM, _qmmm_stage

from myrmidon.config import ComputeDefaults
from myrmidon.core.mandate import Mandate
from myrmidon.engines.mimic.diagnostics import seconds_per_step
from myrmidon.engines.qm import QMScience
from myrmidon.execution.pace import Pace, booked_minutes, price_stage, qm_walltime
from myrmidon.knowledge.methods import MethodStore, TemplateStore, methods_for


def test_a_jobs_pace_is_read_by_the_adapter_of_its_kind(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from myrmidon.engines import registry
    from myrmidon.execution import jobs
    from myrmidon.execution.backend import JobState
    from myrmidon.execution.pace import Pace, study_paces

    expected = Pace(engine="new_engine", atoms=12, s_per_step=2.5)
    record = SimpleNamespace(meta={"kind": "new_job"}, state=JobState.COMPLETED,
                             label="run", job_id="job")
    seen = []

    def read(rec, where):
        seen.append((rec, where))
        return expected, []

    owner = registry.EngineAdapter(name="new_engine", pace_readers={"new_job": read})
    monkeypatch.setattr(registry, "adapters", lambda: (owner,))
    monkeypatch.setattr(jobs, "existing_jobstore",
                        lambda ws: SimpleNamespace(list=lambda: [record]))
    assert study_paces(SimpleNamespace(root=tmp_path)) == ([expected], [])
    assert seen == [(record, f"{tmp_path.name} run")]



def test_cached_pace_preserves_unread_evidence(tmp_path):
    from myrmidon.core.validation import Finding
    from myrmidon.execution.pace import Pace, read_paces, record_pace

    finding = Finding(id="READER_DATA_UNREAD", message="bad timing", details={"first_row": "bad"})
    pace = Pace(engine="cpmd", atoms=2, cores=1, s_per_step=2, cutoff_ry=80, findings=[finding])
    record_pace(tmp_path, pace)
    assert read_paces(tmp_path)[0].findings[0].details == finding.details


def test_a_protocols_stages_are_each_priced_or_say_why_not(ctx):
    from myrmidon.execution.pace import price_protocol
    from myrmidon.knowledge.methods import ProtocolStore

    protocol = ProtocolStore.default().get("mimic_qmmm_solvated_solute")
    prices = price_protocol(protocol, ctx.config.compute, [])
    assert list(prices) == [stage.name for stage in protocol.stages]
    assert all(p.core_h is not None or p.basis for p in prices.values())


def test_a_stage_stated_in_steps_is_priced_at_the_settled_step():
    """Half the step over the same steps is half the simulated time."""
    def priced(decisions):
        mandate = Mandate.model_validate({
            "question": "q", "system": {"hamiltonian": {"mm": "amber"}},
            "method": {"stages": [{**NVT_100PS, "duration_ps": None, "steps": 50000000}]},
            "decisions": {"yours": decisions}})
        return price_stage(mandate, mandate.method.stages[0], templates=TemplateStore.builtin(),
                           methods=methods_for(mandate, MethodStore.builtin()), atoms=10000,
                           paces=[], compute=ComputeDefaults()).walltime_min

    assert priced([{"said": "a", "target": "nvt", "keys": {"dt": 0.001}}]) < priced([])


#: the real step lines of a CPMD log: 15.27 s and 14.46 s
SECONDS = seconds_per_step((FIXTURES / "cpmd" / "nose_steps.out").read_text()).value


#: the acetone region of the machine's reference step: BLYP, 24 electrons, 6370.5 bohr³, 70 Ry
ACETONE = QMScience("GGA_XC_BLYP", 24, 6370.5, 70.0)


def _measured(**over):
    return Pace(**{"engine": "cpmd", "atoms": 10, "cores": 48, "s_per_step": SECONDS,
                   "cutoff_ry": 70.0, "functional": "GGA_XC_BLYP", "n_electrons": 24,
                   "qm_box_volume_bohr3": 6370.5, **over})


# (the paces measured here, whether the price is measured, the walltime booked on 48 cores):
# unmeasured, the machine's reference step of this region, 3.2 s on 5 cores, scaled to the
# node's 48; measured, 1000 steps × 15.27 s × 1.5; a record of other electrons, or one kept
# from before it stated electrons and a cell, prices nothing; a pace on 12 cores scales to 48
# by the catalog's exponent, half the seconds; all in the scheduler's 5-min steps
COUPLED_PRICES = [
    ([], False, 30),
    ([_measured()], True, 385),
    ([_measured(n_electrons=40)], False, 30),
    ([Pace(engine="cpmd", atoms=10, cores=48, s_per_step=SECONDS, cutoff_ry=70.0)], False, 30),
    ([_measured(cores=12)], True, 195),
]


@pytest.mark.parametrize("paces,measured,minutes", COUPLED_PRICES)
def test_a_coupled_stage_is_priced_from_the_seconds_a_qmmm_step_took_here(paces, measured,
                                                                          minutes):
    mandate = Mandate.model_validate({"question": "q", "system": QMMM,
                                      "method": {"stages": [_qmmm_stage(steps=1000)]}})
    priced = price_stage(mandate, mandate.method.stages[0], templates=TemplateStore.builtin(),
                         methods=methods_for(mandate, MethodStore.builtin()), atoms=None,
                         paces=paces, qm=ACETONE,
                         compute=ComputeDefaults(cores_per_node=48, node_exclusive=True))
    assert (priced.measured, priced.walltime_min) == (measured, minutes)


def test_a_coupled_run_is_booked_in_the_schedulers_steps():
    booked, _, _ = qm_walltime(engine="cpmd", steps=1000, points=[ACETONE], cores=48,
                               paces=[_measured(cores=12)], compute=ComputeDefaults())
    assert booked_minutes(booked) == 195


def test_a_qm_step_is_not_priced_from_a_charge_calculations_pace():
    """A ligand's charge calculation of as many atoms is no measure of a coupled step."""
    from myrmidon.execution.pace import measured_s_per_step

    charges = Pace(engine="acpype", atoms=10, cores=1, s_per_step=40.0)
    assert measured_s_per_step([charges], ACETONE, 1, engine="cpmd") == (None, 0.0)


def test_a_price_states_the_unread_evidence_of_its_measured_rate():
    from myrmidon.core.validation import Finding

    pace = _measured(findings=[Finding(id="READER_DATA_UNREAD", message="bad timing")])
    _, why, _ = qm_walltime(engine="cpmd", steps=10, points=[ACETONE], cores=48, paces=[pace],
                            compute=ComputeDefaults())
    assert "bad timing" in why


# regions in the order their steps cost: as many atoms with more valence electrons, a wider
# cell from more padding around the same atoms, a higher cutoff
EXTENT = (8.0, 6.0, 5.0)
LIGHT = QMScience("GGA_XC_BLYP", 24, None, 70.0, EXTENT)


def _padded(nm: float) -> float:
    from myrmidon.execution.pace import NM_BOHR

    return (EXTENT[0] + 2 * nm * NM_BOHR) * (EXTENT[1] + 2 * nm * NM_BOHR) * (
        EXTENT[2] + 2 * nm * NM_BOHR)


@pytest.mark.parametrize("cheaper,dearer", [
    (replace(LIGHT, volume_bohr3=_padded(0.3)),
     replace(LIGHT, n_electrons=60, volume_bohr3=_padded(0.3))),
    (replace(LIGHT, volume_bohr3=_padded(0.3)), replace(LIGHT, volume_bohr3=_padded(0.6))),
    (replace(LIGHT, volume_bohr3=_padded(0.3)),
     replace(LIGHT, volume_bohr3=_padded(0.3), cutoff_ry=110.0)),
])
def test_a_qm_step_is_priced_by_its_electrons_cell_and_cutoff(cheaper, dearer):
    from myrmidon.execution.pace import plausible_s_per_step

    compute = ComputeDefaults()
    assert plausible_s_per_step(compute, cheaper, 48, engine="cpmd")[0] < plausible_s_per_step(
        compute, dearer, 48, engine="cpmd")[0]


@pytest.mark.parametrize("parameter,values,field", [
    ("hamiltonian.qm.cutoff_ry", [70, 110], "cutoff_ry"),
    ("points.qm_region.padding_nm", [0.3, 0.6], "volume_bohr3"),
])
def test_each_scan_point_is_priced_at_its_own_region(parameter, values, field):
    from myrmidon.core.mandate import Stage
    from myrmidon.execution.pace import plausible_s_per_step, scan_points

    stage = Stage.model_validate({"name": "points", "kind": "single_point", "regime": "qmmm",
                                  "qm_region": {"components": ["solute"], "charge": 0},
                                  "scan": {"parameter": parameter, "values": values}})
    points = scan_points(stage, replace(LIGHT, volume_bohr3=_padded(0.3)))
    expected = [float(v) for v in values] if field == "cutoff_ry" else [_padded(v)
                                                                        for v in values]
    assert [getattr(p, field) for p in points] == pytest.approx(expected)
    seconds = [plausible_s_per_step(ComputeDefaults(), p, 48, engine="cpmd")[0]
               for p in points]
    assert seconds[1] > seconds[0]


def test_a_cached_pace_kept_from_before_it_stated_electrons_reads_and_matches_nothing(tmp_path):
    import json

    from myrmidon.execution.pace import PACE_FILE, measured_s_per_step, read_paces

    (tmp_path / PACE_FILE).write_text(json.dumps([{
        "engine": "cpmd", "atoms": 10, "cores": 48, "s_per_step": 2.0, "cutoff_ry": 70.0}]))
    [kept] = read_paces(tmp_path)
    assert (kept.n_electrons, kept.qm_box_volume_bohr3, kept.atoms) == (None, None, 10)
    assert measured_s_per_step([kept], ACETONE, 48, engine="cpmd") == (None, 0.0)
