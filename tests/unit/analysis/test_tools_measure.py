import re
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from tests.conftest import (
    COMPLEX_STAGES,
    GROMACS_FIXTURES,
    approved_study,
    compiles,
    planted_complex,
)

from myrmidon.analysis.observables import OBSERVABLES, offered
from myrmidon.analysis.selection import index_selection
from myrmidon.analysis.tools_measure import MeasureParams
from myrmidon.core.mandate import pinned_selection
from myrmidon.core.observable import Extracted
from myrmidon.core.tool import REGISTRY

GMX = Path(__file__).parents[2] / "fixtures" / "gromacs"


@pytest.fixture
def energies(ws_ctx, engine):
    """A run's energy file, and what gmx energy wrote for its Potential
    (energy_potential.xvg)."""
    stage = ws_ctx.workspace.stage("run")
    (stage / "md.edr").write_bytes(b"energy file")
    engine.answer("gromacs", "energy", writes={"-o": GMX / "energy_potential.xvg"})
    return replace(ws_ctx, process=engine)


def _measure(ctx):
    return REGISTRY.call("observable_measure", ctx, {"property": "potential_energy",
                                                     "energy_file": "01_run/md.edr"})


def test_a_quantitys_own_term_is_what_gmx_energy_is_given(energies, engine):
    _measure(energies)
    assert [stdin for _, a, stdin in engine.calls if a[1] == "energy"] == ["Potential\n\n"]


ACETONE = GMX.parent / "acetone"


def _acetone_case(tmp_path):
    """Real mimicpy QM region on the acetone fixture; synthetic h5 reference forces in
    CPMD order (reversed, to exercise the mapping); a rerun trajectory whose forces are the
    reference plus a known residual on the carbonyl carbon only."""
    import shutil


    h5py = pytest.importorskip("h5py")
    mda = pytest.importorskip("MDAnalysis")
    pytest.importorskip("mimicpy")
    from mimicpy.force_matching.qm_region import QMRegion
    from mimicpy.utils.constants import kjmolnm_to_au

    work = tmp_path / "case"
    shutil.copytree(ACETONE, work)
    top, gro, sele = (work / "acetone_equilibrated.top", work / "acetone_equilibrated.gro",
                      work / "sele.dat")
    q = QMRegion(str(top), str(gro))
    q.setup_qm_region(sele)
    qm_ids = [int(g) for g in q.qm_atoms.index]  # GROMACS ids, topology order
    n_qm = len(qm_ids)
    ref = np.array([[0.01 * (i + 1), -0.005 * (i + 1), 0.002] for i in range(n_qm)])
    residual = np.zeros((n_qm, 3))
    carbonyl = [i for i, g in enumerate(qm_ids) if q.qm_atoms.loc[g, "type"] == "c"]
    residual[carbonyl[0]] = [0.003, 0.004, 0.0]  # |res| = 0.005 a.u. on the C=O carbon
    dtype = [("id", "i4"), ("region", "i4"), ("coordinate", "f8", (3,)),
             ("electric_potential", "f8"), ("electric_field", "f8", (3,)),
             ("hirshfeld_charge", "f8"), ("force", "f8", (3,))]
    cpmd_of = q.gmx_to_cpmd_map
    order = list(range(n_qm))[::-1]
    h5 = work / "ref.h5"
    with h5py.File(h5, "w") as f:
        for i in range(5):
            data = np.zeros(n_qm + 2, dtype=dtype)
            for row, a in enumerate(order):
                data[row] = (cpmd_of[qm_ids[a]], 1, [0, 0, 0], 0.0, [0, 0, 0], 0.0, ref[a])
            data[n_qm] = (9001, 2, [1, 1, 1], 0.0, [0, 0, 0], 0.0, [0, 0, 0])
            data[n_qm + 1] = (9002, 2, [2, 2, 2], 0.0, [0, 0, 0], 0.0, [0, 0, 0])
            f.create_group(f"config_{i}").create_dataset("atoms", data=data)
    u = mda.Universe(str(gro))
    forces = np.zeros((len(u.atoms), 3))
    for a, g in enumerate(qm_ids):
        forces[g - 1] = (ref[a] + residual[a]) / kjmolnm_to_au / 10.0  # kJ/mol/Å
    rerun = work / "rerun.trr"
    u.trajectory.ts.has_forces = True
    with mda.Writer(str(rerun), n_atoms=len(u.atoms)) as w:
        for k in range(3):
            u.trajectory.ts.forces = forces
            u.trajectory.ts.time = float(k)
            w.write(u.atoms)
    return top, gro, sele, h5, rerun, q


def test_a_topologys_forces_are_compared_with_the_reference_per_atom_type(ws_ctx, tmp_path):
    """The rerun's forces against the dataset's, through the CPMD-order mapping, in atomic
    units: only the atom type carrying the planted residual is off."""
    top, gro, sele, h5, rerun, q = _acetone_case(ws_ctx.workspace.root)
    obs = REGISTRY.call("observable_measure", ws_ctx, {
        "topology": str(top), "structure": str(gro), "forces": str(rerun), "fmdata": str(h5),
        "qm_selection": str(sele), "frames": [0, 2, 4], "label": "cand"})
    assert obs.ok, obs.summary
    n_qm = len(q.qm_atoms)
    data = obs.result.data
    assert (data["n_frames"], data["n_atoms"], data["units"]) == (3, n_qm, "Hartree/Bohr")
    by = {t["type"]: t for t in data["by_type"]}
    assert by["c"]["rmse"] == pytest.approx(0.005, abs=1e-5)
    for t in ("o", "c3", "hc"):
        assert by[t]["rmse"] == pytest.approx(0.0, abs=1e-6)
    assert data["rmse"] == pytest.approx((0.005 ** 2 / n_qm) ** 0.5, abs=1e-5)
    assert [a["type"] for a in data["outliers"]] == ["c"]
    roles = {a.role: a.path for a in obs.artifacts}
    rows = (ws_ctx.workspace.root / roles["force_residuals"]).read_text().splitlines()
    assert rows[0].startswith("frame_index,gmx_id,name,type,resname")
    assert len(rows) == 1 + 3 * n_qm


@pytest.fixture
def complex_system(ws_ctx):
    system = planted_complex(ws_ctx)
    compiles(ws_ctx.process, GROMACS_FIXTURES / "grompp_pp_complex_none.top")
    return system


def _ad_hoc(ctx, system, **observable):
    return MeasureParams(property="rmsd", structure=system["structure"],
                         trajectory=system["structure"], **observable).sized(ctx)


def test_a_pair_deliverable_reads_pinned_atoms_instead_of_call_overrides(ws_ctx, complex_system):
    approved_study(ws_ctx, complex_system["structure"], complex_system["topology"],
        COMPLEX_STAGES[-1:], deliverables=[{"name": "contact", "property": "pair_distance",
            "over": "production", "pairs": {"contact": [
                {"of": "ligand", "name": "C1"}, {"of": "protein", "name": "CA"}]}}])
    sized = MeasureParams(deliverable="contact", pairs={"other": (1, 2)}).sized(ws_ctx)
    assert sized.pairs == {"contact": (3, 1)}


def test_an_ad_hoc_target_is_the_atoms_the_mandate_pins_for_it(ws_ctx, complex_system):
    held = approved_study(ws_ctx, complex_system["structure"], complex_system["topology"],
                          COMPLEX_STAGES, deliverables=[
                              {"name": "fold", "property": "rmsd", "target": "protein",
                               "atoms": "backbone", "over": "production"}])
    pinned = pinned_selection(ws_ctx.workspace, held, "protein")
    sized = _ad_hoc(ws_ctx, complex_system, target="protein", atoms="backbone")
    assert sized.selection == index_selection(pinned.spans, "backbone")


def test_with_no_mandate_a_target_is_read_in_the_manifest_of_the_files_named(
        ws_ctx, complex_system):
    sized = _ad_hoc(ws_ctx, complex_system, target="ligand",
                    topology=complex_system["topology"])
    assert sized.selection == "index 2:3 and not name H*"


def test_a_call_naming_its_target_and_a_selection_is_refused(ws_ctx, complex_system):
    obs = REGISTRY.call("observable_measure", ws_ctx, {
        "property": "rmsd", "target": "ligand", "selection": "all",
        "topology": complex_system["topology"], "structure": complex_system["structure"],
        "trajectory": complex_system["structure"]})
    assert obs.ok is False


def test_an_ad_hoc_target_the_mandate_does_not_name_is_read_in_its_manifest(
        ws_ctx, complex_system):
    approved_study(ws_ctx, complex_system["structure"], complex_system["topology"],
                   COMPLEX_STAGES[-1:], deliverables=[
                       {"name": "fold", "property": "rmsd", "target": "protein",
                        "over": "production"}])
    sized = _ad_hoc(ws_ctx, complex_system, target="ligand")
    assert sized.selection == "index 2:3 and not name H*"


#: the extractor's own spellings of what the schema names physically: the metric of the
#: property, the second subsystem, the superposition, the reference frame, the frames read
#: and whether molecules are made whole
EXTRACTOR_SPELLINGS = {"metric", "selection2", "fit_selection", "reference_frame",
                       "start_ps", "stop_ps", "unwrap"}


def test_the_measure_schema_names_each_quantity_once():
    assert EXTRACTOR_SPELLINGS & set(MeasureParams.model_fields) == set()


def test_a_spelling_the_schema_does_not_have_is_refused(ws_ctx):
    obs = REGISTRY.call("observable_measure", ws_ctx, {"property": "rmsd",
                                                       "fit_selection": "backbone"})
    assert (obs.ok, obs.error.code) == (False, "INVALID_PARAMS")


def test_the_extractor_is_asked_the_superposition_the_call_named(ws_ctx, complex_system):
    sized = _ad_hoc(ws_ctx, complex_system, target="ligand",
                    align_to={"subsystem": "ligand", "atoms": "heavy"},
                    topology=complex_system["topology"])
    assert sized._request["fit_selection"] == "index 2:3 and not name H*"


def test_a_deliverable_is_measured_from_its_approved_reference_alone(ws_ctx, complex_system):
    approved_study(ws_ctx, complex_system["structure"], complex_system["topology"],
                   COMPLEX_STAGES[-1:], deliverables=[
                       {"name": "fold", "property": "rmsd", "target": "protein",
                        "over": "production"}])
    sized = MeasureParams(deliverable="fold",
                          reference_structure=complex_system["structure"]).sized(ws_ctx)
    assert sized.reference_structure is None


#: what a stubbed extractor or reader finds: one number
FOUND_BY_STUB = Extracted(summary="read", value=1.0, frames=3)


@pytest.fixture
def every_extractor_stubbed(monkeypatch):
    """The trajectory extractor answering with one number, so the tool's own part of a
    measuring observation is what a test reads; readers are stubbed per call."""
    from myrmidon.analysis import measure

    monkeypatch.setattr(measure, "measure_trajectory", lambda ctx, params: FOUND_BY_STUB)


def _measured_by_stub(name):
    from myrmidon.analysis.observables import reads_of
    from myrmidon.analysis.tools_measure import observable_measure
    from myrmidon.engines.registry import ObservableReader

    params = MeasureParams(
        property=name, structure="s", trajectory="t", energy_file="e", log_file="l",
        topology="p", forces="f", fmdata="m", qm_selection="q")
    if OBSERVABLES[name].stated_by == "engine":
        params._reader = ObservableReader(reads=reads_of(name), term="t", unit="u",
                                          series=lambda ctx, p: FOUND_BY_STUB)
    return observable_measure(None, params)


@pytest.mark.parametrize("name", list(offered()))
def test_a_measuring_observation_states_no_undeclared_field(every_extractor_stubbed, name):
    assert _measured_by_stub(name).model_extra == {}


def test_a_measurement_carries_the_digest_of_the_observable_it_is_of(every_extractor_stubbed):
    from myrmidon.core.observable import Observable

    assert _measured_by_stub("rmsd").result.observable_digest == Observable(
        property="rmsd").digest()


def test_a_property_measured_over_no_file_is_told_which_to_name():
    from myrmidon.analysis.tools_measure import observable_measure

    obs = observable_measure(None, MeasureParams(property="potential_energy"))
    named = set(re.findall(r"\w+", obs.error.hint)) & set(MeasureParams.model_fields)
    assert (obs.error.code, named) == ("MEASURE_FILES_UNNAMED", {"energy_file", "stage"})


def test_a_statistic_the_result_lacks_is_a_finding_on_an_adhoc_call(monkeypatch):
    """A radial distribution is a profile: its peak's height and position, no mean."""
    from myrmidon.analysis import measure

    monkeypatch.setattr(measure, "measure_trajectory", lambda ctx, params: Extracted(
        summary="read", profile={"peak_height": 2.0, "peak_position_a": 3.5}))
    params = MeasureParams(property="rdf", structure="s", trajectory="t", statistics=["mean"])
    params._statistics = ["mean"]
    obs = measure.execute_measurement(None, params)
    assert [f.details["asked"] for f in obs.findings if f.id == "STATISTIC_NOT_HELD"] == [
        ["mean"]]
