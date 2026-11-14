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

from myrmidon.analysis.selection import index_selection
from myrmidon.core.mandate import pinned_selection
from myrmidon.core.tool import REGISTRY
from myrmidon.observables.registry import OBSERVABLES
from myrmidon.tools.measure import MeasureParams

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
    return REGISTRY.call("observable_measure", ctx, {"edr": "01_run/md.edr",
                                                     "terms": ["Potential"]})


def test_the_terms_asked_are_the_ones_gmx_energy_is_given(energies, engine):
    _measure(energies)
    assert [stdin for _, a, stdin in engine.calls if a[1] == "energy"] == ["Potential\n\n"]


def _ar1(n, seed):
    rng = np.random.default_rng(seed)
    x, e = np.zeros(n), rng.normal(size=n)
    for i in range(1, n):
        x[i] = 0.5 * x[i - 1] + e[i]
    return np.arange(n) * 2.0, x


def test_a_time_series_in_an_xvg_is_measured_without_a_verdict(ws_ctx):
    stage = ws_ctx.workspace.stage("analysis")
    t, y = _ar1(400, 1)
    (stage / "density.xvg").write_text('@    title "x"\n@ s0 legend "Density"\n' + "".join(
        f"{a:.1f} {b + 1000:.4f}\n" for a, b in zip(t, y, strict=True)))
    obs = REGISTRY.call("observable_measure", ws_ctx, {"data": "01_analysis/density.xvg"})
    series = obs.result.data["series"][0]
    assert (series.get("criterion_met"), series["effective_samples"] > 10) == (None, True)


# (an array file's axis, whether it is a time series the sensor reads)
@pytest.mark.parametrize("axis,read", [("time_ps", True), ("atom_index", False)])
def test_an_array_is_measured_only_along_time(ws_ctx, axis, read):
    stage = ws_ctx.workspace.stage("analysis")
    t, y = _ar1(400, 1)
    np.savez(stage / "series.npz", **{axis: t, "series": y})
    obs = REGISTRY.call("observable_measure", ws_ctx, {"data": "01_analysis/series.npz"})
    assert obs.ok is read


ACETONE = GMX.parent / "acetone"


def _acetone_case(tmp_path):
    """Real mimicpy QM region on the acetone fixture; synthetic h5 reference forces in
    CPMD order (reversed, to exercise the mapping); a rerun trajectory whose forces are the
    reference plus a known residual on the carbonyl carbon only."""
    import shutil

    import numpy as np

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


def test_a_calls_metric_never_overrides_the_property_it_measures(ws_ctx, complex_system):
    assert _ad_hoc(ws_ctx, complex_system, metric="rg").metric == "rmsd"


def test_a_deliverable_is_measured_from_its_approved_reference_alone(ws_ctx, complex_system):
    approved_study(ws_ctx, complex_system["structure"], complex_system["topology"],
                   COMPLEX_STAGES[-1:], deliverables=[
                       {"name": "fold", "property": "rmsd", "target": "protein",
                        "over": "production"}])
    sized = MeasureParams(deliverable="fold",
                          reference_structure=complex_system["structure"]).sized(ws_ctx)
    assert sized.reference_structure is None


# (the statistics a quantity states, those a deliverable asks for, those kept): the ones
# asked for, or every one when it asks for none or for none the quantity states
ASKED = [
    ({"mean": 1.5, "max": 2.0, "final": 1.9}, ["mean", "max"], {"mean", "max"}),
    ({"mean": 1.5, "max": 2.0}, [], {"mean", "max"}),
    ({"value": 0.012}, ["mean"], {"value"}),
]


@pytest.mark.parametrize("stated,wanted,kept", ASKED)
def test_a_deliverable_states_the_statistics_it_asks_for(stated, wanted, kept):
    from myrmidon.core.observable import Quantity
    from myrmidon.tools.measure import _asked

    held = _asked([Quantity(name="q", statistics=stated)], wanted)
    assert set(held[0].statistics) == kept


@pytest.fixture
def every_extractor_stubbed(monkeypatch):
    """Each extractor answering with one quantity, so the tool's own part of a measuring
    observation is what a test reads."""
    from myrmidon.core.observable import Extracted, Quantity
    from myrmidon.tools import measure

    found = Extracted(summary="read", quantities=Quantity.of("q", "u", value=1.0), frames=3)
    monkeypatch.setattr(measure, "_EXTRACTORS", dict.fromkeys(measure._EXTRACTORS,
                                                              lambda ctx, params: found))


def _measured_by_stub(name):
    from myrmidon.tools.measure import observable_measure

    return observable_measure(None, MeasureParams(
        property=name, structure="s", trajectory="t", edr="e", data="d", log_file="l",
        topology="p", forces="f", fmdata="m", qm_selection="q"))


@pytest.mark.parametrize("name", list(OBSERVABLES))
def test_a_measuring_observation_states_no_undeclared_field(every_extractor_stubbed, name):
    assert _measured_by_stub(name).model_extra == {}


def test_a_measurement_carries_the_digest_of_the_observable_it_is_of(every_extractor_stubbed):
    from myrmidon.core.observable import Observable

    assert _measured_by_stub("rmsd").result.observable_digest == Observable(
        property="rmsd").digest()


def test_the_boundary_selections_of_the_latest_qm_region_are_counted(ws_ctx):
    from myrmidon.core.provenance import ProvenanceEvent

    ws_ctx.workspace.ledger.append(ProvenanceEvent(tool="qm_region", params={
        "selections": ["add resname is LIG", "add-bound resid is 5 and name is CA"]}))
    from myrmidon.tools.measure import _measure_region

    found = _measure_region(ws_ctx, MeasureParams(property="boundary_bonds"))
    assert found.quantities[0].statistics == {"value": 1}


def test_a_property_measured_over_no_file_is_told_which_to_name():
    from myrmidon.tools.measure import observable_measure

    obs = observable_measure(None, MeasureParams(property="energy_terms"))
    named = set(re.findall(r"\w+", obs.error.hint)) & set(MeasureParams.model_fields)
    assert (obs.error.code, named) == ("MEASURE_FILES_UNNAMED", {"edr", "stage"})


def test_unread_structure_count_is_exposed_on_measurement_refusal(ws_ctx):
    from types import SimpleNamespace

    from myrmidon.tools.measure import MeasureParams, _held_to, _refused, observable_measure

    path = ws_ctx.workspace.stage("input") / "broken.gro"
    path.write_text("structure\ninvalid\n")
    mismatch, findings = _held_to(ws_ctx, "01_input/broken.gro", SimpleNamespace(n_atoms=3))
    assert not mismatch
    assert findings[0].details["file"] == str(path)
    params = _refused(MeasureParams(), "MEASURE_STRUCTURE_UNREAD", "atom count not read")
    params._said = findings
    obs = observable_measure(ws_ctx, params)
    assert not obs.ok
    assert obs.model_dump()["findings"][0]["details"]["first_row"] == "invalid"
