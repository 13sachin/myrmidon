import ast
import json
from pathlib import Path

import numpy as np
import pytest

import myrmidon_study as study_sdk
from myrmidon_study import StudyError, metrics

#: three residues of two atoms each, one frame
PDB = "".join(f"ATOM  {i:5d} {name:<4} {res} A{resid:4d}    {x:8.3f}   0.000   0.000  1.00  0.00"
              f"           {name[0]}\n"
              for i, (name, res, resid, x) in enumerate([
                  ("N", "ALA", 1, 0.0), ("CA", "ALA", 1, 1.5), ("C1", "LIG", 2, 3.0),
                  ("H1", "LIG", 2, 4.0), ("O", "HOH", 3, 6.0), ("H1", "HOH", 3, 7.0)], 1)
              ) + "END\n"


def test_the_sdk_imports_nothing_of_the_harness():
    nodes = [node for path in Path(study_sdk.__file__).parent.rglob("*.py")
             for node in ast.walk(ast.parse(path.read_text()))]
    imported = {alias.name.split(".")[0] for node in nodes
                if isinstance(node, ast.Import) for alias in node.names}
    imported |= {node.module.split(".")[0] for node in nodes
                 if isinstance(node, ast.ImportFrom) and node.module}
    assert "myrmidon" not in imported


@pytest.fixture
def view(tmp_path, monkeypatch):
    """A script's view of a study, run in ``tmp_path``."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "three.pdb").write_text(PDB)
    context = {"root": str(tmp_path), "study": "s",
               "selections": {"ligand": {"heavy": "index 2:3 and not name H*",
                                         "all": "index 2:3"}},
               "residues": {"A:HOH3": {"residue_index": 2}},
               "stages": {"npt": {"files": {}, "energy_terms": ["Density", "Volume"]}}}
    (tmp_path / "_myrmidon_study.json").write_text(json.dumps(context))
    return study_sdk.open(tmp_path / "_myrmidon_study.json")


def test_select_resolves_manifest_components_and_deposited_residues(view, tmp_path):
    import MDAnalysis as mda

    u = mda.Universe(str(tmp_path / "three.pdb"))
    assert (list(view.select(u, "ligand").indices),
            list(view.select(u, residue="A:HOH3", atoms="all").indices)) == ([2], [4, 5])


def test_an_unknown_energy_term_is_refused_with_the_menu(view):
    with pytest.raises(StudyError) as refused:
        view.energy("npt", ["Densty"])
    assert refused.value.names == ["Density", "Volume"]


def test_an_unknown_subsystem_is_refused_with_the_names_held(view, tmp_path):
    import MDAnalysis as mda

    with pytest.raises(StudyError) as refused:
        view.select(mda.Universe(str(tmp_path / "three.pdb")), "protein")
    assert refused.value.names == ["ligand"]


def test_recorded_values_merge_into_the_results_file(view, tmp_path):
    view.record(a=1)
    view.record(b=np.float64(2.5))
    assert json.loads((tmp_path / study_sdk.RESULTS).read_text()) == {"a": 1, "b": 2.5}


def test_save_atom_vectors_records_hashed_artifact(tmp_path, monkeypatch):
    """Vectors a script saved cite the file they were computed from by the hash it was
    handed with: the harness keeps them as an artifact while that file stands, and not once
    it has changed; a file the script was not handed cannot be cited."""
    import hashlib

    from myrmidon.execution.study_context import atom_vectors

    monkeypatch.chdir(tmp_path)
    (tmp_path / "three.pdb").write_text(PDB)
    handed = {"three.pdb": hashlib.sha256(PDB.encode()).hexdigest()}
    (tmp_path / "_myrmidon_study.json").write_text(json.dumps(
        {"root": str(tmp_path), "study": "s", "handed": handed}))
    view = study_sdk.open(tmp_path / "_myrmidon_study.json")

    saved = view.save_atom_vectors("residual", [3, 4], [[0.1, 0.0, 0.0], [0.0, -0.2, 0.0]],
                                   quantity="force residual", unit="kJ/mol/nm",
                                   sources=[tmp_path / "three.pdb"])
    kept, unkept = atom_vectors(tmp_path, tmp_path)
    (tmp_path / "three.pdb").write_text(PDB + "REMARK changed\n")

    assert (saved.name, json.loads(saved.read_text())["sources"],
            [(a.role, a.path, a.sha256) for a in kept], unkept,
            [a.path for a in atom_vectors(tmp_path, tmp_path)[0]],
            _refusal(lambda: view.save_atom_vectors("other", [1], [[0, 0, 1]], quantity="d",
                                                    unit="nm", sources=["absent.gro"]))) == (
        "residual.vectors.json", handed,
        [("atom_vectors", "residual.vectors.json",
          hashlib.sha256(saved.read_bytes()).hexdigest())], {}, [], "SOURCE_NOT_HANDED")


def _refusal(act) -> str:
    """The code a call of the study view is refused with; "" when it is not."""
    try:
        act()
    except StudyError as exc:
        return exc.code
    return ""


#: four frames' times and two labelled distances in each: the archive's first key is time
TIMES = [0.0, 2.0, 4.0, 6.0]
DISTANCES = [[3.1, 2.7], [3.3, 2.6], [3.0, 2.9], [3.2, 2.8]]
SHELL = [2.0, 3.0, 3.0, 2.0]
_TIME = {"key": "time_ps", "unit": "ps"}


def _labelled(*labels: str) -> dict:
    return {label: {"key": "pair_distance", "column": n, "unit": "Å"}
            for n, label in enumerate(labels)}


@pytest.fixture
def measured(tmp_path, monkeypatch):
    """A script's view of a study whose deliverables are measured into archives laid out as
    their extractors write them: labelled distances on time, a coordination number on time
    beside its per-coordinator occupancies, a fluctuation per atom; one whose record names
    a label the archive does not hold; and one not measured."""
    monkeypatch.chdir(tmp_path)
    np.savez(tmp_path / "pairs.npz", time_ps=TIMES, pair_distance=DISTANCES,
             pairs=np.array(["a", "b"]))
    np.savez(tmp_path / "shell.npz", time_ps=TIMES, coordination_number=SHELL,
             first_serial=[5, 9, 13], occupancy=[1.0, 0.75, 0.25])
    np.savez(tmp_path / "flex.npz", atom_index=[0.0, 1.0, 2.0], rmsf=[0.4, 0.6, 0.5])
    held = {"available": True, "run": "md@ev-1", "frames": 4, "columns": {}}
    deliverables = {
        "distance": {**held, "file": "pairs.npz", "axis": _TIME, "labels": "pairs",
                     "quantities": _labelled("a", "b")},
        "shell": {**held, "file": "shell.npz", "axis": _TIME,
                  "quantities": {"coordination_number": {"key": "coordination_number",
                                                         "unit": ""}},
                  "columns": {"occupancy": {"key": "occupancy", "unit": ""}}},
        "flex": {**held, "file": "flex.npz", "axis": {"key": "atom_index", "unit": ""},
                 "quantities": {"rmsf": {"key": "rmsf", "unit": "Å"}}},
        "relabelled": {**held, "file": "pairs.npz", "axis": _TIME, "labels": "pairs",
                       "quantities": _labelled("a", "c")},
        "unmeasured": {"available": False, "reason_code": "DELIVERABLE_NOT_MEASURED",
                       "reason": "no successful measurement"},
    }
    (tmp_path / "_myrmidon_study.json").write_text(json.dumps(
        {"root": str(tmp_path), "study": "s", "deliverables": deliverables}))
    return study_sdk.open(tmp_path / "_myrmidon_study.json")


def _series(view, name, quantity) -> tuple:
    """(the refusal's code, the names it lists, the times, the values, the unit) of a
    deliverable's series as the study view reads it."""
    try:
        found = view.deliverable_series(name, quantity)
    except StudyError as exc:
        return exc.code, exc.names, None, None, None
    return "", [], found.time_ps.tolist(), found.values.tolist(), found.unit


_UNREAD = (None, None, None)
#: (the deliverable, the quantity asked, what is read): a labelled column, never the
#: archive's first array; several quantities and none named; a name the deliverable does not
#: hold, a table column among them; a profile over atoms; a label the archive does not hold
#: at the recorded column; a deliverable not measured
DELIVERABLE_SERIES = [
    ("distance", "b", ("", [], TIMES, [row[1] for row in DISTANCES], "Å")),
    ("shell", None, ("", [], TIMES, SHELL, "")),
    ("distance", None, ("DELIVERABLE_QUANTITY_AMBIGUOUS", ["a", "b"], *_UNREAD)),
    ("distance", "c", ("", ["a", "b"], *_UNREAD)),
    ("shell", "occupancy", ("", ["coordination_number"], *_UNREAD)),
    ("flex", None, ("DELIVERABLE_AXIS_NOT_TIME", ["atom_index"], *_UNREAD)),
    ("relabelled", "c", ("DELIVERABLE_LAYOUT_MISMATCH", ["time_ps", "pair_distance", "pairs"],
                         *_UNREAD)),
    ("unmeasured", None, ("DELIVERABLE_NOT_MEASURED", [], *_UNREAD)),
]


@pytest.mark.parametrize(("name", "quantity", "read"), DELIVERABLE_SERIES)
def test_a_deliverables_series_is_read_by_its_recorded_key_and_label(measured, name, quantity,
                                                                     read):
    assert _series(measured, name, quantity) == read


def test_the_standard_trace_draws_the_named_quantity_against_time(measured, tmp_path):
    """The evidence states of each axis the array the figure's line holds: time on x and
    the named column on y, over the measured frames, from the file the view opened."""
    saved = measured.plot_deliverable("distance", "b")
    cited = json.loads(saved.with_name(saved.name + ".myrmidon.json").read_text())["evidence"]
    drawn = {side: tuple(stated[k] for k in ("quantity", "unit", "n", "range", "sha256"))
             for side, stated in cited.pop("axes").items()}
    assert (saved.name, cited, drawn, json.loads((tmp_path / study_sdk.READS).read_text()),
            json.loads((tmp_path / study_sdk.FIGURES).read_text())) == (
        "distance_b.png",
        {"plot": "time_trace", "measurements": ["distance"], "run": "md@ev-1", "frames": 4,
         "sources": ["pairs.npz"]},
        {"x": ("time_ps", "ps", 4, [0.0, 6.0], study_sdk.array_sha256(TIMES)),
         "y": ("b", "Å", 4, [2.6, 2.9],
               study_sdk.array_sha256([row[1] for row in DISTANCES]))},
        [str(tmp_path / "pairs.npz")], [str(saved)])


#: (the manifest the run's atoms are, the selections resolved for another manifest, unwrap,
#: the code the selection is refused with): a Universe is selected in by the selections of
#: its own atoms; one with no bonds is not made whole
TOPOLOGY = [
    ("m1", {}, False, ""),
    ("m2", {"m2": {"ligand": {"all": "index 2:3"}}}, False, ""),
    ("m2", {}, False, "UNIVERSE_TOPOLOGY_MISMATCH"),
    ("m1", {}, True, "UNWRAP_BONDS_ABSENT"),
]


@pytest.mark.parametrize(("manifest", "others", "unwrap", "code"), TOPOLOGY)
def test_sdk_select_and_unwrap_enforce_topology_identity_and_bond_presence(
        tmp_path, monkeypatch, manifest, others, unwrap, code):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "three.pdb").write_text(PDB)
    context = {"root": str(tmp_path), "selections_manifest": "m1", "run_selections": others,
               "selections": {"ligand": {"all": "index 2:3"}},
               "stages": {"md": {"run_id": "md@ev-1", "manifest": manifest, "files": {
                   "run_input": ["three.pdb"], "trajectory": ["three.pdb"]}}}}
    (tmp_path / "_myrmidon_study.json").write_text(json.dumps(context))
    s = study_sdk.open(tmp_path / "_myrmidon_study.json")
    assert _refusal(lambda: s.select(s.universe("md", unwrap=unwrap), "ligand",
                                     atoms="all")) == code


@pytest.mark.parametrize(("run", "opened"), [
    (None, "md@ev-2"), ("md@ev-1", "md@ev-1"), ("ev-1", "md@ev-1"), ("ev-2", "md@ev-2")])
def test_a_replica_of_a_stage_is_opened_by_its_run(tmp_path, monkeypatch, run, opened):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "three.pdb").write_text(PDB)
    files = {"run_input": ["three.pdb"], "trajectory": ["three.pdb"]}
    context = {"root": str(tmp_path), "stages": {"md": {"run_id": "md@ev-2", "files": files}},
               "runs": {"md@ev-1": {"stage": "md", "files": files},
                        "md@ev-2": {"stage": "md", "files": files}}}
    (tmp_path / "_myrmidon_study.json").write_text(json.dumps(context))
    s = study_sdk.open(tmp_path / "_myrmidon_study.json")
    assert s.universe("md", run=run, unwrap=False)._myrmidon_run_id == opened


def test_the_universe_of_a_coupled_stage_holds_the_qm_regions_bonds_and_charges(
        tmp_path, monkeypatch):
    import shutil

    monkeypatch.chdir(tmp_path)
    shutil.copytree(Path(__file__).parents[2] / "fixtures" / "mimic_stage", tmp_path / "prod")
    files = {"analysis_topology": ["prod/production.pp.top"],
             "run_input": ["prod/production.tpr"],
             "trajectory": ["prod/01_production/production.trr"]}
    context = {"root": str(tmp_path), "stages": {"production": {
        "run_id": "production@ev-1", "files": files, "topology_format": "ITP"}}}
    (tmp_path / "_myrmidon_study.json").write_text(json.dumps(context))
    u = study_sdk.open(tmp_path / "_myrmidon_study.json").universe("production")
    region = u.select_atoms("resname BEN")
    assert (len(u.trajectory), len(region.intra_bonds), len(region.intra_angles),
            round(float(region.charges.sum()), 3)) == (3, 18, 27, 1.0)


def test_a_coupled_stage_whose_topology_was_refused_is_not_opened_on_its_run_input(
        tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "three.pdb").write_text(PDB)
    context = {"root": str(tmp_path), "stages": {"production": {
        "run_id": "production@ev-1", "analysis_topology_refused": "no preprocessed topology",
        "files": {"run_input": ["three.pdb"], "trajectory": ["three.pdb"]}}}}
    (tmp_path / "_myrmidon_study.json").write_text(json.dumps(context))
    s = study_sdk.open(tmp_path / "_myrmidon_study.json")
    assert _refusal(lambda: s.universe("production", unwrap=False)) == (
        "ANALYSIS_TOPOLOGY_MISMATCH")


def _universe(frames, box=None):
    """An in-memory Universe of the atom positions of each frame (Å), in a cubic box of
    edge ``box`` where one is given."""
    import MDAnalysis as mda
    from MDAnalysis.coordinates.memory import MemoryReader

    frames = np.array(frames, dtype=np.float32)
    u = mda.Universe.empty(frames.shape[1], trajectory=True)
    u.load_new(frames, format=MemoryReader, dimensions=None if box is None else np.array(
        [[box, box, box, 90, 90, 90]] * len(frames), dtype=np.float32))
    return u


def _ring6(heights):
    """Six ring atoms wrapped across the faces of a box of edge 10, each at its height
    above the ring's mean plane on the face the ring's order is clockwise from."""
    turn = -np.pi * np.arange(6) / 3
    return (np.c_[1.4 * np.cos(turn), 1.4 * np.sin(turn), heights] + 9.5) % 10.0


_J = np.arange(6)
_C, _S = np.cos(np.radians(120)), np.sin(np.radians(120))
_SQUARE = [[2, 0, 0], [0, 2, 0], [-2, 0, 0], [0, -2, 0]]

#: (the frames' atom positions, the cubic box edge, the series measured on the atoms ``a``,
#: the value of each series in each frame)
TRAJECTORY_METRICS = {
    # a proton shared equally, then on a donor whose acceptor is across the box face
    "proton_transfer": (
        [[[0, 0, 0], [1.3, 0, 0], [2.6, 0, 0]], [[0.5, 0, 0], [9.7, 0, 0], [8.0, 0, 0]]], 10.0,
        lambda u, a: metrics.proton_transfer_coordinates(u, a[0], a[1], a[[2]])[1:],
        [[2.6, 2.5], [0.0, -0.9]]),
    # a path written against the atoms' order is measured in the order written
    "alternation_of_a_reversed_path": (
        [[[0, 0, 0], [1.2, 0, 0], [2.5, 0, 0]]], None,
        lambda u, a: [metrics.bond_length_alternation(u, [a[2], a[1], a[0]])[1],
                      metrics.bond_length_alternation(u, a)[1]],
        [[0.1], [-0.1]]),
    # partners at half, exactly and twice the switching distance; the center is no partner
    "coordination": (
        [[[0, 0, 0], [1, 0, 0], [0, 2, 0], [0, 0, 4]]], None,
        lambda u, a: metrics.continuous_coordination(u, a[[0]], a, 2.0)[1],
        [[64 / 65 + 0.5 + 1 / 65]]),
    # an apex leaving a four-atom plane away from, then toward, the atom beneath it
    "doming": (
        [[*_SQUARE, [0, 0, 0.4], [0, 0, -2]], [*_SQUARE, [0, 0, -0.3], [0, 0, -2]]], 30.0,
        lambda u, a: [metrics.plane_displacement(u, a[4], a[:4], away_from=a[5])[1],
                      metrics.plane_displacement(u, a[4], [a[2], a[1], a[0]])[1]],
        [[0.4, -0.3], [-0.4, 0.3]]),
    # a planar center, then an ideal tetrahedral one, in both orders of two substituents
    "pyramidalization": (
        [[[0, 0, 0], [1, 0, 0], [_C, _S, 0], [_C, -_S, 0]],
         [[0, 0, 0], [1, 1, 1], [1, -1, -1], [-1, 1, -1]]], None,
        lambda u, a: [metrics.improper_pyramidalization(u, a[0], a[1], a[2], a[3])[1],
                      metrics.improper_pyramidalization(u, a[0], a[2], a[1], a[3])[1]],
        [[0.0, -60.0], [0.0, 60.0]]),
    # a classical solvent atom outside, then inside, the quantum solvent shell
    "solvent_margin": (
        [[[0, 0, 0], [2, 0, 0], [0, 3, 0], [0, 0, 4]],
         [[0, 0, 0], [2, 0, 0], [0, 3, 0], [0, 0, 2.5]]], None,
        lambda u, a: metrics.qmmm_solvent_margin(u, a[0], a[1:3], a[[3]])[1:],
        [[3.0, 3.0], [4.0, 2.5], [1.0, -0.5]]),
    # the two chairs and a boat of a ring that crosses the box: amplitude and polar angle
    "ring_pucker": (
        [_ring6(0.25 * (-1.0) ** _J), _ring6(-0.25 * (-1.0) ** _J),
         _ring6(0.25 * np.cos(2 * np.pi * _J / 3))], 10.0,
        lambda u, a: metrics.cremer_pople_ring6(u, a)[1:3],
        [[0.25 * 6 ** 0.5, 0.25 * 6 ** 0.5, 0.25 * 3 ** 0.5], [0.0, 180.0, 90.0]]),
    # two wings flat across their hinge, then folded by thirty degrees
    "ring_fold": (
        [[[0, 0, 0], [0, 0, 1], [1, 0, 0.5], [-1, 0, 0.5]],
         [[0, 0, 0], [0, 0, 1], [1, 0, 0.5], [-np.cos(np.pi / 6), 0.5, 0.5]]], None,
        lambda u, a: metrics.ring_fold_angle(u, a[:3], [a[0], a[1], a[3]])[1],
        [180.0, 150.0]),
}


@pytest.mark.parametrize(("frames", "box", "measure", "expected"),
                         TRAJECTORY_METRICS.values(), ids=TRAJECTORY_METRICS)
def test_a_trajectory_metric_measures_each_frame_of_a_known_geometry(
        frames, box, measure, expected):
    u = _universe(frames, box)
    np.testing.assert_allclose(measure(u, u.atoms), expected, atol=1e-4)


#: (the metric, its arguments, what it finds) on ideal polyhedra and counted frames
POLYHEDRA = [
    (metrics.tau4, ([metrics.TETRAHEDRAL_DEG] * 6,), (1.0, 1.0)),
    (metrics.tau4, ([90] * 4 + [180] * 2,), (0.0, 0.0)),
    (metrics.tau5, ([90] * 6 + [120] * 3 + [180],), 1.0),
    (metrics.tau5, ([105] * 4 + [86] * 4 + [150] * 2,), 0.0),
    (metrics.octahedral_distortion, ([90] * 12 + [180] * 3,),
     {"angle_variance_deg2": 0.0, "mean_trans_deg": 180.0}),
    (metrics.octahedral_distortion, ([85] * 6 + [95] * 6 + [175] * 3, [2.0] * 4 + [2.4] * 2),
     {"angle_variance_deg2": 300 / 11, "mean_trans_deg": 175.0,
      "bond_distortion": 0.0078125, "axial_elongation_a": 0.4}),
    (lambda d, t: metrics.nac_fraction(d, t, distance_max_a=3.2, angle_range_deg=(90, 120)),
     ([3.0, 3.5, 2.9, np.nan], [100, 110, 150, 105]),
     {"fraction": 1 / 3, "n_nac": 1, "n_frames": 3}),
]


@pytest.mark.parametrize(("metric", "arguments", "expected"), POLYHEDRA)
def test_a_geometry_index_takes_its_ideal_values(metric, arguments, expected):
    assert metric(*arguments) == pytest.approx(expected, abs=1e-9)


@pytest.mark.parametrize(("metric", "arguments"), [
    (metrics.tau4, ([90] * 5,)),
    (metrics.tau5, ([90] * 9 + [np.nan],)),
    (metrics.octahedral_distortion, ([90] * 12 + [180] * 3, [2.0] * 5)),
    (lambda: metrics.free_energy_2d([0.5], [190.0], 300.0, y_is_polar_angle_deg=True), ()),
    (lambda: metrics.occupancy_2d([0.5], [190.0], y_is_polar_angle_deg=True), ()),
    (lambda: metrics.occupancy_2d([0.5, np.nan], [np.nan, 90.0]), ()),
    (metrics.proton_sharing_summary, ([2.6, np.nan], [np.nan, -0.4])),
])
def test_a_metric_refuses_values_that_are_not_its_geometry(metric, arguments):
    with pytest.raises(ValueError):
        metric(*arguments)


@pytest.mark.parametrize(("polar", "highest_kj_mol"), [(True, 0.0), (False, 5.055)])
def test_isotropic_directions_are_a_flat_free_energy_only_by_solid_angle(polar, highest_kj_mol):
    """Angles whose cosines are uniform lie flat under the solid-angle measure; under the
    bin width, the bins at the poles stand above the equator's by kT ln of their
    solid-angle ratio."""
    theta = np.degrees(np.arccos((np.arange(20000) + 0.5) / 10000 - 1))
    surface = metrics.free_energy_2d(
        np.tile([0.25, 0.75], len(theta)), np.repeat(theta, 2), 300.0, bins=(2, 12),
        x_range=(0, 1), y_range=(0, 180), y_is_polar_angle_deg=polar)
    assert np.nanmax(surface["pmf_kj_mol"]) == pytest.approx(highest_kj_mol, abs=0.05)


_UNIFORM = (np.arange(1200) + 0.5) / 1200

#: (the angles sampled, whether they are binned as a polar angle, the density of every
#: visited bin, the first and last angular edge in degrees)
OCCUPANCY = [
    (np.degrees(np.arccos(2 * _UNIFORM - 1)), True, 1.0, (180.0, 0.0)),
    (180 * _UNIFORM, False, 1 / 90, (0.0, 180.0)),
]


@pytest.mark.parametrize(("theta", "polar", "density", "ends"), OCCUPANCY)
def test_sampled_occupancy_is_flat_in_the_measure_its_bins_are_uniform_in(
        theta, polar, density, ends):
    """Angles uniform in their cosine fill bins uniform in the cosine equally, as angles
    uniform in degrees fill bins uniform in degrees; the half of ``x`` no sample visited
    holds no fraction and no density."""
    found = metrics.occupancy_2d(np.full(len(theta), 0.25), theta, bins=(2, 12),
                                 x_range=(0, 1), y_range=(0, 180), y_is_polar_angle_deg=polar)
    assert (found["n_samples"], found["counts"].tolist(), "cos_theta_edges" in found) == (
        1200, [[100.0] * 12, [0.0] * 12], polar)
    np.testing.assert_allclose(found["density"], [[density] * 12, [np.nan] * 12])
    np.testing.assert_allclose(found["fraction"], [[1 / 12] * 12, [np.nan] * 12])
    np.testing.assert_allclose(found["y_edges"][[0, -1]], ends, atol=1e-9)


#: (donor-acceptor distances, proton-sharing coordinates, the summary): a proton that stays
#: on its donor, one that transfers once through the midpoint, and one that returns
PROTON_SHARING = [
    ([2.8, 2.6, 2.7], [-0.5, -0.4, -0.6],
     {"n_frames": 3, "donor_side_fraction": 1.0, "acceptor_side_fraction": 0.0,
      "sign_changes": 0, "recrossings": 0, "r_da_min_a": 2.6, "r_da_median_a": 2.7,
      "delta_median_a": -0.5}),
    ([2.6, 2.4, 2.5, np.nan], [-0.4, 0.0, 0.3, 0.5],
     {"n_frames": 3, "donor_side_fraction": 1 / 3, "acceptor_side_fraction": 1 / 3,
      "sign_changes": 1, "recrossings": 0, "r_da_min_a": 2.4, "r_da_median_a": 2.5,
      "delta_median_a": 0.0}),
    ([2.5, 2.4, 2.6, 2.5], [-0.3, 0.2, 0.4, -0.1],
     {"n_frames": 4, "donor_side_fraction": 0.5, "acceptor_side_fraction": 0.5,
      "sign_changes": 2, "recrossings": 1, "r_da_min_a": 2.4, "r_da_median_a": 2.5,
      "delta_median_a": 0.05}),
]


@pytest.mark.parametrize(("r_da", "delta", "summary"), PROTON_SHARING)
def test_a_proton_sharing_summary_counts_transfers_and_returns(r_da, delta, summary):
    assert metrics.proton_sharing_summary(r_da, delta) == pytest.approx(summary)


def _starts(*rows):
    """Matched starts ``s1``, ``s2``, ... of ``(independence, a, b)``; an independence of
    None is left unstated."""
    return [{"start": f"s{i}", "a": a, "b": b,
             **({} if independence is None else {"independence": independence})}
            for i, (independence, a, b) in enumerate(rows, 1)]


_OWN = "independent_conformer"

#: (the matched starts, attempted, completed, the incomplete starts, independent starts,
#: each completed contrast, their mean, whether they agree in sign, the across-start
#: interval, which two independent conformers already give)
PAIRED_CONTRASTS = {
    "one_paired_start": (
        _starts((_OWN, 3.0, 1.0)), 1, 1, [], 1, [2.0], 2.0, True, None),
    "velocity_seeds_of_one_conformer": (
        _starts(*[("velocity_seed", a, 1.0) for a in (2.0, 3.0, 4.0)]),
        3, 3, [], 0, [1.0, 2.0, 3.0], 2.0, True, None),
    "two_opposing_conformers": (
        _starts((_OWN, 3.0, 1.0), ("independent_conformer", 1.0, 2.0)),
        2, 2, [], 2, [2.0, -1.0], 0.5, False,
        pytest.approx([0.5 - 19.0593, 0.5 + 19.0593], abs=1e-4)),
    # the velocity seed is in neither the mean nor the interval of the three conformers
    "three_agreeing_conformers": (
        _starts((_OWN, 2.0, 1.0), (_OWN, 3.0, 1.0), (_OWN, 4.0, 1.0),
                ("velocity_seed", 9.0, 1.0)),
        4, 4, [], 3, [1.0, 2.0, 3.0, 8.0], 2.0, True,
        pytest.approx([2.0 - 2.48414, 2.0 + 2.48414], abs=1e-4)),
    "failed_arms_stay_attempted": (
        _starts((_OWN, 3.0, 1.0), (_OWN, 2.0, None), (_OWN, np.nan, 1.0)),
        3, 1, ["s2", "s3"], 1, [2.0], 2.0, True, None),
    "an_unstated_start_is_no_independent_conformer": (
        _starts((None, 3.0, 1.0)), 1, 1, [], 0, [2.0], 2.0, True, None),
    "no_completed_pair": (
        _starts((_OWN, None, 1.0)), 1, 0, ["s1"], 0, [], None, False, None),
}


@pytest.mark.parametrize(
    ("starts", "attempted", "completed", "incomplete", "independent", "contrasts", "mean",
     "consistent", "interval"), PAIRED_CONTRASTS.values(), ids=PAIRED_CONTRASTS)
def test_paired_contrasts_give_an_interval_from_two_independent_conformers_on(
        starts, attempted, completed, incomplete, independent, contrasts, mean, consistent,
        interval):
    found = metrics.paired_contrasts(starts, "a", "b")
    assert (found["contrast"], found["attempted_starts"], found["completed_starts"],
            found["incomplete_starts"], found["independent_starts"],
            [p["contrast"] for p in found["per_start"]], found["mean_contrast"],
            found["consistent_direction"]) == (
        "a_minus_b", attempted, completed, incomplete, independent, contrasts, mean,
        consistent)
    assert found["across_start_interval"] == interval


#: a frozen candidate's evaluation as the study's context hands it to a script
CALIBRATION = {"event": "ev-scored", "selected_fit": "fit_001.r0",
               "topology": "bundle/cand.top", "unit": "kJ/mol/nm", "arrays": {
                   "parameter_shifts": {"label": ["charge C1 q"], "parent": [-0.1],
                                        "fitted": [-0.2]},
                   "final_force_residuals": {"label": ["all/all", "all/target_heavy"],
                                             "parent": [12.0, 10.0],
                                             "candidate": [10.0, 8.0]}}}


# (what the context holds of the calibration, the plot asked; the code the figure is
# refused with, the calibration plot the harness holds it to draw). The standard figure of
# the evaluation names it, cites the candidate's topology and states each array it drew
@pytest.mark.parametrize(("held", "plot", "found"), [
    (CALIBRATION, "parameter_shifts", ("", "parameter_shifts")),
    (CALIBRATION, "final_force_residuals", ("", "final_force_residuals")),
    (None, "parameter_shifts", ("CALIBRATION_NOT_EVALUATED", "")),
])
def test_a_calibration_figure_draws_the_evaluation_the_harness_holds_it_to(
        tmp_path, monkeypatch, held, plot, found):
    from myrmidon.core.artifacts import sha256_file
    from myrmidon.execution.scripts import figure_evidence

    monkeypatch.chdir(tmp_path)
    top = tmp_path / "bundle" / "cand.top"
    top.parent.mkdir()
    top.write_text("; candidate\n")
    calibration = {**held, "sha256": sha256_file(top)} if held else None
    (tmp_path / "_myrmidon_study.json").write_text(json.dumps(
        {"root": str(tmp_path), "study": "s", "calibration": calibration}))
    view = study_sdk.open(tmp_path / "_myrmidon_study.json")
    code = _refusal(lambda: view.plot_calibration(plot))
    drew = (figure_evidence(tmp_path, f"{plot}.png", {}, calibration).calibration
            if not code else "")
    assert (code, drew) == found


def test_the_spread_across_velocity_seeded_starts_is_reported_without_an_interval():
    starts = _starts(*[("velocity_seed", a, 1.0) for a in (2.0, 3.0, 4.0)])
    # each run's own error enters its start's difference in quadrature, where both arms
    # state one; it is no interval across the starts
    starts[0]["standard_error"] = {"a": 0.3, "b": 0.4}
    starts[1]["standard_error"] = {"a": 0.3}
    found = metrics.paired_contrasts(starts, "a", "b")
    assert [(p["within_run_standard_error"], p["without_standard_error"])
            for p in found["per_start"]] == [
        (pytest.approx(0.5), []), (None, ["b"]), (None, ["a", "b"])]
    assert found["across_start_interval"] is None
    assert found["start_independence"] == ["velocity_seed"]
    assert found["start_spread"] == {"n": 3, "mean": 2.0, "std": 1.0, "min": 1.0, "max": 3.0}
