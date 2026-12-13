"""measure_trajectory on a run input its reader cannot take: measured with the atoms and bonds
its engine writes, as gmx trjconv -conect answered (tests/fixtures/gromacs/README.md)."""

import shutil
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

from myrmidon.analysis import trajectory
from myrmidon.analysis.trajectory import TrajectoryRequest, live_frame_window, measure_trajectory
from myrmidon.core.observable import Window
from myrmidon.core.tool import REGISTRY

FIXTURES = Path(__file__).parents[2] / "fixtures"


@pytest.fixture
def unreadable_run_input(ws_ctx, engine):
    """Lone acetone's structure, and a run input MDAnalysis cannot read beside it; trjconv
    answering with the molecule and its bonds."""
    stage = ws_ctx.workspace.stage("run")
    shutil.copy(FIXTURES / "acetone" / "acetone_alone.gro", stage / "conf.gro")
    (stage / "run.tpr").write_text("a run input newer than the reader knows\n")
    engine.answer("gromacs", "trjconv",
                  writes={"-o": FIXTURES / "gromacs" / "trjconv_conect_acetone_alone.pdb"})
    return ws_ctx


def _measured(ctx):
    return measure_trajectory(ctx, TrajectoryRequest(structure="01_run/run.tpr",
                                              trajectory="01_run/conf.gro", metric="rg",
                                              selection="resname ACT", unwrap=True))


def test_a_run_input_the_reader_cannot_take_is_measured_with_the_bonds_its_engine_writes(
        unreadable_run_input):
    obs = _measured(unreadable_run_input)
    assert (obs.ok, "TRAJECTORY_STRUCTURE_WRITTEN" in {f.id for f in obs.notes}) == (
        True, True)


mda = pytest.importorskip("MDAnalysis")

RIGID_GRO = """\
rigid body
    4
    1MOL      C    1   1.000   1.000   1.000
    1MOL      O    2   1.150   1.000   1.000
    1MOL      H    3   1.000   1.120   1.000
    1MOL      N    4   1.000   1.000   1.090
   5.00000   5.00000   5.00000
"""
PAIR_PDB = """\
CRYST1   20.000   20.000   20.000  90.00  90.00  90.00 P 1           1
ATOM      1  C1  MOL A   1       1.000   1.000   1.000  1.00  0.00           C
ATOM      2  C2  MOL A   1       3.000   1.000   1.000  1.00  0.00           C
CONECT    1    2
END
"""
PAIR_GRO = """\
pair without bonds
    2
    1MOL     C1    1   0.100   0.100   0.100
    1MOL     C2    2   0.300   0.100   0.100
   2.00000   2.00000   2.00000
"""


def _write_frames(path, structure, frames):
    """A trajectory of the given positions (Å), one frame per ps."""
    u = mda.Universe(str(structure))
    with mda.Writer(str(path), n_atoms=len(u.atoms)) as w:
        for i, positions in enumerate(frames):
            u.atoms.positions = positions
            u.trajectory.ts.time = float(i)
            w.write(u.atoms)


def _rigid_frames(structure, n=10):
    """The same body rotated about z by 20° per frame and carried 1 Å per frame along x."""
    base = mda.Universe(str(structure)).atoms.positions.copy()
    centre = base.mean(axis=0)
    frames = []
    for i in range(n):
        a = np.deg2rad(20.0 * i)
        rot = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
        frames.append((base - centre) @ rot.T + centre + np.array([float(i), 0.0, 0.0]))
    return frames


@pytest.fixture
def rigid(ws_ctx):
    stage = ws_ctx.workspace.stage("input")
    (stage / "rigid.gro").write_text(RIGID_GRO)
    _write_frames(stage / "rigid.trr", stage / "rigid.gro", _rigid_frames(stage / "rigid.gro"))
    return ws_ctx


def _values(found):
    """The values of a metric's time series."""
    return found.series[""].values


# (metric, extra parameters, axis, n_points, n_frames, has a final value)
RIGID = [
    ("rmsf", {}, "atom_index", 4, 10, False),
    ("rmsd", {}, "time_ps", 10, 10, True),
    ("rmsf", {"start_ps": 5}, "atom_index", 4, 5, False),
    ("rmsd", {"fit_selection": "name C O H", "reference_frame": 3}, "time_ps", 10, 10, True),
]


@pytest.mark.parametrize("metric,extra,axis,n_points,n_frames,has_final", RIGID)
def test_rigid_body_motion_is_not_internal_motion(rigid, metric, extra, axis, n_points,
                                                  n_frames, has_final):
    obs = measure_trajectory(rigid, TrajectoryRequest(**{
        "structure": "01_input/rigid.gro", "trajectory": "01_input/rigid.trr",
        "metric": metric, "selection": "all", **extra}))
    assert obs.ok, obs.summary
    largest = max(obs.series[""].values) if obs.series else obs.profile["max"]
    assert largest < 1e-3, f"{metric} sees motion in a rigid body: {largest} Å"
    assert (obs.axis, obs.n_points, obs.n_frames) == (axis, n_points, n_frames)
    assert bool(obs.series) is has_final
    assert obs.fit_selection == extra.get("fit_selection", "all")
    assert obs.reference.startswith(f"frame {extra.get('reference_frame', 0)}")
    assert any(t.startswith("superposition") for t in obs.transformations)
    if "start_ps" in extra:
        assert obs.time_window_ps == [5.0, 9.0]
    with np.load(rigid.workspace.root / obs.artifacts[0].path) as z:
        assert set(z.files) == {axis, metric} and len(z[metric]) == n_points


# (a trajectory property, its metric): a time series, a profile over atoms
DECLARED = [("rmsd", "rmsd"), ("radius_of_gyration", "rg"), ("rmsf", "rmsf")]


@pytest.mark.parametrize("name,metric", DECLARED)
def test_a_trajectory_quantity_is_found_as_declared(rigid, name, metric):
    """A series where the registry declares one, a profile where it declares that."""
    from myrmidon.analysis.observables import OBSERVABLES

    found = measure_trajectory(rigid, TrajectoryRequest(
        structure="01_input/rigid.gro", trajectory="01_input/rigid.trr", metric=metric,
        selection="all"))
    kind = "series" if found.series else "profile" if found.profile else "scalar"
    assert kind == OBSERVABLES[name].kind


def test_an_rmsd_from_an_external_reference_measures_its_displacement(rigid):
    """The reference holds the rigid body with its N half an ångström along z: superposed on
    C, O and H, every frame's N lies that far from it."""
    shifted = RIGID_GRO.replace("1.000   1.000   1.090", "1.000   1.000   1.140")
    (rigid.workspace.stage("input") / "shifted.gro").write_text(shifted)
    obs = measure_trajectory(rigid, TrajectoryRequest(
        structure="01_input/rigid.gro", trajectory="01_input/rigid.trr", metric="rmsd",
        selection="name N", fit_selection="name C O H",
        reference_structure="01_input/shifted.gro"))
    assert (min(_values(obs)), max(_values(obs))) == (pytest.approx(0.5, abs=1e-3),
                                          pytest.approx(0.5, abs=1e-3))


def _gro(atoms, box_nm=3.0):
    """A structure of named atoms at the positions given (Å), one residue, in a cubic box."""
    rows = [f"{1:5d}{'MOL':<5s}{name:>5s}{n + 1:5d}" + "".join(f"{v / 10:8.3f}" for v in xyz)
            for n, (name, xyz) in enumerate(atoms)]
    return "\n".join(["built", f"{len(atoms):5d}", *rows, f"{box_nm:10.5f}" * 3]) + "\n"


#: four equal masses 1 Å from their centre: a radius of gyration of 1 Å
SQUARE = [("C", (15 + dx, 15 + dy, 15.0)) for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))]
#: one atom, and six about it at 3.05 Å: every pair in the 3.0-3.2 Å bin of the 0.2 Å bins
SHELL = [("O", (15.0, 15.0, 15.0)),
         *[("C", tuple(15.0 + 3.05 * s * (axis == k) for k in range(3)))
           for axis in range(3) for s in (1, -1)]]
#: the rigid body's N, 0.5 Å either side of where it stands in alternate frames
RIGID = [(10.0, 10.0, 10.0), (11.5, 10.0, 10.0), (10.0, 11.2, 10.0), (10.0, 10.0, 10.9)]
SHAKEN = [np.array([*RIGID[:3], (10.0, 10.0, 10.9 + 0.5 * (-1) ** i)]) for i in range(10)]
#: g(r) of six atoms in a bin's shell, over their density in the 30 Å box
SHELL_HEIGHT = 27000.0 / (4.0 / 3.0 * np.pi * (3.2 ** 3 - 3.0 ** 3))

# (the structure built, the frames it moves through, the metric asked, its known answer:
# a series' extremes, a profile's summary):
# the radius of gyration of a square; the per-atom fluctuation of one atom shaken against
# three still ones it is superposed on; the peak of the rdf of a shell, where and how high
KNOWN = [
    (_gro(SQUARE), [], {"metric": "rg", "selection": "all"},
     {"min": 1.0, "max": 1.0}),
    (RIGID_GRO, SHAKEN, {"metric": "rmsf", "selection": "all", "fit_selection": "name C O H"},
     {"min": 0.0, "max": 0.5}),
    (_gro(SHELL), [], {"metric": "rdf", "selection": "name O", "selection2": "name C"},
     {"peak_position_a": 3.1, "peak_height": SHELL_HEIGHT}),
]


@pytest.mark.parametrize("structure,frames,asked,known", KNOWN)
def test_a_trajectory_metric_of_a_built_geometry_is_its_known_value(ws_ctx, structure, frames,
                                                                    asked, known):
    stage = ws_ctx.workspace.stage("input")
    (stage / "built.gro").write_text(structure)
    trajectory = "built.gro"
    if frames:
        _write_frames(stage / "built.trr", stage / "built.gro", frames)
        trajectory = "built.trr"
    obs = measure_trajectory(ws_ctx, TrajectoryRequest(
        structure="01_input/built.gro", trajectory=f"01_input/{trajectory}", **asked))
    held = obs.profile or {"min": min(_values(obs)), "max": max(_values(obs))}
    found = {k: held[k] for k in known}
    assert found == pytest.approx(known, abs=1e-3)


def _periodic(ws_ctx, structure: str, **unwrap):
    """The radius of gyration of two atoms 2 Å apart, one of them pushed across the box in
    the second frame, measured on ``structure``."""
    stage = ws_ctx.workspace.stage("input")
    (stage / "pair.pdb").write_text(PAIR_PDB)
    (stage / "pair.gro").write_text(PAIR_GRO)
    whole = np.array([[1.0, 1.0, 1.0], [3.0, 1.0, 1.0]])
    split = np.array([[1.0, 1.0, 1.0], [-17.0, 1.0, 1.0]])
    _write_frames(stage / "pair.trr", stage / "pair.pdb", [whole, split])
    return measure_trajectory(ws_ctx, TrajectoryRequest(**{
        "structure": f"01_input/{structure}", "trajectory": "01_input/pair.trr",
        "metric": "rg", "selection": "all", **unwrap}))


def test_bonded_molecules_are_unwrapped_across_the_box(ws_ctx):
    obs = _periodic(ws_ctx, "pair.pdb")
    assert float(np.mean(_values(obs))) == pytest.approx(1.0, abs=1e-6)


def test_a_request_not_to_unwrap_measures_the_molecule_as_the_box_split_it(ws_ctx):
    obs = _periodic(ws_ctx, "pair.pdb", unwrap=False)
    assert float(np.mean(_values(obs))) == pytest.approx(5.0, abs=1e-6)


def test_a_structure_without_bonds_is_measured_split_and_said(ws_ctx):
    obs = _periodic(ws_ctx, "pair.gro")
    assert (obs.ok, float(np.mean(_values(obs))), [f.id for f in obs.notes]) == (
        True, pytest.approx(5.0, abs=1e-6), ["TRAJECTORY_NOT_MADE_WHOLE"])


# (this trajectory's frames, the reference's, mean, reference mean): a pair is measured
# under the frame's box, so a pair the box split is measured across the boundary
WHOLE = np.array([[1.0, 1.0, 1.0], [3.0, 1.0, 1.0]])
SPLIT = np.array([[1.0, 1.0, 1.0], [-17.0, 1.0, 1.0]])
PAIR_FAR = np.array([[1.0, 1.0, 1.0], [4.0, 1.0, 1.0]])
PAIR_DISTANCES = [
    ([WHOLE, WHOLE], None, 2.0, None),
    ([WHOLE, SPLIT], None, 2.0, None),
    ([WHOLE, SPLIT], [PAIR_FAR, PAIR_FAR], 2.0, 3.0),
]


@pytest.mark.parametrize("frames,reference,mean,ref_mean", PAIR_DISTANCES)
def test_named_pairs_are_measured_under_the_box_and_against_a_reference(
        ws_ctx, frames, reference, mean, ref_mean):
    stage = ws_ctx.workspace.stage("input")
    (stage / "pair.pdb").write_text(PAIR_PDB)
    _write_frames(stage / "pair.trr", stage / "pair.pdb", frames)
    params = {"structure": "01_input/pair.pdb", "trajectory": "01_input/pair.trr",
              "metric": "pair_distance", "pairs": {"C1-C2": [1, 2]}}
    if reference is not None:
        _write_frames(stage / "ref.trr", stage / "pair.pdb", reference)
        params["reference"] = "01_input/ref.trr"
    obs = measure_trajectory(ws_ctx, TrajectoryRequest(**params))
    assert obs.ok, obs.summary
    assert obs.pairs["C1-C2"]["mean"] == pytest.approx(mean, abs=1e-4)
    assert obs.pairs["C1-C2"].get("reference_mean") == (
        None if ref_mean is None else pytest.approx(ref_mean, abs=1e-4))
    assert obs.mae == (None if ref_mean is None else pytest.approx(abs(mean - ref_mean),
                                                                    abs=1e-4))
    with np.load(ws_ctx.workspace.root / obs.artifacts[0].path) as z:
        assert [str(x) for x in z["pairs"]] == ["C1-C2"]
        assert z["pair_distance"].shape == (len(frames), 1)


def _write_live_frames(path, frames, *, first_step=0):
    from MDAnalysis.lib.formats.libmdaxdr import TRRFile, XTCFile

    trr = path.suffix == ".trr"
    box = np.diag([2.0, 2.0, 2.0]).astype(np.float32)
    with (TRRFile if trr else XTCFile)(str(path), "w") as writer:
        for i, frame in enumerate(frames, first_step):
            coords = frame / 10
            if trr:
                writer.write(coords, None, None, box, i * 10, i * 0.5, 0, len(frame))
            else:
                writer.write(coords, box, i * 10, i * 0.5)


@pytest.mark.parametrize("suffix,n_atoms", [(".trr", 2), (".xtc", 2), (".xtc", 12)])
def test_live_frame_window_keeps_complete_periodic_frames_and_retries_partial_tail(
    ws_ctx, suffix, n_atoms,
):
    stage = ws_ctx.workspace.stage("input")
    topology = stage / "pair.pdb"
    extra = "".join(
        f"ATOM  {i:5d}  C   MOL A   1       5.000   5.000   5.000  1.00  0.00           C\n"
        for i in range(3, n_atoms + 1)
    )
    topology.write_text(PAIR_PDB.replace("CONECT", extra + "CONECT"))

    def padded(frame):
        return np.vstack((frame, np.full((n_atoms - 2, 3), 5.0)))

    path = stage / f"live{suffix}"
    _write_live_frames(path, [padded(WHOLE), padded(PAIR_FAR)])
    prefix = path.read_bytes()
    extra_frame = stage / f"next{suffix}"
    _write_live_frames(extra_frame, [padded(SPLIT)], first_step=2)
    tail = extra_frame.read_bytes()
    pairs = {"pair": (1, 2)}

    path.write_bytes(tail[:3])
    waiting = live_frame_window(path, topology=topology, pairs={}, window=None, step_ps=None)
    assert (waiting["available"], waiting["pending"], waiting["count"]) == (False, True, 0)

    path.write_bytes(prefix + tail[:-3])
    files = set(stage.iterdir())
    waiting = live_frame_window(path, topology=topology, pairs=pairs, window=None, step_ps=None)
    assert (waiting["available"], waiting["pending"], waiting["steps"]) == (True, True, [0, 10])
    assert waiting["times_ps"] == [0.0, 0.5]
    assert waiting["values"]["pair"] == pytest.approx([2.0, 3.0], abs=1e-4)
    assert waiting["unit"] == "Å"
    assert waiting["source"]["end_byte"] == len(prefix)
    assert waiting["source"]["sample_digest"] == sha256(prefix).hexdigest()

    with path.open("ab") as stream:
        stream.write(tail[-3:])
    complete = live_frame_window(path, topology=topology, pairs=pairs,
                                 window=Window(last_ps=0.25), step_ps=0.02)
    assert (complete["pending"], complete["steps"], complete["times_ps"]) == (
        False, [10, 20], [0.2, 0.4])
    assert complete["source"]["end_byte"] == len(prefix + tail)
    assert path.read_bytes() == prefix + tail
    assert set(stage.iterdir()) == files

    collected = measure_trajectory(ws_ctx, TrajectoryRequest(
        structure="01_input/pair.pdb", trajectory=f"01_input/live{suffix}",
        metric="pair_distance", pairs=pairs))
    assert collected.ok
    assert complete["values"]["pair"] == pytest.approx(collected.series["pair"].values[1:])


@pytest.mark.parametrize("change", ["append", "replace", "rewrite_and_append", "truncate"])
def test_live_frame_window_rechecks_source_after_decoding(tmp_path, monkeypatch, change):
    topology = tmp_path / "pair.pdb"
    topology.write_text(PAIR_PDB)
    path = tmp_path / "pair.trr"
    _write_live_frames(path, [WHOLE, PAIR_FAR])
    prefix = path.read_bytes()
    next_frame = tmp_path / "next.trr"
    _write_live_frames(next_frame, [SPLIT], first_step=2)
    tail = next_frame.read_bytes()
    decode = trajectory._decode_live_frames

    def decode_then_change(*args, **kwargs):
        result = decode(*args, **kwargs)
        if change == "replace":
            next_frame.write_bytes(prefix + tail)
            next_frame.replace(path)
        elif change == "truncate":
            path.write_bytes(prefix[:len(prefix) // 2])
        else:
            with path.open("r+b") as stream:
                if change == "rewrite_and_append":
                    stream.seek(len(prefix) - 2)
                    stream.write(bytes([prefix[-2] ^ 1]))
                stream.seek(0, 2)
                stream.write(tail)
        return result

    monkeypatch.setattr(trajectory, "_decode_live_frames", decode_then_change)
    result = live_frame_window(path, topology=topology, pairs={}, window=None, step_ps=None)
    if change == "append":
        assert result["steps"] == [0, 10]
        assert result["source"]["sample_digest"] == sha256(prefix).hexdigest()
        assert result["source"]["end_byte"] == len(prefix)
        assert not result["pending"]
    else:
        assert (result["available"], result["steps"], result["source"]) == (False, [], None)


@pytest.mark.parametrize("suffix", [".trr", ".xtc"])
def test_live_frame_window_pages_from_verified_boundaries(tmp_path, monkeypatch, suffix):
    topology = tmp_path / "pair.pdb"
    topology.write_text(PAIR_PDB)
    path = tmp_path / f"pair{suffix}"
    _write_live_frames(path, [WHOLE, PAIR_FAR, SPLIT, WHOLE, PAIR_FAR, SPLIT])
    frame_bytes = path.stat().st_size // 6
    monkeypatch.setattr(trajectory, "_LIVE_BYTES", 3 * frame_bytes + 1)
    monkeypatch.setattr(trajectory, "_LIVE_FRAMES", 2)

    def read(**kwargs):
        return live_frame_window(path, topology=topology, pairs={}, window=None, step_ps=None,
                                 start_offset=frame_bytes, **kwargs)

    recent = read()
    assert (recent["steps"], recent["truncated"], recent["older_before_byte"]) == (
        [40, 50], True, 4 * frame_bytes)
    older = read(before_byte=recent["older_before_byte"])
    assert (older["steps"], older["truncated"], older["older_before_byte"]) == (
        [20, 30], True, 2 * frame_bytes)
    oldest = read(before_byte=older["older_before_byte"])
    assert (oldest["steps"], oldest["truncated"], oldest["older_before_byte"]) == (
        [10], False, None)
    assert not read(before_byte=oldest["source"]["end_byte"] - 1)["available"]
    selected = live_frame_window(path, topology=topology, pairs={}, window=Window(from_ps=2.25),
                                 step_ps=None)
    assert (selected["steps"], selected["truncated"]) == ([50], False)

    # The same adapter owns structure files, which have no live frame reader.
    structure = path.with_suffix(".gro")
    shutil.copyfile(path, structure)
    unsupported = live_frame_window(structure, topology=topology, pairs={},
                                    window=None, step_ps=None)
    assert (unsupported["available"], unsupported["steps"]) == (False, [])

    topology.write_text(FOUR_PDB)
    assert not read()["available"]


FOUR_PDB = """\
CRYST1   20.000   20.000   20.000  90.00  90.00  90.00 P 1           1
ATOM      1  C1  MOL A   1       3.000   3.000   1.000  1.00  0.00           C
ATOM      2  C2  MOL A   1       1.000   1.000   1.000  1.00  0.00           C
ATOM      3  C3  MOL A   1       1.000   3.000   1.000  1.00  0.00           C
ATOM      4  C4  MOL A   1       1.000   3.000   3.000  1.00  0.00           C
END
"""
FOUR = np.array([[3.0, 3.0, 1.0], [1.0, 1.0, 1.0], [1.0, 3.0, 1.0], [1.0, 3.0, 3.0]])
#: the first atom carried to its periodic image: unwrapped, the angle would read 83.7° and
#: the dihedral's sign flip
FOUR_SPLIT = FOUR - [[20.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]


@pytest.mark.parametrize("metric,field,atoms,value", [
    ("bond_angle", "angles", [1, 2, 3], 45.0),
    ("dihedral", "dihedrals", [1, 2, 3, 4], -90.0),
])
def test_bond_angle_and_dihedral_series_under_periodic_box(ws_ctx, metric, field, atoms,
                                                           value):
    stage = ws_ctx.workspace.stage("input")
    (stage / "four.pdb").write_text(FOUR_PDB)
    _write_frames(stage / "four.trr", stage / "four.pdb", [FOUR, FOUR_SPLIT])
    obs = measure_trajectory(ws_ctx, TrajectoryRequest(
        structure="01_input/four.pdb", trajectory="01_input/four.trr", metric=metric,
        **{field: {"x": atoms}}))
    assert obs.ok, obs.summary
    assert obs.series["x"].values == pytest.approx([value, value], abs=1e-3)
    with np.load(ws_ctx.workspace.root / obs.series_file) as z:
        assert z[metric].shape == (2, 1)


#: a serine's hydroxyl and a ligand's carbonyl oxygen, the O–H bond in CONECT records
HBOND_PDB = """\
CRYST1   20.000   20.000   20.000  90.00  90.00  90.00 P 1           1
ATOM      1  OG  SER A   1       1.000   1.000   1.000  1.00  0.00           O
ATOM      2  HG  SER A   1       1.960   1.000   1.000  1.00  0.00           H
HETATM    3  O1  LIG A   2       3.800   1.000   1.000  1.00  0.00           O
CONECT    1    2
END
"""
#: bonded at 2.8 Å, apart at 4.5 Å, bonded again across the box's boundary
BONDED = np.array([[1.0, 1.0, 1.0], [1.96, 1.0, 1.0], [3.8, 1.0, 1.0]])
APART = np.array([[1.0, 1.0, 1.0], [1.96, 1.0, 1.0], [5.5, 1.0, 1.0]])
ACROSS_BOX = BONDED - [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [20.0, 0.0, 0.0]]


# (the selections, the donor–acceptor cutoff, the count per frame, the bonds found): between
# the two either way round, within one selection holding both, none within a shorter cutoff
@pytest.mark.parametrize("selection,selection2,cutoff,counts,bonds", [
    ("index 0:1 and not name H*", "index 2", None, [1, 0, 1], 1),
    ("index 2", "index 0:1 and not name H*", None, [1, 0, 1], 1),
    ("not name H*", "", None, [1, 0, 1], 1),
    ("not name H*", "", 2.5, [0, 0, 0], 0),
])
def test_hydrogen_bonds_reports_series_and_deposited_occupancy_table(
        ws_ctx, selection, selection2, cutoff, counts, bonds):
    from myrmidon.engines.structure.prepare import save_residue_map

    stage = ws_ctx.workspace.stage("input")
    (stage / "hb.pdb").write_text(HBOND_PDB)
    save_residue_map(ws_ctx.workspace.root, {1: "A:SER195"})
    _write_frames(stage / "hb.trr", stage / "hb.pdb", [BONDED, APART, ACROSS_BOX])
    obs = measure_trajectory(ws_ctx, TrajectoryRequest(
        structure="01_input/hb.pdb", trajectory="01_input/hb.trr", metric="hydrogen_bonds",
        selection=selection, selection2=selection2, cutoff_angstrom=cutoff))
    assert obs.ok, obs.summary
    assert (obs.series[""].values, len(obs.hbonds)) == (counts, bonds)
    assert [(b["donor"]["residue"], b["donor"]["name"], b["hydrogen"]["serial"],
             b["acceptor"]["serial"], b["occupancy"], b["mean_da_angstrom"],
             b["mean_ha_angstrom"], b["mean_dha_deg"]) for b in obs.hbonds] == [
        ("A:SER195", "OG", 2, 3, 0.6667, 2.8, 1.84, 180.0)][:bonds]


def test_hydrogen_bonds_refuses_bondless_structure(ws_ctx):
    stage = ws_ctx.workspace.stage("input")
    (stage / "hb.gro").write_text("no bonds\n    3\n    1SER     OG    1   0.100   0.100   0.100\n"
                                  "    1SER     HG    2   0.196   0.100   0.100\n"
                                  "    2LIG     O1    3   0.380   0.100   0.100\n"
                                  "   2.00000   2.00000   2.00000\n")
    obs = measure_trajectory(ws_ctx, TrajectoryRequest(
        structure="01_input/hb.gro", trajectory="01_input/hb.gro", metric="hydrogen_bonds",
        selection="all"))
    assert (obs.ok, obs.code) == (False, "MEASURE_TOPOLOGY_BONDS_REQUIRED")


#: a magnesium ion at the box's edge and six waters (their oxygens), the waters' residue
#: numbers repeating as a large solvent's wrap
SHELL_PDB = ("CRYST1   20.000   20.000   20.000  90.00  90.00  90.00 P 1           1\n"
             "HETATM    1 MG    MG A   1       1.000  10.000  10.000  1.00  0.00          MG\n"
             + "".join(f"HETATM{i + 2:5d}  OW  SOL A{2 + i % 2:4d}       0.000   0.000   0.000"
                       "  1.00  0.00           O\n" for i in range(6)) + "END\n")
#: the six positions of an octahedral first shell, 2.1 Å out, one across the box's boundary
OCTAHEDRON = np.array([[1.0, 10.0, 10.0], [3.1, 10.0, 10.0], [18.9, 10.0, 10.0],
                       [1.0, 12.1, 10.0], [1.0, 7.9, 10.0], [1.0, 10.0, 12.1],
                       [1.0, 10.0, 7.9]])
#: the waters 6 Å further out, the ion where it was
FAR = OCTAHEDRON + np.array([[0.0, 0.0, 0.0]] + [[0.0, 6.0, 0.0]] * 6)
#: the first three waters in the shell, then the last three
HALF = np.vstack([OCTAHEDRON[:4], FAR[4:]])
OTHER_HALF = np.vstack([FAR[:4], OCTAHEDRON[4:]])


# (the frames, the count per frame, distinct coordinators, the occupancy of each): a locked
# octahedral shell, and one whose waters exchange three by three
@pytest.mark.parametrize("frames,counts,unique,occupancy", [
    ([OCTAHEDRON] * 4, [6, 6, 6, 6], 6, [1.0] * 6),
    ([HALF, OTHER_HALF] * 2, [3, 3, 3, 3], 6, [0.5] * 6),
])
def test_coordination_number_distinguishes_locked_shell_from_solvent_exchange(
        ws_ctx, frames, counts, unique, occupancy):
    stage = ws_ctx.workspace.stage("input")
    (stage / "shell.pdb").write_text(SHELL_PDB)
    _write_frames(stage / "shell.trr", stage / "shell.pdb", frames)
    obs = measure_trajectory(ws_ctx, TrajectoryRequest(
        structure="01_input/shell.pdb", trajectory="01_input/shell.trr",
        metric="coordination_number", selection="resname MG", selection2="resname SOL",
        cutoff_angstrom=3.0))
    assert obs.ok, obs.summary
    assert (obs.series[""].values, obs.unique_coordinators,
            [c["occupancy"] for c in obs.coordinators]) == (counts, unique, occupancy)


#: a magnesium ion, an aspartate's backbone nitrogen and two carboxylate oxygens, a water
DONOR_PDB = ("CRYST1   20.000   20.000   20.000  90.00  90.00  90.00 P 1           1\n"
             + "".join(f"HETATM{i:5d} {name:<4s} {res:3s} A{resid:4d}    {0.0:8.3f}{0.0:8.3f}"
                       f"{0.0:8.3f}  1.00  0.00          {element:>2s}\n"
                       for i, (name, res, resid, element) in enumerate(
                           [("MG", "MG", 1, "MG"), (" N", "ASP", 57, "N"),
                            (" OD1", "ASP", 57, "O"), (" OD2", "ASP", 57, "O"),
                            (" OW", "SOL", 2, "O")], 1)) + "END\n")
#: each atom 2.1-2.5 Å from the ion (the water across the box's boundary) or 6-9 Å out
NEAR = {1: (1.0, 12.5, 10.0), 2: (3.1, 10.0, 10.0), 3: (1.0, 7.9, 10.0), 4: (18.9, 10.0, 10.0)}
AWAY = {1: (1.0, 16.0, 10.0), 2: (7.0, 10.0, 10.0), 3: (1.0, 4.0, 10.0), 4: (10.0, 10.0, 10.0)}
#: the atoms near the ion in each frame: N and the water in three of four, each oxygen in two
DONOR_FRAMES = [np.array([(1.0, 10.0, 10.0)] + [NEAR[k] if k in near else AWAY[k]
                                                 for k in (1, 2, 3, 4)])
                for near in ({1, 2, 4}, {1, 3}, {1, 2, 3, 4}, {4})]


# (the candidates' element, a donor's identity, each donor with its occupancy, most first):
# the oxygens alone; every polar atom, the nitrogen with them; each residue copy of oxygens,
# the aspartate's two held in three frames between them
@pytest.mark.parametrize("element,identity,occupancy", [
    ("O", "atom", [("SOL2:OW", 0.75), ("A:ASP57:OD1", 0.5), ("A:ASP57:OD2", 0.5)]),
    (None, "atom", [("A:ASP57:N", 0.75), ("SOL2:OW", 0.75), ("A:ASP57:OD1", 0.5),
                    ("A:ASP57:OD2", 0.5)]),
    ("O", "residue", [("A:ASP57", 0.75), ("SOL2", 0.75)]),
])
def test_donor_occupancy_is_the_fraction_of_frames_each_donor_binds_under_the_box(
        ws_ctx, element, identity, occupancy):
    from myrmidon.engines.structure.prepare import save_residue_map

    stage = ws_ctx.workspace.stage("input")
    (stage / "donors.pdb").write_text(DONOR_PDB)
    save_residue_map(ws_ctx.workspace.root, {57: "A:ASP57"})
    _write_frames(stage / "donors.trr", stage / "donors.pdb", DONOR_FRAMES)
    obs = measure_trajectory(ws_ctx, TrajectoryRequest(
        structure="01_input/donors.pdb", trajectory="01_input/donors.trr",
        metric="donor_occupancy", selection="resname MG", selection2="not resname MG",
        cutoff_angstrom=3.0, element=element, identity=identity))
    assert obs.ok, obs.summary
    assert ([(label, float(np.mean(s.values))) for label, s in obs.series.items()],
            [d["occupancy"] for d in obs.donors]) == (occupancy, [o for _, o in occupancy])


def test_frames_written_as_one_trajectory_keep_the_order_asked(rigid):
    """The k-th frame of the written trajectory is the k-th index asked for."""
    obs = REGISTRY.call("snapshot_select", rigid, {
        "structure": "01_input/rigid.gro", "trajectory": "01_input/rigid.trr",
        "frames": [7, 2, 5], "output": "trajectory"})
    assert obs.ok, obs.summary
    assert [a.role for a in obs.artifacts] == ["trajectory", "snapshot"]
    u = mda.Universe(str(rigid.workspace.root / "01_input/rigid.gro"),
                     str(rigid.workspace.root / obs.artifacts[0].path))
    assert [ts.time for ts in u.trajectory] == [7.0, 2.0, 5.0]


def test_mindist_reports_minimum_and_contacts_maps_deposited_residues(ws_ctx):
    from myrmidon.engines.structure.prepare import save_residue_map

    stage = ws_ctx.workspace.stage("input")
    (stage / "pair.pdb").write_text(PAIR_PDB)
    save_residue_map(ws_ctx.workspace.root, {1: "A:MET189A"})
    f1 = np.array([[1.0, 1.0, 1.0], [3.5, 1.0, 1.0]])  # 2.5 A
    f2 = np.array([[1.0, 1.0, 1.0], [2.8, 1.0, 1.0]])  # 1.8 A
    _write_frames(stage / "pair.trr", stage / "pair.pdb", [f1, f2])

    md = measure_trajectory(ws_ctx, TrajectoryRequest(**{
        "structure": "01_input/pair.pdb", "trajectory": "01_input/pair.trr",
        "metric": "mindist", "selection": "name C1", "selection2": "name C2"}))
    assert md.ok, md.summary
    assert min(_values(md)) == pytest.approx(1.8, abs=1e-3)
    assert md.min_time_ps == 1.0
    assert max(_values(md)) == pytest.approx(2.5, abs=1e-3)

    ct = measure_trajectory(ws_ctx, TrajectoryRequest(**{
        "structure": "01_input/pair.pdb", "trajectory": "01_input/pair.trr",
        "metric": "contacts", "selection": "name C1", "selection2": "name C2",
        "cutoff_angstrom": 3.0}))
    assert ct.ok, ct.summary
    assert len(ct.contacts) == 1
    assert ct.contacts[0]["resid"] == 1
    assert ct.contacts[0]["deposited"] == "A:MET189A"
    assert ct.contacts[0]["contact_fraction"] == 1.0
    assert ct.contacts[0]["min_distance_angstrom"] == pytest.approx(1.8, abs=1e-3)


TRIO_PDB = """\
CRYST1   20.000   20.000   20.000  90.00  90.00  90.00 P 1           1
ATOM      1  C1  MOL A   1       1.000   1.000   1.000  1.00  0.00           C
ATOM      2  H1  MOL A   1       1.900   1.000   1.000  1.00  0.00           H
ATOM      3  C2  LIG A   2       3.500   1.000   1.000  1.00  0.00           C
ATOM      4  H2  LIG A   2       4.400   1.000   1.000  1.00  0.00           H
END
"""

# (the two selections, whether they treat hydrogens differently): a distance from every atom
# of one side to the heavy atoms of the other reads in the hydrogens each side holds
SELECTION_PAIRS = [
    ("resname MOL", "resname LIG and not name H*", True),
    ("resname LIG and not name H*", "resname MOL", True),
    ("resname MOL and not name H*", "resname LIG and not name H*", False),
    ("resname MOL", "resname LIG", False),
]


@pytest.mark.parametrize("first,second,mixed", SELECTION_PAIRS)
def test_a_distance_states_the_hydrogens_each_selection_holds(ws_ctx, first, second, mixed):
    stage = ws_ctx.workspace.stage("input")
    (stage / "trio.pdb").write_text(TRIO_PDB)
    frame = mda.Universe(str(stage / "trio.pdb")).atoms.positions.copy()
    _write_frames(stage / "trio.trr", stage / "trio.pdb", [frame, frame])
    obs = measure_trajectory(ws_ctx, TrajectoryRequest(**{
        "structure": "01_input/trio.pdb", "trajectory": "01_input/trio.trr",
        "metric": "mindist", "selection": first, "selection2": second}))
    assert obs.ok, obs.summary
    assert repr(second) in obs.summary  # both selections are named
    held, carried = obs.selection_hydrogens, obs.residue_hydrogens
    assert carried == [1, 1]
    assert (0 in held and max(held) > 0) is mixed


CHAIN_PDB = """\
CRYST1   20.000   20.000   20.000  90.00  90.00  90.00 P 1           1
ATOM      1  C1  MOL A   1       1.000   1.000   1.000  1.00  0.00           C
ATOM      2  C2  MOL A   1       2.500   1.000   1.000  1.00  0.00           C
ATOM      3  C3  MOL A   1       4.000   1.000   1.000  1.00  0.00           C
ATOM      4  C4  MOL A   1       4.000   2.500   1.000  1.00  0.00           C
CONECT    1    2
CONECT    2    3
CONECT    3    4
END
"""


def test_an_rmsd_fitted_on_part_of_a_molecule_unwraps_the_molecule(ws_ctx):
    """A fit on atoms that are not contiguous by themselves — a pocket's backbone inside a
    protein — is made whole with the molecule it belongs to, not refused with a traceback."""
    stage = ws_ctx.workspace.stage("input")
    (stage / "chain.pdb").write_text(CHAIN_PDB)
    frame = mda.Universe(str(stage / "chain.pdb")).atoms.positions.copy()
    _write_frames(stage / "chain.trr", stage / "chain.pdb", [frame, frame + 0.5])
    obs = measure_trajectory(ws_ctx, TrajectoryRequest(**{
        "structure": "01_input/chain.pdb", "trajectory": "01_input/chain.trr",
        "metric": "rmsd", "selection": "name C4", "fit_selection": "name C1 C3",
        "unwrap": True}))
    assert obs.ok, obs.summary
    assert max(_values(obs)) == pytest.approx(0.0, abs=1e-3)  # a rigid shift fits away


POCKET_PDB = """\
CRYST1   10.000   10.000   10.000  90.00  90.00  90.00 P 1           1
ATOM      1  C1  PRO A   1       1.000   5.000   5.000  1.00  0.00           C
ATOM      2  C2  PRO A   1       2.500   5.000   5.000  1.00  0.00           C
ATOM      3  C3  PRO A   1       4.000   5.000   5.000  1.00  0.00           C
ATOM      4  C4  PRO A   1       4.000   6.500   5.000  1.00  0.00           C
ATOM      5  O1  LIG B   2       2.500   3.500   5.000  1.00  0.00           O
ATOM      6  O2  LIG B   2       3.500   3.000   5.000  1.00  0.00           O
CONECT    1    2
CONECT    2    3
CONECT    3    4
CONECT    5    6
END
"""


def test_a_ligand_rmsd_fitted_on_its_pocket_survives_the_box_edge(ws_ctx):
    """The complex moves rigidly across the box and is wrapped atom by atom, splitting the
    protein and parting the ligand from its pocket: fitted on the pocket, the ligand has not
    moved, and its RMSD says so."""
    stage = ws_ctx.workspace.stage("input")
    (stage / "pocket.pdb").write_text(POCKET_PDB)
    p0 = mda.Universe(str(stage / "pocket.pdb")).atoms.positions.copy()
    _write_frames(stage / "pocket.trr", stage / "pocket.pdb", [p0, (p0 + [7.5, 0, 0]) % 10.0])
    obs = measure_trajectory(ws_ctx, TrajectoryRequest(**{
        "structure": "01_input/pocket.pdb", "trajectory": "01_input/pocket.trr",
        "metric": "rmsd", "selection": "resname LIG", "fit_selection": "name C1 C3",
        "unwrap": True}))
    assert obs.ok, obs.summary
    assert max(_values(obs)) == pytest.approx(0.0, abs=1e-2)


def test_measurement_keeps_unread_bonded_conversion_evidence(ws_ctx):
    stage = ws_ctx.workspace.stage("run")
    (stage / "run.tpr").write_text("unreadable run input\n")
    (stage / "conf.gro").write_text("structure\ninvalid\n")
    result = _measured(ws_ctx)
    assert [(f.id, f.details["section"]) for f in result.notes] == [
        ("READER_DATA_UNREAD", "atom_count")]


def test_contacts_preserve_unread_deposit_map(ws_ctx):
    from myrmidon.engines.structure.prepare import RESIDUE_MAP_FILE

    stage = ws_ctx.workspace.stage("input")
    (stage / "pair.pdb").write_text(PAIR_PDB)
    _write_frames(stage / "pair.trr", stage / "pair.pdb",
                  [np.array([[1., 1., 1.], [2., 1., 1.]])])
    source = ws_ctx.workspace.root / RESIDUE_MAP_FILE
    source.parent.mkdir(exist_ok=True)
    source.write_text("[]")
    obs = measure_trajectory(ws_ctx, TrajectoryRequest(
        structure="01_input/pair.pdb", trajectory="01_input/pair.trr", metric="contacts",
        selection="name C1", selection2="name C2"))
    assert obs.ok
    assert obs.contacts
    assert obs.notes[0].details["file"] == str(source)


@pytest.mark.parametrize("combine,pairs,label,value", [
    ("difference", {"a": [1, 3], "b": [1, 2]}, "pair_difference", 2.0 - 8 ** 0.5),
    ("minimum", {"a": [1, 2], "b": [1, 3], "c": [3, 4]}, "pair_minimum", 2.0),
    ("difference", {"a": [1, 3]}, None, None),
])
def test_named_pairs_combine_into_one_series_per_frame(ws_ctx, combine, pairs, label, value):
    stage = ws_ctx.workspace.stage("input")
    (stage / "four.pdb").write_text(FOUR_PDB)
    _write_frames(stage / "four.trr", stage / "four.pdb", [FOUR, FOUR])
    obs = measure_trajectory(ws_ctx, TrajectoryRequest(
        structure="01_input/four.pdb", trajectory="01_input/four.trr", metric="pair_distance",
        pairs=pairs, combine=combine))
    assert obs.ok == (label is not None)
    if label:
        assert {k: v.values for k, v in obs.series.items()} == {
            label: [pytest.approx(value, abs=1e-4)] * 2}
