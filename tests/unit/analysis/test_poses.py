"""A ligand pose's evidence: its local support in a map read in the frame the build placed it
in, and its released persistence compared over the ligand's chemical symmetry."""

import numpy as np
import pytest

from myrmidon.engines.gromacs.build import box_translation
from myrmidon_study import poses

mrcfile = pytest.importorskip("mrcfile")

#: an asymmetric six-atom ligand, Å
LIGAND = np.array([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [2.2, 1.2, 0.0], [3.6, 1.2, 0.3],
                   [1.4, 2.4, -0.2], [-0.8, -1.1, 0.4]])
ELEMENTS = ["C", "C", "N", "C", "O", "S"]
SIGMA = 0.9


def write_map(path, atoms, *, shape=(44, 40, 36), spacing=0.5, origin=(0, 0, 0),
              start=(0, 0, 0), order=(1, 2, 3), noise=0.0, fill=None):
    """A map of Gaussians at ``atoms`` computed here, independently of the scorer's gemmi
    density, written with its axes in ``order`` and placed by ``origin`` or ``start``."""
    corner = np.array(origin, float) if any(origin) else np.array(start) * spacing
    grid = np.stack(np.meshgrid(*(np.arange(n) for n in shape), indexing="ij"), -1)
    points = corner + grid * spacing
    values = sum(np.exp(-((points - a) ** 2).sum(-1) / (2 * SIGMA ** 2)) for a in atoms)
    values = values + noise * np.random.default_rng(0).normal(size=shape)
    if fill is not None:
        values[:] = fill
    data = np.transpose(values, [order[2] - 1, order[1] - 1, order[0] - 1])
    with mrcfile.new(path, overwrite=True) as mrc:
        mrc.set_data(data.astype(np.float32))
        h = mrc.header
        h.mapc, h.mapr, h.maps = order
        h.nxstart, h.nystart, h.nzstart = (start[order[0] - 1], start[order[1] - 1],
                                           start[order[2] - 1])
        h.mx, h.my, h.mz = shape
        h.cella = tuple(n * spacing for n in shape)
        h.origin = tuple(origin)
    return path


@pytest.mark.parametrize(("order", "origin", "start"), [
    ((1, 2, 3), (0, 0, 0), (0, 0, 0)),
    ((3, 1, 2), (-6.0, 4.5, 12.0), (0, 0, 0)),
    ((2, 3, 1), (0, 0, 0), (-12, 9, 24))])
def test_a_placed_pose_outscores_a_displaced_one_on_any_axis_order_and_origin(
        tmp_path, order, origin, start):
    corner = np.array(origin) if any(origin) else np.array(start) * 0.5
    placed = LIGAND + corner + [9.0, 8.0, 7.0]
    density = poses.read_map(write_map(tmp_path / "m.mrc", placed, order=order, origin=origin,
                                       start=start))
    peak = np.unravel_index(density.values.argmax(), density.values.shape)
    scores = poses.local_map_correlation(
        density, {"placed": (ELEMENTS, placed), "displaced": (ELEMENTS, placed + [1.5, 0, 0])},
        resolution_a=3.0, mask_radius_a=2.5)
    assert np.linalg.norm(density.positions(peak) - placed, axis=1).min() < 0.5
    assert density.provenance()["origin_from"] == ("origin" if any(origin) else "start")
    assert scores["placed"].correlation > 0.9
    assert scores["placed"].correlation - scores["displaced"].correlation > 0.2
    assert scores["placed"].voxels == scores["displaced"].voxels


@pytest.mark.parametrize(("sign", "supported"), [(-1, True), (1, False)])
def test_boxed_coordinates_enter_the_map_frame_by_the_published_shift_vector(
        tmp_path, sign, supported):
    """The build publishes map_shift_vector_nm = −Δr; moving the boxed atoms by it, and
    only by it, lands them on the density of the input frame."""
    placed = LIGAND + [9.0, 8.0, 7.0]
    density = poses.read_map(write_map(tmp_path / "m.mrc", placed))
    moved = np.array([0.31, -0.22, 0.4])

    def gro(path, xyz_nm):
        path.write_text(f"ligand\n{len(xyz_nm)}\n" + "".join(
            f"{1:5d}{'LIG':<5}{'X' + str(i):>5}{i + 1:5d}{x:8.3f}{y:8.3f}{z:8.3f}\n"
            for i, (x, y, z) in enumerate(xyz_nm)) + "   5.0   5.0   5.0\n")
        return path

    translation = box_translation(gro(tmp_path / "in.gro", placed / 10),
                                  gro(tmp_path / "boxed.gro", placed / 10 + moved))
    boxed_nm = placed / 10 + moved
    in_frame = poses.map_frame(boxed_nm, [sign * x for x in translation])
    score = poses.local_map_correlation(density, {"pose": (ELEMENTS, in_frame)},
                                        resolution_a=3.0, mask_radius_a=2.5)["pose"]
    assert np.allclose(in_frame, placed, atol=0.02) is supported
    assert (score.correlation is not None and score.correlation > 0.9) is supported


@pytest.mark.parametrize(("fill", "offset", "unavailable"), [
    (1.0, (9.0, 8.0, 7.0), "flat_map"),
    (np.nan, (9.0, 8.0, 7.0), "undefined_values"),
    (None, (0.5, 8.0, 7.0), "off_map")])
def test_a_score_without_support_on_the_grid_is_unavailable(tmp_path, fill, offset,
                                                            unavailable):
    placed = LIGAND + offset
    density = poses.read_map(write_map(tmp_path / "m.mrc", placed, fill=fill))
    scores = poses.local_map_correlation(density, {"A": (ELEMENTS, placed),
                                                   "B": (ELEMENTS, placed + [0, 1, 0])},
                                         resolution_a=3.0, mask_radius_a=2.5)
    assert {(s.correlation, s.unavailable) for s in scores.values()} == {(None, unavailable)}


def test_a_receptor_dominated_mask_reports_the_ligands_share_and_still_reads_the_ligand(
        tmp_path):
    placed = LIGAND + [9.0, 8.0, 7.0]
    receptor = np.concatenate([placed + d for d in ([0, 0, 1.8], [0, 0, -1.8], [0, 1.8, 0])])
    density = poses.read_map(write_map(tmp_path / "m.mrc", np.concatenate([placed, receptor]),
                                       noise=0.01))
    # the receptor beyond the mask, a periodic box's length away, adds nothing to it
    far = placed + [60.0, 0, 0]
    pocket = (ELEMENTS * 4, np.concatenate([receptor, far]))
    alone, = poses.local_map_correlation(density, {"A": (ELEMENTS, placed)}, resolution_a=3.0,
                                         mask_radius_a=2.5).values()
    held = poses.local_map_correlation(
        density, {"A": (ELEMENTS, placed), "B": (ELEMENTS, placed + [1.5, 0, 0])},
        resolution_a=3.0, mask_radius_a=2.5, receptor=pocket)
    unbounded, = poses.local_map_correlation(density, {"A": (ELEMENTS, placed)},
                                             resolution_a=3.0, mask_radius_a=2.5,
                                             receptor=(ELEMENTS, far)).values()
    assert alone.ligand_share == unbounded.ligand_share == pytest.approx(1.0)
    assert alone.correlation == pytest.approx(unbounded.correlation)
    assert held["A"].ligand_share < 0.5
    assert held["A"].correlation > held["B"].correlation


@pytest.mark.parametrize(("smiles", "exchanged", "displaced", "rmsd"), [
    ("CC(=O)[O-]", (0, 1, 3, 2), 0.0, 0.0),
    ("C[C@@H](O)[C@@H](C)O", (4, 3, 5, 1, 0, 2), 0.0, 0.0),
    ("C[C@@H](O)[C@H](C)O", (4, 3, 5, 1, 0, 2), 0.0, None),
    ("CS(=O)(=O)[O-]", (0, 1, 3, 4, 2), 0.0, 0.0),
    ("CC(=O)[O-]", (0, 1, 2, 3), 1.2, 1.2)])
def test_released_ligand_rmsd_fits_the_pocket_only_and_counts_only_chemical_symmetry(
        smiles, exchanged, displaced, rmsd):
    """A rigid motion of the whole site is no displacement; exchanging equivalent atoms
    is none either, unless the exchange inverts a stereocentre; a ligand moved in its pocket
    is displaced by exactly that move."""
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from scipy.spatial.transform import Rotation

    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    AllChem.EmbedMolecule(mol, randomSeed=7)
    mol = Chem.RemoveHs(mol)
    ligand = mol.GetConformer().GetPositions()
    pocket = np.random.default_rng(1).normal(scale=4.0, size=(8, 3))
    turn = Rotation.from_euler("xyz", [40, -25, 70], degrees=True).as_matrix()
    released = (ligand[list(exchanged)] + [displaced, 0, 0]) @ turn.T + [3.0, -1.0, 2.0]
    found, mapping = poses.ligand_rmsd(mol, pocket, ligand, pocket @ turn.T + [3.0, -1.0, 2.0],
                                       released)
    assert found > 0.3 if rmsd is None else found == pytest.approx(rmsd, abs=1e-6)
    assert mapping == (tuple(int(i) for i in np.argsort(exchanged)) if rmsd is not None
                       else tuple(range(len(ligand))))


@pytest.mark.parametrize(("smiles", "matches", "swapped"), [
    ("CO[P@](=O)([O-])OCC", 2, (0, 1, 2, 4, 3, 5, 6, 7)),
    ("CC[S@](=O)[O-]", 2, (0, 1, 2, 4, 3)),
    ("CO[P@](=S)([O-])OCC", 1, None),
    ("OC(=O)CCCC[C@@H]1SC[C@@H]2NC(=O)N[C@H]12", 2,
     (2, 1, 0, *range(3, 16)))])
def test_phosphodiester_and_sulfinate_oxygens_are_equivalent_while_chiral_phosphorus_stays_distinct(
        smiles, matches, swapped):
    """Terminal oxygens drawn on a stereocentre are one group, so exchanging them is no
    displacement; a centre whose terminal atoms differ in element keeps its configuration."""
    from rdkit import Chem
    from rdkit.Chem import AllChem

    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    AllChem.EmbedMolecule(mol, randomSeed=7)
    mol = Chem.RemoveHs(mol)
    ligand = mol.GetConformer().GetPositions()
    pocket = np.random.default_rng(2).normal(scale=4.0, size=(6, 3))
    assert len(poses.automorphisms(mol)) == matches
    if swapped is not None:
        found, mapping = poses.ligand_rmsd(mol, pocket, ligand, pocket, ligand[list(swapped)])
        assert (found, mapping) == (pytest.approx(0.0, abs=1e-9), swapped)
    with pytest.raises(ValueError):
        poses.ligand_rmsd(mol, pocket, ligand, pocket, ligand[:-1])


@pytest.mark.parametrize(("limit", "mappings"), [(12, None), (13, 12)])
def test_a_ligand_with_as_many_symmetry_mappings_as_are_enumerated_is_refused(
        monkeypatch, limit, mappings):
    """Benzene's ring maps onto itself 12 ways: an enumeration limit at that count refuses
    the molecule, as a minimum over a truncated set would overstate its RMSD."""
    from contextlib import nullcontext

    from rdkit import Chem

    monkeypatch.setattr(poses, "MAX_AUTOMORPHISMS", limit)
    poses._automorphisms.cache_clear()
    try:
        with nullcontext() if mappings else pytest.raises(ValueError):
            assert len(poses.automorphisms(Chem.MolFromSmiles("c1ccccc1"))) == mappings
    finally:
        poses._automorphisms.cache_clear()
