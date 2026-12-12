"""Evidence for a ligand pose: its local support in a density map, and how far it moves once
the density forces are released.

    from myrmidon_study import poses

    density = poses.read_map("emd_half_1.map")
    scores = poses.local_map_correlation(density, {"A": (elements, xyz_a), "B": ...},
                                         resolution_a=3.2, mask_radius_a=2.5)
    rmsd, mapping = poses.ligand_rmsd(mol, ref_pocket, ref_ligand, pocket, ligand)

Every candidate is scored on one grid over one mask, the union of every candidate's ligand
atoms, so their correlations compare. A map is read with ``mrcfile`` and its voxels placed
by the MRC2014 header: the file's axis order, its voxel size, and its origin, or where the
origin is zero its start indices times the voxel size (the rule ChimeraX displays it by).
Coordinates of a boxed system enter the map's frame by ``map_shift_vector_nm``, exactly as
GROMACS's density-guided-simulation-shift-vector moves them. Distances are in Å.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np

#: the Gaussian width of a calculated map per Å of resolution (ChimeraX ``molmap``'s default
#: sigmaFactor, 1/(π√2); Pettersen et al., doi:10.1002/pro.3943)
SIGMA_PER_RESOLUTION = 1 / (np.pi * np.sqrt(2))


#: the symmetry mappings of a ligand enumerated at most; a ligand with more is refused
MAX_AUTOMORPHISMS = 100_000


@dataclass(frozen=True)
class DensityMap:
    """A map's values on its grid, indexed ``[x, y, z]``, and where each voxel lies."""

    values: np.ndarray
    #: the position of ``values[0, 0, 0]``, Å
    origin_a: np.ndarray
    #: the voxel size along x, y and z, Å
    spacing_a: np.ndarray
    #: the header's mapc, mapr, maps: which of x (1), y (2), z (3) the file's columns, rows
    #: and sections run along
    axis_order: tuple[int, int, int]
    #: the header's start indices, along x, y and z
    start: tuple[int, int, int]
    #: what placed ``values[0, 0, 0]``: the header's ``origin`` or its ``start`` indices
    origin_from: str
    sha256: str

    def positions(self, index: np.ndarray) -> np.ndarray:
        """The positions, Å, of voxels given by their ``[x, y, z]`` indices."""
        return self.origin_a + np.asarray(index) * self.spacing_a

    def provenance(self) -> dict:
        """What a recorded score states of the map it was measured on."""
        return {"sha256": self.sha256, "shape": list(self.values.shape),
                "axis_order": list(self.axis_order), "start": list(self.start),
                "spacing_a": self.spacing_a.tolist(), "origin_a": self.origin_a.tolist(),
                "origin_from": self.origin_from}


def read_map(path: str | Path) -> DensityMap:
    """A CCP4/MRC map, its values reordered to ``[x, y, z]``. A cell that is not
    orthogonal is refused: its voxels are not placed by a spacing along each axis."""
    import mrcfile

    path = Path(path)
    with mrcfile.open(path, permissive=True) as mrc:
        header = mrc.header
        cell = mrc.header.cellb
        if not np.allclose([cell.alpha, cell.beta, cell.gamma], 90.0):
            raise ValueError(f"{path}: the cell's angles are {cell.alpha}, {cell.beta}, "
                             f"{cell.gamma}; only an orthogonal map is placed by its spacing")
        order = (int(header.mapc), int(header.mapr), int(header.maps))
        # the file's data runs [section, row, column]
        along = (order[2] - 1, order[1] - 1, order[0] - 1)
        values = np.transpose(np.asarray(mrc.data, dtype=np.float64),
                              [along.index(axis) for axis in range(3)])
        starts = (int(header.nxstart), int(header.nystart), int(header.nzstart))
        start = tuple(starts[order.index(axis + 1)] for axis in range(3))
        voxel = mrc.voxel_size
        spacing = np.array([voxel.x, voxel.y, voxel.z], dtype=np.float64)
        origin = np.array([header.origin.x, header.origin.y, header.origin.z], dtype=np.float64)
    if origin.any():
        origin_from = "origin"
    else:
        origin, origin_from = np.asarray(start) * spacing, "start"
    return DensityMap(values=values, origin_a=origin, spacing_a=spacing, axis_order=order,
                      start=start, origin_from=origin_from,
                      sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def map_frame(positions_nm, map_shift_vector_nm) -> np.ndarray:
    """Positions of a boxed system, nm, in the frame of the map it was fitted to, Å: each
    moved by the published ``map_shift_vector_nm`` (−Δr), as GROMACS moves them."""
    return 10.0 * (np.asarray(positions_nm, dtype=np.float64)
                   + np.asarray(map_shift_vector_nm, dtype=np.float64))


@dataclass(frozen=True)
class MapScore:
    """One candidate's local support: the Pearson correlation of the observed and the
    calculated density over the shared mask, or None with why it is unavailable:
    ``off_map`` (the mask leaves the map), ``too_few_voxels`` (it holds fewer than two),
    ``undefined_values`` (the observed map is not finite within it), ``flat_map`` (the
    observed map is flat within it) or ``flat_model`` (the calculated map is)."""

    correlation: float | None
    #: the share of the calculated density inside the mask that the ligand gives; a score
    #: whose share is small measures the receptor more than the pose
    ligand_share: float | None
    voxels: int
    unavailable: str = ""
    #: how the calculated density was made and the mask drawn: the calculator and its
    #: version, the resolution, the isotropic B of the blur and the mask radius
    model: Mapping = field(default_factory=dict)


def _b_iso(resolution_a: float) -> float:
    """The isotropic B, Å², of a Gaussian blur of σ = ``SIGMA_PER_RESOLUTION`` × resolution."""
    return float(8 * np.pi ** 2 * (SIGMA_PER_RESOLUTION * resolution_a) ** 2)


def calculated_density(density: DensityMap, elements: Sequence[str], positions_a,
                       *, resolution_a: float, box: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    """The electron-scattering density (gemmi ``DensityCalculatorE``) of atoms at
    ``positions_a``, blurred to ``resolution_a`` by an isotropic B of 8π²σ², σ =
    ``SIGMA_PER_RESOLUTION`` × resolution, on the voxels ``box`` (lowest, highest index
    along x, y, z) of ``density``'s grid."""
    import gemmi

    low, high = box
    shape = high - low + 1
    structure = gemmi.Structure()
    structure.cell = gemmi.UnitCell(*(shape * density.spacing_a), 90, 90, 90)
    structure.spacegroup_hm = "P 1"
    residue = gemmi.Residue()
    residue.name = "LIG"
    b_iso = _b_iso(resolution_a)
    corner = density.positions(low)
    for i, (element, xyz) in enumerate(zip(elements, np.asarray(positions_a), strict=True)):
        atom = gemmi.Atom()
        atom.name, atom.element = f"X{i}", gemmi.Element(element)
        atom.pos, atom.occ, atom.b_iso = gemmi.Position(*(xyz - corner)), 1.0, b_iso
        residue.add_atom(atom)
    chain = gemmi.Chain("A")
    chain.add_residue(residue)
    model = gemmi.Model("1")
    model.add_chain(chain)
    calculator = gemmi.DensityCalculatorE()
    calculator.d_min = resolution_a
    calculator.set_grid_cell_and_spacegroup(structure)
    calculator.initialize_grid()
    calculator.grid.set_size(*(int(n) for n in shape))
    calculator.grid.fill(0.0)
    calculator.add_model_density_to_grid(model)
    calculator.grid.symmetrize_sum()
    return np.array(calculator.grid, copy=True, dtype=np.float64)


def local_map_correlation(density: DensityMap,
                          candidates: Mapping[str, tuple[Sequence[str], np.ndarray]], *,
                          resolution_a: float, mask_radius_a: float,
                          receptor: tuple[Sequence[str], np.ndarray] | None = None,
                          mask_atoms=None) -> dict[str, MapScore]:
    """Each candidate's masked real-space correlation with ``density``: candidates map a
    name to the ligand's elements and positions in the map's frame (Å), and the mask is
    every voxel within ``mask_radius_a`` of any candidate's ligand atom, or of
    ``mask_atoms`` where given (a site's, so placements moved off it score on it too).
    ``receptor``'s atoms add to every calculated map, so a correlation reads the pose in its
    pocket and ``ligand_share`` says how much of it is the ligand's. A score is unavailable
    where the mask holds too few voxels, leaves the map, or the observed map is flat within
    it."""
    ligands = [np.atleast_2d(np.asarray(xyz, dtype=np.float64)) for _, xyz in candidates.values()]
    if not ligands or not all(len(xyz) for xyz in ligands):
        raise ValueError("every candidate needs ligand atoms to score")
    union = (np.concatenate(ligands) if mask_atoms is None
             else np.atleast_2d(np.asarray(mask_atoms, dtype=np.float64)))
    shape = np.array(density.values.shape)
    low = np.floor((union.min(axis=0) - mask_radius_a - density.origin_a) / density.spacing_a)
    high = np.ceil((union.max(axis=0) + mask_radius_a - density.origin_a) / density.spacing_a)
    outside = (low < 0).any() or (high > shape - 1).any()
    low, high = np.clip(low, 0, shape - 1).astype(int), np.clip(high, 0, shape - 1).astype(int)
    grid = np.stack(np.meshgrid(*(np.arange(a, b + 1) for a, b in zip(low, high, strict=True)),
                                indexing="ij"), axis=-1)
    points = density.positions(grid.reshape(-1, 3))
    from scipy.spatial import cKDTree

    near = cKDTree(union).query(points, distance_upper_bound=mask_radius_a)[0]
    mask = np.isfinite(near).reshape(grid.shape[:3])
    observed = density.values[low[0]:high[0] + 1, low[1]:high[1] + 1, low[2]:high[2] + 1][mask]
    voxels = int(mask.sum())
    import gemmi

    model_settings = {"calculator": "gemmi.DensityCalculatorE", "gemmi": gemmi.__version__,
                      "resolution_a": resolution_a, "b_iso_a2": _b_iso(resolution_a),
                      "mask_radius_a": mask_radius_a}
    reason = ("off_map" if outside else "too_few_voxels" if voxels < 2 else
              "undefined_values" if not np.isfinite(observed).all() else
              "flat_map" if np.ptp(observed) <= 1e-9 * max(
                  1.0, float(np.abs(observed).max())) else "")
    if reason:
        return {name: MapScore(None, None, voxels, reason, model_settings)
                for name in candidates}
    # the calculated density is laid on a periodic box padded past the mask by 4σ of its
    # blur and an atom's own width, so none of it wraps back into the mask
    pad = np.ceil((4 * SIGMA_PER_RESOLUTION * resolution_a + 2.0) / density.spacing_a).astype(int)
    box, crop = (low - pad, high + pad), tuple(slice(p, -p) for p in pad)

    lowest, highest = density.positions(box[0]), density.positions(box[1])

    def calculated(elements, xyz):
        # an atom outside the padded box would wrap into it: it reaches no masked voxel
        xyz = np.atleast_2d(np.asarray(xyz, dtype=np.float64))
        inside = ((xyz >= lowest) & (xyz <= highest)).all(axis=1)
        return calculated_density(density, [e for e, kept in zip(elements, inside, strict=True)
                                            if kept], xyz[inside], resolution_a=resolution_a,
                                  box=box)[crop][mask]

    background = calculated(*receptor) if receptor else 0.0
    scores = {}
    for name, (elements, xyz) in candidates.items():
        ligand = calculated(elements, xyz)
        model = ligand + background
        share = float(ligand.sum() / model.sum()) if model.sum() > 0 else None
        if np.ptp(model) <= 0:
            scores[name] = MapScore(None, share, voxels, "flat_model", model_settings)
            continue
        scores[name] = MapScore(float(np.corrcoef(observed, model)[0, 1]), share, voxels,
                                model=model_settings)
    return scores


def automorphisms(mol) -> tuple[tuple[int, ...], ...]:
    """Every mapping of an RDKit molecule's heavy atoms onto themselves that keeps each
    atom's element, each bond's order and each stereocentre's configuration. Terminal O or N
    atoms of one element on one centre, one of them double-bonded to it (a carboxylate's,
    a nitro group's, a sulfonate's or a phosphate's oxygens), count as one group whatever
    their drawn bond orders and charges, as RDKit's ``CalcRMS`` symmetrizes them; such a
    centre is no stereocentre once its terminal atoms are one group (a phosphodiester's
    phosphorus, a sulfinate's sulfur). Computed once per molecule graph."""
    from rdkit import Chem

    graph = Chem.Mol(mol)
    graph.RemoveAllConformers()
    return _automorphisms(graph.ToBinary())


@lru_cache(maxsize=64)
def _automorphisms(binary: bytes) -> tuple[tuple[int, ...], ...]:
    from rdkit import Chem

    query = Chem.RWMol(Chem.RemoveHs(Chem.Mol(binary), sanitize=False))
    for centre in query.GetAtoms():
        terminal = [b for b in centre.GetBonds() if b.GetOtherAtom(centre).GetDegree() == 1
                    and b.GetOtherAtom(centre).GetAtomicNum() in (7, 8)]
        for element in {b.GetOtherAtom(centre).GetAtomicNum() for b in terminal}:
            group = [b for b in terminal if b.GetOtherAtom(centre).GetAtomicNum() == element]
            if len(group) < 2 or all(b.GetBondType() != Chem.BondType.DOUBLE for b in group):
                continue
            centre.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
            for bond in group:
                bond.SetBondType(Chem.BondType.ONEANDAHALF)
                bond.GetOtherAtom(centre).SetFormalCharge(0)
    matches = query.GetSubstructMatches(query, uniquify=False, useChirality=True,
                                        maxMatches=MAX_AUTOMORPHISMS)
    if len(matches) >= MAX_AUTOMORPHISMS:
        raise ValueError(f"the ligand has {MAX_AUTOMORPHISMS} or more symmetry mappings; a "
                         "minimum over a truncated set would overstate its RMSD")
    return matches


def ligand_rmsd(mol, reference_pocket, reference_ligand, pocket, ligand,
                ) -> tuple[float, tuple[int, ...]]:
    """The heavy-atom RMSD, Å, of ``ligand`` from ``reference_ligand`` once ``pocket`` is
    superposed on ``reference_pocket`` (the ligand itself is never fitted), minimized over
    ``automorphisms(mol)``; with the mapping that gave it, ``mapping[i]`` the atom of
    ``ligand`` matched to atom ``i`` of the reference. Ligand rows follow ``mol``'s heavy
    atoms in order; pocket rows pair one to one."""
    from MDAnalysis.analysis.align import rotation_matrix

    heavy = sum(1 for atom in mol.GetAtoms() if atom.GetAtomicNum() > 1)
    if heavy != len(ligand) or heavy != len(reference_ligand):
        raise ValueError(f"the molecule has {heavy} heavy atoms, the ligand {len(ligand)} rows "
                         f"and its reference {len(reference_ligand)}")
    ref_pocket, mobile_pocket = (np.asarray(x, dtype=np.float64)
                                 for x in (reference_pocket, pocket))
    ref_centre, centre = ref_pocket.mean(axis=0), mobile_pocket.mean(axis=0)
    rotation, _ = rotation_matrix(mobile_pocket - centre, ref_pocket - ref_centre)
    moved = (np.asarray(ligand, dtype=np.float64) - centre) @ np.asarray(rotation).T + ref_centre
    return symmetric_rmsd(mol, reference_ligand, moved)


def symmetric_rmsd(mol, reference, positions) -> tuple[float, tuple[int, ...]]:
    """The heavy-atom RMSD, Å, of ``positions`` from ``reference`` as they lie (nothing is
    superposed), minimized over ``automorphisms(mol)``, with the mapping that gave it; rows
    follow ``mol``'s heavy atoms in order."""
    reference = np.asarray(reference, dtype=np.float64)
    positions = np.asarray(positions, dtype=np.float64)
    return min(((float(np.sqrt(((reference - positions[list(m)]) ** 2).sum(axis=1).mean())), m)
                for m in automorphisms(mol)), key=lambda found: found[0])


def heavy_atom_graph(elements: Sequence[str], positions_a):
    """An RDKit molecule of a ligand's heavy atoms in the order given, its bonds perceived
    from their distances in one pose (``positions_a``, Å; RDKit's ``DetermineConnectivity``)
    and no bond orders, for ``symmetric_rmsd`` where no bonded molecule is at hand. Its
    symmetry is its element graph's: two terminal atoms of one element on one centre are
    one group (a carboxylic acid's oxygens as a carboxylate's)."""
    from rdkit import Chem
    from rdkit.Chem import rdDetermineBonds
    from rdkit.Geometry import Point3D

    drawn = Chem.RWMol()
    conformer = Chem.Conformer(len(elements))
    for i, (element, xyz) in enumerate(zip(elements, np.asarray(positions_a, dtype=np.float64),
                                           strict=True)):
        drawn.AddAtom(Chem.Atom(element.capitalize()))
        conformer.SetAtomPosition(i, Point3D(*(float(x) for x in xyz)))
    drawn.AddConformer(conformer, assignId=True)
    mol = drawn.GetMol()
    rdDetermineBonds.DetermineConnectivity(mol)
    mol.UpdatePropertyCache(strict=False)
    return mol
