"""Pocket-relative and map-frame motion reconstructed from frozen coordinate files."""

from itertools import combinations

import numpy as np

from myrmidon.workflows.ligand_placement.density import Sources


def rmsd(molecule, reference, mobile):
    """Minimum heavy-atom RMSD in Å without fitting the ligand to itself."""
    from rdkit import Chem
    from rdkit.Chem.rdMolAlign import CalcRMS

    def conformer(xyz):
        mol = Chem.RemoveHs(molecule, sanitize=False)
        mol.RemoveAllConformers()
        conf = Chem.Conformer(mol.GetNumAtoms())
        conf.SetPositions(np.ascontiguousarray(xyz, dtype=float))
        mol.AddConformer(conf)
        return mol

    return float(CalcRMS(conformer(mobile), conformer(reference)))


def superpose(reference, mobile, ligand):
    """Carry the ligand with the least-squares rotation and translation of the pocket."""
    from scipy.spatial.transform import Rotation

    x = reference - reference.mean(0)
    y = mobile - mobile.mean(0)
    if min(np.linalg.matrix_rank(x), np.linalg.matrix_rank(y)) < 2:
        raise ValueError("collinear pocket atoms")
    rotation, _ = Rotation.align_vectors(x, y)
    return rotation.apply(ligand - mobile.mean(0)) + reference.mean(0)


def _whole(xyz, box, binding):
    from MDAnalysis.lib.distances import minimize_vectors

    pocket = xyz[binding["alignment"]]
    ligand = xyz[binding["ligand"]]
    if box is not None:
        pocket = pocket[0] + minimize_vectors(pocket - pocket[0], box)
        ligand = ligand[0] + minimize_vectors(ligand - ligand[0], box)
        delta = ligand.mean(0) - pocket.mean(0)
        ligand += minimize_vectors(delta[None], box)[0] - delta
    return pocket, ligand


def compare(molecule, reference, frame, binding):
    """Measure one release frame against its parent in the same box-to-map transform."""
    from MDAnalysis.lib.distances import calc_bonds

    xyz, box = frame
    ids = binding["ligand"]
    distances = {name: {key: float(calc_bonds(xyz[i], xyz[j], box=box))
                        for key, (i, j) in pairs.items()}
                 for name, pairs in binding["pairs"].items()}
    row = {"map_displacement_a": rmsd(molecule, reference[0][ids], xyz[ids]),
           "distances_a": distances, "pocket_rmsd_a": None}
    if not binding["alignment"]:
        return row | {"missing": "alignment_atoms"}
    pocket, initial = _whole(*reference, binding)
    mobile, ligand = _whole(*frame, binding)
    try:
        moved = superpose(pocket, mobile, ligand)
    except ValueError as exc:
        return row | {"missing": str(exc)}
    return row | {"pocket_rmsd_a": rmsd(molecule, initial, moved)}


def motion(ws, *, molecule=None):
    """Reconstruct endpoint separations and the same release windows as the density audit."""
    from rdkit import Chem

    source = Sources(ws)
    state = source.spec.system.states[source.spec.ligand]
    if molecule is None:
        if not state.smiles:
            raise ValueError("supply the declared heavy-atom graph in binding order")
        molecule = Chem.MolFromSmiles(state.smiles)
    endpoints, releases, missing, files = {}, {}, {}, {}
    common = source.files.copy()
    for name, candidate in source.design.candidates.items():
        source.files = common.copy()
        try:
            binding = source.binding(name)
            parent = source.structure(candidate.refine)
        except ValueError as exc:
            missing[candidate.refine] = str(exc)
            continue
        reference = parent.atoms.positions.astype(float), parent.dimensions
        endpoints[name] = reference[0][binding["ligand"]] + source.shifts[candidate.refine]
        files[name] = source.files
        for stage in candidate.release:
            source.files = files[name].copy()
            files[stage] = source.files
            try:
                u = source.structure(stage)
                releases[stage] = [
                    {"frame": frame, "time_ps": t,
                     **compare(molecule, reference, (xyz, box), binding)}
                    for frame, t, xyz, box in source.frames(stage, u)]
            except ValueError as exc:
                missing[stage] = str(exc)
    return {"files": files, "releases": releases, "missing": missing,
            "endpoints": [{"left": a, "right": b, "files": files[a] | files[b],
                           "rmsd_a": rmsd(molecule, endpoints[a], endpoints[b])}
                          for a, b in combinations(endpoints, 2)]}
