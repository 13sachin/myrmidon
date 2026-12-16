"""Retrospective agreement of supplied and refined ligands with a sealed structure."""

import io
from itertools import combinations

import numpy as np

from myrmidon.analysis.trajectory import universe
from myrmidon.core.artifacts import sha256_cached
from myrmidon.workflows.ligand_placement.geometry import rmsd, superpose
from myrmidon.workflows.ligand_placement.reveal import reveal


def _selected(u, selectors, elements=None):
    indices = []
    for selection in selectors:
        group = u.select_atoms(selection)
        if not len(group):
            raise ValueError("missing_atom")
        if len(group) != 1 or group[0].ix in indices:
            raise ValueError("ambiguous_mapping")
        indices.append(group[0].ix)
    atoms = u.atoms[indices]
    if elements and len(elements) == len(indices) and hasattr(atoms, "elements") and any(
            e and e.capitalize() != expected
            for e, expected in zip(atoms.elements, elements, strict=True)):
        raise ValueError("element_mismatch")
    return atoms.positions.astype(float)


def compare_reference(ws, manifest, digest, *, key, reference):
    """Compare frozen poses in pocket coordinates, with no further ligand fitting.

    The key maps blinded labels to curator labels. Selections list one MDAnalysis
    expression per pocket atom in correspondence order and per heavy atom in SMILES
    order. Each pose states its path and SHA-256. A separate pocket_source supplies
    the receptor for a ligand-only start. Distances and tolerances are in Å.
    """
    import MDAnalysis as mda
    from rdkit import Chem

    held = reveal(ws, manifest, digest, key=key, reference=reference)
    labels = held["key"]
    spec, tolerances = held["selections"], held["tolerances"]
    molecule = Chem.MolFromSmiles(spec["smiles"])
    elements = [a.GetSymbol() for a in molecule.GetAtoms() if a.GetAtomicNum() > 1]
    target = mda.Universe(io.StringIO(held["coordinates"].decode()), format="PDB")
    selected = spec["reference"]

    def structure(source):
        path = ws.resolve(source["path"])
        if not path.is_file() or sha256_cached(path) != source["sha256"]:
            raise ValueError("missing_or_changed_file")
        return universe(path)

    def coordinates(pose):
        if not pose:
            raise ValueError("missing_pose")
        u = structure(pose)
        receptor = structure(pose["pocket_source"]) if pose.get("pocket_source") else u
        pocket = _selected(receptor, pose["pocket"])
        ligand = _selected(u, pose["ligand"], elements)
        fixed = _selected(target, selected["pocket"])
        reference_ligand = _selected(target, selected["ligand"], elements)
        if len(fixed) != len(pocket) or len(reference_ligand) != len(ligand) or (
                len(ligand) != molecule.GetNumHeavyAtoms()):
            raise ValueError("missing_atom")
        moved = superpose(fixed, pocket, ligand)
        return moved, rmsd(molecule, reference_ligand, moved)

    result = {"freeze_sha256": digest, "tolerances": tolerances}
    positions = {}
    for group in ("starts", "endpoints"):
        result[group], positions[group] = {}, {}
        for name, label in labels.items():
            row = {"label": label}
            try:
                moved, distance = coordinates(spec.get(group, {}).get(name))
                positions[group][name] = moved
                row.update(rmsd_a=distance, remote=distance > tolerances["remote_a"])
            except ValueError as exc:
                row.update(missing=str(exc), rmsd_a=None)
            result[group][name] = row
    result["orientation_change_a"] = {
        n: rmsd(molecule, positions["starts"][n], positions["endpoints"][n])
        if n in positions["starts"] and n in positions["endpoints"] else None for n in labels}
    if direction := spec.get("direction"):
        from MDAnalysis.lib.distances import calc_angles

        i, j = direction
        angles = dict.fromkeys(labels)
        for name in positions["starts"].keys() & positions["endpoints"].keys():
            start, end = positions["starts"][name], positions["endpoints"][name]
            angles[name] = float(np.degrees(calc_angles(
                start[j] - start[i], np.zeros(3), end[j] - end[i])))
        result["direction_change_deg"] = angles
    for group, flag in (("starts", "equivalent_starts"), ("endpoints", "converged")):
        poses = positions[group]
        pairs = [{"left": a, "right": b, "rmsd_a": rmsd(molecule, poses[a], poses[b])}
                 for a, b in combinations(poses, 2)]
        result[group + "_pairs"] = pairs
        result[flag] = (all(p["rmsd_a"] <= tolerances["equivalent_a"] for p in pairs)
                        if pairs and len(poses) == len(labels) else None)
    for choice in ("fit_only", "final_choice"):
        names = held["audit"][choice]
        result[choice] = [labels[n] for n in names] if names is not None else None
    return result
