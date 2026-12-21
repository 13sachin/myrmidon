"""A ligand placement's assessment on the work map, before anything is approved and at no
compute cost: the maps registered, the common site mask, the rigid decoys and one rigid
placement of every candidate and decoy, each scored on the work map.

    work map ──► its hash and frame        reserved map ──► its hash alone, never read
    candidates (maps' frame) ──► each one's heavy atoms in the declared molecule's order
          (its SMILES, stereo held, or its .itp's named atoms and bonds)
      ──► site mask: every voxel within mask_padding_nm of their union
      ──► decoys of each: flips, rotations, translations about its principal axes,
          duplicates within cluster_rmsd_nm (symmetry-aware) of a kept placement dropped
      ──► every candidate and decoy rigidly placed by one ChimeraX ``fitmap`` script on its
          heavy atoms, the rigid transform recovered and applied to all its atoms
      ──► each scored on the site mask (correlation, the ligand's share of the calculated map,
          the receptor's heavy atoms in every calculated map), and the receptor alone on it;
          the placements within cluster_rmsd_nm of one another after the fit counted

The calculated density is blurred to the work map's Nyquist resolution, twice its widest
voxel: the finest detail its grid holds, chosen by no one. The rigid-decoy scores are
descriptive: they are reported beside the candidates' and decide nothing.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel

from myrmidon.core.artifacts import ArtifactRef, sha256_file
from myrmidon.core.contracts import AtomMapping, AtomRange, Contract, MappedAtoms, Produces
from myrmidon.core.observation import Observation, failed
from myrmidon.core.provenance import CALL_EVENT
from myrmidon.core.tool import ToolContext, recorded

#: the ChimeraX commands that place one placement on the work map (``#1``) and save it in
#: the map's frame: one procedure for every candidate and decoy
FITMAP = ("open {source}", "fitmap #2 inMap #1 moveWholeMolecules true",
          "save {placed} models #2 relModel #1", "close #2")


#: how far an atom may sit from where one rigid motion carries it (Å): a few times the
#: 0.01 Å a structure file written to 0.001 nm rounds each coordinate by
ROUNDING_A = 0.05


class AssessmentRequest(BaseModel):
    """What an assessment reads: the receptor, the candidates (each the ligand's atoms in
    the maps' frame), both maps, the site mask's padding and the decoy generator's
    settings."""

    receptor: str
    candidates: dict[str, str]
    work_map: str
    #: the reserved map's hash, which the build registers: its path is no parameter, so the
    #: step is handed no byte of it
    reserved_sha256: str | None = None
    #: the receptor the spec builds from, one way spelled (``evidence.receptor_source``)
    receptor_source: str
    #: ``evaluation.resolution_a``: Å, or the rule ``nyquist``
    resolution_a: float | Literal["nyquist"]
    mask_padding_nm: float
    #: the ligand's declared chemistry the candidates' atoms are matched to: its SMILES, else
    #: its .itp
    smiles: str | None = None
    itp: str | None = None
    rotations_deg: list[float]
    flips: bool
    translations_nm: list[float]
    cluster_rmsd_nm: float


def _atoms(path: Path) -> tuple[list[str], np.ndarray]:
    """A structure file's elements and positions (Å), each element from the file's own
    column, else from its atom name."""
    from myrmidon.analysis.trajectory import universe

    atoms = universe(path).atoms
    return elements_of(atoms), atoms.positions.astype(np.float64)


def mask_sha256(placements) -> str:
    """The hash of the site mask's atoms (every candidate's heavy atoms in the molecule's
    order, the candidates by name, Å, rounded to 0.001 Å), so a score can be checked to be
    on the mask the assessment drew."""
    import hashlib

    held = np.round(np.concatenate([np.asarray(p, dtype=np.float64) for p in placements]), 3)
    return hashlib.sha256(held.tobytes()).hexdigest()


def site_atoms(ws, candidates: dict[str, str], order: dict[str, list[int]]) -> list[np.ndarray]:
    """The site mask's atoms as an assessment drew them: each candidate's heavy atoms (Å) in
    the molecule's order the record states (``order``), the candidates by name."""
    return [_atoms(ws.resolve(candidates[n]))[1][order[n]] for n in sorted(candidates)]


def elements_of(atoms, named: dict[str, str] | None = None) -> list[str]:
    """An atom group's elements, each from the file's own column, else the element of the
    declared molecule's atom so named (``named``, by upper-case name), else MDAnalysis's
    guess from its name, which reads two-letter elements (``CL1`` chlorine, ``BR2``
    bromine) rather than the first letter alone."""
    from MDAnalysis.guesser.default_guesser import DefaultGuesser

    guess = DefaultGuesser(None).guess_atom_element
    named = named or {}
    stated = list(atoms.elements) if hasattr(atoms, "elements") else []
    return [e.strip().capitalize() if e.strip() else
            named.get(str(name).upper()) or str(guess(str(name))).capitalize()
            for e, name in zip(stated or [""] * len(atoms), atoms.names, strict=True)]


def named_elements(graph) -> dict[str, str]:
    """The element of each named atom of a declared molecule (``chemistry``: an .itp's), by
    upper-case name; empty for a SMILES, which names none."""
    return {info.GetName().strip().upper(): atom.GetSymbol() for atom in graph.GetAtoms()
            if (info := atom.GetMonomerInfo()) is not None and info.GetName().strip()}


def chemistry(ws, smiles: str | None, itp: str | None):
    """The ligand's declared molecule, an RDKit graph, and where it was declared: its SMILES
    (stereo included), else its .itp's named heavy atoms (each element by its mass) and the
    bonds among them."""
    from rdkit import Chem

    from myrmidon.analysis.trajectory import universe
    from myrmidon.knowledge.chemistry import ATOMIC_NUMBERS, element_from_mass

    if smiles:
        return Chem.MolFromSmiles(smiles), f"smiles {smiles}"
    atoms = universe(ws.resolve(itp)).atoms
    numbers = [ATOMIC_NUMBERS.get(element_from_mass(float(a.mass)) or "", 0) for a in atoms]
    at = {a.ix: k for k, a in enumerate(a for a, z in zip(atoms, numbers, strict=True)
                                         if z > 1)}
    drawn = Chem.RWMol()
    for atom, number in zip(atoms, numbers, strict=True):
        if atom.ix in at:
            made = Chem.Atom(number)
            made.SetNoImplicit(True)
            info = Chem.AtomPDBResidueInfo()
            info.SetName(str(atom.name))
            made.SetMonomerInfo(info)
            drawn.AddAtom(made)
    for bond in atoms.bonds:
        i, j = (int(a.ix) for a in bond.atoms)
        if i in at and j in at:
            drawn.AddBond(at[i], at[j], Chem.BondType.SINGLE)
    return drawn.GetMol(), f"itp {itp}"


def heavy_order(graph, source: str, names: list[str], elements: list[str],
                xyz: np.ndarray) -> list[int]:
    """The index in a ligand file of each heavy atom of the declared molecule (``chemistry``),
    in the molecule's order (``protonation.heavy_atom_order``)."""
    from myrmidon.engines.structure.protonation import heavy_atom_order
    from myrmidon.knowledge.chemistry import ATOMIC_NUMBERS

    heavy = [i for i, e in enumerate(elements) if e not in ("H", "D")]
    rows = [(names[i], ATOMIC_NUMBERS.get(elements[i], 0), xyz[i]) for i in heavy]
    return [heavy[k] for k in heavy_atom_order(graph, rows, source)]


def ligand_atoms(path: Path, named: dict[str, str] | None = None
                 ) -> tuple[list[str], list[str], np.ndarray, list[str]]:
    """A ligand file's atom names, elements (``elements_of``, ``named`` the declared
    molecule's), positions (Å) and residue names, in its order."""
    from myrmidon.analysis.trajectory import universe

    atoms = universe(path).atoms
    return ([str(n) for n in atoms.names], elements_of(atoms, named),
            atoms.positions.astype(np.float64), [str(r) for r in atoms.resnames])


def decoys(mol, candidates: dict[str, tuple[np.ndarray, list[int]]], *,
           rotations_deg: list[float], flips: bool, translations_nm: list[float],
           cluster_rmsd_nm: float) -> tuple[dict[str, tuple[str, str, np.ndarray]], list[str]]:
    """The rigid decoys of each candidate (its positions, Å, and the index of each of its
    heavy atoms in the molecule's order), by name: its flips (180° about each principal
    axis of its heavy atoms), its rotations by each angle either way about each axis, and
    its translations by each distance either way along each axis, about its heavy atoms'
    centre; each as (its candidate, the move, its positions). A decoy within
    ``cluster_rmsd_nm`` of a placement kept before it (the candidates first), by the
    heavy-atom RMSD minimized over the ligand's symmetry, is dropped: those dropped are
    named second."""
    from scipy.spatial.transform import Rotation

    from myrmidon_study.poses import symmetric_rmsd

    made = []
    for name, (xyz, heavy) in candidates.items():
        centre = xyz[heavy].mean(axis=0)
        axes = np.linalg.eigh(np.cov((xyz[heavy] - centre).T))[1][:, ::-1].T
        moves = [(f"flip{k + 1}", Rotation.from_rotvec(np.pi * axis), None)
                 for k, axis in enumerate(axes) if flips]
        moves += [(f"rot{angle:g}_{k + 1}{side}", Rotation.from_rotvec(
            sign * np.radians(angle) * axis), None) for angle in rotations_deg
            for k, axis in enumerate(axes) for side, sign in (("p", 1), ("m", -1))]
        moves += [(f"shift{distance:g}_{k + 1}{side}", None, sign * 10 * distance * axis)
                  for distance in translations_nm for k, axis in enumerate(axes)
                  for side, sign in (("p", 1), ("m", -1))]
        for move, rotation, shift in moves:
            moved = (rotation.apply(xyz - centre) + centre) if rotation is not None \
                else xyz + shift
            made.append((f"{name}_{move}", name, move, moved))
    kept = [xyz[heavy] for xyz, heavy in candidates.values()]
    out, dropped = {}, []
    for decoy, name, move, xyz in made:
        heavy = candidates[name][1]
        if min(symmetric_rmsd(mol, held, xyz[heavy])[0] for held in kept) \
                < 10 * cluster_rmsd_nm:
            dropped.append(decoy)
            continue
        kept.append(xyz[heavy])
        out[decoy] = (name, move, xyz)
    return out, dropped


def _write_pdb(path: Path, elements: list[str], xyz: np.ndarray,
               names: list[str] | None = None, resnames: list[str] | None = None) -> None:
    """A ligand's atoms as PDB records, each under its own name and residue name (an element
    and its serial, ``LIG``, where none is given)."""
    names = names or [f"{e}{n}" for n, e in enumerate(elements, 1)]
    resnames = resnames or ["LIG"] * len(elements)
    path.write_text("".join(
        f"HETATM{n:5d} {name:<4} {resname:>3} A   1    "
        + "".join(f"{x:8.3f}" for x in at) + f"  1.00  0.00          {element:>2}\n"
        for n, (name, resname, element, at) in enumerate(
            zip(names, resnames, elements, xyz, strict=True), 1)) + "END\n")


def _written_order(path, names, elements, positions, resnames) -> bool:
    """Compare every PDB record with the row sent to the writer at its precision."""
    from myrmidon.engines.structure.prepare import parse_pdb_atoms

    try:
        read = parse_pdb_atoms(path.read_text(errors="replace"))
    except OSError:
        return False
    atoms, models, _ = read.value
    return (not read.unread and models == 1 and len(atoms) == len(names)
            and all((a.serial, a.name, a.element, a.resname) ==
                    (i + 1, names[i], elements[i].upper(), resnames[i])
                    for i, a in enumerate(atoms))
            and np.allclose([a.xyz for a in atoms], positions, atol=.0005 + 1e-12, rtol=0))


def rigid_transform(given: np.ndarray, placed: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The proper rotation and the translation (Å) that carry ``given`` onto ``placed``,
    paired row for row; a cause where they are not one rigid motion within ``ROUNDING_A``,
    or where too few atoms off one line fix the rotation."""
    from scipy.spatial.transform import Rotation

    centre, onto = given.mean(axis=0), placed.mean(axis=0)
    if len(given) < 3 or np.linalg.matrix_rank(given - centre, tol=1e-3) < 2:
        raise RuntimeError("fewer than three heavy atoms off one line fix no rotation")
    rotation, _ = Rotation.align_vectors(placed - onto, given - centre)
    matrix = rotation.as_matrix()
    moved = (given - centre) @ matrix.T + onto
    if np.abs(moved - placed).max() > ROUNDING_A:
        raise RuntimeError("the fit moved the heavy atoms other than as one rigid body")
    return matrix, onto - centre @ matrix.T


def rigid_placement(ctx: ToolContext, run: Path, work_map: Path,
                    placements: dict[str, tuple[list[str], list[str], np.ndarray, list[str],
                                                list[int]]]
                    ) -> tuple[dict[str, dict], Path]:
    """Every placement (names, elements, positions in Å, residue names, its heavy atoms in
    the molecule's order) rigidly fitted to the work map by one ChimeraX script (``FITMAP``
    for each, on its heavy atoms alone, run headless with the configured ``chimerax_bin``),
    each read back in the map's frame; the rigid transform recovered from the paired heavy
    atoms and applied to every atom of the placement. Each placement's ``positions``, its
    ``rotation`` and ``translation`` (Å), and the script, which the step records among its
    inputs."""
    from myrmidon.engines import process

    given, placed = run / "given", run / "placed"
    given.mkdir(exist_ok=True)
    placed.mkdir(exist_ok=True)
    commands = [f"open {work_map}"]
    for name, (names, elements, xyz, resnames, heavy) in placements.items():
        _write_pdb(given / f"{name}.pdb", [elements[i] for i in heavy], xyz[heavy],
                   [names[i] for i in heavy], [resnames[i] for i in heavy])
        commands += [c.format(source=given / f"{name}.pdb", placed=placed / f"{name}.pdb")
                     for c in FITMAP]
    script = run / "placement.cxc"
    script.write_text("\n".join([*commands, "exit"]) + "\n")
    done = process.run(ctx, "chimerax", [ctx.config.chimerax_bin, "--nogui", "--offscreen",
                                          "--exit", "--script", str(script)], run)
    if done.returncode != 0:
        raise RuntimeError(f"ChimeraX exited {done.returncode}: {done.stderr[-400:]}")
    out = {}
    for name, (names, elements, xyz, resnames, heavy) in placements.items():
        saved = placed / f"{name}.pdb"
        _, fitted = _atoms(saved)
        if len(fitted) != len(heavy):
            raise RuntimeError(f"ChimeraX saved {len(fitted)} atoms of {name}, not "
                               f"{len(heavy)}")
        try:
            rotation, translation = rigid_transform(xyz[heavy], fitted)
        except RuntimeError as exc:
            raise RuntimeError(f"{name}: {exc}") from exc
        # A rigid fit alone cannot detect an exchange of symmetric atoms.
        # Require the unique names and serials sent to the fitter in that order.
        labels = [names[i] for i in heavy]
        symbols = [elements[i] for i in heavy]
        residues = [resnames[i] for i in heavy]
        verified = (len(set(labels)) == len(heavy)
                    and _written_order(given / saved.name, labels, symbols, xyz[heavy], residues)
                    and _written_order(saved, labels, symbols, fitted, residues))
        out[name] = {"positions": xyz @ rotation.T + translation, "rotation": rotation,
                     "translation": translation, "verified_order": verified}
    return out, script


def after_fit(mol, heavy: dict[str, np.ndarray], candidates: list[str],
              cluster_rmsd_nm: float) -> dict:
    """The placements that lie within ``cluster_rmsd_nm`` of one another once fitted (the
    heavy-atom RMSD minimized over the ligand's symmetry, strictly below): the connected
    groups of that relation, the counts before and after, and each pair of candidates that
    lies so close directly, with its RMSD (Å). A path through decoys joins two candidates
    in one group but is no collision of theirs."""
    from myrmidon_study.poses import symmetric_rmsd

    names = list(heavy)
    group = {n: n for n in names}

    def root(n: str) -> str:
        while group[n] != n:
            n = group[n]
        return n

    collisions = []
    for k, left in enumerate(names):
        for right in names[k + 1:]:
            rmsd = symmetric_rmsd(mol, heavy[left], heavy[right])[0]
            if rmsd < 10 * cluster_rmsd_nm:
                group[root(right)] = root(left)
                if left in candidates and right in candidates:
                    collisions.append({"candidates": [left, right], "rmsd_a": rmsd})
    groups: dict[str, list[str]] = {}
    for n in names:
        groups.setdefault(root(n), []).append(n)
    return {"groups": list(groups.values()), "placements": len(names),
            "groups_count": len(groups), "candidate_collisions": collisions}


def receptor_heavy(elements: list[str], xyz: np.ndarray) -> tuple[list[str], np.ndarray]:
    """A receptor's or a placement's heavy atoms: its elements and positions without
    hydrogens, so every calculated map holds the same atoms whether a file states hydrogens
    or not."""
    kept = [i for i, e in enumerate(elements) if e not in ("H", "D")]
    return [elements[i] for i in kept], np.asarray(xyz, dtype=np.float64)[kept]


def element_counts(elements: list[str]) -> dict[str, int]:
    """How many atoms of each element, by element."""
    return {e: elements.count(e) for e in sorted(set(elements))}


def receptor_only(density, receptor, resolution_a: float, mask_radius_a: float, mask_atoms):
    """The correlation of ``density`` with the receptor's calculated density alone over the
    site mask (``myrmidon_study.poses.local_map_correlation``, the receptor in place of a
    ligand): what the mask reads with no ligand in it, beside every score with one."""
    from myrmidon_study import poses

    return poses.local_map_correlation(density, {"receptor": receptor},
                                       resolution_a=resolution_a, mask_radius_a=mask_radius_a,
                                       mask_atoms=mask_atoms)["receptor"]


#: the basis of each way ``evaluation.resolution_a`` states the calculated maps' resolution
RESOLUTION_BASIS = {"nyquist": "nyquist: twice the work map's largest voxel spacing",
                    "stated": "evaluation.resolution_a, as the researcher stated it"}


def model_resolution(work, stated) -> dict:
    """The resolution every calculated map is blurred to, Å, and its basis: the rule
    ``nyquist`` applied to the work map, or the number ``evaluation.resolution_a`` states."""
    if stated == "nyquist":
        return {"a": 2 * float(work.spacing_a.max()), "basis": RESOLUTION_BASIS["nyquist"]}
    return {"a": float(stated), "basis": RESOLUTION_BASIS["stated"]}


@recorded("ligand_placement_assessment", contract=Contract(
    produces=(Produces("structure", mapped_by="atom_mapping"),)))
def assess(ctx: ToolContext, params: AssessmentRequest) -> Observation:
    """A ligand placement's assessment on the work map (this module's flow), written to
    ``assessment.json`` in a directory of its own per request: the maps' hashes and the work map's
    frame, the declared molecule and each candidate's heavy atoms in its order, the site
    mask, the decoys with how each was made and those dropped as duplicates, the placement
    script, each placement's rigid transform, fitted file and heavy-atom displacement (Å,
    minimized over the ligand's symmetry, nothing superposed), the placements that lie
    together after the fit (``after_fit``), and each placement's work-map scores. The
    reserved map is registered by the hash the build gives and never read. Fails where a
    candidate's atoms are not the declared molecule's (the ligand's refusal codes)."""
    import hashlib

    from myrmidon.core.access import SessionPolicy, require_unsealed
    from myrmidon.core.tool import Refused
    from myrmidon_study import poses

    ws = ctx.workspace
    # one directory per request: a later assessment (a draft's) never rewrites the files of
    # one a mandate pins
    run = ws.stage("ligand_placement_assessment") / hashlib.sha256(
        params.model_dump_json().encode()).hexdigest()[:12]
    run.mkdir(exist_ok=True)
    work_path = ws.resolve(params.work_map)
    require_unsealed(SessionPolicy.of(ctx), work_path.resolve())
    work = poses.read_map(work_path)
    graph, source = chemistry(ws, params.smiles, params.itp)
    names = sorted(params.candidates)
    sources = {n: ArtifactRef.from_path(ws.resolve(path), "structure", root=ws.root)
               for n, path in params.candidates.items()}
    read = {n: ligand_atoms(ws.resolve(params.candidates[n]), named_elements(graph))
            for n in names}
    try:
        order = {n: heavy_order(graph, source, read[n][0], read[n][1], read[n][2])
                 for n in names}
    except Refused as exc:
        stopped = exc.findings[0]
        return failed(stopped.id, f"design.candidates: {stopped.message}",
                      "give each candidate as the declared ligand's atoms, its heavy atoms "
                      "bonded and, where the SMILES states it, stereo as the molecule's")
    elements = [read[names[0]][1][i] for i in order[names[0]]]
    heavy = {n: read[n][2][order[n]] for n in names}
    mol = poses.heavy_atom_graph(elements, heavy[names[0]])
    made, dropped = decoys(mol, {n: (read[n][2], order[n]) for n in names},
                           rotations_deg=params.rotations_deg, flips=params.flips,
                           translations_nm=params.translations_nm,
                           cluster_rmsd_nm=params.cluster_rmsd_nm)
    placements = {n: (*read[n][:2], read[n][2], read[n][3], order[n]) for n in names}
    placements |= {d: (read[c][0], read[c][1], xyz, read[c][3], order[c])
                   for d, (c, _, xyz) in made.items()}
    try:
        placed, script = rigid_placement(ctx, run, work_path, placements)
    except (OSError, RuntimeError) as exc:
        return failed("RIGID_PLACEMENT_FAILED", f"the rigid placement failed: {exc}")
    fitted_dir = run / "fitted"
    fitted_dir.mkdir(exist_ok=True)
    fitted, moved = {}, {}
    for name, (atom_names, atom_elements, xyz, resnames, own) in placements.items():
        path = fitted_dir / f"{name}.pdb"
        _write_pdb(path, atom_elements, placed[name]["positions"], atom_names, resnames)
        fitted[name] = path
        moved[name] = poses.symmetric_rmsd(mol, xyz[own], placed[name]["positions"][own])[0]
    receptor = receptor_heavy(*_atoms(ws.resolve(params.receptor)))
    resolution = model_resolution(work, params.resolution_a)
    site = np.concatenate([heavy[n] for n in names])
    scores = poses.local_map_correlation(
        work, {name: receptor_heavy(placements[name][1], held["positions"])  # heavy atoms
               for name, held in placed.items()},
        resolution_a=resolution["a"], mask_radius_a=10 * params.mask_padding_nm,
        receptor=receptor, mask_atoms=site)
    alone = receptor_only(work, receptor, resolution["a"], 10 * params.mask_padding_nm, site)
    record = {
        "maps": {"work": {"path": params.work_map, **work.provenance()},
                 "reserved": ({"sha256": params.reserved_sha256}
                              if params.reserved_sha256 else None)},
        "chemistry": {"source": source, "heavy_elements": elements,
                      "order": {n: order[n] for n in names}},
        "mask": {"padding_nm": params.mask_padding_nm, "of": names,
                 "atoms": "each candidate's heavy atoms in the molecule's order",
                 "voxels": next(iter(scores.values())).voxels},
        "decoys": {"of": {name: {"candidate": c, "move": move}
                          for name, (c, move, _) in made.items()}, "dropped": dropped},
        "placement": {"procedure": "ChimeraX fitmap, rigid, on the heavy atoms",
                      "commands": list(FITMAP), "script": ws.relpath(script),
                      "fitted": {name: {"path": ws.relpath(path), "sha256": sha256_file(path),
                                        "rotation": placed[name]["rotation"].round(6).tolist(),
                                        "translation_a": placed[name]["translation"]
                                        .round(4).tolist(),
                                        "displacement_a": moved[name]}
                                 for name, path in fitted.items()}},
        "after_fit": after_fit(mol, {name: placed[name]["positions"][placements[name][4]]
                                     for name in placements}, names, params.cluster_rmsd_nm),
        "scores": {name: {"kind": "candidate" if name in params.candidates else "decoy",
                          "correlation": score.correlation, "ligand_share": score.ligand_share,
                          **({"unavailable": score.unavailable} if score.unavailable else {})}
                   for name, score in scores.items()},
        "receptor_only": {"correlation": alone.correlation,
                          **({"unavailable": alone.unavailable} if alone.unavailable else {})},
        "receptor": {"path": params.receptor,
                     "sha256": sha256_file(ws.resolve(params.receptor)),
                     "heavy_elements": element_counts(receptor[0])},
        "model": dict(next(iter(scores.values())).model),
        "resolution": resolution, "mask_sha256": mask_sha256(heavy[n] for n in names),
        "receptor_source": params.receptor_source}
    path = run / "assessment.json"
    path.write_text(json.dumps(record, indent=1, sort_keys=True))
    # the reserved map is registered by its hash in the record alone: this step reads no
    # byte of it as an input, so it opens nothing; every file it read is an input, so an
    # edited receptor or candidate at the same path is never served the earlier record: it
    # is assessed again into the same directory, rewriting assessment.json, and a mandate
    # pinning the earlier bytes then finds no record (``scoring.assessed`` gives None)
    inputs = [ArtifactRef.from_path(ws.resolve(params.receptor), "structure", root=ws.root),
              *sources.values()]
    if params.itp and not params.smiles:
        inputs.append(ArtifactRef.from_path(ws.resolve(params.itp), "topology", root=ws.root))
    inputs.extend([ArtifactRef.from_path(work_path, "density_map", root=ws.root),
                   ArtifactRef.from_path(script, "script", root=ws.root)])
    products = {n: ArtifactRef.from_path(p, "structure", root=ws.root)
                for n, p in fitted.items()}
    maps = []
    # Each rigid move acts on the candidate array without reindexing it.
    # The fit of a decoy does not read the fitted candidate or any sibling.
    parents = {n: (ws.ledger.producer(ref), ws.supplied_input(ref.path))
               for n, ref in sources.items()}
    for name in products:
        if not placed[name]["verified_order"]:
            continue
        candidate = made[name][0] if name in made else name
        atom_names, elements, _, resnames = read[candidate]
        if not _written_order(fitted[name], atom_names, elements, placed[name]["positions"],
                              resnames):
            continue
        source = sources[candidate]
        producer, supplied = parents[candidate]
        count = len(atom_names)
        target = MappedAtoms(target=products[name], parameters=[], ranges=[
            AtomRange(source_start=1, target_start=1, count=count)])
        mapping = AtomMapping(study=ws.root.name, producer=CALL_EVENT.get(),
                              source=source, source_atoms=count,
                              source_event=producer, supplied=supplied,
                              molecule=resnames[0], atom_names=atom_names, targets=[target])
        try:
            maps.append(mapping.write(fitted_dir, ws.root, label=name))
        except OSError:
            # No data lost: the fit and its score are independent of atom evidence.
            continue
    kept = {n: sum(c == n for c, _, _ in made.values()) for n in names}
    return Observation(
        ok=True, summary=f"assessed {len(names)} candidates and {len(made)} decoys on "
        f"the work map ({len(dropped)} duplicates dropped); work-map correlation and decoys "
        "kept by candidate: " + ", ".join(
            f"{n} {_score(scores[n].correlation)} ({kept[n]} decoys)" for n in names),
        artifacts=[ArtifactRef.from_path(path, "measurement_data", root=ws.root),
                   *products.values(), *maps],
        inputs=inputs)


def _score(value) -> str:
    return "unavailable" if value is None else f"{value:.3f}"
