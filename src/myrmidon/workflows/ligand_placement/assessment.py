"""A ligand placement's assessment on the work map, before anything is approved and at no
compute cost: the maps registered, the common site mask, the rigid decoys and one rigid
placement of every candidate and decoy, each scored on the work map.

    work map ──► its hash and frame        reserved map ──► its hash alone, never read
    candidates (maps' frame) ──► site mask: every voxel within mask_padding_nm of their union
      ──► decoys of each: flips, rotations, translations about its principal axes,
          duplicates within cluster_rmsd_nm (symmetry-aware) of a kept placement dropped
      ──► every candidate and decoy rigidly placed by one ChimeraX ``fitmap`` script
      ──► each scored on the site mask (correlation, the ligand's share of the calculated map)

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

from myrmidon.core.observation import Observation, failed
from myrmidon.core.tool import ToolContext, recorded

#: the ChimeraX commands that place one placement on the work map (``#1``) and save it in
#: the map's frame: one procedure for every candidate and decoy
FITMAP = ("open {source}", "fitmap #2 inMap #1 moveWholeMolecules true",
          "save {placed} models #2 relModel #1", "close #2")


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
    """The hash of the site mask's atoms (every candidate's supplied positions, Å, rounded
    to 0.001 Å), so a score can be checked to be on the mask the assessment drew."""
    import hashlib

    held = np.round(np.concatenate([np.asarray(p, dtype=np.float64) for p in placements]), 3)
    return hashlib.sha256(held.tobytes()).hexdigest()


def elements_of(atoms) -> list[str]:
    """An atom group's elements, each from the file's own column, else from its name."""
    stated = list(atoms.elements) if hasattr(atoms, "elements") else []
    return [e.strip().capitalize() if e.strip() else name.lstrip("0123456789")[:1].upper()
            for e, name in zip(stated or [""] * len(atoms), atoms.names, strict=True)]


def decoys(mol, heavy: list[int], candidates: dict[str, np.ndarray], *,
           rotations_deg: list[float], flips: bool, translations_nm: list[float],
           cluster_rmsd_nm: float) -> tuple[dict[str, tuple[str, str, np.ndarray]], list[str]]:
    """The rigid decoys of each candidate, by name: its flips (180° about each principal
    axis of its heavy atoms), its rotations by each angle either way about each axis, and
    its translations by each distance either way along each axis, about its heavy atoms'
    centre; each as (its candidate, the move, its positions). A decoy within
    ``cluster_rmsd_nm`` of a placement kept before it (the candidates first), by the
    heavy-atom RMSD minimized over the ligand's symmetry, is dropped: those dropped are
    named second."""
    from scipy.spatial.transform import Rotation

    from myrmidon_study.poses import symmetric_rmsd

    made = []
    for name, xyz in candidates.items():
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
    kept = [xyz[heavy] for xyz in candidates.values()]
    out, dropped = {}, []
    for decoy, name, move, xyz in made:
        if min(symmetric_rmsd(mol, held, xyz[heavy])[0] for held in kept) \
                < 10 * cluster_rmsd_nm:
            dropped.append(decoy)
            continue
        kept.append(xyz[heavy])
        out[decoy] = (name, move, xyz)
    return out, dropped


def _write_pdb(path: Path, elements: list[str], xyz: np.ndarray) -> None:
    path.write_text("".join(
        f"HETATM{n:5d} {element + str(n):<4} LIG A   1    "
        + "".join(f"{x:8.3f}" for x in at) + f"  1.00  0.00          {element:>2}\n"
        for n, (element, at) in enumerate(zip(elements, xyz, strict=True), 1)) + "END\n")


def rigid_placement(ctx: ToolContext, run: Path, work_map: Path, elements: list[str],
                    placements: dict[str, np.ndarray]) -> tuple[dict[str, np.ndarray], Path]:
    """Every placement rigidly fitted to the work map by one ChimeraX script (``FITMAP``
    for each, run headless with the configured ``chimerax_bin``), each read back in the
    map's frame; with the script, which the step records among its inputs."""
    from myrmidon.engines import process

    given, placed = run / "given", run / "placed"
    given.mkdir(exist_ok=True)
    placed.mkdir(exist_ok=True)
    commands = [f"open {work_map}"]
    for name, xyz in placements.items():
        _write_pdb(given / f"{name}.pdb", elements, xyz)
        commands += [c.format(source=given / f"{name}.pdb", placed=placed / f"{name}.pdb")
                     for c in FITMAP]
    script = run / "placement.cxc"
    script.write_text("\n".join([*commands, "exit"]) + "\n")
    done = process.run(ctx, "chimerax", [ctx.config.chimerax_bin, "--nogui", "--offscreen",
                                          "--exit", "--script", str(script)], run)
    if done.returncode != 0:
        raise RuntimeError(f"ChimeraX exited {done.returncode}: {done.stderr[-400:]}")
    out = {}
    for name in placements:
        _, xyz = _atoms(placed / f"{name}.pdb")
        if len(xyz) != len(elements):
            raise RuntimeError(f"ChimeraX saved {len(xyz)} atoms of {name}, not "
                               f"{len(elements)}")
        out[name] = xyz
    return out, script


#: the basis of each way ``evaluation.resolution_a`` states the calculated maps' resolution
RESOLUTION_BASIS = {"nyquist": "nyquist: twice the work map's largest voxel spacing",
                    "stated": "evaluation.resolution_a, as the researcher stated it"}


def model_resolution(work, stated) -> dict:
    """The resolution every calculated map is blurred to, Å, and its basis: the rule
    ``nyquist`` applied to the work map, or the number ``evaluation.resolution_a`` states."""
    if stated == "nyquist":
        return {"a": 2 * float(work.spacing_a.max()), "basis": RESOLUTION_BASIS["nyquist"]}
    return {"a": float(stated), "basis": RESOLUTION_BASIS["stated"]}


@recorded("ligand_placement_assessment")
def assess(ctx: ToolContext, params: AssessmentRequest) -> Observation:
    """A ligand placement's assessment on the work map (this module's flow), written to
    ``assessment.json`` in a run directory of its own: the maps' hashes and the work map's
    frame, the site mask, the decoys with how each was made and those dropped as
    duplicates, the placement script, and each placement's work-map scores. The reserved
    map is registered by the hash the build gives and never read."""
    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon_study import poses

    ws = ctx.workspace
    run = ws.stage("ligand_placement_assessment")
    work_path = ws.resolve(params.work_map)
    work = poses.read_map(work_path)
    given = {name: _atoms(ws.resolve(path)) for name, path in params.candidates.items()}
    elements = next(iter(given.values()))[0]
    if any(held[0] != elements for held in given.values()):
        return failed("PLACEMENT_ATOMS_DIFFER", "the candidates differ in their atoms",
                      "give each candidate as the same ligand's atoms in the same order")
    heavy = [i for i, e in enumerate(elements) if e not in ("H", "D")]
    first = next(iter(given.values()))[1]
    mol = poses.heavy_atom_graph([elements[i] for i in heavy], first[heavy])
    candidates = {name: xyz for name, (_, xyz) in given.items()}
    made, dropped = decoys(mol, heavy, candidates, rotations_deg=params.rotations_deg,
                           flips=params.flips, translations_nm=params.translations_nm,
                           cluster_rmsd_nm=params.cluster_rmsd_nm)
    placements = {**candidates, **{name: xyz for name, (_, _, xyz) in made.items()}}
    try:
        placed, script = rigid_placement(ctx, run, work_path, elements, placements)
    except (OSError, RuntimeError) as exc:
        return failed("RIGID_PLACEMENT_FAILED", f"the rigid placement failed: {exc}")
    receptor = _atoms(ws.resolve(params.receptor))
    resolution = model_resolution(work, params.resolution_a)
    scores = poses.local_map_correlation(
        work, {name: (elements, xyz) for name, xyz in placed.items()},
        resolution_a=resolution["a"], mask_radius_a=10 * params.mask_padding_nm,
        receptor=receptor, mask_atoms=np.concatenate(list(candidates.values())))
    record = {
        "maps": {"work": {"path": params.work_map, **work.provenance()},
                 "reserved": ({"sha256": params.reserved_sha256}
                              if params.reserved_sha256 else None)},
        "mask": {"padding_nm": params.mask_padding_nm, "of": list(candidates),
                 "voxels": next(iter(scores.values())).voxels},
        "decoys": {"of": {name: {"candidate": c, "move": move}
                          for name, (c, move, _) in made.items()}, "dropped": dropped},
        "placement": {"procedure": "ChimeraX fitmap, rigid", "commands": list(FITMAP),
                      "script": ws.relpath(script)},
        "scores": {name: {"kind": "candidate" if name in candidates else "decoy",
                          "correlation": score.correlation, "ligand_share": score.ligand_share,
                          **({"unavailable": score.unavailable} if score.unavailable else {})}
                   for name, score in scores.items()},
        "model": dict(next(iter(scores.values())).model),
        "resolution": resolution, "mask_sha256": mask_sha256(candidates.values()),
        "receptor_source": params.receptor_source}
    path = run / "assessment.json"
    path.write_text(json.dumps(record, indent=1, sort_keys=True))
    # the reserved map is registered by its hash in the record alone: this step reads no
    # byte of it as an input, so it opens nothing; every file it read is an input, so an
    # edited receptor or candidate at the same path is assessed anew, never reused
    inputs = [ArtifactRef.from_path(p, role, root=ws.root) for p, role in (
        (ws.resolve(params.receptor), "structure"),
        *((ws.resolve(path), "structure") for path in params.candidates.values()),
        (work_path, "density_map"), (script, "script"))]
    kept = {n: sum(c == n for c, _, _ in made.values()) for n in candidates}
    return Observation(
        ok=True, summary=f"assessed {len(candidates)} candidates and {len(made)} decoys on "
        f"the work map ({len(dropped)} duplicates dropped); work-map correlation and decoys "
        "kept by candidate: " + ", ".join(
            f"{n} {_score(scores[n].correlation)} ({kept[n]} decoys)" for n in candidates),
        artifacts=[ArtifactRef.from_path(path, "measurement_data", root=ws.root)],
        inputs=inputs)


def _score(value) -> str:
    return "unavailable" if value is None else f"{value:.3f}"
