"""What a ligand placement measures beside its map scores: where the ligand moves relative
to its pocket and in the maps' frame, the distances of named atom pairs, and how the refined
candidates lie to one another and to their supplied coordinates. Each is a measurement with
its coverage and its missing reasons; none decides anything.

```text
selected receptor (chains, deposit labels) + one built candidate system
  ──► bind: the built residues before the ligand, residue for residue the selected
      receptor's; their heavy atoms the scored receptor; each named atom one atom of its
      residue; the ligand's heavy atoms in the declared molecule's order
  ──► per scored frame of a release, against the end of its parent refinement:
        pocket-relative RMSD (pocket superposed, ligand carried, minimized over symmetry)
        displacement in the maps' frame (nothing superposed, minimized over symmetry)
        each named pair's distance under the frame's periodic box
  ──► per release: mean, minimum and maximum; with a stated cutoff, hits, valid and total
      frames and their ratio
```
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass, field

import numpy as np

#: why a frame's pocket-relative motion is unavailable
ALIGNMENT_UNSPECIFIED = "alignment_atoms_unspecified"
POCKET_DEGENERATE = "pocket_degenerate"
#: a residue label as a spec's atom names it (``A:SER12``, ``A:12``, ``B:HIS184A``)
_RESIDUE = re.compile(r"^(?P<chain>[A-Za-z0-9]{1,4}):(?P<resname>[A-Za-z0-9]*?)"
                      r"(?P<number>-?\d+)(?P<icode>[A-Za-z]?)$")
#: the fields a placement's measurement may set
MEASURE_FIELDS = {"quantity", "over", "pairs", "distance"}


def measure_problems(spec) -> list[str]:
    """What keeps a placement's measurements and alignment atoms from binding, each as
    ``field: cause``: a measurement other than ``pair_distance`` over ``release``, another
    field set, a pair that is not one atom of the ligand and one receptor atom, any
    measurement under a regime that stops at assessment; alignment atoms fewer than three
    distinct receptor atoms."""
    from myrmidon.workflows.ligand_placement.spec import SITE_ONLY

    out, ligand = [], spec.ligand
    for name, measure in spec.measure.items():
        where = f"measure.{name}"
        if spec.design.regime in SITE_ONLY:
            out.append(f"{where}: regime {spec.design.regime} stops at assessment, so no "
                       "release is measured")
        if measure.quantity != "pair_distance":
            out.append(f"{where}.quantity: a ligand placement measures pair_distance, not "
                       f"{measure.quantity}")
        if measure.over != "release":
            out.append(f"{where}.over: a ligand placement measures over release, not "
                       f"{measure.over}")
        out += [f"{where}.{field}: a ligand placement's measurement sets quantity, over, "
                "pairs and distance alone" for field in sorted(
                    measure.model_fields_set - MEASURE_FIELDS)]
        for pair, ends in measure.pairs.items():
            kinds = sorted("ligand" if _ligand_atom(atom, ligand) else
                           "receptor" if atom.count(":") == 2 else "other" for atom in ends)
            if kinds != ["ligand", "receptor"]:
                out.append(f"{where}.pairs.{pair}: a pair is one atom of {ligand} "
                           f"({ligand}:<name>) and one receptor atom (<chain>:<residue>:"
                           f"<name>), not {', '.join(ends)}")
    atoms = spec.site.alignment_atoms
    if atoms is not None:
        out += [f"site.alignment_atoms: {atom} is no receptor atom (<chain>:<residue>:<name>)"
                for atom in atoms if atom.count(":") != 2]
        if len(set(atoms)) < 3 or len(set(atoms)) != len(atoms):
            out.append("site.alignment_atoms: three or more distinct receptor atoms, each "
                       "named once, fix a superposition")
    return out


def _ligand_atom(atom: str, ligand: str) -> bool:
    return atom.count(":") == 1 and atom.split(":")[0] == ligand


def geometry_sha256(spec) -> str:
    """The hash of what a release's geometry is computed by: its measurements, alignment
    atoms and scored window; a changed cutoff is another hash, so a geometry record made
    under the earlier one disagrees with the spec."""
    held = {"measure": {n: m.model_dump(mode="json", exclude_unset=True)
                        for n, m in sorted(spec.measure.items())},
            "alignment_atoms": spec.site.alignment_atoms, "frames": spec.evaluation.frames}
    return hashlib.sha256(json.dumps(held, sort_keys=True).encode()).hexdigest()


@dataclass(frozen=True)
class Binding:
    """One built candidate system's atoms as a placement measures them, 0-based indices of
    its structure: the scored receptor's heavy atoms and their elements counted by
    component, each residue whose built heavy atoms are not the selected receptor's by name
    (``differs``: the atoms the build added and dropped, a fact beside the scores), the
    ligand's heavy atoms in the declared molecule's order with their
    elements, each named pair as (ligand atom, receptor atom) by measurement, and the
    alignment atoms (None where none are stated)."""

    receptor: list[int]
    components: dict[str, dict[str, int]]
    ligand: list[int]
    elements: list[str]
    pairs: dict[str, dict[str, tuple[int, int]]]
    alignment: list[int] | None
    differs: list[dict] = field(default_factory=list)

    def record(self) -> dict:
        return asdict(self)


#: where each candidate's binding is written for the mandate to pin before approval
BINDINGS = "ligand_placement_bindings"


def write_binding(ws, candidate: str, binding: Binding) -> str:
    """A candidate's binding written as the approval pins it (``<candidate>.json``): its
    workspace path."""
    path = ws.stage(BINDINGS) / f"{candidate}.json"
    text = json.dumps(binding.record(), indent=1, sort_keys=True)
    if not path.is_file() or path.read_text() != text:
        path.write_text(text)
    return ws.relpath(path)


def pinned_binding(ws, candidate: str) -> dict | None:
    """The binding of a candidate the approved mandate pins, where the file still holds the
    pinned bytes; None otherwise."""
    from myrmidon.core.artifacts import sha256_file
    from myrmidon.workflows.ligand_placement.evidence import pins

    path = ws.stage(BINDINGS) / f"{candidate}.json"
    try:
        if pins(ws).get(ws.relpath(path)) != sha256_file(path):
            return None
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def _label(residue) -> tuple[str, int, str, str]:
    """A selected receptor residue's chain, number, insertion code and name."""
    chain = str(residue.atoms[0].chainID) if hasattr(residue.atoms, "chainIDs") else ""
    icode = str(getattr(residue, "icode", "") or "").strip()
    return chain, int(residue.resid), icode.upper(), str(residue.resname)


def _component(residue, polymer: set[int]) -> str:
    from myrmidon.knowledge.chemistry import water_names

    return ("water" if str(residue.resname).upper() in water_names()
            else "polymer" if residue.ix in polymer else "hetero")


def bind(ws, spec, receptor: str, structure: str) -> tuple[Binding | None, list[str]]:
    """The placement's atoms in one built system (``structure``) through the selected
    receptor it was built from (``receptor``, whose chains and numbers the spec's labels
    name): the built residues before the ligand's are the selected receptor's, residue for
    residue, as the build writes them; a named atom is the one atom of that name in its
    residue. (the binding, what keeps it from binding, each as ``field: cause``)."""
    from myrmidon.analysis.trajectory import universe
    from myrmidon.core.tool import Refused
    from myrmidon.workflows.ligand_placement.assessment import (
        chemistry,
        elements_of,
        heavy_order,
        named_elements,
    )

    selected, built = universe(ws.resolve(receptor)), universe(ws.resolve(structure))
    ligand = spec.ligand
    placed = [r for r in built.residues if r.resname == ligand]
    if len(placed) != 1:
        return None, [f"design.candidates: {structure} holds {len(placed)} residues named "
                      f"{ligand}, not one"]
    held, kept = placed[0], list(selected.residues)
    before = list(built.residues[:held.ix])
    if len(before) != len(kept):
        return None, [f"system.keep: {structure} holds {len(before)} residues before "
                      f"{ligand}, the selected receptor {receptor} {len(kept)}; rebuild the "
                      "candidate from the selected receptor"]
    polymer = {r.ix for r in selected.select_atoms("protein or nucleic").residues}
    receptor_atoms, components, differs = [], {}, []
    for mine, theirs in zip(kept, before, strict=True):
        counted = components.setdefault(_component(mine, polymer), {})
        built_heavy = set()
        for atom, element in zip(theirs.atoms, elements_of(theirs.atoms), strict=True):
            if element not in ("H", "D"):
                receptor_atoms.append(int(atom.ix))
                built_heavy.add(str(atom.name))
                counted[element] = counted.get(element, 0) + 1
        selected_heavy = {str(a.name) for a, e in zip(mine.atoms, elements_of(mine.atoms),
                                                      strict=True) if e not in ("H", "D")}
        # a water's oxygen takes the water model's name; its membership is not in question
        if built_heavy != selected_heavy and _component(mine, polymer) != "water":
            chain, number, icode, name = _label(mine)
            differs.append({"residue": f"{chain}:{name}{number}{icode}",
                            "added": sorted(built_heavy - selected_heavy),
                            "dropped": sorted(selected_heavy - built_heavy)})
    problems = []

    def receptor_atom(atom: str, where: str) -> int | None:
        label, _, name = atom.rpartition(":")
        said = _RESIDUE.match(label)
        found = [k for k, r in enumerate(kept) if said and _label(r)[:3] == (
            said["chain"], int(said["number"]), said["icode"].upper())
            and (not said["resname"] or said["resname"].upper() == _label(r)[3].upper())]
        if len(found) != 1:
            problems.append(f"{where}: {label} names {len(found)} residues of the selected "
                            f"receptor {receptor}, not one; name the residue by its chain and "
                            "number as the receptor file gives them")
            return None
        atoms = [a for a in before[found[0]].atoms if a.name == name]
        if len(atoms) != 1:
            problems.append(f"{where}: the built residue of {label} holds {len(atoms)} atoms "
                            f"named {name}, not one; its atoms: "
                            + ", ".join(sorted({str(a.name) for a in before[found[0]].atoms})))
            return None
        return int(atoms[0].ix)

    def ligand_atom(atom: str, where: str) -> int | None:
        name = atom.split(":", 1)[1]
        atoms = [a for a in held.atoms if a.name == name]
        if len(atoms) != 1:
            problems.append(f"{where}: the built {ligand} holds {len(atoms)} atoms named "
                            f"{name}, not one")
            return None
        return int(atoms[0].ix)

    state = spec.system.states[ligand]
    graph, source = chemistry(ws, state.smiles, state.itp)
    names = [str(n) for n in held.atoms.names]
    elements = elements_of(held.atoms, named_elements(graph))
    try:
        order = heavy_order(graph, f"{source}, the built {ligand}", names, elements,
                            held.atoms.positions.astype(np.float64))
    except Refused as exc:
        return None, [f"design.candidates: {exc.findings[0].message}"]
    pairs = {}
    for measure, defined in spec.measure.items():
        pairs[measure] = {}
        for pair, ends in defined.pairs.items():
            where = f"measure.{measure}.pairs.{pair}"
            mine = next((a for a in ends if _ligand_atom(a, ligand)), None)
            theirs = next((a for a in ends if a != mine), None)
            if mine is None or theirs is None:
                continue  # refused by measure_problems
            at = (ligand_atom(mine, where), receptor_atom(theirs, where))
            if None not in at:
                pairs[measure][pair] = at
    alignment = None
    if spec.site.alignment_atoms is not None:
        found = [receptor_atom(a, "site.alignment_atoms") for a in spec.site.alignment_atoms]
        alignment = [a for a in found if a is not None]
        heavy = set(receptor_atoms)
        problems += [f"site.alignment_atoms: {label} is no heavy atom of the scored receptor"
                     for label, a in zip(spec.site.alignment_atoms, found, strict=True)
                     if a is not None and a not in heavy]
        if len(alignment) == len(found) and degenerate(built.atoms.positions[alignment]):
            problems.append("site.alignment_atoms: the atoms lie on one line in the built "
                            "system and fix no superposition; name atoms off that line")
    if problems:
        return None, problems
    return Binding(receptor=receptor_atoms, components=components,
                   ligand=[int(held.atoms[i].ix) for i in order],
                   elements=[elements[i] for i in order], pairs=pairs,
                   alignment=alignment, differs=differs), []


def degenerate(positions) -> bool:
    """Whether atoms fix no superposition: fewer than three, or all on one line."""
    xyz = np.asarray(positions, dtype=np.float64)
    return len(xyz) < 3 or np.linalg.matrix_rank(xyz - xyz.mean(axis=0), tol=1e-3) < 2


def imaged(pocket, ligand, box) -> tuple[np.ndarray | None, np.ndarray]:
    """Copies of a frame's pocket and ligand (Å) for geometry alone: each made whole about
    its first atom by the minimum image under ``box`` (MDAnalysis dimensions, triclinic
    cells included), the ligand then moved by the lattice vector that brings its centre
    nearest the pocket's; as given where the frame has no box."""
    from MDAnalysis.lib.distances import minimize_vectors

    ligand = np.asarray(ligand, dtype=np.float64)
    pocket = None if pocket is None else np.asarray(pocket, dtype=np.float64)
    if box is None or not np.all(np.asarray(box)[:3] > 0):
        return pocket, ligand
    box = np.asarray(box, dtype=np.float32)

    def whole(xyz):
        return xyz[0] + minimize_vectors((xyz - xyz[0]).astype(np.float32), box)

    ligand = whole(ligand)
    if pocket is None:
        return None, ligand
    pocket = whole(pocket)
    centre, near = ligand.mean(axis=0), pocket.mean(axis=0)
    toward = near + minimize_vectors((centre - near)[None].astype(np.float32), box)[0]
    return pocket, ligand + (toward - centre)


def motion(mol, reference: tuple, frame: tuple) -> dict:
    """One frame's ligand motion from a reference, each of ``reference`` and ``frame`` its
    pocket (None where no alignment atoms are stated) and ligand imaged for geometry
    (``imaged``), and its ligand in the maps' frame, Å: the pocket-relative RMSD (the
    pocket superposed on the reference's, the ligand carried by that transform, minimized
    over the ligand's symmetry) with the mapping that gave it, or None and why; and the
    displacement in the maps' frame, nothing superposed, minimized over the same symmetry."""
    from myrmidon_study.poses import ligand_rmsd, symmetric_rmsd

    (ref_pocket, ref_ligand, ref_map), (pocket, ligand, mapped) = reference, frame
    out = {"map_displacement_a": symmetric_rmsd(mol, ref_map, mapped)[0]}
    if ref_pocket is None or pocket is None:
        return out | {"pocket_rmsd_a": None, "unavailable": ALIGNMENT_UNSPECIFIED}
    if degenerate(pocket) or degenerate(ref_pocket):
        return out | {"pocket_rmsd_a": None, "unavailable": POCKET_DEGENERATE}
    rmsd, mapping = ligand_rmsd(mol, ref_pocket, ref_ligand, pocket, ligand)
    return out | {"pocket_rmsd_a": rmsd, "mapping": list(mapping)}


def release_geometry(mol, binding: Binding, reference: tuple, frames: list[tuple],
                     shift_a, cutoffs: dict[str, float | None]) -> dict:
    """A release's geometry over its scored frames, each frame and the ``reference`` (the
    end of its parent refinement) as (positions in Å, MDAnalysis box or None): per frame
    the ligand's motion (``motion``; the maps' frame the positions moved by ``shift_a``)
    and each named pair's distance under the frame's box; per series its ``summary``, a
    pair's with its measurement's cutoff (``cutoffs``, by measurement). An unavailable
    frame is listed with its reason and counted as no valid frame, never as zero."""
    from MDAnalysis.lib.distances import calc_bonds

    def parts(xyz, box):
        xyz = np.asarray(xyz, dtype=np.float64)
        pocket, ligand = imaged(xyz[binding.alignment] if binding.alignment else None,
                                xyz[binding.ligand], box)
        return pocket, ligand, xyz[binding.ligand] + np.asarray(shift_a, dtype=np.float64)

    held = parts(*reference)
    rows = [motion(mol, held, parts(xyz, box)) for xyz, box in frames]
    pairs = {}
    for measure, named in binding.pairs.items():
        pairs[measure] = {}
        for pair, (i, j) in named.items():
            series = [float(calc_bonds(np.asarray(xyz, dtype=np.float32)[[i]],
                                       np.asarray(xyz, dtype=np.float32)[[j]],
                                       box=box if box is not None and np.all(
                                           np.asarray(box)[:3] > 0) else None)[0])
                      for xyz, box in frames]
            pairs[measure][pair] = {"atoms": [i + 1, j + 1], "distance_a": series,
                                    **summary(series, cutoffs.get(measure))}
    series = {key: [r[key] for r in rows] for key in ("pocket_rmsd_a", "map_displacement_a")}
    return {**series, "mapping": [r.get("mapping") for r in rows],
            "unavailable": [{"frame": k, "reason": r["unavailable"]}
                            for k, r in enumerate(rows) if "unavailable" in r],
            "summary": {key: summary(values) for key, values in series.items()},
            "pairs": pairs}


def _finite(value) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


def summary(values: list, cutoff: float | None = None) -> dict:
    """A series' valid and total frames, mean, minimum and maximum (None for each where no
    frame is valid), and its coverage; with ``cutoff``, the frames at or below it (hits) and
    hits per valid frame (None without a valid frame)."""
    held = [float(v) for v in values if _finite(v)]
    out = {"valid": len(held), "total": len(values),
           "mean": float(np.mean(held)) if held else None,
           "min": min(held) if held else None, "max": max(held) if held else None,
           "coverage": "none" if not held else "complete" if len(held) == len(values)
           else "partial"}
    if cutoff is not None:
        hits = sum(v <= cutoff for v in held)
        out |= {"cutoff_a": cutoff, "hits": hits,
                "occupancy": hits / len(held) if held else None}
    return out


def kept_frames(times: list[list[float]]) -> list[tuple[int, int]]:
    """The frames (segment, frame within it) a run of several segments keeps, in order: a
    frame at or after the time a later segment starts is dropped, so the frames a restart
    writes again are kept once, as the later segment wrote them."""
    starts = [segment[0] if segment else math.inf for segment in times]
    return [(s, f) for s, segment in enumerate(times)
            for f, t in enumerate(segment) if t < min(starts[s + 1:], default=math.inf)]


def release_status(records: list[dict], seed: int | None) -> str:
    """A release run's status from what each segment's run input states
    (``<run input>.myrmidon.json``): ``held`` where a segment applied density forces or
    restraints, ``unverified`` where one states neither, ``seed_differs`` where the first
    segment does not draw fresh velocities from ``seed`` (the release's locked seed;
    continuations carry their velocities on), else ``released``."""
    from myrmidon.workflows.ligand_placement.evidence import RELEASED

    if any(r.get("density_guided") or r.get("restrained_atoms") for r in records):
        return "held"
    if not records or any(not {"density_guided", "restrained_atoms"} <= set(r)
                          for r in records):
        return "unverified"
    drawn = records[0].get("velocities")
    if seed is not None and not isinstance(drawn, dict):
        return "unverified"
    if seed is not None and (not drawn.get("generated") or drawn.get("seed") != int(seed)):
        return "seed_differs"
    return RELEASED


def refined_poses(mol, supplied: dict[str, np.ndarray], refined: dict[str, np.ndarray]
                  ) -> dict:
    """Where the candidates' ligands stand at the end of refinement, heavy atoms in the
    molecule's order in the maps' frame (Å): each one's drift from its supplied
    coordinates and every pair's RMSD, nothing superposed, each minimized over the ligand's
    symmetry."""
    from itertools import combinations

    from myrmidon_study.poses import symmetric_rmsd

    names = sorted(refined)
    return {"drift_a": {n: symmetric_rmsd(mol, supplied[n], refined[n])[0] for n in names},
            "pairs": [{"left": a, "right": b,
                       "rmsd_a": symmetric_rmsd(mol, refined[a], refined[b])[0]}
                      for a, b in combinations(names, 2)]}
