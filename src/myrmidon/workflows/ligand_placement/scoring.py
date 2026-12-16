"""The scores a ligand placement's findings read, computed by the workflow itself once every
candidate has a terminal status: each release's latest collected run, its scored window of
frames, on the work map and then on the reserved map. Scoring the reserved map is the one
step that opens it.

```text
every candidate terminal ──► compare_refined: the candidates where refinement ended
  ──► each release: score_release(work), with its geometry ──► each release:
  score_release(reserved), the map read here for the first time ──► score_rigid: the
  assessment's rigid placements on the reserved map ──► one record per (release run, map
  role), one geometry record per release run, the findings' only source
```
"""

from __future__ import annotations

import json
from typing import Literal

import numpy as np
from pydantic import BaseModel

from myrmidon.core.observation import Observation, failed
from myrmidon.core.tool import ToolContext, recorded

#: the recorded step whose records the findings read
STEP = "ligand_placement_scores"


class ScoreRequest(BaseModel):
    """One release stage scored on one map, by the map's role."""

    release: str
    role: Literal["work", "reserved"]


def _shift(ws, refine: str) -> tuple[float, float, float]:
    """The shift vector the approved mandate locks on ``refine``, nm; zero where none."""
    from myrmidon.core.mandate import read_mandate
    from myrmidon.workflows.ligand_placement.compile import SHIFT_KEY

    held = read_mandate(ws)
    said = next((lock.keys[SHIFT_KEY] for lock in (held.locks if held else [])
                 if lock.target == refine and SHIFT_KEY in lock.keys), "0 0 0")
    return tuple(float(x) for x in str(said).split())


def assessed(ws) -> dict | None:
    """The assessment's record the approved mandate pins: the one ``assessment.json`` an
    assessment event wrote whose bytes the mandate pins and the file still holds; None
    where none, or more than one, is so pinned."""
    from myrmidon.core.artifacts import sha256_file
    from myrmidon.workflows.ligand_placement.evidence import pins

    held = pins(ws)
    written = {(a.path, a.sha256) for ev in ws.ledger.events()
               if ev.tool == "ligand_placement_assessment" and ev.ok for a in ev.outputs
               if a.path.endswith("assessment.json") and held.get(a.path) == a.sha256}
    if len(written) != 1:
        return None
    (path, sha256), = written
    try:
        return json.loads(ws.resolve(path).read_text()) \
            if sha256_file(ws.resolve(path)) == sha256 else None
    except (OSError, ValueError):
        return None


def scored_runs(ws, events) -> set[tuple[str, str, str]]:
    """Each (release, map role, run submission) a scoring event on the ledger scored, by
    the event alone, whatever its file holds now."""
    return {(ev.params.get("release", ""), ev.params.get("role", ""),
             a.path.rsplit("_", 1)[-1].removesuffix(".json"))
            for ev in events if ev.tool == STEP and ev.ok for a in ev.outputs}


def pose_states(ws, design) -> dict[str, str | None]:
    """The state of each candidate stage's latest run, as ``CryoEMPoseDesign.terminal``
    reads it: ``live`` while a job of the stage is pending or its failed run may still be
    recovered, ``failed`` once the walk recorded that run as the stage's end (as it last
    recorded, under the mandate it held), else ``collected``; None for a stage never
    run."""
    from myrmidon.core.stage_run import StageRun
    from myrmidon.execution.jobs import existing_jobstore
    from myrmidon.orchestration.continuation import RECOVERY_FILE

    store = existing_jobstore(ws)
    live = {label.split(":")[1] for r in (store.list(pending_only=True) if store else [])
            if (label := r.label or "").startswith("stage:")}
    try:
        recorded = json.loads((ws.state_dir / RECOVERY_FILE).read_text())
    except (OSError, ValueError):
        recorded = {}
    progress = recorded.get("progress") or {}
    states = {}
    for stage in design.stages():
        runs = StageRun.all(ws, stage, include_failed=True)
        run = runs[-1] if runs else None
        states[stage] = (None if run is None else "live" if stage in live
                         else run.status if run.status == "collected"
                         or (progress.get(stage) or {}).get("ended") == run.segments[-1].submission
                         else "live")
    return states


def settled(ws, design) -> bool:
    """Whether every candidate stands at a terminal status (``CryoEMPoseDesign.terminal``)."""
    return all(c["status"] != "running" for c in design.terminal(pose_states(ws, design)).values())


def _map_change(ws, design, record: dict, *, reserved: bool) -> Observation | None:
    """Check the work map before scoring and both assessed maps before opening the reserve."""
    from myrmidon.core.simulation import file_hash
    from myrmidon.workflows.ligand_placement.evidence import pinned_as, pins

    held = pins(ws)
    maps = {"work": design.work_map}
    if reserved:
        maps["reserved"] = design.reserved_map
    for role, path in maps.items():
        expected = (record["maps"].get(role) or {}).get("sha256")
        if (not expected or held.get(pinned_as(ws, path)) != expected
                or file_hash(ws, path) != expected):
            return failed("PLACEMENT_UNSCORABLE", f"The {role} map differs from the one "
                          "registered at assessment.", "Restore the approved map file.")
    return None


def _comparison(ws, protocol, events) -> str:
    """Bind the reserved scores to the approved maps, assessment and settings, the
    candidate histories and terminal states, and the work scores that fix each window."""
    import hashlib

    from myrmidon.core.mandate import read_mandate
    from myrmidon.core.stage_run import StageRun

    design = protocol.design_of("ligand_placement")
    mandate = read_mandate(ws)
    frozen = {
        "mandate": mandate.digest if mandate else None,
        "design": design.model_dump(mode="json"),
        "terminal": design.terminal(pose_states(ws, design)),
        "collections": [s.collection for run in StageRun.all(ws, include_failed=True)
                        if run.stage in design.stages() for s in run.segments],
        "work": [a.sha256 for e in events if e.tool == STEP and e.ok
                 and e.params["role"] == "work" for a in e.outputs],
    }
    return hashlib.sha256(json.dumps(frozen, sort_keys=True).encode()).hexdigest()


def _opened(ws, protocol) -> set[str]:
    """Publish scores together once the ledger covers every collected release.
    If a record is later lost, the surviving scores still stand, but opening the map
    requires every record to verify against the same frozen comparison."""
    from myrmidon.core.simulation import file_hash
    from myrmidon.core.stage_run import StageRun

    design = protocol.design_of("ligand_placement")
    events = list(ws.ledger.events())
    done = scored_runs(ws, events)
    if not any(role == "reserved" for _, role, _ in done) or not settled(ws, design):
        return set()
    releases = {stage: runs[-1] for c in design.candidates.values() for stage in c.release
                if (runs := StageRun.all(ws, stage))}
    if not releases or any((stage, "reserved", run.root_submission) not in done
                           for stage, run in releases.items()):
        return set()
    comparison = _comparison(ws, protocol, events)
    reserved = file_hash(ws, design.reserved_map)
    scored = {r["run_id"]: r["record"] for _, r in records(ws, events)
              if r.get("role") == "reserved" and r.get("comparison") == comparison
              and r["map"]["sha256"] == reserved}
    current = {run.run_id for run in releases.values()}
    opened = {scored[r] for r in current if r in scored}
    if current <= scored.keys():
        opened.add(design.reserved_map)
    return opened


def study_context(ws, protocol) -> tuple[dict, list]:
    """Withhold the reserved half-map and its scores through evaluation."""
    from myrmidon.core.artifacts import ArtifactRef

    design = protocol.design_of("ligand_placement")
    opened = _opened(ws, protocol) if design.reserved_map else set()
    sealed = bool(design.reserved_map) and design.reserved_map not in opened
    stated = design.model_dump(mode="json")
    if sealed:
        stated["reserved_map"] = ""
    maps = [ws.resolve(path) for path in (design.work_map, stated["reserved_map"]) if path]
    return ({"sealed_files": [design.reserved_map] if sealed else [],
             "opened_files": sorted(opened),
             "cryoem_pose": {**stated, "reserved_sealed": sealed}},
            [ArtifactRef.from_path(path, "density_map", ws.root) for path in maps
             if path.is_file()])


def _receptor(ws, record: dict) -> str | None:
    """The selected receptor the assessment record names, where the file still holds the
    bytes it recorded; None otherwise."""
    from myrmidon.core.artifacts import sha256_file

    held = record.get("receptor") or {}
    try:
        return held["path"] if sha256_file(ws.resolve(held["path"])) == held["sha256"] else None
    except (OSError, KeyError, TypeError):
        return None


def _joined(u, segments: int) -> list[int]:
    """The frames of a run read as one universe of its segments' trajectories, each once
    (``measures.kept_frames``): a restart's frames written again kept as the later segment
    wrote them."""
    from myrmidon.workflows.ligand_placement.measures import kept_frames

    counts = ([r.n_frames for r in u.trajectory.readers] if segments > 1
              else [len(u.trajectory)])
    times = [float(ts.time) for ts in u.trajectory]
    starts = np.cumsum([0, *counts])
    split = [times[a:b] for a, b in zip(starts[:-1], starts[1:], strict=True)]
    return [int(starts[s]) + f for s, f in kept_frames(split)]


@recorded(STEP)
def score_release(ctx: ToolContext, params: ScoreRequest) -> Observation:
    """A release's scored window (the pinned spec's ``evaluation.frames`` of its latest
    collected run's frames, every segment's trajectory joined, a restart's repeated frames
    once) scored on one map: each frame's ligand and the scored receptor (the selected
    receptor's heavy atoms as the build kept them, ``measures.bind``) moved into the maps'
    frame by its refinement's shift vector, the masked correlation of the map with their
    calculated density (``myrmidon_study.poses.local_map_correlation``) over the site mask
    (every candidate's supplied heavy atoms, ``site.mask_padding_nm``, as the assessment
    hashed them) at the resolution the assessment recorded, with the ligand's share of the
    calculated density and the receptor's correlation alone on the same mask. On the work
    map, the release's geometry too (``measures.release_geometry``), once per run whatever
    the map: against the end of its parent refinement, written to its own record. Refused
    for the reserved map until every candidate stands at a terminal status, for a run
    already scored on the map, and without an assessment record the approved spec made
    (``evidence.agreed``). Written to ``<release>_<role>_<submission>.json``."""
    from myrmidon.analysis.trajectory import universe
    from myrmidon.core.artifacts import ArtifactRef, sha256_file
    from myrmidon.core.simulation import read_protocol
    from myrmidon.core.stage_run import StageRun
    from myrmidon.orchestration.spec import pinned_spec
    from myrmidon.workflows.ligand_placement.assessment import (
        elements_of,
        mask_sha256,
        receptor_only,
        site_atoms,
    )
    from myrmidon.workflows.ligand_placement.evidence import agreed, scored
    from myrmidon.workflows.ligand_placement.measures import (
        bind,
        geometry_sha256,
        pinned_binding,
    )
    from myrmidon_study import poses

    ws = ctx.workspace
    protocol, pinned = read_protocol(ws), pinned_spec(ws)
    design = protocol.design_of("ligand_placement") if protocol is not None else None
    if design is None or pinned is None:
        return failed("PLACEMENT_UNSTATED", "the study holds no approved ligand placement")
    spec = pinned[1]
    name = next((n for n, c in design.candidates.items() if params.release in c.release), "")
    path = design.work_map if params.role == "work" else design.reserved_map
    if not name or not path:
        return failed("PLACEMENT_UNSCORABLE", f"{params.release} is no release of a candidate"
                      if not name else "the placement has no reserved map")
    if params.role == "reserved" and not settled(ws, design):
        return failed("RESERVED_MAP_SEALED", "a candidate has no terminal status yet: the "
                      "reserved map stays sealed")
    record = agreed(ws, spec)
    if record is None or "resolution" not in record or "mask_sha256" not in record:
        return failed("ASSESSMENT_UNRECORDED", "the study holds no assessment record the "
                      "approved spec made: its resolution and site mask are what every score "
                      "is computed by", "build the approved spec again so its assessment runs")
    receptor_file = _receptor(ws, record)
    if receptor_file is None:
        return failed("RECEPTOR_CHANGED", "the selected receptor the assessment read is gone "
                      "or changed", "build the approved spec again so its assessment runs")
    resolution = record["resolution"]
    runs = StageRun.all(ws, params.release)
    run = runs[-1] if runs else None
    trajectories = run.files("trajectory") if run is not None else []
    structure = run.file("structure") if run is not None else None
    if not trajectories or structure is None:
        return failed("RELEASE_UNSCORABLE", f"{params.release} has no collected run with a "
                      "trajectory and a structure")
    if (params.release, params.role, run.root_submission) in scored_runs(
            ws, ws.ledger.events()):
        return failed("RELEASE_ALREADY_SCORED", f"{run.run_id} is already scored on the "
                      f"{params.role} map: each run is scored once on each map")
    placements = site_atoms(ws, spec.design.candidates, record["chemistry"]["order"])
    if mask_sha256(placements) != record["mask_sha256"]:
        return failed("SITE_MASK_CHANGED", "the candidates' atoms are not the ones the "
                      "assessment drew the site mask from")
    binding, unbound = bind(ws, spec, receptor_file, structure.path)
    if binding is None:
        return failed("RELEASE_UNBOUND", f"{params.release}: " + "; ".join(unbound))
    if json.loads(json.dumps(binding.record())) != pinned_binding(ws, name):
        return failed("RELEASE_UNBOUND", f"{params.release}: its atoms are not the ones the "
                      f"approval pinned for {name}",
                      "build the approved spec again so its atoms are bound and pinned")
    if changed := _map_change(ws, design, record, reserved=params.role == "reserved"):
        return changed
    comparison = (_comparison(ws, protocol, ws.ledger.events())
                  if params.role == "reserved" else None)
    density = poses.read_map(ws.resolve(path))
    shift = _shift(ws, design.candidates[name].refine)
    mask = np.concatenate(placements)
    u = universe(ws.resolve(structure.path), *(ws.resolve(t.path) for t in trajectories))
    # the ligand's heavy atoms, as the assessment and the rigid placements are scored
    ligand, receptor = u.atoms[binding.ligand], u.atoms[binding.receptor]
    held_elements = elements_of(receptor)
    frames = scored(_joined(u, len(trajectories)), spec.evaluation.frames)
    radius = 10 * spec.site.mask_padding_nm
    held, alone, times, geometry_frames = [], [], [], []
    for frame in frames:
        ts = u.trajectory[frame]
        times.append(float(ts.time))
        background = (held_elements, poses.map_frame(receptor.positions / 10, shift))
        held.append(poses.local_map_correlation(
            density, {name: (binding.elements, poses.map_frame(ligand.positions / 10, shift))},
            resolution_a=resolution["a"], mask_radius_a=radius, receptor=background,
            mask_atoms=mask)[name])
        alone.append(receptor_only(density, background, resolution["a"], radius, mask))
        geometry_frames.append((u.atoms.positions.astype(np.float64),
                                None if ts.dimensions is None else np.array(ts.dimensions)))
    segments = [{"path": t.path, "sha256": t.sha256} for t in trajectories]
    record = {"release": params.release, "role": params.role, "run_id": run.run_id,
              "map": {"path": path, "sha256": density.sha256}, "frames": frames,
              "times_ps": times, "segments": segments,
              "fraction": spec.evaluation.frames, "mask_sha256": record["mask_sha256"],
              "correlation": [s.correlation for s in held],
              "ligand_share": [s.ligand_share for s in held],
              "receptor_only": [s.correlation for s in alone],
              "unavailable_by_frame": [s.unavailable or None for s in held],
              "unavailable": sorted({s.unavailable for s in held if s.unavailable}),
              "voxels": held[0].voxels if held else None,
              "model": dict(held[0].model) if held else {},
              "receptor": {"heavy_atoms": len(binding.receptor),
                           "components": binding.components},
              "resolution": resolution, "mask_radius_a": radius}
    if comparison:
        record["comparison"] = comparison
    # the run's submission names the file, so no record an earlier event points to changes
    out = ws.stage(STEP) / f"{params.release}_{params.role}_{run.root_submission}.json"
    if params.role == "reserved":
        # Register the destination before writing, even if the process stops before
        # the ledger records this release.
        ws.restrict_access((str(out),), blinded=False)
    out.write_text(json.dumps(record, indent=1))
    written = [ArtifactRef.from_path(out, "measurement_data", root=ws.root)]
    inputs = [ArtifactRef.from_path(ws.resolve(path), "density_map", root=ws.root),
              *(ArtifactRef.from_path(ws.resolve(t.path), "trajectory", root=ws.root)
                for t in trajectories)]
    if params.role == "work":
        parents = StageRun.all(ws, design.candidates[name].refine)
        parent = parents[-1].file("structure") if parents else None
        reference = universe(ws.resolve(parent.path)) if parent is not None else None
        # a geometry that cannot be measured is recorded unavailable with its reason; the
        # map scores stand
        reason = ("parent_refinement_left_no_structure" if reference is None
                  else "parent_refinement_atom_count_differs"
                  if len(reference.atoms) != len(u.atoms) else None)
        geometry = ({"geometry_sha256": geometry_sha256(spec), "summary": {}, "pairs": {},
                     "unavailable": [{"frame": None, "reason": reason}]}
                    if reason else _geometry(spec, binding, reference, geometry_frames, shift))
        geometry |= {"release": params.release, "role": "geometry", "run_id": run.run_id,
                     "frames": frames, "times_ps": times, "segments": segments,
                     "fraction": spec.evaluation.frames,
                     "parent": {"stage": design.candidates[name].refine,
                                "run_id": parents[-1].run_id if parents else None,
                                "path": parent.path if parent else None,
                                "sha256": sha256_file(ws.resolve(parent.path))
                                if parent else None},
                     "binding": binding.record()}
        traced = ws.stage(STEP) / f"{params.release}_geometry_{run.root_submission}.json"
        traced.write_text(json.dumps(geometry, indent=1))
        written.append(ArtifactRef.from_path(traced, "measurement_data", root=ws.root))
        if parent is not None:
            inputs.append(ArtifactRef.from_path(ws.resolve(parent.path), "structure",
                                                root=ws.root))
    return Observation(
        ok=True, summary=f"scored {len(frames)} frames of {params.release} on the "
        f"{params.role} map", artifacts=written, inputs=inputs)


def _geometry(spec, binding, reference, frames: list[tuple], shift) -> dict:
    """A release's geometry (``measures.release_geometry``) against the parent refinement's
    end (``reference``, a universe), with what it was computed by."""
    from myrmidon.workflows.ligand_placement.measures import geometry_sha256, release_geometry
    from myrmidon_study import poses

    positions = reference.atoms.positions.astype(np.float64)
    box = reference.trajectory.ts.dimensions
    mol = poses.heavy_atom_graph(binding.elements, positions[binding.ligand])
    cutoffs = {n: m.distance.cutoff_angstrom if m.distance else None
               for n, m in spec.measure.items()}
    return {"geometry_sha256": geometry_sha256(spec),
            **release_geometry(mol, binding, (positions, None if box is None else np.array(box)),
                               frames, 10 * np.asarray(shift), cutoffs)}


#: the recorded step that scores the assessment's rigid placements on the reserved map
RIGID_STEP = "ligand_placement_rigid_scores"
#: the recorded step that compares the candidates where their refinements ended
REFINED_STEP = "ligand_placement_refined_poses"


class RigidRequest(BaseModel):
    """The assessment record whose rigid placements are scored on the reserved map, by its
    hash."""

    assessment: str


class RefinedRequest(BaseModel):
    """The refinement runs compared, by candidate."""

    runs: dict[str, str]


@recorded(RIGID_STEP)
def score_rigid(ctx: ToolContext, params: RigidRequest) -> Observation:
    """Every rigid placement of the assessment (each candidate's and decoy's, as fitted to the
    work map) scored on the reserved map once every candidate stands at a terminal status:
    the same masked correlation, ligand share and receptor-alone correlation as the
    assessment's on the work map, at its resolution over its site mask; a null at no
    simulation cost, beside the releases' scores. Written to ``rigid_reserved.json``."""
    from myrmidon.core.artifacts import ArtifactRef, sha256_file
    from myrmidon.core.simulation import read_protocol
    from myrmidon.orchestration.spec import pinned_spec
    from myrmidon.workflows.ligand_placement.assessment import (
        _atoms,
        receptor_heavy,
        receptor_only,
        site_atoms,
    )
    from myrmidon.workflows.ligand_placement.evidence import agreed
    from myrmidon_study import poses

    ws = ctx.workspace
    protocol, pinned = read_protocol(ws), pinned_spec(ws)
    design = protocol.design_of("ligand_placement") if protocol is not None else None
    if design is None or not design.reserved_map:
        return failed("PLACEMENT_UNSCORABLE", "the study holds no placement with a reserved "
                      "map")
    if not settled(ws, design):
        return failed("RESERVED_MAP_SEALED", "a candidate has no terminal status yet: the "
                      "reserved map stays sealed")
    spec = pinned[1] if pinned is not None else None
    record = agreed(ws, spec) if spec is not None else None
    receptor_file = _receptor(ws, record or {})
    if record is None or receptor_file is None:
        return failed("ASSESSMENT_UNRECORDED", "the study holds no assessment record the "
                      "approved spec made, or its receptor changed")
    fitted = (record.get("placement") or {}).get("fitted") or {}
    if not fitted:
        return failed("RIGID_PLACEMENTS_UNRECORDED", "the assessment record lists no rigid "
                      "placement to score")
    changed = [n for n, f in fitted.items() if sha256_file(ws.resolve(f["path"])) != f["sha256"]]
    if changed:
        return failed("ASSESSMENT_UNRECORDED", "the rigid placements of "
                      f"{', '.join(changed)} are not the files the assessment wrote")
    if problem := _map_change(ws, design, record, reserved=True):
        return problem
    density = poses.read_map(ws.resolve(design.reserved_map))
    receptor = receptor_heavy(*_atoms(ws.resolve(receptor_file)))
    mask = np.concatenate(site_atoms(ws, spec.design.candidates, record["chemistry"]["order"]))
    radius = 10 * spec.site.mask_padding_nm
    # each placement's heavy atoms, as the assessment and every release are scored
    placed = {name: receptor_heavy(*_atoms(ws.resolve(held["path"])))
              for name, held in fitted.items()}
    scores = poses.local_map_correlation(density, placed, resolution_a=record["resolution"]["a"],
                                         mask_radius_a=radius, receptor=receptor,
                                         mask_atoms=mask)
    alone = receptor_only(density, receptor, record["resolution"]["a"], radius, mask)
    out = ws.stage(RIGID_STEP) / "rigid_reserved.json"
    out.write_text(json.dumps({
        "assessment": params.assessment,
        "map": {"path": design.reserved_map, "sha256": density.sha256},
        "scores": {n: {"kind": record["scores"].get(n, {}).get("kind"),
                       "correlation": s.correlation, "ligand_share": s.ligand_share,
                       **({"unavailable": s.unavailable} if s.unavailable else {})}
                   for n, s in scores.items()},
        "receptor_only": {"correlation": alone.correlation,
                          **({"unavailable": alone.unavailable} if alone.unavailable else {})},
        "resolution": record["resolution"], "mask_radius_a": radius}, indent=1))
    return Observation(
        ok=True, summary=f"scored {len(scores)} rigid placements on the reserved map",
        artifacts=[ArtifactRef.from_path(out, "measurement_data", root=ws.root)],
        inputs=[ArtifactRef.from_path(ws.resolve(design.reserved_map), "density_map",
                                      root=ws.root),
                *(ArtifactRef.from_path(ws.resolve(f["path"]), "structure", root=ws.root)
                  for f in fitted.values())])


@recorded(REFINED_STEP)
def compare_refined(ctx: ToolContext, params: RefinedRequest) -> Observation:
    """Where each candidate's ligand stands at the end of its refinement (the run named in
    ``params``, its structure moved into the maps' frame by its shift vector):
    ``measures.refined_poses``, each candidate's drift from its supplied coordinates and
    every pair's RMSD; a candidate whose refinement left no structure is listed with the
    reason. Written to ``refined_<hash of the runs>.json``."""
    import hashlib

    from myrmidon.analysis.trajectory import universe
    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.simulation import read_protocol
    from myrmidon.core.stage_run import StageRun
    from myrmidon.orchestration.spec import pinned_spec
    from myrmidon.workflows.ligand_placement.assessment import ligand_atoms
    from myrmidon.workflows.ligand_placement.evidence import agreed
    from myrmidon.workflows.ligand_placement.measures import bind, refined_poses
    from myrmidon_study import poses

    ws = ctx.workspace
    protocol, pinned = read_protocol(ws), pinned_spec(ws)
    design = protocol.design_of("ligand_placement") if protocol is not None else None
    spec = pinned[1] if pinned is not None else None
    record = agreed(ws, spec) if spec is not None else None
    receptor_file = _receptor(ws, record or {})
    if design is None or record is None or receptor_file is None:
        return failed("ASSESSMENT_UNRECORDED", "the study holds no approved placement with "
                      "the assessment record its spec made")
    order = record["chemistry"]["order"]
    supplied, refined, held, inputs, elements = {}, {}, {}, [], []
    for name, candidate in sorted(design.candidates.items()):
        runs = [r for r in StageRun.all(ws, candidate.refine) if r.run_id == params.runs.get(name)]
        structure = runs[0].file("structure") if runs else None
        if structure is None:
            held[name] = {"unavailable": "refinement_left_no_structure"}
            continue
        binding, unbound = bind(ws, spec, receptor_file, structure.path)
        if binding is None:
            held[name] = {"unavailable": "; ".join(unbound)}
            continue
        xyz = universe(ws.resolve(structure.path)).atoms.positions.astype(np.float64)
        refined[name] = xyz[binding.ligand] + 10 * np.asarray(_shift(ws, candidate.refine))
        supplied[name] = ligand_atoms(ws.resolve(spec.design.candidates[name]))[2][order[name]]
        held[name] = {"run_id": runs[0].run_id, "path": structure.path,
                      "sha256": structure.sha256}
        inputs.append(ArtifactRef.from_path(ws.resolve(structure.path), "structure",
                                            root=ws.root))
        elements = binding.elements
    compared = (refined_poses(poses.heavy_atom_graph(elements, next(iter(supplied.values()))),
                              supplied, refined) if refined else {"drift_a": {}, "pairs": []})
    out = ws.stage(REFINED_STEP) / ("refined_" + hashlib.sha256(json.dumps(
        params.runs, sort_keys=True).encode()).hexdigest()[:12] + ".json")
    out.write_text(json.dumps({"candidates": held, **compared}, indent=1))
    return Observation(
        ok=True, summary=f"compared {len(refined)} refined candidates",
        artifacts=[ArtifactRef.from_path(out, "measurement_data", root=ws.root)],
        inputs=inputs)


def records(ws, events) -> list[tuple[int, dict]]:
    """Every score record on the ledger, with the order of its event, its path and event
    named in it: a file whose bytes are not the ones the ledger recorded is no record."""
    from myrmidon.core.artifacts import sha256_file

    out = []
    for n, ev in enumerate(events):
        if ev.tool != STEP or not ev.ok:
            continue
        for artifact in ev.outputs:
            path = ws.resolve(artifact.path)
            try:
                if sha256_file(path) != artifact.sha256:
                    continue
                out.append((n, {**json.loads(path.read_text()), "record": artifact.path,
                                "event": ev.event_id}))
            except (OSError, ValueError):
                continue
    return out


def evaluate(ctx: ToolContext) -> Observation | None:
    """The walk's hook once every stage is walked: with every candidate at a terminal
    status, the candidates compared where their refinements ended (``compare_refined``,
    once per set of refinement runs), each release's latest collected run scored on the
    work map, then on the reserved map, each (run, map role) once, and the assessment's
    rigid placements on the reserved map, tried once per assessment record (``score_rigid``,
    whose failure stops nothing); None where nothing is left to do or a candidate has no
    terminal status yet, else the first step that failed or the last."""
    from myrmidon.core.simulation import read_protocol
    from myrmidon.core.stage_run import StageRun

    ws = ctx.workspace
    protocol = read_protocol(ws)
    design = protocol.design_of("ligand_placement") if protocol is not None else None
    if design is None or not settled(ws, design):
        return None
    events = list(ws.ledger.events())
    done = scored_runs(ws, events)
    last = None
    refines = {n: runs[-1].run_id for n, c in design.candidates.items()
               if (runs := StageRun.all(ws, c.refine))}
    if not any(ev.tool == REFINED_STEP and ev.ok and ev.params.get("runs") == refines
               for ev in events):
        last = compare_refined(ctx, RefinedRequest(runs=refines))
        if not last.ok:
            return last
    for role in ("work", "reserved") if design.reserved_map else ("work",):
        for candidate in design.candidates.values():
            for release in candidate.release:
                runs = StageRun.all(ws, release)
                if not runs or (release, role, runs[-1].root_submission) in done:
                    continue
                last = score_release(ctx, ScoreRequest(release=release, role=role))
                if not last.ok:
                    return last
    from myrmidon.workflows.ligand_placement.evidence import pins

    written = [sha for path, sha in pins(ws).items() if path.endswith("assessment.json")]
    if design.reserved_map and written and not any(
            ev.tool == RIGID_STEP and ev.params.get("assessment") == written[0]
            for ev in events):
        # a measurement beside the others, tried once: where it fails, its event records
        # why and nothing else stops
        rigid = score_rigid(ctx, RigidRequest(assessment=written[0]))
        last = rigid if rigid.ok else last
    return last


def latest(ws, events, step: str) -> dict | None:
    """The record the latest successful event of ``step`` wrote, where its file still holds
    the bytes the ledger recorded; None where none does."""
    from myrmidon.core.artifacts import sha256_file

    for ev in reversed(list(events)):
        if ev.tool != step or not ev.ok:
            continue
        for artifact in ev.outputs:
            try:
                path = ws.resolve(artifact.path)
                if sha256_file(path) == artifact.sha256:
                    return {**json.loads(path.read_text()), "record": artifact.path,
                            "event": ev.event_id}
            except (OSError, ValueError):
                continue
        return None
    return None
