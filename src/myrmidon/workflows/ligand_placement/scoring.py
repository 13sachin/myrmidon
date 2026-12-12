"""The scores a ligand placement's findings read, computed by the workflow itself once every
candidate has a terminal status: each release's latest collected run, its scored window of
frames, on the work map and then on the reserved map. Scoring the reserved map is the one
step that opens it.

```text
every candidate terminal ──► each release: score_release(work) ──► each release:
  score_release(reserved), the map read here for the first time ──► one record per
  (release run, map role), the findings' only source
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
#: the key a refinement's lock moves the built atoms into the maps' frame by
SHIFT_KEY = "density-guided-simulation-shift-vector"


class ScoreRequest(BaseModel):
    """One release stage scored on one map, by the map's role."""

    release: str
    role: Literal["work", "reserved"]


def _elements(atoms) -> list[str]:
    stated = list(atoms.elements) if hasattr(atoms, "elements") else []
    return [e.strip().capitalize() if e.strip() else name.lstrip("0123456789")[:1].upper()
            for e, name in zip(stated or [""] * len(atoms), atoms.names, strict=True)]


def _shift(ws, refine: str) -> tuple[float, float, float]:
    """The shift vector the approved mandate locks on ``refine``, nm; zero where none."""
    from myrmidon.core.mandate import read_mandate

    held = read_mandate(ws)
    said = next((lock.keys[SHIFT_KEY] for lock in (held.locks if held else [])
                 if lock.target == refine and SHIFT_KEY in lock.keys), "0 0 0")
    return tuple(float(x) for x in str(said).split())


def _resolution(ws, work) -> dict:
    """The resolution the assessment recorded, else the same rule applied to the work map."""
    from myrmidon.workflows.ligand_placement.assessment import RESOLUTION_BASIS, model_resolution

    try:
        held = json.loads((ws.stage("ligand_placement_assessment")
                           / "assessment.json").read_text())["resolution"]
    except (OSError, ValueError, KeyError):
        held = {"a": model_resolution(work), "basis": RESOLUTION_BASIS}
    return held


def settled(ws, design) -> bool:
    """Whether every candidate stands at a terminal status (``CryoEMPoseDesign.terminal``)."""
    from myrmidon.execution.study_context import pose_states

    return all(c["status"] != "running" for c in design.terminal(pose_states(ws, design)).values())


@recorded(STEP)
def score_release(ctx: ToolContext, params: ScoreRequest) -> Observation:
    """A release's scored window (the pinned spec's ``evaluation.frames`` of its latest
    collected run's frames) scored on one map: each frame's ligand and receptor moved into
    the maps' frame by its refinement's shift vector, the masked correlation of the map with
    their calculated density (``myrmidon_study.poses.local_map_correlation``) over the site
    mask (every candidate's supplied atoms, ``site.mask_padding_nm``) at the assessment's
    resolution. The reserved map is refused until every candidate stands at a terminal
    status. Written to ``<release>_<role>.json``."""
    from myrmidon.analysis.trajectory import universe
    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.simulation import read_protocol
    from myrmidon.core.stage_run import StageRun
    from myrmidon.orchestration.spec import pinned_spec
    from myrmidon.workflows.ligand_placement.assessment import _atoms
    from myrmidon.workflows.ligand_placement.evidence import scored
    from myrmidon_study import poses

    ws = ctx.workspace
    protocol, pinned = read_protocol(ws), pinned_spec(ws)
    design = protocol.cryoem_pose if protocol is not None else None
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
    runs = StageRun.all(ws, params.release)
    run = runs[-1] if runs else None
    trajectory = run.file("trajectory") if run is not None else None
    structure = run.file("structure") if run is not None else None
    if trajectory is None or structure is None:
        return failed("RELEASE_UNSCORABLE", f"{params.release} has no collected run with a "
                      "trajectory and a structure")
    density, work = poses.read_map(ws.resolve(path)), poses.read_map(ws.resolve(design.work_map))
    resolution = _resolution(ws, work)
    shift = _shift(ws, design.candidates[name].refine)
    mask = np.concatenate([_atoms(ws.resolve(p))[1] for p in spec.design.candidates.values()])
    u = universe(ws.resolve(structure.path), ws.resolve(trajectory.path))
    ligand, receptor = u.select_atoms(f"resname {spec.ligand}"), u.select_atoms("protein")
    frames = scored(list(range(len(u.trajectory))), spec.evaluation.frames)
    held = []
    for frame in frames:
        u.trajectory[frame]
        score = poses.local_map_correlation(
            density, {name: (_elements(ligand), poses.map_frame(ligand.positions / 10, shift))},
            resolution_a=resolution["a"], mask_radius_a=10 * spec.site.mask_padding_nm,
            receptor=(_elements(receptor), poses.map_frame(receptor.positions / 10, shift))
            if len(receptor) else None, mask_atoms=mask)[name]
        held.append(score)
    record = {"release": params.release, "role": params.role, "run_id": run.run_id,
              "map": {"path": path, "sha256": density.sha256}, "frames": frames,
              "correlation": [s.correlation for s in held],
              "unavailable": sorted({s.unavailable for s in held if s.unavailable}),
              "resolution": resolution, "mask_radius_a": 10 * spec.site.mask_padding_nm}
    where = ws.stage(STEP)
    out = where / f"{params.release}_{params.role}.json"
    out.write_text(json.dumps(record, indent=1))
    return Observation(
        ok=True, summary=f"scored {len(frames)} frames of {params.release} on the "
        f"{params.role} map",
        artifacts=[ArtifactRef.from_path(out, "measurement_data", root=ws.root)],
        inputs=[ArtifactRef.from_path(ws.resolve(path), "density_map", root=ws.root),
                ArtifactRef.from_path(ws.resolve(trajectory.path), "trajectory", root=ws.root)])


def records(ws, events) -> list[tuple[int, dict]]:
    """Every score record on the ledger, with the order of its event."""
    out = []
    for n, ev in enumerate(events):
        if ev.tool != STEP or not ev.ok:
            continue
        for artifact in ev.outputs:
            try:
                out.append((n, json.loads(ws.resolve(artifact.path).read_text())))
            except (OSError, ValueError):
                continue
    return out


def evaluate(ctx: ToolContext) -> Observation | None:
    """The walk's hook once every stage is walked: with every candidate at a terminal
    status, each release's latest collected run scored on the work map, then on the
    reserved map, each (run, map role) once; None where nothing is left to score or a
    candidate has no terminal status yet, else the first step that failed or the last."""
    from myrmidon.core.simulation import read_protocol
    from myrmidon.core.stage_run import StageRun

    ws = ctx.workspace
    protocol = read_protocol(ws)
    design = protocol.cryoem_pose if protocol is not None else None
    if design is None or not settled(ws, design):
        return None
    done = {(r["run_id"], r["role"]) for _, r in records(ws, ws.ledger.events())}
    last = None
    for role in ("work", "reserved") if design.reserved_map else ("work",):
        for candidate in design.candidates.values():
            for release in candidate.release:
                runs = StageRun.all(ws, release)
                if not runs or (runs[-1].run_id, role) in done:
                    continue
                last = score_release(ctx, ScoreRequest(release=release, role=role))
                if not last.ok:
                    return last
    return last
