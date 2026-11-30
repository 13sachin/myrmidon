"""A scene to turn by hand, offline: one self-contained page drawing the focus and the
residues around it on a canvas, and the scene as a script for each viewer.

The page holds its coordinates and its code and asks the network for nothing, so it opens
from the study's directory on a machine with no renderer and no connection.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from myrmidon.analysis.viz.scene import SceneRevision

#: the atoms a page draws at most, nearest the focus first: the page stays under a megabyte
MAX_ATOMS = 4000
#: element (an atom name's first letter) -> colour
COLOURS = {"C": "#5f6b7a", "N": "#2f5fd0", "O": "#d03a2f", "S": "#c9a227", "H": "#c8ccd2",
           "P": "#d07a1f"}
PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>__TITLE__</title>
<style>body{margin:0;font:14px system-ui,sans-serif;background:#fff;color:#111}
canvas{display:block;width:100vw;height:calc(100vh - 2.4em);cursor:grab}
p{margin:.5em 1em}</style></head><body>
<p>__TITLE__ — drag to turn, wheel to zoom; frames after the first are drawn in their
ensemble's colour.</p><canvas id="c"></canvas>
<script id="scene" type="application/json">__DATA__</script>
<script>
const D = JSON.parse(document.getElementById("scene").textContent);
const c = document.getElementById("c"), g = c.getContext("2d");
let R = D.rotation, zoom = 1, drag = null;
const mul = (a, b) => a.map(r => [0, 1, 2].map(
  j => r[0]*b[0][j] + r[1]*b[1][j] + r[2]*b[2][j]));
function turn(ax, ay) {
  const cx = Math.cos(ax), sx = Math.sin(ax), cy = Math.cos(ay), sy = Math.sin(ay);
  R = mul(mul([[1,0,0],[0,cx,-sx],[0,sx,cx]], [[cy,0,sy],[0,1,0],[-sy,0,cy]]), R);
}
function draw() {
  c.width = c.clientWidth; c.height = c.clientHeight;
  const s = zoom * Math.min(c.width, c.height) / (2 * D.half_width);
  const at = p => { const q = p.map((v, i) => v - D.center[i]);
    return [c.width/2 + s*(R[0][0]*q[0]+R[0][1]*q[1]+R[0][2]*q[2]),
            c.height/2 - s*(R[1][0]*q[0]+R[1][1]*q[1]+R[1][2]*q[2]),
            R[2][0]*q[0]+R[2][1]*q[1]+R[2][2]*q[2]]; };
  const items = [];
  D.frames.forEach((f, n) => { const P = f.xyz.map(at);
    D.bonds.forEach(([i, j]) => items.push({z: (P[i][2]+P[j][2])/2, a: P[i], b: P[j],
      colour: n ? f.colour : null, i, j}));
    if (!n) P.forEach((p, i) => items.push({z: p[2], p, i})); });
  items.sort((x, y) => x.z - y.z);
  for (const it of items) {
    if (it.p) { g.fillStyle = D.colours[it.i]; g.beginPath();
      g.arc(it.p[0], it.p[1], (D.focus[it.i] ? .42 : .26) * s, 0, 7); g.fill(); }
    else { g.strokeStyle = it.colour || D.colours[it.i]; g.lineWidth = (it.colour ? .1 : .16) * s;
      g.beginPath(); g.moveTo(it.a[0], it.a[1]); g.lineTo(it.b[0], it.b[1]); g.stroke(); }
  }
}
c.onmousedown = e => drag = [e.clientX, e.clientY];
onmouseup = () => drag = null;
onmousemove = e => { if (!drag) return; turn((e.clientY-drag[1])/150, (e.clientX-drag[0])/150);
  drag = [e.clientX, e.clientY]; draw(); };
c.onwheel = e => { e.preventDefault(); zoom *= e.deltaY < 0 ? 1.1 : 1/1.1; draw(); };
onresize = draw; draw();
</script></body></html>
"""


def scene_data(scene: SceneRevision, root: Path) -> dict:
    """What the page draws: the focus and the residues with an atom within the scene's
    shell of it (every atom, for a scene with no focus; the nearest ``MAX_ATOMS`` at most),
    each frame's coordinates of those atoms, the bonds among them from the scene's bond
    table, and the front view to start from."""
    from MDAnalysis.lib.distances import capped_distance

    from myrmidon.analysis.trajectory import universe

    frames = [universe(root / m.path) for m in scene.models]
    first = frames[0].atoms
    focal = np.zeros(len(first), dtype=bool)
    for a, b in scene.spans.get("focus", []):
        focal[a - 1:b] = True
    centre = first.positions[focal].mean(axis=0) if focal.any() else first.positions.mean(axis=0)
    if focal.any():
        close = capped_distance(first.positions, first.positions[focal], scene.shell_angstrom,
                                return_distances=False)[:, 0]
        near = np.isin(first.resindices, first.resindices[close])
    else:
        near = np.ones(len(first), dtype=bool)
    order = np.argsort(np.linalg.norm(first.positions - centre, axis=1))
    kept = np.sort(order[near[order]][:MAX_ATOMS])
    place = {int(atom): n for n, atom in enumerate(kept)}
    pairs = json.loads((root / scene.bonds).read_text()) if scene.bonds else []
    front = next((p for p in scene.poses if p.name == "front"), None)
    reach = float(np.linalg.norm(first.positions[kept] - centre, axis=1).max()) if len(kept) else 1
    return {
        "center": [round(float(v), 3) for v in centre],
        "rotation": front.rotation if front else [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
        "half_width": front.half_width_angstrom if front else max(reach, 1.0),
        "colours": [COLOURS.get(str(n)[:1], "#8a8f98") for n in first.names[kept]],
        "focus": [bool(v) for v in focal[kept]],
        "bonds": [[place[a - 1], place[b - 1]] for a, b in pairs
                  if a - 1 in place and b - 1 in place],
        "frames": [{"xyz": np.round(u.atoms.positions[kept].astype(float), 3).tolist(),
                    "colour": "#d07a1f" if m.ensemble == "compare" else "#1f8fa0"}
                   for u, m in zip(frames, scene.models, strict=True)
                   if len(u.atoms) == len(first)]}


def write_interactive_scene(scene: SceneRevision, root: Path, out_dir: Path) -> list[Path]:
    """The scene as files a researcher opens without the harness, in ``out_dir``: the page,
    and the script that builds the scene in VMD and in ChimeraX (models under ``root``)."""
    from myrmidon.analysis.viz.chimerax import (
        camera_commands,
        scene_commands,
        volume_commands,
    )
    from myrmidon.analysis.viz.scene import AtomVectorManifest
    from myrmidon.analysis.viz.vmd import compile_tcl

    stem = out_dir / f"{scene.scene_id}.r{scene.revision}"
    title = f"{scene.scene_id} revision {scene.revision}"
    page = stem.with_name(stem.name + ".html")
    page.write_text(PAGE.replace("__TITLE__", title).replace(
        "__DATA__", json.dumps(scene_data(scene, root), separators=(",", ":"))))
    tcl = stem.with_name(stem.name + ".scene.tcl")
    tcl.write_text(compile_tcl(
        scene, root, [], width=800, height=600, renderer="POV3",
        bonds=json.loads((root / scene.bonds).read_text()) if scene.bonds else None,
        vectors=AtomVectorManifest.model_validate_json(
            (root / scene.vectors.path).read_text()) if scene.vectors else None))
    # a script run in a fresh ChimeraX numbers the models it opens from 1
    fresh = scene.model_copy(update={"models": [
        m.model_copy(update={"id": f"#{n}"}) for n, m in enumerate(scene.models, 1)]})
    front = next((p for p in scene.poses if p.name == "front"), None)
    next_id = f"#{len(fresh.models) + 1}"
    ref_lines: list[str] = []
    if fresh.reference_structure:
        ids = ",".join(m.id.lstrip("#") for m in fresh.models)
        ref_lines = [f'open "{root / fresh.reference_structure}"',
                     f"matchmaker #{ids} to {next_id}", f"close {next_id}"]
    vol_lines: list[str] = []
    if fresh.volume is not None:
        zone_target = ("vizfocus" if fresh.spans.get("focus")
                       else (fresh.models[0].id if fresh.models else ""))
        vol_lines = [f'open "{root / fresh.volume.path}"',
                     *volume_commands(next_id, fresh.volume, zone_target=zone_target)]
    cxc = stem.with_name(stem.name + ".scene.cxc")
    cxc.write_text("\n".join([*(f'open "{root / m.path}"' for m in fresh.models),
                              *ref_lines,
                              *scene_commands(fresh, None),
                              *vol_lines,
                              *(camera_commands(front, "vizfocus" if fresh.spans.get("focus")
                                                else "") if front else ["view"])]) + "\n")
    return [page, tcl, cxc]
