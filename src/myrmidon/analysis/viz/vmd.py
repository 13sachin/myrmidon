"""Headless VMD: a scene revision compiled to one Tcl script, run in text mode, each view
ray-traced by POV-Ray (or VMD's built-in Tachyon where POV-Ray is not found).

    revision ──► script: each model loaded and its molecule id read back, the topology's
                 bond table set in place of VMD's distance guess, representations by atom
                 index, the camera's matrices per view, one scene file a view
            ──► vmd -dispdev text (no display) ──► povray per view ──► .png

VMD holds nothing between calls: the script is the whole scene, raw commands included, so a
drawing is reproduced by running it again.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

from myrmidon.analysis.viz.backend import VizRenderError
from myrmidon.analysis.viz.camera import CameraPose
from myrmidon.analysis.viz.scene import AtomVectorManifest, SceneRevision
from myrmidon.core.tool import ToolContext
from myrmidon.engines import process

#: VMD's POV-Ray camera stands 4 of its scaled units from what it looks at, and POV-Ray 3.7
#: refuses that camera as VMD 1.9.4 writes it ("Viewing angle has to be smaller than 180
#: degrees"). Given this angle it is taken, and one scaled unit is half the image's width
#: (measured on rendered atoms): a pose's half-width is drawn at a scale of 1 / half-width.
POV_CAMERA_ANGLE = math.degrees(2 * math.atan(1 / 4))
#: a preset -> the material its atoms are drawn in
MATERIALS = {"": "Opaque", "paper": "AOShiny", "flat": "Diffuse", "qmmm": "AOShiny"}
#: VMD colour ids: the cartoon, then each ensemble's frames after the first
SILVER, ENSEMBLE = 6, {"primary": 10, "compare": 3}
_MODEL = re.compile(r"^VIZ_MODEL (\d+) (\S+)$", re.M)
_FAILED = re.compile(r"^VIZ_COMMAND_FAILED (\d+) (.*)$", re.M)
_ERROR = re.compile(r"^VIZ_ERROR (.*)$", re.M)
ARROW = """\
proc viz_arrow {mol index dx dy dz} {
  set sel [atomselect $mol "index $index"]
  set from [lindex [$sel get {x y z}] 0]
  $sel delete
  set to [vecadd $from [list $dx $dy $dz]]
  set neck [vecadd $from [vecscale 0.6 [vecsub $to $from]]]
  graphics $mol color red
  graphics $mol cylinder $from $neck radius 0.09 resolution 18 filled yes
  graphics $mol cone $neck $to radius 0.22 resolution 18
}"""


def bond_neighbours(pairs: list[list[int]]) -> list[list[int]]:
    """Each atom's bonded partners, 0-based and in atom order up to the last bonded atom, as
    ``setbonds`` takes them, from 1-based pairs."""
    partners: list[list[int]] = [[] for _ in range(max((b for p in pairs for b in p), default=0))]
    for a, b in pairs:
        partners[a - 1].append(b - 1)
        partners[b - 1].append(a - 1)
    return [sorted(p) for p in partners]


def index_selection(spans) -> str:
    """VMD's selection of 1-based inclusive spans, 0-based; ``none`` for no atoms."""
    return "index " + " ".join(f"{a - 1} to {b - 1}" for a, b in spans) if spans else "none"


def camera_lines(pose: CameraPose) -> list[str]:
    """The pose as every molecule's view matrices: its centre at the origin, its rotation,
    and the scale at which its half-width is one unit."""
    scale = 1.0 / pose.half_width_angstrom

    def matrix(rows) -> str:
        return " ".join("{" + " ".join(f"{v:.7f}" for v in row) + "}" for row in rows)

    rotate = matrix([(*row, 0.0) for row in pose.rotation] + [(0.0, 0.0, 0.0, 1.0)])
    zoom = matrix([[scale * (i == j) if i < 3 else float(j == 3) for j in range(4)]
                   for i in range(4)])
    offset = " ".join(f"{-v:.5f}" for v in pose.center)
    return ["foreach m [molinfo list] {",
            f"  molinfo $m set center_matrix [list [transoffset {{{offset}}}]]",
            f"  molinfo $m set rotate_matrix [list {{{rotate}}}]",
            f"  molinfo $m set scale_matrix [list {{{zoom}}}]",
            "  molinfo $m set global_matrix [list [transidentity]]",
            "}"]


def _shell(scene: SceneRevision, focus: str) -> str:
    return (f"(same residue as within {scene.shell_angstrom:g} of ({focus})) and not "
            f"({focus}) and noh")


def _representations(scene: SceneRevision, first: bool, ensemble: str) -> list[tuple]:
    """(style, selection, colouring, material) of each representation of a model: the
    first in full — its cartoon, the cartoon of what a view finds in front of the focus
    (none until a view names it), the focus, the residues around it — and a later frame as
    its focus alone in its ensemble's colour."""
    material = MATERIALS[scene.preset]
    focus = index_selection(scene.spans.get("focus"))
    if not first:
        return [("Licorice 0.1 12 12", f"({focus}) and noh" if focus != "none" else
                 "noh and not water", f"ColorID {ENSEMBLE[ensemble]}", material)]
    qm = index_selection(scene.spans.get("qm_selection"))
    ghosted = scene.preset == "qmmm" and qm != "none"
    reps = [("NewCartoon 0.28 18 4.1 0", "all", f"ColorID {SILVER}",
             "Ghost" if ghosted else material),
            ("NewCartoon 0.28 18 4.1 0", "none", f"ColorID {SILVER}", "Ghost")]
    if focus == "none":
        reps.append(("Licorice 0.2 18 18", "not protein and not nucleic and not water",
                     "Name", material))
    else:
        reps += [("CPK 0.9 0.3 18 18", focus, "Name", material),
                 ("Licorice 0.2 18 18", _shell(scene, focus), "Name", material)]
    if ghosted:
        reps.append(("CPK 1.0 0.3 18 18", qm, "Name", material))
    return reps


def compile_tcl(scene: SceneRevision, root: Path, shots: list[tuple[CameraPose | None, Path]],
                *, width: int, height: int, renderer: str,
                bonds: list[list[int]] | None = None,
                vectors: AtomVectorManifest | None = None) -> str:
    """The script that builds ``scene`` (files under ``root``) and writes a scene file for
    each of ``shots``. It prints ``VIZ_MODEL <n> <molid>`` for each model as loaded, and
    ``VIZ_COMMAND_FAILED <n> <why>`` then stops at the first raw command that fails."""
    lines = ["display projection Orthographic", "display depthcue off",
             f"display resize {width} {height}",
             "axes location Off", "color Display Background white",
             "material change opacity Ghost 0.16", ARROW]
    if bonds is not None:
        table = " ".join("{" + " ".join(map(str, p)) + "}" for p in bond_neighbours(bonds))
        lines.append(f"set bonds {{{table}}}")
    for n, model in enumerate(scene.models):
        lines += [f"set model({n}) [mol new {{{root / model.path}}} "
                  f"autobonds {'off' if bonds is not None else 'on'} waitfor all]",
                  f'puts "VIZ_MODEL {n} $model({n})"', f"mol delrep 0 $model({n})"]
        if bonds is not None:
            # an atom after the last bonded one (an ion) has no partners
            lines += [f"set all [atomselect $model({n}) all]",
                      "while {[llength $bonds] < [$all num]} {lappend bonds {}}",
                      "$all setbonds $bonds", "$all delete"]
        for style, selection, colour, material in _representations(
                scene, n == 0, model.ensemble):
            lines += [f"mol representation {style}", f'mol selection "{selection}"',
                      f"mol color {colour}", f"mol material {material}",
                      f"mol addrep $model({n})"]
    if vectors is not None and scene.vectors is not None:
        lines += [f"viz_arrow $model(0) {atom - 1} "
                  + " ".join(f"{v * scene.vectors.angstrom_per_unit:.4f}" for v in vector)
                  for atom, vector in zip(vectors.atoms, vectors.vectors, strict=True)]
    if scene.volume is not None:
        lines += [f"set volume [mol new {{{root / scene.volume.path}}} waitfor all]",
                  "mol delrep 0 $volume"]
        for n, isovalue in enumerate(scene.volume.isovalues):
            lines += [f"mol representation Isosurface {isovalue:g} 0 0 0 1 1",
                      f"mol color ColorID {n % 2}", "mol material Transparent",
                      "mol addrep $volume"]
    for n, command in enumerate(scene.commands):
        lines.append(f"if {{[catch {{{command}}} message]}} "
                     f'{{puts "VIZ_COMMAND_FAILED {n} $message"; return}}')
    focus = index_selection(scene.spans.get("focus"))
    for pose, path in shots:
        lines += camera_lines(pose) if pose else ["display resetview"]
        # what this view finds in front of the focus: its cartoon ghosted, its sticks hidden
        front = index_selection(pose.occluder_spans if pose else ())
        lines += [f'mol modselect 0 $model(0) "not ({front})"',
                  f'mol modselect 1 $model(0) "{front}"']
        if focus != "none":
            lines.append(f'mol modselect 3 $model(0) "{_shell(scene, focus)} and not ({front})"')
        lines.append(f"render {renderer} {{{path}}}" + (" true" if renderer == "POV3" else ""))
    return "\n".join(lines) + "\n"


class VmdBackend:
    name = "vmd"

    def _run(self, ctx: ToolContext, script: Path) -> str:
        """VMD's output after sourcing ``script``; VizRenderError when the script stopped."""
        done = process.run(
            ctx, "vmd", [ctx.engines["vmd"].path, "-dispdev", "text", "-eofexit"],
            cwd=script.parent, timeout=900, stdin=f"if {{[catch {{source {{{script}}}}} "
            'message]} {puts "VIZ_ERROR $message"}\nquit\n')
        stopped = _ERROR.search(done.stdout)
        if stopped or done.returncode != 0:
            raise VizRenderError(f"VMD stopped in {script.name}: " + (
                stopped.group(1) if stopped else done.stderr.strip()[-300:]
                or f"exit {done.returncode}"))
        return done.stdout

    def _script(self, ctx, scene, stem: Path, shots, width=800, height=600) -> Path:
        root = ctx.workspace.root
        bonds = json.loads((root / scene.bonds).read_text()) if scene.bonds else None
        vectors = AtomVectorManifest.model_validate_json(
            (root / scene.vectors.path).read_text()) if scene.vectors else None
        povray = getattr(ctx.engines.get("povray"), "available", False)
        script = stem.with_name(stem.name + ".tcl")
        script.write_text(compile_tcl(
            scene, root, shots, width=width, height=height, bonds=bonds, vectors=vectors,
            renderer="POV3" if povray else "TachyonInternal"))
        return script

    def render_scene(self, ctx, scene, stem, *, width, height, supersample=1,
                     transparent=False):
        povray = ctx.engines.get("povray")
        suffix = ".pov" if getattr(povray, "available", False) else ".tga"
        names = [f".{p.name}" for p in scene.poses] or [""]
        shots = [(pose, stem.with_name(stem.name + name + suffix))
                 for pose, name in zip(scene.poses or [None], names, strict=True)]
        out = self._run(ctx, self._script(ctx, scene, stem, shots, width, height))
        stopped = _FAILED.search(out)
        if stopped:
            raise VizRenderError(f"a command of the scene fails when run again: {stopped.group(2)}")
        ids = {int(n): molid for n, molid in _MODEL.findall(out)}
        images = []
        for _, drawn in shots:
            image = drawn.with_suffix(".png")
            if suffix == ".pov":
                if drawn.is_file():
                    drawn.write_text(drawn.read_text().replace(
                        "  orthographic\n", f"  orthographic\n  angle {POV_CAMERA_ANGLE:.4f}\n", 1))
                # by name, in the directory it runs in: POV-Ray 3.7 reads and writes its own
                # directory wherever the study lives, and ends on a long absolute path
                done = process.run(ctx, "povray", [
                    povray.path, f"+I{drawn.name}", f"+O{image.name}", f"+W{width}",
                    f"+H{height}", "-D", "+FN",
                    # antialiasing: a draft's threshold, or a finer one over more samples
                    *(["+A0.1", f"+R{min(supersample, 9)}"] if supersample > 1 else ["+A0.3"]),
                    *(["+UA"] if transparent else [])],
                    cwd=stem.parent, timeout=900)
                why = f"POV-Ray exit {done.returncode}: {done.stderr.strip()[-300:]}"
            else:
                from PIL import Image

                if drawn.is_file():
                    Image.open(drawn).save(image)
                why = "VMD's Tachyon wrote no image"
            if not image.is_file():
                raise VizRenderError(f"no image for {drawn.name}: {why}")
            images.append(image)
        return scene.model_copy(update={"models": [
            m.model_copy(update={"id": ids.get(n, m.id)})
            for n, m in enumerate(scene.models)]}), images

    def run_raw_commands(self, ctx, scene, commands):
        for n, command in enumerate(commands):  # the script wraps each in braces
            if command.count("{") != command.count("}"):
                ran, error = self.run_raw_commands(ctx, scene, commands[:n])
                return ran, error or "unbalanced braces"
        trial = scene.model_copy(update={"commands": [*scene.commands, *commands]})
        stem = ctx.workspace.stage("viz") / f"{scene.scene_id}.r{scene.revision}.commands"
        failed = _FAILED.search(self._run(ctx, self._script(ctx, trial, stem, [])))
        if failed is None:
            return len(commands), None
        ran = int(failed.group(1)) - len(scene.commands)
        if ran < 0:  # one that ran on an earlier revision fails on the scene as it is now
            raise VizRenderError("a command of the scene fails when run again: "
                                 + failed.group(2))
        return ran, failed.group(2)

    def close(self, ctx) -> None:
        return None
