"""ChimeraX as a scene's renderer: the study's live session (analysis/viz/session.py) told
what a revision holds, command by command.

    models not yet open ──► opened; each one's id is the one ChimeraX lists for it after,
                            never a count of the files opened
    the topology's bonds ──► set by atom order in place of ChimeraX's own
    a pose ──► ``view matrix camera``: the pose's axes as the camera's, then the view fitted
               to what the pose frames (ChimeraX's orthographic width has no command)
    atom vectors ──► arrows in a BILD file

Atoms are named by the serial numbers of the coordinate files written for the scene, which
are the system's ordinals up to 99,999 atoms; a larger system is VMD's to draw.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from myrmidon.analysis.viz.backend import VizRenderError
from myrmidon.analysis.viz.camera import CameraPose
from myrmidon.analysis.viz.scene import AtomVectorManifest, SceneRevision, latest_scene
from myrmidon.core.tool import ToolContext

#: the largest serial a PDB atom record holds
MAX_SERIAL = 99_999
#: run by ChimeraX (``open`` of a Python file): the models named get the bond table's bonds
BONDS_SCRIPT = """\
import json
pairs = json.load(open({table!r}))
for model in session.models:
    if model.id_string in {ids!r}:
        model.bonds.delete()
        atoms = model.atoms
        for a, b in pairs:
            model.new_bond(atoms[a - 1], atoms[b - 1])
"""


def atom_spec(model_id: str, spans) -> str:
    """ChimeraX's specifier of 1-based inclusive spans of a model's atoms."""
    runs = " | ".join(f"(@@serial_number>={a} & @@serial_number<={b})" for a, b in spans)
    return f"({model_id} & ({runs}))"


def camera_commands(pose: CameraPose, target: str) -> list[str]:
    """The pose as ChimeraX's camera: its axes the columns of the camera's matrix, looking
    at its centre, then the view fitted to ``target`` without turning."""
    rotation = np.array(pose.rotation)
    position = np.array(pose.center) + 4.0 * pose.half_width_angstrom * rotation[2]
    matrix = np.column_stack([rotation.T, position])
    return ["camera ortho", "view matrix camera " + ",".join(f"{v:.6f}" for v in matrix.ravel()),
            f"view {target}"]


class ChimeraXBackend:
    name = "chimerax"

    def _session(self, ctx: ToolContext):
        from myrmidon.analysis.viz.session import VizSession

        return VizSession.ensure(ctx.engines["chimerax"].path, ctx.workspace.state_dir)[0]

    def _do(self, session, command: str):
        result = session.run(command)
        if not result.ok:
            raise VizRenderError(f"ChimeraX refused '{command}': {result.error}")
        return result

    def _model_ids(self, session) -> list[str]:
        listed = self._do(session, "info models").json_values
        return [str(m["spec"]) for entry in listed for m in (entry if isinstance(entry, list)
                                                             else []) if "spec" in m]

    def _opened(self, session, path: Path) -> str:
        """The id ChimeraX gave the model it opened from ``path``."""
        before = set(self._model_ids(session))
        self._do(session, f'open "{path}"')
        new = [m for m in self._model_ids(session) if m not in before]
        if not new:
            raise VizRenderError(f"ChimeraX lists no model for {path.name}")
        return new[0]

    def _styled(self, session, scene: SceneRevision, root: Path, stem: Path) -> None:
        """A freshly opened scene's models as the revision draws them."""
        first = scene.models[0].id
        self._do(session, "hide atoms; show cartoons; color lightgray target c")
        if scene.bonds:
            script = stem.with_name(stem.name + ".bonds.py")
            script.write_text(BONDS_SCRIPT.format(table=str(root / scene.bonds),
                                                  ids=[m.id.lstrip("#") for m in scene.models]))
            self._do(session, f'open "{script}"')
        focus = scene.spans.get("focus")
        if focus:
            for model in scene.models:
                self._do(session, f"show {atom_spec(model.id, focus)} atoms")
            near = atom_spec(first, focus)
            self._do(session, f"style {near} ball; show ({near} :< {scene.shell_angstrom:g}) "
                     "atoms")
        else:
            self._do(session, "show ligand atoms")
        occluders = [s for p in scene.poses for s in p.occluder_spans]
        if occluders:
            self._do(session, f"transparency {atom_spec(first, occluders)} 85 target c")
        for model in scene.models[1:]:
            self._do(session, f"hide {model.id} cartoons; color {model.id} "
                     f"{'orange' if model.ensemble == 'compare' else 'cyan'} target a")

    def _overlays(self, session, scene: SceneRevision, held, root: Path, stem: Path) -> None:
        from myrmidon.analysis.trajectory import universe
        from myrmidon.analysis.viz import presets

        qm = scene.spans.get("qm_selection")
        if scene.preset and scene.preset != (held.preset if held else ""):
            for command in presets.resolve(
                    scene.preset, atom_spec(scene.models[0].id, qm) if qm else None):
                self._do(session, command)
        if scene.vectors and scene.vectors != (held.vectors if held else None):
            vectors = AtomVectorManifest.model_validate_json(
                (root / scene.vectors.path).read_text())
            at = universe(root / scene.models[0].path).atoms.positions
            arrows = stem.with_name(stem.name + ".vectors.bild")
            arrows.write_text(".color red\n" + "".join(
                ".arrow " + " ".join(f"{v:.4f}" for v in (
                    *at[atom - 1], *(at[atom - 1] + scene.vectors.angstrom_per_unit
                                     * np.array(vector)))) + " 0.09 0.22 0.6\n"
                for atom, vector in zip(vectors.atoms, vectors.vectors, strict=True)))
            self._opened(session, arrows)
        if scene.volume and scene.volume != (held.volume if held else None):
            grid = self._opened(session, root / scene.volume.path)
            levels = " ".join(f"level {v:g}" for v in scene.volume.isovalues)
            self._do(session, f"volume {grid} style mesh {levels} transparency 0.5")

    def render_scene(self, ctx, scene, stem, *, width, height, supersample=1,
                     transparent=False):
        root = ctx.workspace.root
        session = self._session(ctx)
        held = latest_scene(stem.parent)
        if held is not None and held.scene_id != scene.scene_id:
            held = None
        if held is None:  # a scene just opened: nothing of it is in the viewer yet
            if scene.spans and any(b > MAX_SERIAL for spans in scene.spans.values()
                                   for _, b in spans):
                raise VizRenderError(
                    f"the scene names atoms past {MAX_SERIAL}, the last serial ChimeraX reads "
                    "from the coordinate files: draw it with VMD")
            self._do(session, "close session")
            scene = scene.model_copy(update={"models": [
                m.model_copy(update={"id": self._opened(session, root / m.path)})
                for m in scene.models]})
            self._styled(session, scene, root, stem)
        self._overlays(session, scene, held, root, stem)
        focus = scene.spans.get("focus")
        images = []
        for pose in scene.poses or [None]:
            image = stem.with_name(stem.name + (f".{pose.name}" if pose else "") + ".png")
            if pose is not None:
                target = (atom_spec(scene.models[0].id, focus)
                          if focus and pose.name != "overview" else "")
                for command in camera_commands(pose, target):
                    self._do(session, command.strip())
            self._do(session, f'save "{image}" width {width} height {height} supersample '
                     f"{supersample}" + (" transparentBackground true" if transparent else ""))
            if not image.is_file():
                raise VizRenderError(f"ChimeraX wrote no {image.name}")
            images.append(image)
        return scene, images

    def run_raw_commands(self, ctx, scene, commands):
        session = self._session(ctx)
        for n, command in enumerate(commands):
            result = session.run(command)
            if not result.ok:
                return n, result.error
        return len(commands), None

    def close(self, ctx) -> None:
        from myrmidon.analysis.viz.session import VizSession

        session = VizSession.attach(ctx.workspace.state_dir)
        if session is not None:
            session.close(ctx.workspace.state_dir)
