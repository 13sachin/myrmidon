"""The viewer steps: ``viz_open`` builds a scene from structures or a stage's frames and
draws it, ``viz_command`` changes the latest revision and draws it again.

    viz_open ──► export (analysis/viz/export.py): frames written, selections as atom spans
             ──► camera (camera.py): the focus framed, what stands in front of it named
             ──► revision 0 ──► backend (backend.py) ──► one sheet of its views
    viz_command ──► the latest revision, unless expected_revision names another (refused)
                ──► typed changes (preset, QM atoms, vectors, volume), then raw commands
                ──► the next revision, unverified once a raw command ran ──► drawn again

A machine with no renderer refuses both; the numbers a picture would show are measured
without one (observable_measure, script_run).
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Literal

import numpy as np
from pydantic import BaseModel, Field, field_validator

from myrmidon.analysis.selection import FILTERS
from myrmidon.analysis.viz.backend import VizRenderError, select_backend
from myrmidon.analysis.viz.camera import CameraPose, auto_frame_camera
from myrmidon.analysis.viz.composite import stitch_contact_sheet
from myrmidon.analysis.viz.export import SceneExportError, export_scene_frames, selection_spans
from myrmidon.analysis.viz.scene import (
    DensityStyle,
    ModelEntry,
    SceneRevision,
    VectorOverlay,
    VolumeOverlay,
    latest_scene,
    new_scene_id,
    read_atom_vectors,
)
from myrmidon.core.artifacts import ArtifactRef, fresh_path, sha256_cached
from myrmidon.core.observation import Observation, failed, refused
from myrmidon.core.tool import ToolContext, recorded
from myrmidon.core.validation import Finding
from myrmidon.engines.inputs import require_input, resolve_in_ws

#: a draft tile, in pixels
DRAFT = (720, 540)
_DENSITY_MAP_SUFFIXES = {".mrc", ".ccp4", ".map"}


def _no_renderer(ctx: ToolContext) -> Observation:
    info = ctx.engines.get("viz")
    return failed("VIZ_RENDERER_UNAVAILABLE", "no picture can be drawn here: "
                  + (getattr(info, "hint", "") or "neither ChimeraX nor VMD was discovered"),
                  "observable_measure and script_run measure the same coordinates without "
                  "a renderer")


def _poses(root: Path, first: ModelEntry, focus: list[tuple[int, int]], shell: float,
           views: str) -> list[CameraPose]:
    """The views of a focus: its front, framed with the residues around it, and for
    ``tri`` the whole polymer before it and the side after."""
    from myrmidon.analysis.trajectory import universe

    u = universe(root / first.path)
    atoms = [i for a, b in focus for i in range(a, b + 1)]
    heavy = np.zeros(len(u.atoms), dtype=bool)
    heavy[u.select_atoms(FILTERS["heavy"]).indices] = True
    front = auto_frame_camera(u.atoms.positions, atoms, u.atoms.resindices, heavy)
    front = front.model_copy(update={"half_width_angstrom": front.half_width_angstrom + shell})
    if views != "tri":
        return [front]
    polymer = u.select_atoms("protein or nucleic")
    seen = (polymer if len(polymer) else u.atoms[np.array(atoms) - 1]).positions
    centre = seen.mean(axis=0)
    reach = np.abs((seen - centre) @ np.array(front.rotation)[:2].T).max(axis=0)
    overview = CameraPose(
        name="overview", center=tuple(float(v) for v in centre), rotation=front.rotation,
        half_width_angstrom=max(float(max(reach[0], reach[1] * DRAFT[0] / DRAFT[1])) * 1.1,
                                front.half_width_angstrom))
    return [overview, front, front.turned(90.0, "side")]


def _drawn(ctx: ToolContext, backend, scene: SceneRevision, *, figure: Path | None = None,
           width: int = DRAFT[0], height: int = DRAFT[1], supersample: int = 1,
           transparent: bool = False) -> tuple[SceneRevision, str, list[ArtifactRef]]:
    """``scene`` drawn and written as a revision: (the scene as the renderer holds it, the
    image to look at, the files written). A draft is every view on one sheet within the
    inline size; ``figure`` is the scene's main view alone at the size asked."""
    ws = ctx.workspace
    stem = ws.stage("viz") / f"{scene.scene_id}.r{scene.revision}"
    main = [p for p in scene.poses if p.name != "overview"][:1]
    shown = scene.model_copy(update={"poses": main}) if figure else scene
    held, images = backend.render_scene(ctx, shown, stem, width=width, height=height,
                                        supersample=supersample, transparent=transparent)
    scene = scene.model_copy(update={"models": held.models, "alignment": held.alignment,
                                     "vectors": held.vectors, "volume": held.volume})
    made = [ArtifactRef.from_path(scene.written(ws.stage("viz")), "scene", root=ws.root)]
    if figure is not None:
        images[0].replace(figure)
        made.append(ArtifactRef.from_path(figure, "figure", root=ws.root))
        return scene, ws.relpath(figure), made
    sheet = stem.with_name(stem.name + ".sheet.png")
    stitch_contact_sheet([(p.name if p else "view", i) for p, i in zip(
        scene.poses or [None], images, strict=True)], sheet, scene)
    made += [ArtifactRef.from_path(i, "panel", root=ws.root) for i in images]
    made += [ArtifactRef.from_path(sheet.with_suffix(".panel.json"), "panel_manifest",
                                   root=ws.root),
             ArtifactRef.from_path(sheet, "snapshot", root=ws.root)]
    return scene, ws.relpath(sheet), made


class VizOpenRequest(BaseModel):
    """What a scene is built from, and how it is framed."""

    structure: str = Field(default="", description="structure file (.pdb/.gro/.cif), "
                           "study-relative")
    structures: list[str] = Field(default_factory=list, description="several structure files "
                                  "opened together, in order (an end state beside a start)")
    stage: str = Field(default="", description="a collected stage: frames of its run's "
                       "trajectory are written as structures and opened")
    run: str = Field(default="", description="an earlier run of the stage, <stage>@<event>; "
                     "unset: its latest")
    frames: list[int] = Field(default_factory=list, description="0-based frames of the "
                              "trajectory, negative from its end; unset: the first and last")
    sample: Literal["", "endpoints", "uniform:5", "uniform:12"] = Field(
        default="", description="frames by rule instead: the endpoints, or evenly spaced "
        "ones; the frames between those shown are not seen")
    compare_stage: str = Field(default="", description="a second stage whose frames are "
                               "superposed on the first's for comparison")
    compare_run: str = Field(default="", description="an earlier run of compare_stage")
    reference_structure: str = Field(
        default="", description="optional structure (.pdb/.cif/.gro) whose coordinate frame "
        "the scene's models are superposed onto (e.g. a deposit in the cryo-EM map frame)")
    align_on: str = Field(default="", description="a selection the protocol names "
                          "(a component, group or named selection): every frame is fitted "
                          "on its atoms to the first")
    focus: str = Field(default="", description="a selection the protocol names to look at: "
                       "framed on its principal axes from its open side, the residues "
                       "around it as sticks, what stands in front of it ghosted")
    shell_angstrom: float = Field(default=4.5, gt=0, description="how near a residue is "
                                  "to the focus to be drawn around it")
    density_map: str = Field(
        default="", description="volumetric density map (.mrc/.ccp4/.map) overlaid on the "
        "scene in ChimeraX")
    contour_level: float | None = Field(
        default=None, description="explicit volume contour isovalue; unset uses ChimeraX's "
        "initial contour level")
    density_style: DensityStyle = Field(
        default="mesh", description="volume rendering style: wireframe 'mesh' or "
        "semi-transparent 'surface'")
    density_shift_nm: Annotated[list[float], Field(min_length=3, max_length=3)] | None = Field(
        default=None, description="3-vector [dx, dy, dz] in nm translating the density map "
        "by (10*dx, 10*dy, 10*dz) Å into the structure's frame (negate GROMACS "
        "density-guided-simulation-shift-vector)")
    density_zone_angstrom: float | None = Field(
        default=None, gt=0, description="crop density map within this radius (Å) around "
        "focus (or the first model when focus is unset) via ChimeraX volume zone")
    views: Literal["single", "tri"] = Field(
        default="tri", description="with focus: tri draws overview, front and a side turned "
        "90 degrees on one sheet; single the front alone")
    interactive_html: bool = Field(default=False, description="also write a self-contained "
                                   "page that turns the focus in a browser, offline, and "
                                   "the scene as scripts for each viewer")

    @field_validator("density_shift_nm")
    @classmethod
    def _finite_shift(cls, value: list[float] | None) -> list[float] | None:
        if value is not None and not np.isfinite(value).all():
            raise ValueError("density_shift_nm values must be finite numbers")
        return value


@recorded("viz_open", counts_as_work=False, requires={"viz"})
def open_viz(ctx: ToolContext, params: VizOpenRequest) -> Observation:
    """A scene built from structure files or frames of a stage's run — atoms named by the
    protocol's selections, frames fitted on ``align_on``, bonds the topology's — and drawn:
    revision 0, with one sheet of its views."""
    ws = ctx.workspace
    named = ([params.structure] if params.structure else []) + params.structures
    if not (named or params.stage or params.run):
        return failed("VIZ_NOTHING_TO_OPEN", "name a structure, structures, or a stage",
                      "set structure, structures or stage")
    density_path: Path | None = None
    if params.density_map:
        density_path, missing = require_input(ctx, "density_map", params.density_map)
        if missing is not None:
            return refused([missing])
    reference_path: Path | None = None
    if params.reference_structure:
        reference_path, missing = require_input(
            ctx, "reference_structure", params.reference_structure
        )
        if missing is not None:
            return refused([missing])
    if select_backend(ctx) is None:  # said before any frame is written
        return _no_renderer(ctx)
    if density_path is not None and not getattr(ctx.engines.get("chimerax"), "available", False):
        return failed(
            "VIZ_VOLUME_UNSUPPORTED",
            f"density_map ({density_path.name}) requires ChimeraX, which is not available on "
            "this machine",
            "install ChimeraX or set chimerax_bin in the myrmidon config",
        )
    try:
        export = export_scene_frames(
            ctx, stage=params.stage, run=params.run, frames=params.frames,
            sample=params.sample, compare_stage=params.compare_stage,
            compare_run=params.compare_run, structures=[resolve_in_ws(ctx, p) for p in named],
            selections={"align_on": params.align_on, "focus": params.focus})
    except SceneExportError as exc:
        return refused([exc.finding])
    try:
        backend = select_backend(ctx, n_atoms=export.n_atoms)
    except VizRenderError as exc:
        return failed("VIZ_RENDERER_UNAVAILABLE", str(exc), "observable_measure and "
                      "script_run measure the same coordinates without a renderer",
                      artifacts=export.written)
    if density_path is not None and backend.name != "chimerax":
        return failed(
            "VIZ_VOLUME_UNSUPPORTED",
            f"density_map ({density_path.name}) requires ChimeraX, and the selected backend "
            f"is {backend.name}",
            "open a structure within ChimeraX's atom serial limit or configure ChimeraX",
            artifacts=export.written,
        )
    models = [ModelEntry(id="", path=f.path, sha256=sha256_cached(ws.resolve(f.path)),
                         ensemble=f.ensemble, source=f.source, frame=f.frame,
                         time_ps=f.time_ps) for f in export.frames]
    # frames no selection fitted are the viewer's to superpose, where it can
    asked = ("matchmaker" if export.alignment == "none"
             and (reference_path is not None or len(models) > 1)
             and backend.name == "chimerax" else export.alignment)
    volume = (
        VolumeOverlay(
            path=ws.relpath(density_path),
            sha256=sha256_cached(density_path),
            contour_level=params.contour_level,
            isovalues=[params.contour_level] if params.contour_level is not None else [],
            density_style=params.density_style,
            density_shift_nm=(tuple(float(v) for v in params.density_shift_nm)
                              if params.density_shift_nm is not None else None),
            density_zone_angstrom=params.density_zone_angstrom,
        )
        if density_path is not None else None
    )
    focus = export.spans.get("focus")
    scene = SceneRevision(
        scene_id=new_scene_id(ws.stage("viz")), backend=backend.name, n_atoms=export.n_atoms,
        models=models,
        reference_structure=ws.relpath(reference_path) if reference_path is not None else "",
        alignment=asked, spans=export.spans, bonds=export.bonds,
        shell_angstrom=params.shell_angstrom, volume=volume,
        poses=_poses(ws.root, models[0], focus, params.shell_angstrom, params.views)
        if focus else [])
    try:
        scene, image, made = _drawn(ctx, backend, scene)
    except VizRenderError as exc:
        backend.close(ctx)  # a session left holding part of a scene no revision records
        return failed("VIZ_RENDER_FAILED", str(exc), "viz_open again once the renderer "
                      "runs; observable_measure needs none", artifacts=export.written)
    notes = [Finding(id="VIZ_NOT_SUPERPOSED", message="the models are shown as their files "
                     "place them: the viewer could not superpose them", suggestion="set "
                     "align_on to a selection the frames share")] \
        if scene.alignment != asked or (reference_path is not None
                                        and backend.name != "chimerax") else []
    if params.interactive_html:
        from myrmidon.analysis.viz.web import write_interactive_scene

        made += [ArtifactRef.from_path(p, "interactive_scene", root=ws.root)
                 for p in write_interactive_scene(scene, ws.root, ws.stage("viz"))]
    inputs = [
        *export.read,
        *([ArtifactRef.from_path(reference_path, "reference_structure", root=ws.root)]
          if reference_path is not None else []),
        *([ArtifactRef.from_path(density_path, "density_map", root=ws.root)]
          if density_path is not None else []),
    ]
    front = next((p for p in scene.poses if p.name == "front"), None)
    vol_note = ""
    if scene.volume is not None:
        lvl = (f" level {scene.volume.contour_level:g}"
               if scene.volume.contour_level is not None else "")
        vol_note = f", volume {scene.volume.id} ({scene.volume.density_style}{lvl})"
    return Observation(
        ok=True,
        summary=f"Scene {scene.scene_id} revision 0 ({backend.name}): {len(models)} model(s) "
        f"of {export.n_atoms} atoms, alignment {scene.alignment}{vol_note}"
        + (f", {front.foreground_atoms} heavy atom(s) in front of the focus against "
           f"{front.behind_atoms} behind" if front else "") + f". Sheet at {image}.",
        scene_id=scene.scene_id, revision=scene.revision, backend=backend.name,
        verified=scene.verified, alignment=scene.alignment, n_models=len(models),
        n_atoms=export.n_atoms, spans=scene.spans, frames=[f.model_dump() for f in export.frames],
        transformations=export.transformations, image=image, inputs=inputs,
        findings=notes, artifacts=[*export.written, *made],
        **({"volume": scene.volume.model_dump(mode="json")} if scene.volume is not None else {}),
        **({"reference_structure": scene.reference_structure}
           if scene.reference_structure else {}))


class VizCommandRequest(BaseModel):
    """A change to the scene last opened, and the image drawn after it."""

    expected_revision: int | None = Field(
        default=None, description="the revision this change was decided on; refused when "
        "the scene has moved on since")
    preset: Literal["paper", "flat", "qmmm"] | None = Field(
        default=None, description="a style: paper (print), flat (diagram), qmmm (the QM "
        "atoms over a ghosted environment; needs qm_selection)")
    qm_selection: str | None = Field(
        default=None, description="the QM atoms, as a selection the protocol names")
    vectors: str | None = Field(
        default=None, description="a .vectors.json a script saved (save_atom_vectors): "
        "drawn as an arrow on each atom")
    volume: str | None = Field(default=None, description="a volumetric grid (.cube, .dx) "
                               "drawn as surfaces at isovalues")
    isovalues: list[float] = Field(default_factory=list)
    commands: list[str] = Field(
        default_factory=list, description="the renderer's own commands (ChimeraX commands, "
        "VMD Tcl), run in order after the above; the scene is unverified from then on")
    output: str | None = Field(
        default=None, description="draw a figure to this filename (png) instead of a draft "
        "sheet: the main view, width_px wide")
    width_px: int = Field(default=2400, description="figure width (2400 ≈ 8 in @ 300 dpi)")
    height_px: int | None = Field(default=None, description="figure height (default: 3:4)")
    supersample: int = Field(default=3, description="figure antialiasing supersample factor")
    transparent_background: bool = Field(default=False)
    close_session: bool = Field(default=False, description="end the renderer's session for "
                                "the study instead of changing anything")


@recorded("viz_command", counts_as_work=False, requires={"viz"})
def run_viz_command(ctx: ToolContext, params: VizCommandRequest) -> Observation:
    """The scene last opened taken to its next revision — a style, QM atoms, atom vectors,
    a volume, then raw commands up to the first that fails — and drawn: a draft sheet, or
    a figure. Refused when ``expected_revision`` is not the latest."""
    ws = ctx.workspace
    latest = latest_scene(ws.stage("viz"))
    backend = select_backend(ctx, latest)
    if backend is None:
        return _no_renderer(ctx)
    if params.close_session:
        backend.close(ctx)
        return Observation(ok=True, summary=f"{backend.name} session closed")
    if latest is None:
        return failed("VIZ_NO_SCENE", "no scene has been opened in this study",
                      "viz_open first")
    stale = latest.conflict(params.expected_revision)
    if stale is not None:
        return stale
    changes: dict = {}
    scene = None
    try:
        if params.qm_selection:
            changes["spans"] = {**latest.spans, **selection_spans(
                ctx, {"qm_selection": params.qm_selection}, latest.n_atoms)}
        elif params.preset == "qmmm" and "qm_selection" not in latest.spans:
            raise SceneExportError("VIZ_SELECTION_UNRESOLVED", "preset qmmm draws the QM "
                                   "atoms, and the scene names none", "set qm_selection")
    except SceneExportError as exc:
        return refused([exc.finding])
    if params.preset:
        changes["preset"] = params.preset
    if params.vectors:
        path = ws.resolve(params.vectors)
        try:
            read_atom_vectors(ws.root, path, latest.n_atoms or None)
        except ValueError as exc:
            return failed("VIZ_VECTORS_INVALID", f"{params.vectors}: {exc}", "save the "
                          "vectors again from a script handed the files as they are now")
        changes["vectors"] = VectorOverlay(path=ws.relpath(path), sha256=sha256_cached(path))
    if params.volume:
        grid = resolve_in_ws(ctx, params.volume)
        if grid.suffix.lower() in _DENSITY_MAP_SUFFIXES and backend.name != "chimerax":
            return failed(
                "VIZ_VOLUME_UNSUPPORTED",
                f"volume ({grid.name}) requires ChimeraX, and the scene's backend is "
                f"{backend.name}",
                "install ChimeraX or set chimerax_bin in the myrmidon config",
            )
        changes["volume"] = VolumeOverlay(path=ws.relpath(grid), sha256=sha256_cached(grid),
                                          isovalues=params.isovalues)
    try:
        ran, error = (backend.run_raw_commands(ctx, latest.amended(**changes), params.commands)
                      if params.commands else (0, None))
        scene = latest.amended(commands=params.commands[:ran], **changes)
        if error is not None:
            # what ran before the failure changed the viewer: that is the next revision
            kept = [] if not (ran or changes) else [ArtifactRef.from_path(
                scene.written(ws.stage("viz")), "scene", root=ws.root)]
            return failed(
                "VIZ_COMMAND_FAILED", f"command failed: '{params.commands[ran]}' — {error} "
                f"({ran} command(s) before it ran)", "correct that command; the ones before "
                "it have run", executed=params.commands[:ran], scene_id=latest.scene_id,
                revision=scene.revision if kept else latest.revision,
                verified=scene.verified if kept else latest.verified, artifacts=kept)
        # a figure already drawn under the name is kept: the ledger holds it by its hash
        figure = fresh_path(ws.stage("viz") / Path(params.output).name) \
            if params.output else None
        size = {"width": params.width_px, "height": params.height_px
                or round(params.width_px * DRAFT[1] / DRAFT[0]),
                "supersample": params.supersample,
                "transparent": params.transparent_background} if figure else {}
        scene, image, made = _drawn(ctx, backend, scene, figure=figure, **size)
    except VizRenderError as exc:
        # what reached the renderer before it failed is the scene's next revision
        path = ws.stage("viz") / f"{latest.scene_id}.r{latest.revision + 1}.scene.json"
        kept = [ArtifactRef.from_path(scene.written(ws.stage("viz")), "scene", root=ws.root)] \
            if scene is not None and not path.exists() else []
        return failed("VIZ_RENDER_FAILED", str(exc), "viz_open the scene again",
                      artifacts=kept)
    return Observation(
        ok=True,
        summary=f"Scene {scene.scene_id} revision {scene.revision}"
        + ("" if scene.verified else " (unverified: raw commands shaped it)")
        + f": {ran} command(s) ran; " + ("figure" if figure else "sheet") + f" at {image}",
        scene_id=scene.scene_id, revision=scene.revision, backend=backend.name,
        verified=scene.verified, executed=params.commands[:ran], image=image, artifacts=made,
        **({"volume": scene.volume.model_dump(mode="json")} if scene.volume is not None else {}))
