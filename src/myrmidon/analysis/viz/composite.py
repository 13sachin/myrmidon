"""The views of one scene as a single image a client can show inline, and the record of
what each tile is.

    tiles (label, image) ──► one row under their labels, a line of provenance beneath
                         ──► 256 colours; scaled down until the file is within the cap
                         ──► <name>.png + <name>.panel.json (PanelManifest)
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from pydantic import BaseModel, Field

from myrmidon.analysis.viz.camera import CameraPose
from myrmidon.analysis.viz.scene import ModelEntry, SceneRevision

#: the largest image a tool result carries inline
INLINE_BYTE_CAP = 512_000
_LABEL_PX, _GAP_PX = 30, 8


class PanelTile(BaseModel):
    label: str
    #: where the tile lies in the image: left, top, width, height in pixels
    box: tuple[int, int, int, int]
    #: the view it was drawn from; None for the renderer's own
    pose: CameraPose | None = None


class PanelManifest(BaseModel):
    """What an image of a scene shows: the revision drawn, the renderer, the coordinate
    files with the run, frame and time each is, how they were superposed, and each tile's
    place and camera."""

    image: str
    sha256: str
    size_bytes: int
    scene_id: str
    revision: int
    backend: str
    alignment: str
    verified: bool
    models: list[ModelEntry] = Field(default_factory=list)
    tiles: list[PanelTile] = Field(default_factory=list)


def stitch_contact_sheet(tiles: list[tuple[str, Path]], out: Path, scene: SceneRevision, *,
                         byte_cap: int = INLINE_BYTE_CAP) -> PanelManifest:
    """``tiles`` side by side as ``out``, at most ``byte_cap`` bytes, with its manifest
    written beside it as ``<out stem>.panel.json``. A tile's label that names a pose of
    ``scene`` carries that pose."""
    from PIL import Image, ImageDraw, ImageFont

    images = [Image.open(path).convert("RGB") for _, path in tiles]
    height = min(i.height for i in images)
    images = [i.resize((round(i.width * height / i.height), height)) for i in images]
    font = ImageFont.load_default(size=16)
    sheet = Image.new("RGB", (sum(i.width for i in images) + _GAP_PX * (len(images) + 1),
                              height + 2 * _LABEL_PX), "white")
    draw = ImageDraw.Draw(sheet)
    poses = {p.name: p for p in scene.poses}
    placed, left = [], _GAP_PX
    for (label, _), image in zip(tiles, images, strict=True):
        sheet.paste(image, (left, _LABEL_PX))
        draw.text((left, 6), label, fill="black", font=font)
        placed.append(PanelTile(label=label, box=(left, _LABEL_PX, image.width, height),
                                pose=poses.get(label)))
        left += image.width + _GAP_PX
    shown = scene.models[0] if scene.models else None
    draw.text((_GAP_PX, height + _LABEL_PX + 6), " · ".join(filter(None, [
        f"{scene.scene_id} r{scene.revision}", scene.backend, f"alignment {scene.alignment}",
        shown and shown.source, shown and shown.frame is not None and f"frame {shown.frame}",
        shown and shown.time_ps is not None and f"{shown.time_ps:g} ps",
        "" if scene.verified else "unverified"])), fill="black", font=font)

    scale = 1.0
    while True:
        sized = sheet if scale == 1.0 else sheet.resize(
            (round(sheet.width * scale), round(sheet.height * scale)), Image.Resampling.LANCZOS)
        sized.quantize(colors=256, method=Image.Quantize.MEDIANCUT).save(out, optimize=True)
        if out.stat().st_size <= byte_cap:
            break
        scale *= 0.85
    manifest = PanelManifest(
        image=out.name, sha256=hashlib.sha256(out.read_bytes()).hexdigest(),
        size_bytes=out.stat().st_size, scene_id=scene.scene_id, revision=scene.revision,
        backend=scene.backend, alignment=scene.alignment, verified=scene.verified,
        models=scene.models,
        tiles=[t.model_copy(update={"box": tuple(round(v * scale) for v in t.box)})
               for t in placed])
    out.with_suffix(".panel.json").write_text(manifest.model_dump_json(indent=1))
    return manifest
