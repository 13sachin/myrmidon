"""A scene's views as one inline image with its manifest (analysis/viz/composite.py)."""

import hashlib

import numpy as np
import pytest

from myrmidon.analysis.viz.camera import CameraPose
from myrmidon.analysis.viz.composite import (
    INLINE_BYTE_CAP,
    PanelManifest,
    stitch_contact_sheet,
)
from myrmidon.analysis.viz.scene import ModelEntry, SceneRevision

Image = pytest.importorskip("PIL.Image")


def test_contact_sheet_respects_inline_byte_cap_and_panel_manifest(tmp_path):
    """Three tiles of noise, which no compression shrinks: the sheet is scaled down to fit,
    and its manifest says where each tile is and what it shows."""
    rng = np.random.default_rng(0)
    tiles = []
    for name in ("overview", "front", "side"):
        Image.fromarray(rng.integers(0, 255, (540, 720, 3), dtype=np.uint8)).save(
            tmp_path / f"{name}.png")
        tiles.append((name, tmp_path / f"{name}.png"))
    front = CameraPose(name="front", center=(0.0, 0.0, 0.0), half_width_angstrom=8.0,
                       rotation=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)))
    scene = SceneRevision(
        scene_id="scene_001", revision=2, backend="vmd", alignment="kabsch", poses=[front],
        models=[ModelEntry(id="0", path="viz/a.ent", sha256="0" * 64, source="nvt@e1",
                           frame=4, time_ps=8.0)])

    manifest = stitch_contact_sheet(tiles, tmp_path / "sheet.png", scene)
    sheet = (tmp_path / "sheet.png").read_bytes()
    width, height = Image.open(tmp_path / "sheet.png").size

    assert (len(sheet) <= INLINE_BYTE_CAP, manifest.size_bytes, manifest.sha256,
            [(t.label, t.pose) for t in manifest.tiles],
            all(x + w <= width and y + h <= height for x, y, w, h in
                (t.box for t in manifest.tiles)),
            (manifest.scene_id, manifest.revision, manifest.alignment,
             manifest.models[0].source, manifest.models[0].frame),
            PanelManifest.model_validate_json((tmp_path / "sheet.panel.json").read_text())) == (
        True, len(sheet), hashlib.sha256(sheet).hexdigest(),
        [("overview", None), ("front", front), ("side", None)], True,
        ("scene_001", 2, "kabsch", "nvt@e1", 4), manifest)
