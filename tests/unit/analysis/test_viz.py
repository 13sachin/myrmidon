"""The viewer steps on a stage's run (analysis/viz/session.py), drawn by headless VMD: VMD
answers with the markers its script prints and POV-Ray with an image for each view."""

import numpy as np
import pytest
from tests.conftest import prepare_and_run, wait_for

from myrmidon.analysis.viz.session import (
    VizCommandRequest,
    VizOpenRequest,
    open_viz,
    run_viz_command,
)
from myrmidon.engines.discovery import EngineInfo
from myrmidon.execution.jobs import JobStatusRequest, job_status_of

Image = pytest.importorskip("PIL.Image")

#: the complex of tests/conftest.py with its bonds, as trjconv -conect writes them
BONDED = """\
CRYST1   30.000   30.000   30.000  90.00  90.00  90.00 P 1           1
ATOM      1  CA  ALA     1      10.000  10.000  10.000  1.00  0.00
ATOM      2  CB  ALA     1      11.000  10.000  10.000  1.00  0.00
ATOM      3  C1  JZ4     2      15.000  10.000  10.000  1.00  0.00
ATOM      4  C2  JZ4     2      16.000  10.000  10.000  1.00  0.00
CONECT    1    2
CONECT    3    4
END
"""


def test_viz_open_focus_and_expected_revision(ws_ctx, engine, nvt_system, tmp_path):
    _, run = prepare_and_run(ws_ctx, "nvt", {"structure": nvt_system["structure"]})
    wait_for(ws_ctx, run.job_id)
    collected = {(a.role, a.path): a.sha256 for a in job_status_of(
        ws_ctx, JobStatusRequest(job_id=run.job_id)).artifacts}
    unseen = open_viz(ws_ctx, VizOpenRequest(stage="nvt", focus="ligand"))

    ws_ctx.engines.update(vmd=EngineInfo(name="vmd", path="vmd", available=True),
                          povray=EngineInfo(name="povray", path="povray", available=True))
    Image.fromarray(np.full((54, 72, 3), 200, dtype=np.uint8)).save(tmp_path / "tile.png")
    engine.answer("gromacs", "trjconv", writes={"-o": BONDED})
    engine.answer("vmd", stdout="VIZ_MODEL 0 0\n")
    engine.answer("povray", writes={f"scene_001.r{revision}.{view}.png": tmp_path / "tile.png"
                                    for revision in (0, 1)
                                    for view in ("overview", "front", "side")})
    opened = open_viz(ws_ctx, VizOpenRequest(stage="nvt", focus="ligand"))
    stale = run_viz_command(ws_ctx, VizCommandRequest(expected_revision=4, preset="paper"))
    styled = run_viz_command(ws_ctx, VizCommandRequest(expected_revision=0, preset="paper"))

    # the frames are read from the structure and the compressed trajectory the run left
    assert (unseen.error.code, opened.ok, opened.revision, opened.spans,
            {(a.role, a.path): a.sha256 for a in opened.inputs},
            sorted({a.role for a in opened.artifacts}),
            stale.error.code, stale.scene["revision"],
            (styled.ok, styled.revision, styled.verified)) == (
        "VIZ_RENDERER_UNAVAILABLE", True, 0, {"focus": [(3, 4)]},
        {key: collected[key] for key in [("structure", "02_nvt/nvt.gro"),
                                         ("trajectory", "02_nvt/nvt.xtc")]},
        ["bonds", "panel", "panel_manifest", "scene", "snapshot", "structure"],
        "VIZ_SCENE_REVISION_STALE", 0, (True, 1, True))
