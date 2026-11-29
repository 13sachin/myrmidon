"""A scene revision compiled for headless VMD and drawn (analysis/viz/vmd.py); VMD and
POV-Ray answer as the script's own markers and the files it names."""

import json

from myrmidon.analysis.viz.camera import CameraPose
from myrmidon.analysis.viz.scene import ModelEntry, SceneRevision
from myrmidon.analysis.viz.vmd import VmdBackend
from myrmidon.engines.discovery import EngineInfo


def test_vmd_compiler_emits_camera_and_explicit_bonds(ws_ctx, engine):
    ws = ws_ctx.workspace
    stage = ws.stage("viz")
    ws_ctx.engines.update(vmd=EngineInfo(name="vmd", path="vmd", available=True),
                          povray=EngineInfo(name="povray", path="povray", available=True))
    (stage / "bonds.json").write_text(json.dumps([[1, 2], [2, 3], [4, 5]]))
    scene = SceneRevision(
        scene_id="scene_001", backend="vmd", bonds=ws.relpath(stage / "bonds.json"),
        models=[ModelEntry(id="", path=ws.relpath(stage / "a.ent"), sha256="0" * 64)],
        poses=[CameraPose(name="front", center=(1.0, 2.0, 3.0), half_width_angstrom=10.0,
                          rotation=((0.0, 1.0, 0.0), (-1.0, 0.0, 0.0), (0.0, 0.0, 1.0)))])
    # VMD gave the model another id than its place in the script
    engine.answer("vmd", stdout="VIZ_MODEL 0 7\n",
                  writes={"s.front.pov": "camera {\n  orthographic\n  up <0, 3, 0>\n}\n"})
    engine.answer("povray", writes={"s.front.png": "image"})

    drawn, images = VmdBackend().render_scene(ws_ctx, scene, stage / "s", width=800, height=600)
    script = (stage / "s.tcl").read_text().splitlines()
    engine.answer("vmd", stdout="VIZ_COMMAND_FAILED 3 invalid command name\n")
    ran = VmdBackend().run_raw_commands(
        ws_ctx, scene.amended(commands=["color a", "color b"]), ["color c", "nonsense", "x"])

    assert ([m.id for m in drawn.models], images, ran,
            (stage / "s.front.pov").read_text().splitlines()[2],
            [a for e, a, _ in engine.calls if e == "povray"][0][1:5],
            {
                f"set model(0) [mol new {{{stage / 'a.ent'}}} autobonds off waitfor all]",
                "set bonds {{1} {0 2} {1} {4} {3}}",
                "  molinfo $m set center_matrix [list [transoffset {-1.00000 -2.00000 -3.00000}]]",
                "  molinfo $m set rotate_matrix [list {{0.0000000 1.0000000 0.0000000 0.0000000}"
                " {-1.0000000 0.0000000 0.0000000 0.0000000} {0.0000000 0.0000000 1.0000000"
                " 0.0000000} {0.0000000 0.0000000 0.0000000 1.0000000}}]",
                # 10 Å across half the image: one scaled unit
                "  molinfo $m set scale_matrix [list {{0.1000000 0.0000000 0.0000000 0.0000000}"
                " {0.0000000 0.1000000 0.0000000 0.0000000} {0.0000000 0.0000000 0.1000000"
                " 0.0000000} {0.0000000 0.0000000 0.0000000 1.0000000}}]",
                f"render POV3 {{{stage / 's.front.pov'}}} true"} <= set(script)) == (
        ["7"], [stage / "s.front.png"], (1, "invalid command name"), "  angle 28.0725",
        [f"+I{stage / 's.front.pov'}", f"+O{stage / 's.front.png'}", "+W800", "+H600"], True)
