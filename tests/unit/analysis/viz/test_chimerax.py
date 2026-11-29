"""A scene revision drawn in ChimeraX (analysis/viz/chimerax.py) by a session that answers
each command with the result the backend reads (analysis/viz/session.py ``CommandResult``)."""

import shlex
from pathlib import Path

from myrmidon.analysis.viz.camera import CameraPose
from myrmidon.analysis.viz.chimerax import ChimeraXBackend
from myrmidon.analysis.viz.scene import ModelEntry, SceneRevision
from myrmidon.analysis.viz.session import CommandResult, VizSession
from myrmidon.engines.discovery import EngineInfo


class _Session:
    """Lists the models opened so far under the ids it was told to give them; a ``save``
    writes the image it names."""

    def __init__(self, ids):
        self.ids, self.opened, self.commands = list(ids), [], []

    def run(self, command: str, timeout: float = 120) -> CommandResult:
        self.commands.append(command)
        words = shlex.split(command)
        if words[0] == "open":
            self.opened.append(self.ids.pop(0))
        if words[0] == "save":
            Path(words[1]).write_bytes(b"image")
        listed = [[{"spec": spec} for spec in self.opened]] if command == "info models" else []
        return CommandResult(command, True, None, [], [], listed)


def test_chimerax_parses_returned_model_ids_and_camera(ws_ctx, monkeypatch):
    ws = ws_ctx.workspace
    stage = ws.stage("viz")
    ws_ctx.engines["chimerax"] = EngineInfo(name="chimerax", path="chimerax", available=True)
    session = _Session(["#2", "#5"])  # ChimeraX numbers a model as it will, not by count
    monkeypatch.setattr(VizSession, "ensure", classmethod(lambda cls, b, d: (session, True)))
    scene = SceneRevision(
        scene_id="scene_001", backend="chimerax",
        models=[ModelEntry(id="", path=ws.relpath(stage / name), sha256="0" * 64)
                for name in ("a.ent", "b.ent")],
        poses=[CameraPose(name="front", center=(1.0, 2.0, 3.0), half_width_angstrom=10.0,
                          rotation=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)))])

    drawn, images = ChimeraXBackend().render_scene(ws_ctx, scene, stage / "s", width=800,
                                                   height=600)

    # the camera's axes are the pose's, its position 4 half-widths out along the view axis
    assert ([m.id for m in drawn.models], images,
            "view matrix camera 1.000000,0.000000,0.000000,1.000000,0.000000,1.000000,"
            "0.000000,2.000000,0.000000,0.000000,1.000000,43.000000" in session.commands,
            "hide #5 cartoons; color #5 cyan target a" in session.commands) == (
        ["#2", "#5"], [stage / "s.front.png"], True, True)
