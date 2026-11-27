"""viz_open and viz_command on a session that answers each command with the result the tool
reads (analysis/viz/session.py ``CommandResult``): what each tool makes of the answers. How
ChimeraX's own REST replies are read into those results is the session's, not these tools'."""

import shlex
from pathlib import Path

import pytest

from myrmidon.analysis.viz.session import CommandResult, VizSession
from myrmidon.core.tool import REGISTRY
from myrmidon.engines.discovery import EngineInfo


class _Session:
    """Answers each command as ``answers`` says by its first words, else as done; a ``save``
    writes the image it names."""

    def __init__(self, answers: dict[str, CommandResult]):
        self.answers = answers

    def run(self, command: str, timeout: float = 120) -> CommandResult:
        if command.startswith("save "):
            Path(shlex.split(command)[1]).write_bytes(b"image")
        found = next((r for head, r in self.answers.items() if command.startswith(head)), None)
        return found or CommandResult(command, True, None, [], [], [])


def _answered(command, values=None, error=None) -> CommandResult:
    return CommandResult(command, error is None, error, [], [], values or [])


@pytest.fixture
def viz(ws_ctx, monkeypatch):
    """A study whose ChimeraX session answers: one model of 304 atoms in chain A of 20
    residues, no ligand; an unknown command refused."""
    ws_ctx.engines["chimerax"] = EngineInfo(name="chimerax", path="chimerax", available=True)
    session = _Session({
        "info models": _answered("info models", [[{"value": 304}]]),
        "info chains": _answered("info chains", [[{"value": "A", "residues": [0] * 20}]]),
        "bogus": _answered("bogus_command_xyz", error="Unknown command: bogus_command_xyz"),
    })
    monkeypatch.setattr(VizSession, "ensure", classmethod(lambda cls, b, d: (session, True)))
    structure = ws_ctx.workspace.stage("fetch") / "1l2y.pdb"
    structure.write_text("ATOM      1  N   ASN A   1\n")
    return ws_ctx


def test_a_stages_frames_are_written_and_the_run_they_came_from_recorded(viz, nvt_system):
    from tests.conftest import wait_for

    REGISTRY.call("stage_prepare", viz, {"stage": "nvt", "structure": nvt_system["structure"]})
    job = REGISTRY.call("stage_run", viz, {"stage": "nvt"}).job_id
    wait_for(viz, job)
    REGISTRY.call("job_status", viz, {"job_id": job})
    obs = REGISTRY.call("viz_open", viz, {"stage": "nvt"})
    assert ({a.role for a in obs.inputs} >= {"structure", "trajectory"},
            [a.role for a in obs.artifacts]) == (True, ["structure", "snapshot"])
