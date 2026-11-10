"""viz_open and viz_command on a session that answers each command with the result the tool
reads (viz/session.py ``CommandResult``): what each tool makes of the answers. How ChimeraX's
own REST replies are read into those results is the session's, not these tools'."""

import shlex
from pathlib import Path

import pytest

from myrmidon.core.tool import REGISTRY
from myrmidon.engines.discovery import EngineInfo
from myrmidon.viz.session import CommandResult, VizSession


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


def _opened(ctx):
    return REGISTRY.call("viz_open", ctx, {"structure": "01_fetch/1l2y.pdb"})


def test_an_opened_structure_is_reported_as_the_session_counts_it(viz):
    obs = _opened(viz)
    assert (obs.ok, obs.n_models, obs.n_atoms, obs.chains, obs.ligands) == (
        True, 1, 304, {"A": 20}, [])


def test_an_opened_structure_leaves_a_draft_snapshot(viz):
    obs = _opened(viz)
    assert ((viz.workspace.root / obs.image).is_file(), {a.role for a in obs.artifacts}) == (
        True, {"snapshot"})


def test_commands_stop_at_the_first_that_fails_and_name_it(viz):
    _opened(viz)
    obs = REGISTRY.call("viz_command", viz, {
        "commands": ["color /A red", "bogus_command_xyz", "lighting soft"]})
    assert (obs.ok, "bogus_command_xyz" in obs.summary, obs.executed) == (
        False, True, ["color /A red", "bogus_command_xyz"])
