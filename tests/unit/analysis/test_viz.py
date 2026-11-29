"""open_viz on a session that answers each command with the result the step reads
(analysis/viz/session.py ``CommandResult``). How ChimeraX's own REST replies are read into
those results is the session's."""

import shlex
from pathlib import Path

from tests.conftest import prepare_and_run, wait_for

from myrmidon.analysis.viz.session import CommandResult, VizOpenRequest, VizSession, open_viz
from myrmidon.engines.discovery import EngineInfo
from myrmidon.execution.jobs import JobStatusRequest, job_status_of


class _Session:
    """Answers ``info models`` with one model of 304 atoms and ``info chains`` with chain A
    of 20 residues, every other command as done; a ``save`` writes the image it names."""

    ANSWERS = {"info models": [[{"value": 304}]],
               "info chains": [[{"value": "A", "residues": [0] * 20}]]}

    def run(self, command: str, timeout: float = 120) -> CommandResult:
        if command.startswith("save "):
            Path(shlex.split(command)[1]).write_bytes(b"image")
        values = next((v for head, v in self.ANSWERS.items() if command.startswith(head)), [])
        return CommandResult(command, True, None, [], [], values)


def test_a_stages_frames_are_opened_as_chimerax_reports_them_from_the_run_recorded(
        ws_ctx, nvt_system, monkeypatch):
    ws_ctx.engines["chimerax"] = EngineInfo(name="chimerax", path="chimerax", available=True)
    session = _Session()
    monkeypatch.setattr(VizSession, "ensure", classmethod(lambda cls, b, d: (session, True)))
    _, run = prepare_and_run(ws_ctx, "nvt", {"structure": nvt_system["structure"]})
    wait_for(ws_ctx, run.job_id)
    collected = {(a.role, a.path): a.sha256 for a in job_status_of(
        ws_ctx, JobStatusRequest(job_id=run.job_id)).artifacts}
    obs = open_viz(ws_ctx, VizOpenRequest(stage="nvt"))
    # the frames are read from the structure and the compressed trajectory the run left
    assert ({(a.role, a.path): a.sha256 for a in obs.inputs},
            [a.role for a in obs.artifacts], obs.n_atoms, obs.chains) == (
        {key: collected[key] for key in [("structure", "02_nvt/nvt.gro"),
                                         ("trajectory", "02_nvt/nvt.xtc")]},
        ["structure", "snapshot"], 304, {"A": 20})
