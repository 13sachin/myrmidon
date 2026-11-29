"""A study under the researcher's approval, end to end: the person's yes recorded against the
digest they were shown, and a stage the approval covers previewed without booking."""

import json

import pytest
from tests.conftest import GROMACS_FIXTURES, compiles, sign, write_study

from myrmidon.core.tool import REGISTRY


@pytest.fixture
def approved(ws_ctx, solvated):
    """A box of acetone under an approved mandate of one NVT stage at the 300 K the
    researcher decided, prepared."""
    compiles(ws_ctx.process, GROMACS_FIXTURES / "grompp_pp_acetone_equilibrated.top")
    written = write_study(ws_ctx, {
        "question": "Equilibrate the box at 300 K", "ceiling_core_h": 10.0,
        "system_files": [{"path": solvated["structure"], "kind": "structure"},
                         {"path": solvated["topology"], "kind": "topology"}],
        "stages": [{"name": "nvt", "kind": "molecular_dynamics", "ensemble": "NVT",
                    "temperature_k": 300, "steps": 5000}],
        # an empty decision ("no restraint define") is met by a file that sets none
        "decisions_yours": [{"said": "300 K", "target": "gromacs.molecular_dynamics",
                             "keys": {"ref_t": 300, "define": ""}}]})
    assert written.status == "ready", written.summary
    sign(ws_ctx)
    assert REGISTRY.call("stage_prepare", ws_ctx, {"stage": "nvt",
                                                   "structure": solvated["structure"]}).ok


def test_an_approval_given_on_the_persons_channel_is_recorded_against_the_digest_shown(
        ws_ctx, solvated, cli_env):
    """The dialog's yes travels the person's channel with the session's secret; the harness's
    own approve command records it, bound to the digest the view showed."""
    from typer.testing import CliRunner

    from myrmidon.cli import app
    from myrmidon.core import mandate as mandates
    from myrmidon.server.mcp_server import PersonChannel

    compiles(ws_ctx.process, GROMACS_FIXTURES / "grompp_pp_acetone_equilibrated.top")
    stage = {"kind": "molecular_dynamics", "ensemble": "NVT", "temperature_k": 300, "steps": 5000}
    written = write_study(ws_ctx, {
        "question": "Equilibrate the box at 300 K", "ceiling_core_h": 10.0,
        "system_files": [{"path": solvated["structure"], "kind": "structure"},
                         {"path": solvated["topology"], "kind": "topology"}],
        "stages": [{"name": "nvt", **stage}]})
    assert written.status == "ready", written.summary
    ws = ws_ctx.workspace

    def harness(argv):
        ran = CliRunner().invoke(app, [*argv[:1], "--study", str(ws.root), *argv[1:]]
                                 if "--study" not in argv else argv)
        return ran.exit_code, ran.output, ""

    channel = PersonChannel("secret", harness)
    shown = channel.handle({"secret": "secret", "act": "approval"})
    digest = json.loads(shown["stdout"])["digest"]
    done = channel.handle({"secret": "secret", "act": "approve", "study": str(ws.root),
                           "digest": digest, "challenge": shown["challenge"]})
    assert (done["ok"], [a.digest for a in mandates.approvals(ws)]) == (True, [digest])


def test_a_preview_of_a_stage_that_would_run_books_nothing(ws_ctx, approved):
    from myrmidon.execution.jobs import existing_jobstore

    looked = REGISTRY.call("stage_run", ws_ctx, {"stage": "nvt", "preview": True})
    assert looked.ok, looked.summary
    assert existing_jobstore(ws_ctx.workspace) is None
