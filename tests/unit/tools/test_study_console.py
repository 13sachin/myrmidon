"""The lab tools return what `myrmidon studies`, `attention` and `status --json` print, and
record nothing."""

import json

from tests.unit.cli.test_study_console import _run, lab  # noqa: F401 (the fixture)

from myrmidon.core.tool import REGISTRY
from myrmidon.core.workspace import Workspace


def test_tools_match_cli_json_for_the_same_lab(lab, ctx):  # noqa: F811
    root, project, studies = lab
    pointer = root / ".active"
    pointer.write_text(json.dumps({"workspace": str(studies["approval"].root),
                                   "origin": str(project)}) + "\n")
    written = pointer.read_bytes()

    for tool, params, args in [
            ("study_list", {}, ["studies"]),
            ("study_list", {"all": True, "scratch": False}, ["studies", "--all", "--no-scratch"]),
            ("study_attention", {}, ["attention"]),
            ("study_attention", {"all": True}, ["attention", "--all"])]:
        obs = REGISTRY.call(tool, ctx, params)
        assert obs.ok and obs.console == json.loads(_run(*args, "--json")[1]), tool

    ctx.workspace = Workspace.open(studies["approval"].root)
    running = str(studies["running"].root)
    obs = REGISTRY.call("study_status", ctx, {"path": running})
    shown = json.loads(_run("status", "--json", "--study", running)[1])
    # the agents and gaps of a workflow are shown to the researcher alone
    assert (shown.pop("agents"), shown.pop("gaps")) == ([], [])
    assert obs.ok and obs.console == shown
    assert obs.console["path"] == "running"
    assert ctx.workspace.root == studies["approval"].root and pointer.read_bytes() == written

    ctx.workspace = None
    assert REGISTRY.call("study_status", ctx, {}).error.code == "NO_STUDY"


def test_console_reads_do_not_append_ledger_events(lab, ctx):  # noqa: F811
    _, _, studies = lab
    before = {name: len(list(ws.ledger.events())) for name, ws in studies.items()}

    ctx.workspace = Workspace.open(studies["running"].root)
    for tool, params in [("study_list", {"all": True}), ("study_attention", {}),
                         ("study_status", {}), ("study_status", {"path": "approval"})]:
        assert REGISTRY.call(tool, ctx, params).ok, tool

    assert {name: len(list(ws.ledger.events())) for name, ws in studies.items()} == before
