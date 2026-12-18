"""The command line for the registry.

The rule these tests hold to: the command line never has a capability the registry
lacks. `myrmidon call` is that rule in code, so what is tested is that a person at a
terminal reaches the same registry, the same gate and the same ledger an agent does.
"""


import pytest
from tests.conftest import FIXTURES
from typer.testing import CliRunner

from myrmidon.cli import app


@pytest.fixture
def runner():
    return CliRunner()


@pytest.fixture
def planted(ws_ctx):
    """A workspace with the acetone inputs in it, as stage A starts."""
    import shutil

    ws = ws_ctx.workspace
    stage = ws.stage("input")
    for name in ("gro", "top"):
        shutil.copy(FIXTURES / "acetone" / f"acetone_stageA_entry.{name}",
                    stage / f"acetone.{name}")
    shutil.copy(FIXTURES / "acetone" / "acetone.itp", stage / "acetone.itp")
    return ws


# --- the command itself --------------------------------------------------------------


def test_a_call_from_the_terminal_lands_in_the_ledger(runner, cli_env, planted):
    result = runner.invoke(app, [
        "call", "file_write", "--study", str(planted.root),
        "path=notes/a.txt", "content=written at a terminal"])
    events = [ev for ev in planted.ledger.events() if ev.tool == "file_write"]
    assert (result.exit_code, [ev.ok for ev in events]) == (0, [True])


# (what a person types, the value the call is given): a number is a number, not its string
TYPED = [("distance_nm=1.0384", "distance_nm", 1.0384), ("box_type=cubic", "box_type", "cubic")]


@pytest.mark.parametrize("typed,key,value", TYPED)
def test_a_typed_assignment_is_given_as_its_fields_type(typed, key, value):
    from myrmidon.cli.cli_call import parse_assignments
    from myrmidon.tools.gromacs import EditconfParams

    assert parse_assignments([typed], EditconfParams, "gmx_editconf") == {key: value}


def test_a_gate_refusal_exits_one_and_an_advisory_is_printed_with_the_call(
    runner, cli_env, planted
):
    common = ["call", "inputset_apply", "--study", str(planted.root),
              "method=forcefield.amber", "output=01_input/mini.mdp"]
    refused = runner.invoke(app, [*common, "inputset=gromacs.nonsense"])
    assert refused.exit_code == 1, refused.output
    assert not (planted.root / "01_input" / "mini.mdp").exists()

    ran = runner.invoke(app, [*common, "inputset=gromacs.minimise",
                              'overrides={"integrator": "md"}'])
    assert ran.exit_code == 0, ran.output
    assert "INPUTSET_VALUE_OVERRIDDEN" in ran.output
    assert (planted.root / "01_input" / "mini.mdp").is_file()
    kinds = [ev.kind for ev in planted.ledger.events() if ev.tool == "inputset_apply"]
    assert kinds == ["gate_refused", "call"]


def test_terminal_and_model_receive_the_same_argument_repair(runner, cli_env, ws_ctx):
    import asyncio
    import json

    from myrmidon.server.mcp_server import build_server

    out = runner.invoke(app, ["call", "file_read", "--study", str(ws_ctx.workspace.root),
                              "--json", "path=notes", "offset=-1"])
    result = asyncio.run(build_server(ctx=ws_ctx).call_tool(
        "file_read", {"path": "notes", "offset": -1}))
    person, model = json.loads(out.output), json.loads(result.content[0].text)
    assert (person["error"], person["repairs"]) == (model["error"], model["data"]["repairs"])
