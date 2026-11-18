"""tool_lookup names the tools the model is shown and those missing an engine."""

from myrmidon.orchestration.tools_diagnostics import ToolLookupParams, tool_lookup


def test_tool_lookup_names_no_tool_the_profile_does_not_show(ctx):
    obs = tool_lookup(ctx, ToolLookupParams(query="solvate the box and add ions", limit=50))
    assert "gmx_solvate" not in obs.shown + obs.hidden


def test_tool_lookup_names_a_shown_tool_whose_engine_is_missing(ctx):
    assert "chimerax" not in ctx.engines
    obs = tool_lookup(ctx, ToolLookupParams(query="open a structure in chimerax", limit=50))
    assert "viz_open" in obs.hidden


def test_doctor_exposes_engine_locations_and_force_fields(ctx, tmp_path):
    from myrmidon.core.observation import model_view
    from myrmidon.core.tool import REGISTRY
    from myrmidon.engines.discovery import EngineInfo

    data = tmp_path / "top"
    data.mkdir()
    (data / "amber.ff").mkdir()
    (data / "charmm.ff").mkdir()
    (data / "ignored.ff").write_text("not a force-field directory")
    ctx.engines = {"gromacs": EngineInfo(name="gromacs", available=True,
                                       path="/opt/bin/gmx", version="2021.6", data_dir=str(data))}
    obs = REGISTRY.call("doctor", ctx, {})
    found = model_view(obs)["data"]["engine_environment"]["gromacs"]
    assert found["executable"] == "/opt/bin/gmx"
    assert found["version"] == "2021.6"
    assert found["data_dir"] == str(data)
    assert found["force_fields"] == ["amber.ff", "charmm.ff"]
    assert found["force_fields_status"] == "checked"
