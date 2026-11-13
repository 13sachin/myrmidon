"""tool_lookup names the tools the model is shown and those missing an engine."""

from myrmidon.tools.diagnostics import ToolLookupParams, tool_lookup


def test_tool_lookup_names_no_tool_the_profile_does_not_show(ctx):
    obs = tool_lookup(ctx, ToolLookupParams(query="solvate the box and add ions", limit=50))
    assert "gmx_solvate" not in obs.shown + obs.hidden


def test_tool_lookup_names_a_shown_tool_whose_engine_is_missing(ctx):
    assert "chimerax" not in ctx.engines
    obs = tool_lookup(ctx, ToolLookupParams(query="open a structure in chimerax", limit=50))
    assert "viz_open" in obs.hidden
