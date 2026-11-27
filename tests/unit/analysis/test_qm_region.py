def test_inline_qm_selection_is_sent_as_atom_ordinals(ws_ctx):
    from tests.conftest import planted_complex

    from myrmidon.analysis.qm_region import region_selections
    from myrmidon.core.manifest import SelectionDefinition

    files = planted_complex(ws_ctx)
    resolution = region_selections(ws_ctx, files["topology"],
        files["structure"], [SelectionDefinition(of="ligand", atoms="heavy")])
    assert resolution.unresolved == []
    assert resolution.commands and all("id" in cmd and "resid" not in cmd
                                       for cmd in resolution.commands)
