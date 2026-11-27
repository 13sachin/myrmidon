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


def test_explicit_boundary_resolves_original_atoms_without_adding_cap_to_core(ws_ctx):
    from tests.conftest import planted_complex

    from myrmidon.analysis.qm_region import QMRegionParams, region_selections
    from myrmidon.core.mandate import QMBoundary
    from myrmidon.core.manifest import SelectionDefinition
    from myrmidon.engines.qm import ResolvedBoundary

    files = planted_complex(ws_ctx)
    pairs = [QMBoundary(core={"of": "protein", "name": "CB"},
                        cap={"of": "protein", "name": "CA"})]
    names = [SelectionDefinition(of="protein", names=["CB"])]
    resolved = region_selections(ws_ctx, files["topology"], files["structure"], names, pairs)
    assert not resolved.unresolved
    assert resolved.atoms == (2,)
    assert resolved.boundaries == (ResolvedBoundary(2, 1),)
    assert len(resolved.evidence) == 2  # identical core selection shares its proof
    request = QMRegionParams(topology=files["topology"], coords=files["structure"],
        components=names, boundaries=pairs, charge=1, multiplicity=1,
        padding_nm=.4).request(resolved)
    assert request.boundaries == pairs
    assert (request.charge, request.multiplicity) == (1, 1)
    assert request.selections == ["add id is 2"]
