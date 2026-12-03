"""Sanitized original-atom fragment graph and recorded PP header chemistry."""

from dataclasses import replace
from pathlib import Path

import pytest

from myrmidon.core.manifest import Component, Manifest, ResidueLabel, TemplateAtom
from myrmidon.core.simulation import QMBoundary
from myrmidon.engines.mimic.boundary import (
    POTENTIAL_TABLE,
    assignment_refusals,
    boundary_assignment,
    refusal_for,
    validate_boundary,
)
from myrmidon.engines.mimic.qm_region import parse_pp_info
from myrmidon.engines.partner import TopologyGraph
from myrmidon.engines.qm import PartitionRequest, QMSelection, ResolvedBoundary
from myrmidon.engines.reading import Reading
from myrmidon.execution.qm_region import resolved

POTENTIALS = {**{f"{e}.pp_name": f"{e}_MT_BLYP.psp" for e in "CHNO"},
              "C.pp_bound_name": "C_CAP_BLYP_KOMIN"}


@pytest.fixture
def covalent_region():
    # Original residue charges and connectivity; component identities are generic.
    fragment = [("N", -.4157), ("H", .2719), ("CA", -.0249), ("HA", .0843),
                ("CB", .2117), ("HB1", .0352), ("HB2", .0352), ("OG", -.6546),
                ("HG", .4275), ("C", .5973), ("O", -.5679)]
    ligand = [("C1", -.2619), ("C2", -.082), ("C3", -.116), ("C4", -.058),
              ("C5", -.116), ("C6", -.082), ("C7", .5234), ("N1", -.4691),
              ("N2", -.4532), ("H1", .149), ("H2", .170), ("H3", .170),
              ("H4", .170), ("H5", .149), ("H6", .3267), ("H7", .3267),
              ("H8", .3267), ("H9", .3267)]
    templates = {key: [TemplateAtom(name=n, charge=q, element=n[0], resname=key, resnr=1)
                       for n, q in rows] for key, rows in (("FRG", fragment), ("LIG", ligand))}
    manifest = Manifest(n_atoms=29, templates=templates, components=[
        Component(id="FRG#1", molecule="FRG", kind="protein", index=1, start=1,
                  atoms_per_copy=11, residues=[ResidueLabel(offset=0, resname="FRG", number=1)]),
        Component(id="LIG#1", molecule="LIG", kind="ligand", index=1, start=12,
                  atoms_per_copy=18, residues=[ResidueLabel(offset=0, resname="LIG", number=2)])])
    edges = {(1, 2), (1, 3), (3, 4), (3, 5), (3, 10), (5, 6), (5, 7), (5, 8), (8, 9),
             (10, 11), (12, 13), (12, 17), (12, 18), (13, 14), (13, 21), (14, 15),
             (14, 22), (15, 16), (15, 23), (16, 17), (16, 24), (17, 25), (18, 19),
             (18, 20), (19, 26), (19, 27), (20, 28), (20, 29)}
    graph = TopologyGraph(tuple(n for n, _ in fragment + ligand),
                          tuple(q for _, q in fragment + ligand), frozenset(edges), "source")
    pair = QMBoundary(core={"of": "FRG#1", "name": "CB"}, cap={"of": "FRG#1", "name": "CA"})
    core = (*range(5, 10), *range(12, 30))
    request = PartitionRequest(topology="top", coords="gro", padding_nm=.4, boundaries=[pair],
                               charge=1, multiplicity=1)
    request._resolution = QMSelection(atoms=core, boundaries=(ResolvedBoundary(5, 3),),
                                      manifest=manifest)
    return request, graph


def test_covalent_core_cap_and_leftover_charge(covalent_region):
    from myrmidon.engines.mimic.pp_library import pseudopotential_species

    request, graph = covalent_region
    state = validate_boundary(request, graph, POTENTIALS)
    assert state.core == (*range(5, 10), *range(12, 30))
    assert state.leftovers[0].atoms == (1, 2, 4, 10, 11)
    assert state.leftovers[0].charge == pytest.approx(-.0301)
    assert state.leftovers[1].charge == 0
    # every atom outside core plus cap keeps its charge in the coupled run
    kept = sum(q for i, q in enumerate(graph.charges, 1) if i not in {*state.core, 3})
    assert state.mm_remaining_charge == pytest.approx(kept, abs=1e-6)
    assert state.record()["mm_remaining_charge"] == state.mm_remaining_charge
    order = [5, *range(12, 19), 6, 7, 9, *range(21, 30), 19, 20, 8, 3]
    sections = {"MIMIC": ["PATHS", "1", "run", "OVERLAPS", "24",
                 *(f"2 {atom} 1 {i}" for i, atom in enumerate(order, 1))], "ATOMS": []}
    for name, count in (("C_MT_BLYP.psp", 8), ("H_MT_BLYP.psp", 12), ("N_MT_BLYP.psp", 2),
                        ("O_MT_BLYP.psp", 1), ("C_CAP_BLYP_KOMIN", 1)):
        sections["ATOMS"].extend([f"*{name}", "LMAX=P", str(count), *(["0 0 0"] * count)])
    library = Path(__file__).parents[3] / "fixtures/mimic_topology/pp_potentials"
    counts = pseudopotential_species(sections, library=library, environ={})
    assert not counts.unread
    selected = sorted(order)
    result = boundary_assignment(request, state, sections, counts.value, selected)
    assert not result.unread
    assert counts.value["valence_sum"] - request.charge == 60
    assignments = {a["atom"]: a for a in result.value["atom_pseudopotentials"]}
    assert assignments[5]["potential"] == "C_MT_BLYP.psp"
    assert assignments[3]["potential"] == "C_CAP_BLYP_KOMIN"
    # Same total species counts cannot hide a cap/core swap.
    sections["MIMIC"][-24], sections["MIMIC"][-1] = "2 3 1 1", "2 5 1 24"
    assert boundary_assignment(request, state, sections, counts.value, selected).unread


@pytest.mark.parametrize("pairs,core,charge,spin,message", [
    ((ResolvedBoundary(5, 3), ResolvedBoundary(5, 3)), tuple(range(5, 10)), 1, 1, "distinct"),
    ((ResolvedBoundary(5, 4),), tuple(range(5, 10)), 1, 1, "bonded"),
    ((ResolvedBoundary(5, 6),), (5, 7, 8, 9), 1, 1, "carbon"),
    ((ResolvedBoundary(5, 3),), (5, 6, 7, 8), 1, 1, "all core"),
    ((ResolvedBoundary(5, 3),), tuple(range(3, 10)), 1, 1, "outside"),
    ((ResolvedBoundary(5, 3),), tuple(range(5, 10)), None, 1, "explicit"),
    ((ResolvedBoundary(5, 3),), tuple(range(5, 10)), 1, None, "explicit"),
])
def test_boundary_refuses_unverified_membership_and_chemistry(
        covalent_region, pairs, core, charge, spin, message):
    request, graph = covalent_region
    request = resolved(request.model_copy(update={
        "boundaries": request.boundaries * len(pairs), "charge": charge,
        "multiplicity": spin}), replace(request.resolution, boundaries=pairs,
                                        atoms=(*core, *range(12, 30))))
    with pytest.raises(ValueError, match=message):
        validate_boundary(request, graph, POTENTIALS)


@pytest.mark.parametrize("copy_index", [1, 2])
def test_population_boundary_remainder_names_only_the_affected_copy(covalent_region, copy_index):
    request, graph = covalent_region
    manifest = request.resolution.manifest.model_copy(deep=True)
    manifest.components[0].copies = 2
    manifest.components[1].start = 23
    manifest.n_atoms = 40
    fragment = {(a, b) for a, b in graph.edges if b <= 11}
    repeated = fragment | {(a + 11, b + 11) for a, b in graph.edges}
    graph = replace(graph, names=(*graph.names[:11], *graph.names),
                    charges=(*graph.charges[:11], *graph.charges), edges=frozenset(repeated))
    offset = (copy_index - 1) * 11
    resolution = replace(request.resolution, manifest=manifest,
        atoms=(*(i + offset for i in range(5, 10)), *range(23, 41)),
        boundaries=(ResolvedBoundary(5 + offset, 3 + offset),))
    state = validate_boundary(resolved(request, resolution), graph, POTENTIALS)
    assert len(state.leftovers) == 2
    assert state.leftovers[0].label == f"FRG#{copy_index} FRG"
    assert state.leftovers[0].atoms == tuple(i + offset for i in (1, 2, 4, 10, 11))
    assert state.leftovers[0].charge == pytest.approx(-.0301)


@pytest.mark.parametrize("fault,code,needs", [
    ("unparsable", "QM_POTENTIAL_TABLE_INVALID", ["pp_info"]),
    ("missing path", "QM_POTENTIAL_TABLE_INVALID", ["pp_info"]),
    ("inline text", "QM_POTENTIAL_TABLE_INVALID", ["pp_info"]),
    ("no carbon boundary potential", "QM_POTENTIAL_TABLE_INVALID", ["pp_info"]),
    ("bad cut pair", "QM_BOUNDARY_UNVERIFIED", ["qm_region.boundaries"]),
])
def test_a_table_fault_and_a_cut_fault_name_different_inputs(
        covalent_region, tmp_path, fault, code, needs):
    request, graph = covalent_region
    table = tmp_path / "table.dat"
    table.write_text("C C_MT_BLYP only five columns\n")
    potentials = POTENTIALS
    if fault == "bad cut pair":
        request = resolved(request, replace(request.resolution,
                                            boundaries=(ResolvedBoundary(5, 4),)))
    try:
        if fault == "unparsable":
            parse_pp_info(table)
        elif fault == "missing path":
            parse_pp_info(tmp_path / "absent.dat")
        elif fault == "inline text":
            parse_pp_info(Path("C C_MT_BLYP C_CAP KLEINMAN-BYLANDER P -\nH H_MT_BLYP"))
        else:
            if fault == "no carbon boundary potential":
                potentials = {k: v for k, v in POTENTIALS.items() if k != "C.pp_bound_name"}
            validate_boundary(request, graph, potentials)
    except ValueError as exc:
        refusal = refusal_for(exc)
    assert (refusal.id, refusal.needs) == (code, needs)


@pytest.mark.parametrize("section,code", [
    (POTENTIAL_TABLE, "QM_POTENTIAL_TABLE_INVALID"),
    ("boundary assignment", "QM_BOUNDARY_UNVERIFIED"),
    ("boundary spin", "QM_BOUNDARY_UNVERIFIED"),
])
def test_a_written_deck_that_contradicts_the_table_or_the_cut_refuses_the_input_at_fault(
        section, code):
    read = Reading({})
    read.skip(section, "1", "reason")
    assert [r.id for r in assignment_refusals(read)] == [code]


def test_a_potential_that_is_not_the_atoms_element_is_a_table_fault(covalent_region):
    from myrmidon.engines.mimic.pp_library import pseudopotential_species

    request, graph = covalent_region
    state = validate_boundary(request, graph, POTENTIALS)
    order = [5, *range(12, 19), 6, 7, 9, *range(21, 30), 19, 20, 8, 3]
    sections = {"MIMIC": ["PATHS", "1", "run", "OVERLAPS", "24",
                 *(f"2 {atom} 1 {i}" for i, atom in enumerate(order, 1))], "ATOMS": []}
    for name, count in (("C_MT_BLYP.psp", 8), ("H_MT_BLYP.psp", 12), ("N_MT_BLYP.psp", 2),
                        ("O_MT_BLYP.psp", 1), ("C_CAP_BLYP_KOMIN", 1)):
        sections["ATOMS"].extend([f"*{name}", "LMAX=P", str(count), *(["0 0 0"] * count)])
    library = Path(__file__).parents[3] / "fixtures/mimic_topology/pp_potentials"
    counts = pseudopotential_species(sections, library=library, environ={})
    # the boundary potential written for a normal carbon: the table names it, the cut is right
    wrong = replace(state, potentials={**POTENTIALS, "C.pp_name": "C_CAP_BLYP_KOMIN"})
    read = boundary_assignment(request, wrong, sections, counts.value, sorted(order))
    assert [r.id for r in assignment_refusals(read)] == ["QM_POTENTIAL_TABLE_INVALID"]
