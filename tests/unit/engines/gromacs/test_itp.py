from pathlib import Path

import pytest

from myrmidon.engines.gromacs.itp import (
    connectivity,
    itp_rows,
    molecule_components,
    molecule_layout,
    molecule_of,
)

GMX = Path(__file__).parents[3] / "fixtures" / "gromacs"


def test_a_preprocessed_topology_lays_out_each_molecule_with_its_count_and_atoms():
    text = (GMX / "grompp_pp_trpcage_posres.top").read_text()
    assert molecule_layout(text) == [("Protein_chain_A", 1, 304), ("SOL", 1876, 3), ("CL", 1, 1)]


def _moltype(name, n):
    rows = "".join(f"{i} X 1 {name} A{i} {i} 0.0 1.0\n" for i in range(1, n + 1))
    return f"[ moleculetype ]\n{name} 3\n[ atoms ]\n{rows}\n"


#: a protein of 304 atoms and ten waters; an anion first, water, and its ion last
PROTEIN = (_moltype("Protein_chain_A", 304) + _moltype("SOL", 3)
           + "[ system ]\nx\n[ molecules ]\nProtein_chain_A 1\nSOL 10\n")
ANION = (_moltype("OAC", 7) + _moltype("SOL", 3) + _moltype("NA", 1)
         + "[ system ]\nx\n[ molecules ]\nOAC 1\nSOL 20\nNA 1\n")

# (a topology, atoms numbered over the whole structure, where they sit): one copy of one
# molecule and its first atom; "spans" across molecules or copies; None when a molecule before
# them has no definition read
PLACED = [
    (PROTEIN, list(range(1, 305)), ("Protein_chain_A", 1)),
    (PROTEIN, [2, 30, 300], ("Protein_chain_A", 1)),
    (ANION, list(range(1, 8)), ("OAC", 1)),
    (ANION, [68], ("NA", 68)),
    (ANION, [*range(1, 8), 68], "spans"),
    (PROTEIN, list(range(305, 335)), "spans"),
    ('#include "elsewhere.itp"\n' + _moltype("SOL", 3)
     + "[ system ]\nx\n[ molecules ]\nProtein_chain_A 1\nSOL 10\n", list(range(305, 335)), None),
    (_moltype("Protein_chain_A", 304) + '#include "elsewhere.itp"\n'
     + "[ system ]\nx\n[ molecules ]\nProtein_chain_A 1\nSOL 10\n", list(range(1, 305)),
     ("Protein_chain_A", 1)),
]


@pytest.mark.parametrize("top,atoms,where", PLACED)
def test_atoms_are_placed_in_the_molecule_and_copy_that_holds_them(top, atoms, where):
    assert molecule_of(molecule_layout(top), atoms) == where


def test_unread_topology_rows_are_returned_with_the_retained_values():
    from myrmidon.engines.gromacs.itp import parse_itp_atoms

    row = "1 N 1 GLY N 1 invalid 14"
    result = parse_itp_atoms(f"[ moleculetype ]\nPeptide 3\n[ atoms ]\n{row}\n")
    assert [(u.section, u.count, u.first_row) for u in result.unread] == [("atoms", 1, row)]


def test_preprocessor_directives_are_not_topology_data_rows():
    from myrmidon.engines.gromacs.itp import itp_rows

    text = ('[ moleculetype ]\n#ifdef PEPTIDE\nPeptide 3\n#endif\n'
            '[ atoms ]\n1 N 1 GLY N 1 0.1 14\n#ifdef POSRES\n'
            '#include "posre.itp"\n#endif\n')
    assert list(itp_rows(text)) == [
        ("Peptide", "atoms", ["1", "N", "1", "GLY", "N", "1", "0.1", "14"])]


def test_invalid_atom_numbers_are_counted_together():
    from myrmidon.engines.gromacs.itp import parse_itp_atoms

    result = parse_itp_atoms("[ atoms ]\nbad N 1 GLY N 1 0.1\nwrong C 1 GLY CA 2 0.2\n")
    assert [(u.section, u.count) for u in result.unread] == [("atoms", 2)]


@pytest.mark.parametrize('parameters', ['', '0.203 250000', 'gb_27'])
def test_connectivity_does_not_require_explicit_numeric_bond_parameters(parameters):
    from myrmidon.engines.gromacs.itp import bond_connectivity

    read = bond_connectivity('[ moleculetype ]\nProtein 3\n[ bonds ]\n'
                             f'2 1 1 {parameters}\n')
    assert read.value == {'Protein': {(1, 2)}}
    assert read.unread == []


@pytest.mark.parametrize('row', ['1', '1 invalid 1', '0 2 1', '1 1 1', '1 2 invalid'])
def test_connectivity_retains_unread_bond_rows(row):
    from myrmidon.engines.gromacs.itp import bond_connectivity

    read = bond_connectivity(f'[ moleculetype ]\nProtein 3\n[ bonds ]\n{row}\n')
    assert [(u.section, u.count, u.first_row) for u in read.unread] == [('bonds', 1, row)]
    assert not any(read.value.values())


def test_recorded_special_bond_is_read_from_the_generated_topology():
    from myrmidon.engines.gromacs.itp import bond_connectivity, parse_itp_atoms

    text = (GMX / 'pdb2gmx_choices' / 'processed.top').read_text()
    atoms = parse_itp_atoms(text).value
    read = bond_connectivity(text)
    linked = [(atoms[mol][a - 1]['name'], atoms[mol][b - 1]['name'])
              for mol, bonds in read.value.items() for a, b in bonds
              if atoms[mol][a - 1]['name'] == atoms[mol][b - 1]['name'] == 'SG']
    assert linked == [('SG', 'SG')]


def test_conditional_bonds_are_unverified_without_preprocessing():
    from myrmidon.engines.gromacs.itp import bond_connectivity

    read = bond_connectivity('[ moleculetype ]\nProtein 3\n[ bonds ]\n'
                             '#ifdef LINK\n1 2 1\n#else\n1 3 1\n#endif\n2 3 1\n')
    assert read.value == {'Protein': {(2, 3)}}
    assert [(u.section, u.count) for u in read.unread] == [('bonds', 2)]


FIXTURES = Path(__file__).parents[3] / "fixtures"


def _pieces(text: str, mol: str) -> list[int]:
    pairs, _ = connectivity((s, f) for m, s, f in itp_rows(text) if m == mol)
    n = sum(1 for m, s, _ in itp_rows(text) if m == mol and s == "atoms")
    return [len(c) for c in molecule_components(n, pairs)]


def test_molecule_components_detects_detached_methyl_fragments():
    text = (FIXTURES / "ligand" / "jq1_fragmented_GMX.itp").read_text()
    assert _pieces(text, "JQ1") == [49, 4, 4]


def test_a_virtual_site_water_is_one_molecule():
    text = ("[ moleculetype ]\nSOL 2\n[ atoms ]\n1 OW 1 SOL OW 1 0\n2 HW 1 SOL HW1 1 0.52\n"
            "3 HW 1 SOL HW2 1 0.52\n4 MW 1 SOL MW 1 -1.04\n"
            "[ settles ]\n1 1 0.09572 0.15139\n"
            "[ virtual_sites3 ]\n4 1 2 3 1 0.128 0.128\n"
            "[ exclusions ]\n1 2 3 4\n2 1 3 4\n3 1 2 4\n4 1 2 3\n")
    assert _pieces(text, "SOL") == [4]


def test_a_constraints_only_molecule_is_one_molecule():
    text = ("[ moleculetype ]\nN2 1\n[ atoms ]\n1 N 1 N2 N1 1 0\n2 N 1 N2 N2 1 0\n"
            "[ constraints ]\n1 2 1 0.11\n")
    assert _pieces(text, "N2") == [2]


def test_an_unrecognised_directive_is_named_as_not_checked():
    text = ("[ moleculetype ]\nX 1\n[ atoms ]\n1 C 1 X C1 1 0\n2 C 1 X C2 1 0\n"
            "[ bonds ]\n1 2 1\n[ thole_polarization ]\n1 2 1 2 2.6 0.001 0.001\n")
    _, unread = connectivity((s, f) for m, s, f in itp_rows(text) if m == "X")
    assert unread == ["thole_polarization"]


def test_a_centre_of_weights_site_joins_its_atoms_not_its_weights():
    rows = [("virtual_sitesn", ["4", "3", "1", "2", "2", "1", "3", "1"])]
    assert connectivity(rows) == ({(1, 4), (2, 4), (3, 4)}, [])


# (an include of a bundled topology, the files beside the bundle) -> what it reads outside
# the bundle
@pytest.mark.parametrize("include,outside,problems", [
    ("mol.itp", False, []),
    ("absent.itp", False, [("absent.itp", "missing")]),
    ("../outside.itp", True, [("../outside.itp", "escaping")]),
    ("{root}/outside.itp", True, [("{root}/outside.itp", "escaping")]),
])
def test_a_bundled_topology_reads_nothing_outside_its_bundle(tmp_path, include, outside,
                                                             problems):
    from myrmidon.engines.gromacs.itp import bundle_problems

    bundle = tmp_path / "bundle"
    bundle.mkdir()
    (bundle / "mol.itp").write_text(_moltype("MOL", 1))
    if outside:
        (tmp_path / "outside.itp").write_text(_moltype("MOL", 1))
    include = include.format(root=tmp_path)
    (bundle / "system.top").write_text(f'#include "{include}"\n[ system ]\nx\n')
    assert bundle_problems(bundle / "system.top", bundle) == [
        (inc.format(root=tmp_path), why) for inc, why in problems]
