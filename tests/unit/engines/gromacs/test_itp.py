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


def test_an_itps_charges_are_read_by_atom_name():
    from myrmidon.engines.gromacs.itp import atom_charges

    text = ("[ moleculetype ]\nACT 3\n[ atoms ]\n; nr type resnr res atom cgnr charge mass\n"
            " 1 c 1 ACT C1 1 0.81020 12.0\n 2 o 1 ACT O1 2 -0.58640 16.0\n[ bonds ]\n 1 2 1\n")
    assert atom_charges(text).value == [("C1", 0.8102), ("O1", -0.5864)]


@pytest.mark.parametrize("reader,section,row", [
    ("parse_itp_atoms", "atoms", "1 N 1 GLY N 1 invalid 14"),
    ("parse_itp_bonded", "bonds", "1 2 1 invalid 100"),
    ("bond_angle_rows", "angles", "1 2 3 1 invalid 100"),
])
def test_unread_topology_rows_are_returned_with_the_retained_values(reader, section, row):
    from myrmidon.engines.gromacs import itp

    result = getattr(itp, reader)(f"[ moleculetype ]\nPeptide 3\n[ {section} ]\n{row}\n")
    assert [(u.section, u.count, u.first_row) for u in result.unread] == [(section, 1, row)]


def test_charge_extraction_keeps_unread_atom_evidence():
    from myrmidon.engines.gromacs.itp import atom_charges

    result = atom_charges("[ moleculetype ]\nPeptide 3\n[ atoms ]\n"
                          "1 N 1 GLY N 1 invalid 14\n2 C 1 GLY CA 2 0.1 12\n")
    assert (result.value, result.unread[0].count) == ([("CA", 0.1)], 1)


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
