from pathlib import Path

import pytest

from myrmidon.engines.gromacs.complex import Assembly, Component, Refusal, assemble
from myrmidon.engines.gromacs.itp import parse_itp_atoms

LIGAND = Path(__file__).parents[3] / "fixtures" / "ligand"
#: JZ4 as acpype parametrised it: its molecule (with its atom types) and its whole topology
JZ4_ITP = LIGAND / "jz4_gaff2_bcc.itp"
JZ4_TOP = LIGAND / "jz4_GMX.top"

#: a protein topology laid out as pdb2gmx writes one: force field, molecule, water, ions
PROTEIN_TOP = """\
#include "amber99sb-ildn.ff/forcefield.itp"

[ moleculetype ]
Protein_chain_A     3

[ atoms ]
     1         N3      1    MET      N      1     0.1592      14.01
     2         CT      1    MET     CA      2     0.0221      12.01
     3          C      1    MET      C      3     0.8187      12.01

#ifdef POSRES
#include "posre.itp"
#endif

; Include water topology
#include "amber99sb-ildn.ff/tip3p.itp"

; Include topology for ions
#include "amber99sb-ildn.ff/ions.itp"

[ system ]
Protein

[ molecules ]
; Compound        #mols
Protein_chain_A     1
"""
PROTEIN_GRO = ("protein\n    3\n    1MET      N    1   2.000   2.000   2.000\n"
               "    1MET     CA    2   2.100   2.000   2.000\n"
               "    1MET      C    3   2.200   2.000   2.000\n   4.00000   4.00000   4.00000\n")
#: the force field's own convention, as amber99sb-ildn.ff/forcefield.itp states it
FORCEFIELD = "[ defaults ]\n1 2 yes 0.5 0.8333\n"


@pytest.mark.parametrize('code', [
    'COMPLEX_LIGAND_DEFAULTS', 'COMPLEX_LIGAND_NOT_ONE_MOLECULE',
    'COMPLEX_MOLECULE_NAME_TAKEN', 'COMPLEX_ATOMTYPE_CONFLICT',
    'COMPLEX_DEFAULTS_MISMATCH', 'COMPLEX_LIGAND_ATOM_ORDER',
    'COMPLEX_RESTRAINTS_OUT_OF_RANGE', 'COMPLEX_NO_FORCEFIELD_INCLUDE',
    'READER_DATA_UNREAD',
])
def test_every_component_refusal_carries_a_suggestion(code):
    from myrmidon.core.validation import Finding

    original = Finding(id=code, message='input cannot be assembled', sources=['component.itp'])
    refused = Refusal('assembly stopped', [original])
    assert refused.findings[0].suggestion
    assert (refused.findings[0].id, refused.findings[0].sources) == (code, ['component.itp'])


@pytest.fixture
def host(tmp_path):
    """The protein's files, and the force field directory the topology includes from."""
    (tmp_path / "ff" / "amber99sb-ildn.ff").mkdir(parents=True)
    (tmp_path / "ff" / "amber99sb-ildn.ff" / "forcefield.itp").write_text(FORCEFIELD)
    (tmp_path / "protein.top").write_text(PROTEIN_TOP)
    (tmp_path / "protein.gro").write_text(PROTEIN_GRO)
    (tmp_path / "out").mkdir()
    return tmp_path


def _jz4(where: Path, names=None, restrained=range(1, 11), itp=JZ4_ITP, molecule="JZ4"
         ) -> Component:
    """JZ4's coordinates (its atoms in the order ``names`` gives, the .itp's by default),
    molecule and restraints."""
    names = names or [a["name"] for a in parse_itp_atoms(JZ4_ITP.read_text()).value["JZ4"]]
    rows = "".join(f"    1  {molecule}{name:>5}{i:5d}   2.000   2.000   2.000\n"
                   for i, name in enumerate(names, start=1))
    (where / f"{molecule}.gro").write_text(f"{molecule}\n{len(names):5d}\n{rows}   3.0 3.0 3.0\n")
    (where / f"posre_{molecule}.itp").write_text("[ position_restraints ]\n" + "".join(
        f"{i} 1 1000 1000 1000\n" for i in restrained or ()))
    return Component(structure=where / f"{molecule}.gro", itp=itp,
                     restraints=where / f"posre_{molecule}.itp" if restrained else None,
                     label=molecule)


def _assemble(host: Path, *components: Component) -> Assembly | Refusal:
    return assemble(host / "protein.gro", host / "protein.top", list(components),
                    host / "out", "complex", (host / "ff",))


def _refused(made) -> list[str]:
    assert isinstance(made, Refusal)
    return [f.id for f in made.findings]


def test_a_component_is_placed_after_the_hosts_molecule_with_its_atom_types_before_it(host):
    made = _assemble(host, _jz4(host))
    lines = [ln.strip() for ln in made.top.read_text().splitlines()]
    assert (lines.index('#include "complex_atomtypes.itp"') < lines.index("[ moleculetype ]")
            < lines.index('#include "JZ4.itp"')
            < lines.index('#include "amber99sb-ildn.ff/tip3p.itp"'))


def test_the_molecules_are_listed_in_the_order_the_coordinates_lay_them_out(host):
    made = _assemble(host, _jz4(host))
    top = made.top.read_text().splitlines()
    assert ([ln.split() for ln in top[-2:]],
            made.gro.read_text().splitlines()[-2][5:15].split()) == (
        [["Protein_chain_A", "1"], ["JZ4", "1"]], ["JZ4", "H11"])


def test_an_assembly_counts_its_atoms_and_their_charge(host):
    made = _assemble(host, _jz4(host))
    assert (made.n_atoms, made.host_atoms, made.net_charge) == (25, 3, 1.0)


def test_a_components_restraints_are_switched_by_its_own_define(host):
    made = _assemble(host, _jz4(host))
    assert ("#ifdef POSRES_JZ4" in made.top.read_text(), made.placed[0].restrained) == (True, 10)


def test_a_component_without_restraints_is_placed_unrestrained(host):
    made = _assemble(host, _jz4(host, restrained=None))
    assert ("#ifdef POSRES_JZ4" in made.top.read_text(), made.placed[0].restrained) == (
        False, 0)


def test_a_components_whole_topology_given_as_its_molecule_is_refused(host):
    """Only the force field states [ defaults ]."""
    assert _refused(_assemble(host, _jz4(host, itp=JZ4_TOP))) == ["COMPLEX_LIGAND_DEFAULTS"]


def test_restraints_not_numbered_within_the_component_are_refused(host):
    assert _refused(_assemble(host, _jz4(host, restrained=range(1, 31)))) == [
        "COMPLEX_RESTRAINTS_OUT_OF_RANGE"]


def test_coordinates_that_cannot_be_read_are_refused(host):
    component = _jz4(host)
    component.structure.write_text("JZ4\n   22\n")
    assert _refused(_assemble(host, component)) == ["READER_DATA_UNREAD"]


def test_coordinates_whose_atoms_are_not_the_molecules_in_its_order_are_refused(host):
    names = [a["name"] for a in parse_itp_atoms(JZ4_ITP.read_text()).value["JZ4"]]
    assert _refused(_assemble(host, _jz4(host, names=names[1:] + names[:1]))) == [
        "COMPLEX_LIGAND_ATOM_ORDER"]


def test_an_atom_type_two_components_define_with_other_numbers_is_refused(host):
    """grompp keeps one definition of a type for every molecule."""
    other = host / "JZ5.itp"
    other.write_text(JZ4_ITP.read_text().replace("JZ4", "JZ5").replace("3.39771e-01",
                                                                       "3.50000e-01"))
    assert _refused(_assemble(host, _jz4(host), _jz4(host, itp=other, molecule="JZ5"))) == [
        "COMPLEX_ATOMTYPE_CONFLICT"]


def test_a_component_built_for_another_convention_is_refused(host):
    """Its topology beside its .itp states another 1-4 scaling than the force field's."""
    (host / "lig").mkdir()
    (host / "lig" / "JZ4.itp").write_text(JZ4_ITP.read_text())
    (host / "lig" / "JZ4.top").write_text(JZ4_TOP.read_text().replace(
        "0.5     0.8333333333", "1.0     1.0"))
    assert _refused(_assemble(host, _jz4(host, itp=host / "lig" / "JZ4.itp"))) == [
        "COMPLEX_DEFAULTS_MISMATCH"]


def test_a_component_brought_without_its_topology_is_placed_with_its_convention_unchecked(host):
    """A centre built outside: only a .itp, no topology stating its [ defaults ]."""
    (host / "lig").mkdir()
    (host / "lig" / "JZ4.itp").write_text(JZ4_ITP.read_text())
    made = _assemble(host, _jz4(host, itp=host / "lig" / "JZ4.itp"))
    assert made.placed[0].convention_checked is False


def test_a_component_whose_topology_states_the_force_fields_convention_is_checked(host):
    (host / "lig").mkdir()
    (host / "lig" / "JZ4.itp").write_text(JZ4_ITP.read_text())
    (host / "lig" / "JZ4.top").write_text(JZ4_TOP.read_text())
    made = _assemble(host, _jz4(host, itp=host / "lig" / "JZ4.itp"))
    assert made.placed[0].convention_checked is True


def test_assembly_names_every_generated_include(host):
    made = _assemble(host, _jz4(host))
    assert {p.name for p in made.includes} == {
        "complex_atomtypes.itp", "JZ4.itp", "posre_JZ4.itp"}
