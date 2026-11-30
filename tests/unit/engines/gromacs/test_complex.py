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


@pytest.fixture
def host(tmp_path):
    """The protein's files, and the force field directory the topology includes from."""
    (tmp_path / "ff" / "amber99sb-ildn.ff").mkdir(parents=True)
    (tmp_path / "ff" / "amber99sb-ildn.ff" / "forcefield.itp").write_text(FORCEFIELD)
    (tmp_path / "protein.top").write_text(PROTEIN_TOP)
    (tmp_path / "protein.gro").write_text(PROTEIN_GRO)
    (tmp_path / "out").mkdir()
    return tmp_path


def _jz4(where: Path, names=None, restrained=range(1, 11), itp=JZ4_ITP, molecule="JZ4",
         y: float = 2.4, file: str | None = None) -> Component:
    """JZ4's coordinates (its atoms in the order ``names`` gives, the .itp's by default, at
    ``y`` nm, 0.4 nm from the protein's by default), molecule and restraints."""
    names = names or [a["name"] for a in parse_itp_atoms(JZ4_ITP.read_text()).value["JZ4"]]
    rows = "".join(f"    1  {molecule}{name:>5}{i:5d}   2.000{y:8.3f}   2.000\n"
                   for i, name in enumerate(names, start=1))
    file = file or f"{molecule}.gro"
    (where / file).write_text(f"{molecule}\n{len(names):5d}\n{rows}   3.0 3.0 3.0\n")
    (where / f"posre_{molecule}.itp").write_text("[ position_restraints ]\n" + "".join(
        f"{i} 1 1000 1000 1000\n" for i in restrained or ()))
    return Component(structure=where / file, itp=itp,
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


# (where each component's atoms lie, its .itp): copies of one molecule defined once; a
# component on atoms already placed refused; one out of contact with them said
PLACEMENTS = [
    ([(2.4, JZ4_ITP)], ["JZ4"], []),
    ([(2.4, JZ4_ITP), (2.8, JZ4_ITP)], ["JZ4", "JZ4"], []),
    ([(2.0, JZ4_ITP)], None, ["COMPLEX_COMPONENT_CLASH"]),
    ([(2.4, JZ4_ITP), (2.4, JZ4_ITP)], None, ["COMPLEX_COMPONENT_CLASH"]),
    ([(4.0, JZ4_ITP)], ["JZ4"], ["COMPLEX_COMPONENT_DETACHED"]),
    ([(2.4, JZ4_ITP), (2.8, LIGAND / "jz4_dictionary_GMX.itp")], None,
     ["COMPLEX_MOLECULE_NAME_TAKEN"]),
]


@pytest.mark.parametrize("components,rows,said", PLACEMENTS)
def test_components_are_held_to_what_is_placed_and_copies_share_a_definition(
        host, components, rows, said):
    made = _assemble(host, *(_jz4(host, y=y, itp=itp, file=f"c{i}.gro")
                             for i, (y, itp) in enumerate(components)))
    top = None if isinstance(made, Refusal) else made.top.read_text().splitlines()
    written = top and (top.count('#include "JZ4.itp"'), [ln.split()[0] for ln in top[-len(rows):]])
    assert ([f.id for f in made.findings], written) == (said, rows and (1, rows))


def _in_study(ws_ctx) -> dict[str, str]:
    """The protein and JZ4 as acpype parametrised it, in the study."""
    stage = ws_ctx.workspace.stage("input")
    (stage / "protein.top").write_text(PROTEIN_TOP)
    (stage / "protein.gro").write_text(PROTEIN_GRO)
    (stage / "lig.itp").write_text(JZ4_ITP.read_text())
    names = [a["name"] for a in parse_itp_atoms(JZ4_ITP.read_text()).value["JZ4"]]
    (stage / "lig.gro").write_text("JZ4\n   22\n" + "".join(
        f"    1  JZ4{name:>5}{i:5d}   2.000   2.400   2.000\n"
        for i, name in enumerate(names, start=1)) + "   3.0 3.0 3.0\n")
    return {k: ws_ctx.workspace.relpath(stage / k) for k in
            ("protein.top", "protein.gro", "lig.itp", "lig.gro")}


# (how the call names its one ligand): by its own fields, or as the one of the components
LIGAND_FORMS = [
    lambda f: {"ligand_structure": f["lig.gro"], "ligand_itp": f["lig.itp"]},
    lambda f: {"ligands": [{"structure": f["lig.gro"], "itp": f["lig.itp"]}]},
]


@pytest.mark.parametrize("named", LIGAND_FORMS)
def test_a_ligand_is_assembled_however_the_call_names_it(ws_ctx, named):
    from myrmidon.engines.gromacs.complex import ComplexRequest, assemble_complex

    files = _in_study(ws_ctx)
    made = assemble_complex(ws_ctx, ComplexRequest(
        structure=files["protein.gro"], topology=files["protein.top"], **named(files)))
    assert (made.ok, made.system_profile["ligand_atoms"]) == (True, 22)


def _parametrised(where: Path) -> Path:
    """JZ4 as a parametrisation leaves it in its directory: its .itp, the coordinates in the
    .itp's order, and the bonded molecule acpype was handed, each atom named."""
    import shutil

    from rdkit import Chem

    from myrmidon.engines.structure import gro

    where.mkdir()
    for suffix in (".itp", ".gro"):
        shutil.copy(LIGAND / f"jz4_dictionary_GMX{suffix}", where / f"JZ4_GMX{suffix}")
    mol = Chem.MolFromMol2File(str(LIGAND / "jz4_dictionary_obabel.mol2"), removeHs=False)
    for atom, name in zip(mol.GetAtoms(), gro.read(where / "JZ4_GMX.gro").names, strict=True):
        atom.SetProp("name", str(name))
    Chem.CreateAtomStringPropertyList(mol, "name")
    with Chem.SDWriter(str(where / "JZ4_h.sdf")) as writer:
        writer.write(mol)
    return where / "JZ4_GMX.itp"


DEPOSIT = (LIGAND / "jz4_deposit.pdb").read_text().replace("OAB", "O1 ")


def test_another_pose_of_a_parametrised_ligand_is_placed_on_its_parameters(host):
    """A deposited pose of the parametrised molecule, its oxygen under another name, is laid
    on the .itp's atoms (nm), its hydrogens placed, under the .itp's own charges."""
    from myrmidon.engines.structure import gro

    itp = _parametrised(host / "ligand")
    (host / "pose.pdb").write_text(DEPOSIT)
    made = _assemble(host, Component(structure=host / "pose.pdb", itp=itp))
    written = parse_itp_atoms((host / "out" / "JZ4.itp").read_text()).value["JZ4"]
    given = parse_itp_atoms(itp.read_text()).value["JZ4"]
    system = gro.read(host / "out" / "complex.gro")
    oxygen = system.positions_nm[list(system.names).index("OAB")]
    assert (made.placed[0].atoms, made.placed[0].hydrogens_placed,
            [round(float(x), 3) for x in oxygen], [a["charge"] for a in written]) == (
        22, 12, [2.341, -2.354, -0.434], [a["charge"] for a in given])


def test_two_poses_of_one_parametrised_ligand_are_copies_each_laid_in_its_own_file(host):
    itp = _parametrised(host / "ligand")
    (host / "pose.pdb").write_text(DEPOSIT)
    (host / "other.pdb").write_text("".join(
        ln[:30] + f"{float(ln[30:38]) + 10.0:8.3f}" + ln[38:] + "\n"
        if ln.startswith("HETATM") else ln + "\n" for ln in DEPOSIT.splitlines()))
    made = _assemble(host, Component(structure=host / "pose.pdb", itp=itp),
                     Component(structure=host / "other.pdb", itp=itp))
    assert ([p.name for p in made.posed], [c.molecule for c in made.placed]) == (
        ["JZ4_pose.gro", "JZ4_pose_2.gro"], ["JZ4", "JZ4"])


# (the pose, whether the .itp's parametrisation is beside it, why it is refused): a pose of
# other atoms, and a pose for an .itp whose parametrisation is not beside it, are
# coordinates that are not the .itp's
NOT_POSED = [
    (DEPOSIT.replace(" O  \n", " N  \n"), _parametrised, "COMPLEX_LIGAND_ATOM_ORDER"),
    (DEPOSIT, lambda where: JZ4_ITP, "READER_DATA_UNREAD"),
]


@pytest.mark.parametrize("pose,itp,refused", NOT_POSED)
def test_a_pose_that_cannot_be_laid_on_the_itp_is_refused(host, pose, itp, refused):
    (host / "pose.pdb").write_text(pose)
    made = _assemble(host, Component(structure=host / "pose.pdb", itp=itp(host / "ligand")))
    assert _refused(made) == [refused]
