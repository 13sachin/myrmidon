"""A state graph laid on a deposited ligand, its hydrogens, its pH states and the bonded file
acpype reads: the mapping, round-trip and reader contracts the harness owns."""

from pathlib import Path

import pytest
from rdkit import Chem

from myrmidon.core.tool import Refused
from myrmidon.engines.structure.protonation import (
    atom_name,
    ph_states,
    read_bonded,
    state_mol,
    with_hydrogens,
    write_bonded,
)
from myrmidon.knowledge.databases import ccd_rdkit_mol, ccd_table

FIXTURES = Path(__file__).parents[3] / "fixtures"


def _attached(mol) -> dict[str, int]:
    """Each named heavy atom's hydrogens: two graphs are one state when these agree."""
    from myrmidon.engines.structure.protonation import atom_name

    return {atom_name(a): a.GetTotalNumHs(includeNeighbors=True)
            for a in mol.GetAtoms() if a.GetAtomicNum() > 1}
JQ1 = ccd_table((FIXTURES / "ccd" / "JQ1.cif").read_text())
IMD = ccd_table((FIXTURES / "ccd" / "IMD.cif").read_text())
#: (+)-JQ1 as PubChem registers it (CID 46907787): neutral, its stereo centre S
NEUTRAL_JQ1 = "CC1=C(SC2=C1C(=N[C@H](C3=NN=C(N32)C)CC(=O)OC(C)(C)C)C4=CC=C(C=C4)Cl)C"


@pytest.fixture
def jq1_swapped(tmp_path) -> Path:
    """The 3MXF copy of JQ1 with two of its tert-butyl methyls named the other way round
    from the sense the dictionary's ideal coordinates give them."""
    text = (FIXTURES / "ccd" / "jq1_3mxf_A1.pdb").read_text()
    path = tmp_path / "JQ1_A1.pdb"
    path.write_text(text.replace(" CAE ", " TMP ").replace(" CAF ", " CAE ")
                    .replace(" TMP ", " CAF "))
    return path


def _graph(source: str):
    return ccd_rdkit_mol(JQ1).value if source == "dictionary" else Chem.MolFromSmiles(source)


@pytest.mark.parametrize("source, charge, atoms, bonds", [
    ("dictionary", 1, 57, 60),
    (NEUTRAL_JQ1, 0, 56, 59),
])
def test_state_mol_maps_dictionary_and_smiles_preserving_deposit_coords_and_symmetric_bonds(
        jq1_swapped, source, charge, atoms, bonds):
    placed = with_hydrogens(state_mol(_graph(source), jq1_swapped, JQ1))
    deposited = {ln[12:16].strip(): tuple(float(ln[i:i + 8]) for i in (30, 38, 46))
                 for ln in jq1_swapped.read_text().splitlines() if ln.startswith("HETATM")}
    at = placed.GetConformer().GetPositions()
    moved = max(abs(a - b) for atom in placed.GetAtoms() if atom.GetAtomicNum() > 1
                for a, b in zip(at[atom.GetIdx()], deposited[atom_name(atom)], strict=True))
    tert_butyl = sorted(atom_name(n) for a in placed.GetAtoms() if atom_name(a) == "CBE"
                        for n in a.GetNeighbors() if n.GetAtomicNum() == 6)
    names = [atom_name(a) for a in placed.GetAtoms()]
    assert (Chem.GetFormalCharge(placed), placed.GetNumAtoms(), placed.GetNumBonds(),
            len(Chem.GetMolFrags(placed)), round(moved, 6), tert_butyl,
            len(set(names)) == len(names)) == (
                charge, atoms, bonds, 1, 0.0, ["CAD", "CAE", "CAF"], True)


BEN = ccd_table((FIXTURES / "ccd" / "BEN.cif").read_text())


# the dictionary draws benzamidine neutral, its imine hydrogen defining the C=N stereo
@pytest.mark.parametrize("graph, charge, atoms", [
    (ccd_rdkit_mol(BEN).value, 0, 17),
    (Chem.MolFromSmiles("[NH2+]=C(N)c1ccccc1"), 1, 18),
])
def test_a_terminal_imine_state_lies_on_a_deposit_without_hydrogens(graph, charge, atoms):
    placed = with_hydrogens(state_mol(graph, FIXTURES / "ccd" / "ben_3ptb_A1.pdb", BEN))
    assert (Chem.GetFormalCharge(placed), placed.GetNumAtoms()) == (charge, atoms)


@pytest.mark.parametrize("entry, deposit, smiles, refused", [
    (JQ1, "jq1_3mxf_A1.pdb", NEUTRAL_JQ1.replace("OC(C)(C)C", "OC(C)C"),
     "LIGAND_ATOMS_NOT_THE_STATES"),
    (JQ1, "jq1_3mxf_A1.pdb", NEUTRAL_JQ1.replace("[C@H]", "[C@@H]"), "LIGAND_STEREO_DIFFERS"),
    (IMD, "imd_model.pdb", "c1c[nH]cn1", "LIGAND_MAPPING_AMBIGUOUS"),
    # the deposit holds another molecule than the dictionary's entry names
    (BEN, "imd_model.pdb", "NC(=N)c1ccccc1", "LIGAND_ATOMS_DIFFER_FROM_CCD"),
])
def test_state_mol_refuses_mismatched_ambiguous_or_inverted_graph(entry, deposit, smiles,
                                                                  refused):
    with pytest.raises(Refused) as stopped:
        state_mol(Chem.MolFromSmiles(smiles), FIXTURES / "ccd" / deposit, entry)
    assert stopped.value.findings[0].id == refused


#: 2-propylphenol's bonds as a docking program's CONECT records state them
PROPYLPHENOL_CONECT = ("CONECT 1376 1384\nCONECT 1377 1378 1381\nCONECT 1378 1379\n"
                       "CONECT 1379 1380\nCONECT 1380 1382 1385\nCONECT 1381 1382\n"
                       "CONECT 1382 1383\nCONECT 1383 1384\n")


def _laid(graph: str, deposit: Path):
    try:
        return with_hydrogens(state_mol(Chem.MolFromSmiles(graph), deposit, {})).GetNumAtoms()
    except Refused as stopped:
        return stopped.findings[0].id


# (a deposit under a residue code no dictionary draws, the CONECT records it carries, the
# state given): the atoms of the state laid on it, or the refusal
@pytest.mark.parametrize("deposit, conect, smiles, laid", [
    ("ligand/jz4_deposit.pdb", "", "CCCc1ccccc1O", 22),
    ("ligand/jz4_deposit.pdb", PROPYLPHENOL_CONECT, "CCCc1ccccc1O", 22),
    ("ccd/jq1_3mxf_A1.pdb", "", NEUTRAL_JQ1, 56),
    # bonds the records state are the molecule's, whatever the geometry would perceive
    ("ligand/jz4_deposit.pdb", "CONECT 1376 1384\n", "CCCc1ccccc1O",
     "LIGAND_ATOMS_NOT_THE_STATES"),
    ("ccd/jq1_3mxf_A1.pdb", "", NEUTRAL_JQ1.replace("[C@H]", "[C@@H]"),
     "LIGAND_STEREO_DIFFERS"),
    ("ccd/jq1_3mxf_A1.pdb", "", NEUTRAL_JQ1.replace("OC(C)(C)C", "OC(C)C"),
     "LIGAND_ATOMS_NOT_THE_STATES"),
])
def test_a_state_lies_on_a_deposit_by_its_own_bonds_without_a_dictionary(
        tmp_path, deposit, conect, smiles, laid):
    path = tmp_path / "UNL.pdb"
    path.write_text((FIXTURES / deposit).read_text().replace("END", conect + "END"))
    assert _laid(smiles, path) == laid


def test_ph_states_places_output_using_retained_atom_maps_and_graph_match():
    """Neutral imidazole laid on the deposit is ambiguous by graph alone (which nitrogen
    carries the hydrogen); from the imidazolium laid by name, the map numbers the pH model
    keeps place its neutral state once, and the placement says which atoms it fixed."""
    start = state_mol(ccd_rdkit_mol(IMD).value, FIXTURES / "ccd" / "imd_model.pdb", IMD)
    states = ph_states(start, 7.4)
    assert ([(Chem.GetFormalCharge(s), sum(_attached(s).values()),
              s.GetProp("tautomer_atoms")) for s in states.value], states.unread) == (
                [(0, 4, "N1,N3")], [])


def test_write_and_read_bonded_round_trip_elements_orders_charges_and_names(ws_ctx, engine,
                                                                              tmp_path):
    engine.answer("obabel", writes={"-O": FIXTURES / "ligand" / "jq1_cation_obabel.mol2"})
    mol = with_hydrogens(state_mol(ccd_rdkit_mol(JQ1).value,
                                   FIXTURES / "ccd" / "jq1_3mxf_A1.pdb", JQ1))
    path = tmp_path / "JQ1_h.mol2"
    why = write_bonded(ws_ctx, mol, path, {"PATH": ""}, 60)
    back = read_bonded(path.with_suffix(".sdf"))

    def described(m):
        return ([(atom_name(a), a.GetSymbol(), a.GetFormalCharge()) for a in m.GetAtoms()],
                sorted((b.GetBeginAtomIdx(), b.GetEndAtomIdx(), b.GetBondTypeAsDouble())
                       for b in m.GetBonds()))

    Chem.Kekulize(kekule := Chem.Mol(mol), clearAromaticFlags=True)
    Chem.Kekulize(kekule_back := Chem.Mol(back), clearAromaticFlags=True)
    written = [ln.split()[1] for ln in path.read_text().split("@<TRIPOS>ATOM")[1]
               .split("@<TRIPOS>")[0].splitlines() if ln.strip()]
    assert (why, described(kekule_back), written) == (
        None, described(kekule), [atom_name(a) for a in mol.GetAtoms()])


def test_a_ph_state_given_back_by_its_mapped_smiles_lies_on_the_same_atoms():
    """Phosphoenolpyruvate at pH 7.4: Dimorphite-DL gives two states, and which phosphate
    oxygen carries the hydrogen is fixed by its atom maps alone; the SMILES a candidate
    holds lays the state on the same atoms again."""
    from myrmidon.engines.structure.protonation import mapped_smiles

    pep = ccd_table((FIXTURES / "ccd" / "PEP.cif").read_text())
    deposit = FIXTURES / "ccd" / "pep_model.pdb"
    start = state_mol(Chem.MolFromSmiles("C=C(C(=O)O)OP(=O)(O)O"), deposit, pep)
    states = ph_states(start, 7.4).value
    again = [_attached(state_mol(Chem.MolFromSmiles(mapped_smiles(s)), deposit, pep))
             for s in states]
    assert (len(states), again) == (2, [_attached(s) for s in states])


def _rows(deposit: str) -> list:
    """A deposit's heavy atoms as (name, atomic number, Å), in reverse file order."""
    from myrmidon.knowledge.chemistry import ATOMIC_NUMBERS

    atoms = [ln for ln in (FIXTURES / deposit).read_text().splitlines()
             if ln.startswith(("ATOM", "HETATM")) and ln[76:78].strip() not in ("H", "D")]
    return [(ln[12:16].strip(), ATOMIC_NUMBERS[ln[76:78].strip().capitalize()],
             tuple(float(ln[i:i + 8]) for i in (30, 38, 46))) for ln in atoms][::-1]


def _named(smiles: str, names: list[str]):
    """``smiles``'s heavy atoms, each under one of ``names`` in turn."""
    graph = Chem.MolFromSmiles(smiles)
    for atom, name in zip(graph.GetAtoms(), names, strict=True):
        info = Chem.AtomPDBResidueInfo()
        info.SetName(name)
        atom.SetMonomerInfo(info)
    return graph


#: bromochloromethane's heavy atoms
HALIDE = [("BR1", 35, (-1.9, 0.0, 0.0)), ("C1", 6, (0.0, 0.0, 0.0)), ("CL1", 17, (1.8, 0.0, 0.0))]
#: formic acid's heavy atoms, its two oxygens interchangeable on its carbon
FORMIC = [("C1", 6, (0.0, 0.0, 0.0)), ("O1", 8, (1.2, 0.0, 0.0)), ("O2", 8, (-0.6, 1.1, 0.0))]


# (the molecule, a pose's heavy atoms in any order): the pose atom of each of the
# molecule's heavy atoms laid on elements and bonds, or by the names a named molecule
# carries; else the refusal
@pytest.mark.parametrize("graph, rows, laid", [
    (Chem.MolFromSmiles(NEUTRAL_JQ1), _rows("ccd/jq1_3mxf_A1.pdb"), "elements"),
    (Chem.MolFromSmiles("OC=O"), FORMIC, "elements"),
    (_named("C(O)O", ["O2", "C1", "O1"]), FORMIC, "LIGAND_ATOMS_NOT_THE_STATES"),
    (_named("C(O)O", ["C1", "O2", "O1"]), FORMIC, [0, 2, 1]),
    (Chem.MolFromSmiles(NEUTRAL_JQ1.replace("[C@H]", "[C@@H]")), _rows("ccd/jq1_3mxf_A1.pdb"),
     "LIGAND_STEREO_DIFFERS"),
    (Chem.MolFromSmiles("CC=O"), FORMIC, "LIGAND_ATOMS_NOT_THE_STATES"),
    # a chlorine and a bromine on one carbon, and the chlorine stated as a carbon
    (Chem.MolFromSmiles("ClCBr"), HALIDE, "elements"),
    (Chem.MolFromSmiles("ClCBr"), [(n, 6 if n == "CL1" else z, xyz) for n, z, xyz in HALIDE],
     "LIGAND_ATOMS_NOT_THE_STATES"),
])
def test_a_poses_heavy_atoms_are_ordered_as_the_molecules(graph, rows, laid):
    from myrmidon.engines.structure.protonation import heavy_atom_order

    try:
        order = heavy_atom_order(graph, rows, "pose")
    except Refused as stopped:
        order = stopped.findings[0].id
    if laid == "elements":  # one to one, each atom on one of its own element
        laid = order if sorted(order) == list(range(len(rows))) and all(
            rows[j][1] == a.GetAtomicNum() for a, j in zip(graph.GetAtoms(), order,
                                                           strict=True)) else "mislaid"
    assert order == laid
