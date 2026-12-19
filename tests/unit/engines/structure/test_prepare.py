from pathlib import Path

import pytest

from myrmidon.engines.structure.prepare import PdbAtom


class _TopologyRead(Exception):
    pass


@pytest.fixture
def modelling_input(monkeypatch):
    import pdbfixer

    from myrmidon.engines.structure.prepare import parse_pdb_atoms

    path = Path(__file__).parents[3] / 'fixtures' / 'ligand' / '3htb_excerpt.pdb'
    atoms, _, _ = parse_pdb_atoms(path.read_text()).value
    polymer = [a for a in atoms if a.record == 'ATOM' and not a.altloc]
    real = pdbfixer.PDBFixer
    observed = []

    def inspect(**kwargs):
        fixer = real(**kwargs)
        observed.extend((a.residue.id, b.residue.id) for a, b in fixer.topology.bonds()
                        if a.residue != b.residue)
        raise _TopologyRead

    monkeypatch.setattr(pdbfixer, 'PDBFixer', inspect)
    return polymer, observed


def test_missing_atom_modelling_has_no_bond_across_a_requested_chain_end(modelling_input):
    from myrmidon.engines.structure.prepare import build_missing_atoms

    polymer, observed = modelling_input
    with pytest.raises(_TopologyRead):
        build_missing_atoms(polymer, end_after={('A', 2, '')})
    assert observed == [('1', '2')]


def test_mutation_modelling_has_no_bond_across_a_requested_chain_end(modelling_input):
    from myrmidon.engines.structure.prepare import apply_mutations

    polymer, observed = modelling_input
    with pytest.raises(_TopologyRead):
        apply_mutations(polymer, ['A:THR21->ALA'], end_after={('A', 2, '')})
    assert observed == [('1', '2')]


@pytest.mark.parametrize('resname,oxygens,spec,placed', [
    ('ASH', ('OD1', 'OD2'), 'A:ASP25:OD1', ['OD2', 'OD1']),
    ('ASH', ('OD1', 'OD2'), 'A:ASP25:OD2', ['OD1', 'OD2']),
    ('GLH', ('OE1', 'OE2'), 'A:GLU25:OE1', ['OE2', 'OE1']),
    ('ASH', ('OD1', 'OD2'), 'A:ASP25:CG', None),
    ('ASP', ('OD1', 'OD2'), 'A:ASP25:OD1', None),
])
def test_a_proton_is_placed_by_exchanging_the_names_of_the_acids_oxygens(
        resname, oxygens, spec, placed):
    from myrmidon.engines.structure.prepare import place_protons

    atoms = [PdbAtom(record='ATOM', serial=n, name=name, altloc='', resname=resname,
                     chain='A', resseq=25, icode='', element=name[0], x=float(n))
             for n, name in enumerate(['CG', *oxygens], 1)]
    out, _, refusal = place_protons(atoms, [spec])
    assert (refusal is None) == (placed is not None)
    if placed:
        assert [a.name for a in out if a.x > 1] == placed
        assert [a.x for a in out] == [1.0, 2.0, 3.0]


def _chain_atom(number, residue, record='ATOM', chain='A', icode='', serial=None):
    return PdbAtom(record=record, serial=serial or number, name='CA', altloc='',
                   resname=residue, chain=chain, resseq=number, icode=icode, element='C')


@pytest.mark.parametrize('chain', ['A', ''])
def test_ter_separates_chemical_segments_without_changing_author_chain_ids(chain):
    from myrmidon.engines.structure.prepare import parse_pdb_atoms, pdb_records

    first = _chain_atom(1, 'ALA', chain=chain)
    second = _chain_atom(5, 'GLY', chain=chain)
    text = first.line + '\nTER\n' + second.line + '\nTER\nEND\n'
    atoms, _, _ = parse_pdb_atoms(text).value
    assert [a.chain for a in atoms] == [chain, chain]
    assert atoms[0].segment != atoms[1].segment
    assert pdb_records(atoms, [], {}, 'REMARK').splitlines().count('TER') == 2


def test_a_hetero_residue_discarded_inside_a_chain_is_named_with_its_neighbours():
    from myrmidon.engines.structure.prepare import discarded_chain_findings

    left = _chain_atom(10, 'ALA')
    discarded = _chain_atom(10, 'MSE', 'HETATM', icode='A')
    right = _chain_atom(11, 'GLY')
    atoms = [left, discarded, discarded.model_copy(update={'name': 'CB', 'serial': 20}), right]
    findings = discarded_chain_findings(atoms, [left, right])
    assert len(findings) == 1
    assert findings[0].id == 'STRUCTURE_CHAIN_RESIDUE_DISCARDED'
    assert findings[0].details == {'residue': 'A:MSE10A', 'before': 'A:ALA10',
                                   'after': 'A:GLY11', 'atoms': 2}


@pytest.mark.parametrize('middle', [
    _chain_atom(10, 'MSE', 'HETATM', chain='B'),
    _chain_atom(9, 'MSE', 'HETATM'),
    _chain_atom(13, 'MSE', 'HETATM'),
    _chain_atom(11, 'HOH', 'HETATM'),
    _chain_atom(11, 'ZN', 'HETATM'),
])
def test_discarded_residues_outside_the_polymer_interval_are_not_chain_breaks(middle):
    from myrmidon.engines.structure.prepare import discarded_chain_findings

    polymer = [_chain_atom(10, 'ALA'), _chain_atom(12, 'GLY')]
    assert discarded_chain_findings([*polymer, middle], polymer) == []


def test_a_kept_hetero_residue_is_not_reported_as_discarded():
    from myrmidon.engines.structure.prepare import discarded_chain_findings

    atoms = [_chain_atom(10, 'ALA'), _chain_atom(11, 'MSE', 'HETATM'),
             _chain_atom(12, 'GLY')]
    assert discarded_chain_findings(atoms, atoms) == []


def test_a_chain_gap_is_a_finding():
    from myrmidon.engines.structure.prepare import Deposit, chain_gap_findings

    polymer = [_chain_atom(10, 'ALA'), _chain_atom(13, 'GLY')]
    deposit = Deposit(missing_residues=[('A', 11, '', 'SER'), ('A', 12, '', 'THR')])
    findings = chain_gap_findings(polymer, deposit)
    assert len(findings) == 1
    assert findings[0].id == 'STRUCTURE_CHAIN_GAP'
    assert findings[0].details == {'before': 'A:ALA10', 'after': 'A:GLY13',
                                   'missing': ['A:SER11', 'A:THR12']}
    assert chain_gap_findings(polymer, Deposit()) == []
    assert chain_gap_findings(polymer, Deposit(missing_residues=[('B', 11, '', 'SER')])) == []


def test_a_chain_is_ended_at_each_gap_on_request():
    from myrmidon.engines.structure.prepare import pdb_records

    polymer = [_chain_atom(10, 'ALA'), _chain_atom(13, 'GLY'), _chain_atom(17, 'SER')]
    text = pdb_records(polymer, [], {}, 'REMARK', end_after={('A', 10, ''), ('A', 13, '')})
    lines = text.splitlines()
    assert [line[:6].strip() for line in lines] == [
        'REMARK', 'ATOM', 'TER', 'ATOM', 'TER', 'ATOM', 'TER', 'END']
    assert pdb_records(polymer, [], {}, 'REMARK').splitlines().count('TER') == 1


@pytest.mark.parametrize('suffix', ['.pdb', '.cif'])
def test_recorded_missing_residues_are_read(tmp_path, suffix):
    import gemmi

    from myrmidon.engines.structure.prepare import read_structure_atoms

    pdb = 'REMARK 465     SER A  11\n' + _chain_atom(10, 'ALA').line + '\nEND\n'
    path = tmp_path / ('deposit' + suffix)
    if suffix == '.pdb':
        path.write_text(pdb)
    else:
        block = gemmi.read_pdb_string(pdb).make_mmcif_document().sole_block()
        loop = block.init_loop('_pdbx_unobs_or_zero_occ_residues.', [
            'PDB_model_num', 'polymer_flag', 'occupancy_flag', 'auth_asym_id',
            'auth_comp_id', 'auth_seq_id', 'PDB_ins_code'])
        loop.add_row(['1', 'Y', '1', 'A', 'SER', '11', '?'])
        path.write_text(block.as_string())
    atoms, deposit = read_structure_atoms(path).value
    assert atoms
    assert deposit.missing_residues == [('A', 11, '', 'SER')]


@pytest.mark.parametrize('suffix', ['.pdb', '.cif'])
def test_a_ligand_bonded_to_the_polymer_is_stated_with_both_atoms(tmp_path, suffix):
    import gemmi

    from myrmidon.engines.structure.prepare import ligand_bond_findings, read_structure_atoms

    polymer = _chain_atom(10, 'CYS', icode='A')
    ligand = _chain_atom(20, 'LIG', 'HETATM', serial=20)
    st = gemmi.read_pdb_string(polymer.line + '\n' + ligand.line + '\nEND\n')
    connection = gemmi.Connection()
    connection.name = 'bond1'
    connection.type = gemmi.ConnectionType.Covale
    connection.partner1 = gemmi.AtomAddress('A', gemmi.SeqId(10, 'A'), 'CYS', 'CA')
    connection.partner2 = gemmi.AtomAddress('A', gemmi.SeqId(20, ' '), 'LIG', 'CA')
    st.connections.append(connection)
    path = tmp_path / ('linked' + suffix)
    if suffix == '.pdb':
        st.write_pdb(str(path))
    else:
        st.make_mmcif_document().write_file(str(path))
    atoms, deposit = read_structure_atoms(path).value
    assert len(deposit.links) == 1
    findings = ligand_bond_findings([a for a in atoms if a.record == 'ATOM'],
                                    [a for a in atoms if a.record == 'HETATM'], deposit)
    assert len(findings) == 1
    assert findings[0].id == 'STRUCTURE_LIGAND_BONDED'
    assert findings[0].details['polymer_atom'] == 'A:CYS10A:CA'
    assert findings[0].details['ligand_atom'] == 'A:LIG20:CA'
    assert ligand_bond_findings(atoms, [], deposit) == []


def test_a_conect_only_polymer_ligand_bond_is_reported_once(tmp_path):
    from myrmidon.engines.structure.prepare import ligand_bond_findings, read_structure_atoms

    polymer = _chain_atom(10, 'CYS')
    ligand = _chain_atom(20, 'LIG', 'HETATM')
    path = tmp_path / 'bond.pdb'
    path.write_text(polymer.line + '\n' + ligand.line +
                    '\nCONECT   10   20\nCONECT   20   10\nEND\n')
    atoms, deposit = read_structure_atoms(path).value
    findings = ligand_bond_findings(atoms[:1], atoms[1:], deposit)
    assert len(findings) == 1
    assert findings[0].details['polymer_atom'] == 'A:CYS10:CA'


def test_a_link_to_an_unselected_alternate_is_not_reported():
    from myrmidon.engines.structure.prepare import (
        Deposit,
        DepositLink,
        LinkedAtom,
        ligand_bond_findings,
    )

    polymer = _chain_atom(10, 'CYS')
    ligand = _chain_atom(20, 'LIG', 'HETATM').model_copy(update={'altloc': 'A'})
    first = LinkedAtom.model_validate(polymer.model_dump())
    second = LinkedAtom.model_validate(ligand.model_dump()).model_copy(update={'altloc': 'B'})
    deposit = Deposit(links=[DepositLink(first=first, second=second, kind='Covale')])
    assert ligand_bond_findings([polymer], [ligand], deposit) == []


def test_residue_map_keeps_valid_labels_and_unread_entries(tmp_path):
    from myrmidon.engines.structure.prepare import RESIDUE_MAP_FILE, load_residue_map

    path = tmp_path / RESIDUE_MAP_FILE
    path.parent.mkdir()
    path.write_text('{"1": "A:ALA184A", "bad": "A:GLY188A", "2": null}')
    read = load_residue_map(tmp_path)
    assert read.value == {1: "A:ALA184A"}
    assert len(read.unread) == 2
    assert all(f.details["file"] == str(path) for f in read.findings("map"))


def test_malformed_residue_map_is_distinct_from_absent_map(tmp_path):
    from myrmidon.engines.structure.prepare import RESIDUE_MAP_FILE, load_residue_map

    assert not load_residue_map(tmp_path).unread
    path = tmp_path / RESIDUE_MAP_FILE
    path.parent.mkdir()
    for text in ["{", "[]"]:
        path.write_text(text)
        read = load_residue_map(tmp_path)
        assert read.value == {}
        assert read.unread


def test_structure_metadata_failure_preserves_read_evidence(tmp_path, monkeypatch):
    import gemmi

    from myrmidon.engines.structure.prepare import read_structure_atoms

    path = tmp_path / "structure.pdb"
    path.write_text("END\n")

    def unread(*args):
        raise ValueError("invalid header")

    monkeypatch.setattr(gemmi, "read_structure", unread)
    read = read_structure_atoms(path)
    atoms, deposit = read.value
    assert atoms == []
    assert deposit.resolution_a is None
    assert read.unread[0].reason == "invalid header"
    assert read.findings(str(path))[0].details["file"] == str(path)


def test_pdb_reader_keeps_valid_atoms_and_reports_invalid_coordinates():
    from myrmidon.engines.structure.prepare import parse_pdb_atoms

    atom = PdbAtom(record="ATOM", serial=1, name="CA", altloc="", resname="ALA",
                   chain="A", resseq=184, icode="A", element="C", x=1, y=2, z=3)
    bad = atom.line[:30] + "     bad" + atom.line[38:]
    read = parse_pdb_atoms(atom.line + "\n" + bad)
    assert len(read.value[0]) == 1
    assert read.unread[0].first_row == bad


def test_pdb_reader_does_not_silently_drop_invalid_identifiers():
    from myrmidon.engines.structure.prepare import parse_pdb_atoms

    read = parse_pdb_atoms("ATOM    bad  CA  ALA A 184A      1.000   2.000   3.000")
    assert read.value[0] == []
    assert read.unread[0].section == "ATOM"


def test_numeric_fields_distinguish_absence_from_invalid_values():
    from myrmidon.engines.structure.prepare import _number

    assert _number("", None).value is None
    assert not _number("", None).unread
    for value in ["bad", "nan", "inf"]:
        read = _number(value, None)
        assert read.value is None
        assert read.unread[0].first_row == value
    assert _number("", 0, required=True).unread


def test_atom_count_distinguishes_empty_unread_and_unsupported(tmp_path):
    from myrmidon.engines.structure.prepare import atom_count

    source = tmp_path / "system.gro"
    source.write_text("empty\n0\n1 1 1\n")
    assert atom_count(source).value == 0
    assert not atom_count(source).unread
    source.write_text("bad\nnot a count\n")
    assert atom_count(source).value is None
    assert atom_count(source).unread[0].first_row == "not a count"
    unknown = tmp_path / "system.xyz"
    unknown.write_text("unsupported")
    assert atom_count(unknown).value is None and atom_count(unknown).unread
    assert atom_count(tmp_path / "missing.pdb").unread


def test_partial_pdb_has_no_asserted_atom_count(tmp_path):
    from myrmidon.engines.structure.prepare import atom_count

    source = tmp_path / "system.pdb"
    source.write_text("ATOM    bad  CA  ALA A 184A      1.000   2.000   3.000")
    read = atom_count(source)
    assert read.value is None
    assert read.unread


def test_a_components_ideal_coordinates_are_written_with_its_bonds(tmp_path):
    from myrmidon.engines.structure.prepare import parse_pdb_atoms, write_component
    from myrmidon.knowledge.databases import ccd_table

    entry = (Path(__file__).parents[3] / "fixtures" / "ccd" / "IBP.cif").read_text()
    table = ccd_table(entry)
    record = write_component(tmp_path, 'IBP', table)
    atoms, _, bonds = parse_pdb_atoms((tmp_path / record['file']).read_text()).value
    assert len(atoms) == 33
    assert [(a.name, a.element, *a.xyz) for a in atoms] == [
        (a[0], a[1], *a[3:]) for a in table['atoms']]
    ids = {a.name: a.serial for a in atoms}
    for first, second, order in table['bonds']:
        row = next(line for line in bonds if int(line[6:11]) == ids[first])
        assert [int(row[i:i + 5]) for i in range(11, len(row), 5)].count(ids[second]) == order


@pytest.mark.parametrize('missing', ['?', '.', 'nan'])
def test_a_partly_missing_ideal_coordinate_table_cannot_write_a_component(tmp_path, missing):
    import gemmi

    from myrmidon.engines.structure.prepare import write_component
    from myrmidon.knowledge.databases import ccd_table

    entry = (Path(__file__).parents[3] / "fixtures" / "ccd" / "IBP.cif").read_text()
    block = gemmi.cif.read_string(entry).sole_block()
    block.find_values('_chem_comp_atom.pdbx_model_Cartn_x_ideal')[0] = missing
    table = ccd_table(block.as_string())
    assert write_component(tmp_path, 'IBP', table) is None
    assert list(tmp_path.iterdir()) == []


def _placed(name, element, resname, resseq, xyz, record="ATOM"):
    return PdbAtom(record=record, serial=resseq, name=name, altloc="", resname=resname,
                   chain="A", resseq=resseq, icode="", element=element,
                   x=xyz[0], y=xyz[1], z=xyz[2])


#: a ligand's nitrogen at the origin and its carbon; around it two carboxylate oxygens, a
#: hydroxyl, a carbon (not a heteroatom), a crystal water and an oxygen beyond the cutoff
POCKET_LIGAND = [_placed("N1", "N", "LIG", 1, (0, 0, 0), "HETATM"),
                 _placed("C1", "C", "LIG", 1, (1.4, 0, 0), "HETATM")]
POCKET = [*POCKET_LIGAND,
          _placed("OD1", "O", "ASP", 10, (2.8, 0, 0)), _placed("OD2", "O", "ASP", 10, (0, 2.9, 0)),
          _placed("OG", "O", "SER", 11, (0, 0, 3.0)), _placed("CB", "C", "SER", 11, (0, 0, 1.5)),
          _placed("O", "O", "HOH", 50, (1, 1, 1), "HETATM"),
          _placed("O", "O", "GLY", 12, (10, 0, 0))]


def test_pocket_contacts_lists_closest_polymer_heteroatoms_to_a_ligand():
    from myrmidon.engines.structure.prepare import pocket_contacts

    found = pocket_contacts(POCKET_LIGAND, POCKET)
    assert [(c["ligand_atom"], c["partner"], c["distance_a"]) for c in found] == [
        ("N1", "A:ASP10:OD1", 2.8), ("N1", "A:ASP10:OD2", 2.9), ("N1", "A:SER11:OG", 3.0)]


def test_pocket_contacts_mark_partners_left_out_of_the_selection():
    from myrmidon.engines.structure.prepare import pocket_contacts

    found = pocket_contacts(POCKET_LIGAND, POCKET, kept={("A", 10, "")})
    assert [c["kept"] for c in found] == [True, True, False]


def test_an_atom_at_exactly_the_cutoff_is_a_neighbour_and_an_atom_is_not_its_own():
    from myrmidon.engines.structure.prepare import metal_shells

    # a zinc named by its element only, so it is among the candidate partners itself
    atoms = [_placed("ZN", "ZN", "ZNX", 1, (0, 0, 0), "HETATM"),
             _placed("O", "O", "HOH", 2, (3.0, 0, 0), "HETATM"),
             _placed("NE2", "N", "HIS", 3, (0, 3.01, 0))]
    assert metal_shells(atoms) == ["A:ZNX1: A:HOH2 O 3.00"]


#: His57's ring nitrogens with an aspartate oxygen, a water and a third oxygen farther off
#: around ND1 and a serine oxygen at NE2, beside its own backbone nitrogen and a carbon; His40
#: with a zinc nearer than any of them; His80 with nothing near; and Glu35 beside Asp52, two
#: of their oxygen pairs within the cutoff
ACTIVE_SITE = [
    _placed("N", "N", "HIS", 57, (0, 2.0, 0)), _placed("ND1", "N", "HIS", 57, (0, 0, 0)),
    _placed("NE2", "N", "HIS", 57, (2.2, 0, 0)),
    _placed("OD2", "O", "ASP", 102, (-2.71, 0, 0)), _placed("CB", "C", "ASP", 102, (0, 0, 2.0)),
    _placed("OG", "O", "SER", 195, (5.23, 0, 0)), _placed("O", "O", "GLY", 193, (0, 0, -3.4)),
    _placed("O", "O", "HOH", 300, (0, -3.2, 0), "HETATM"),
    _placed("ND1", "N", "HIS", 40, (0, 50, 0)),
    _placed("ZN", "ZN", "ZN", 201, (0, 52.05, 0), "HETATM"),
    _placed("NE2", "N", "HIS", 80, (50, 0, 0)),
    _placed("OE1", "O", "GLU", 35, (100, 2.2, 0)), _placed("OE2", "O", "GLU", 35, (100, 0, 0)),
    _placed("OD1", "O", "ASP", 52, (102.88, 0, 0)), _placed("OD2", "O", "ASP", 52, (100, -3.3, 0)),
]


def test_histidine_nd1_ne2_and_carboxylate_pair_facts():
    from myrmidon.engines.structure.prepare import CONTACTS_ARE_NOT_STATES, inspect_pdb_atoms

    profile, _ = inspect_pdb_atoms(ACTIVE_SITE)
    assert (profile.histidines, profile.histidine_contacts, profile.carboxylate_pairs,
            profile.contacts_note) == (
        ["A:HIS57", "A:HIS40", "A:HIS80"],
        ["A:HIS40: ND1 -> A:ZN201 ZN 2.05",
         "A:HIS57: ND1 -> A:ASP102 OD2 2.71, A:HOH300 O 3.20; NE2 -> A:SER195 OG 3.03"],
        ["A:GLU35 OE2 - A:ASP52 OD1 (2.88 A)"], CONTACTS_ARE_NOT_STATES)


FIXTURES = Path(__file__).parents[3] / "fixtures"
#: a deposited excerpt of 3HTB: three residues of chain A, nine atoms with a B location, the
#: ligand JZ4, two phosphates, a buffer molecule, three crystal waters
EXCERPT = (FIXTURES / "ligand" / "3htb_excerpt.pdb").read_text()
#: 1HEL's first twenty residues
LYSOZYME = (FIXTURES / "structure" / "1hel_excerpt.pdb").read_text()
#: the excerpt with THR A 21's OG1 and CG2 gone, as its REMARK 470 says
INCOMPLETE = "\n".join(["REMARK 470     THR A  21    OG1  CG2", *(
    ln for ln in EXCERPT.splitlines()
    if not (ln[17:26] == "THR A  21" and ln[12:16].strip() in ("OG1", "CG2")))]) + "\n"
#: the excerpt with the residue between ASN 2 and THR 21 recorded as unobserved
GAPPED = "REMARK 465     SER A   3\n" + EXCERPT
_LYSOZYME_ATOMS = "".join(ln + "\n" for ln in LYSOZYME.splitlines() if ln.startswith("ATOM"))
#: the lysozyme excerpt with a zinc two angstroms off His15's NE2, as a deposit would hold a
#: coordinated metal
_ZINC = "HETATM 1002 ZN    ZN A 201    {:8.3f}{:8.3f}{:8.3f}  1.00 20.00          ZN"
_NE2 = next(ln for ln in LYSOZYME.splitlines() if ln[17:26] == "HIS A  15" and " NE2" in ln)
LYSOZYME_ZINC = LYSOZYME.replace("END", _ZINC.format(
    float(_NE2[30:38]) + 2.1, float(_NE2[38:46]), float(_NE2[46:54])) + "\nEND")
#: the lysozyme excerpt as an ensemble of two models
TWO_MODELS = (f"MODEL        1\n{_LYSOZYME_ATOMS}ENDMDL\n"
              f"MODEL        2\n{_LYSOZYME_ATOMS}ENDMDL\nEND\n")


def _select(ctx, monkeypatch, deposit, jz4_formula="C9 H12 O", **params):
    """``deposit`` (a PDB file's text, or a file the study holds) selected as ``params``
    ask, the dictionary drawing JZ4 as ``jz4_formula`` and holding no other code."""
    from myrmidon.engines.structure.prepare import StructureSelectRequest, select_structure

    monkeypatch.setattr("myrmidon.engines.structure.prepare.ccd_facts",
                        lambda code: {"formula": jz4_formula} if code == "JZ4" else {})
    path = deposit
    if isinstance(deposit, str):
        path = ctx.workspace.stage("fetch") / "deposit.pdb"
        path.write_text(deposit)
    return select_structure(ctx, StructureSelectRequest(
        structure=ctx.workspace.relpath(path), **params))


# (the deposit, what is selected, the dictionary's formula of JZ4, what the selection says
# of its curation, fields of the selection): an alternate location chosen, a ligand without
# hydrogens or with fewer heavy atoms than the dictionary's molecule, heavy atoms a REMARK 470
# lists left missing or built, a recorded gap, an ensemble's first model
CURATED = [
    (EXCERPT, {"chains": ["A"], "ligand": "JZ4"}, "C9 H12 O",
     {"STRUCTURE_ALTLOC_CHOSEN", "LIGAND_HAS_NO_HYDROGENS"}, {"altloc_atoms": 9}),
    (EXCERPT, {"chains": ["A"], "ligand": "JZ4"}, "C10 H14 O",
     {"STRUCTURE_ALTLOC_CHOSEN", "LIGAND_HAS_NO_HYDROGENS", "STRUCTURE_LIGAND_ATOMS_MISSING"},
     {"ligand_atoms": 10}),
    (INCOMPLETE, {"chains": ["A"], "ligand": "JZ4", "build_missing_atoms": False}, "C9 H12 O",
     {"STRUCTURE_ALTLOC_CHOSEN", "LIGAND_HAS_NO_HYDROGENS", "STRUCTURE_ATOMS_MISSING"},
     {"missing_atoms": {"A:THR21": ["OG1", "CG2"]}, "built_atoms": {}, "protein_atoms": 21}),
    (INCOMPLETE, {"chains": ["A"], "ligand": "JZ4"}, "C9 H12 O",
     {"STRUCTURE_ALTLOC_CHOSEN", "LIGAND_HAS_NO_HYDROGENS", "STRUCTURE_ATOMS_BUILT"},
     {"missing_atoms": {}, "built_atoms": {"A:THR21": ["CG2", "OG1"]}, "protein_atoms": 23}),
    (GAPPED, {"chains": ["A"], "build_missing_atoms": False}, "C9 H12 O",
     {"STRUCTURE_ALTLOC_CHOSEN", "STRUCTURE_CHAIN_GAP"}, {"protein_atoms": 23}),
    (TWO_MODELS, {"chains": ["A"]}, "C9 H12 O", {"STRUCTURE_FIRST_MODEL"},
     {"models": 2, "protein_atoms": 158}),
]


@pytest.mark.parametrize("deposit,params,jz4_formula,said,fields", CURATED)
def test_a_selection_says_how_it_curated_the_deposit(ws_ctx, monkeypatch, deposit, params,
                                                     jz4_formula, said, fields):
    sel = _select(ws_ctx, monkeypatch, deposit, jz4_formula, **params)
    assert (sel.ok, {f.id for f in sel.findings} - {"LIGAND_STATE_FACTS"},
            {key: getattr(sel, key) for key in fields}) == (True, said, fields)


# (the residue identities changed, the atoms residue 17 has, whether the selection says it
# built a side chain): a protonation state is a rename pdb2gmx keeps; another residue a side
# chain built on the backbone
MUTATIONS = [
    ([], {"N", "CA", "C", "O", "CB", "CG", "CD1", "CD2"}, False),
    (["A:HIS15->HIP"], {"N", "CA", "C", "O", "CB", "CG", "CD1", "CD2"}, False),
    (["A:LEU17->ALA"], {"N", "CA", "C", "O", "CB"}, True),
]


@pytest.mark.parametrize("mutations,leu17,said", MUTATIONS)
def test_a_residue_is_mutated_or_protonated_by_its_name(ws_ctx, monkeypatch, mutations, leu17,
                                                        said):
    sel = _select(ws_ctx, monkeypatch, LYSOZYME_ZINC, chains=["A"], mutations=mutations)
    written = ws_ctx.workspace.resolve(sel.artifacts[0].path).read_text().splitlines()
    atoms = {ln[12:16].strip() for ln in written
             if ln.startswith("ATOM") and ln[22:26] == "  17"}
    assert (atoms, len(sel.mutated), sel.system_profile.get("mutated_residues", []),
            "STRUCTURE_RESIDUES_MUTATED" in {f.id for f in sel.findings}) == (
        leu17, len(mutations), sel.mutated, said)


#: the pocket as a deposit, with a second water far from the ligand
BRIDGED = "\n".join(a.line for a in [
    *POCKET, _placed("O", "O", "HOH", 51, (30, 0, 0), "HETATM")]) + "\nEND\n"
# (the residues kept by label, whether the selection is made, the waters kept, the refusal):
# one water of two by its label or by its number alone; a label the chain does not hold
KEPT_BY_LABEL = [
    (["A:HOH50"], True, {"HOH": 1}, set()),
    (["A:50"], True, {"HOH": 1}, set()),
    (["A:HOH99"], False, None, {"STRUCTURE_KEEP_NOT_FOUND"}),
    (["A:1"], False, None, {"STRUCTURE_KEEP_NOT_FOUND"}),
]


@pytest.mark.parametrize("keep,ok,kept,refusal", KEPT_BY_LABEL)
def test_selective_keep_retains_named_bridging_water_and_refuses_unknown(
        ws_ctx, monkeypatch, keep, ok, kept, refusal):
    named = _select(ws_ctx, monkeypatch, BRIDGED, chains=["A"], ligand="LIG",
                    build_missing_atoms=False)
    sel = _select(ws_ctx, monkeypatch, BRIDGED, chains=["A"], ligand="LIG", keep=keep,
                  build_missing_atoms=False)
    assert (named.system_profile["bridging_waters"], named.system_profile["pocket_waters"],
            sel.ok, getattr(sel, "kept_hetero", None),
            {f.id for f in sel.findings} & {"STRUCTURE_KEEP_NOT_FOUND"}) == (
        ["A:HOH50: A:LIG1 N1 1.73, A:ASP10 OD1 2.29"], 1, ok, kept, refusal)


def _atoms(ctx, path) -> list[str]:
    return [ln for ln in ctx.workspace.resolve(path).read_text().splitlines()
            if ln.startswith(("ATOM", "HETATM"))]


# (what is selected, fields of the selection): the protein, the ligand and what is discarded
# counted; kept heteroatoms leave the polymer's chain, as pdb2gmx refuses a chain of mixed
# types; another alternate location; one copy of a ligand the deposit holds twice
SELECTED = [
    ({"chains": ["A"], "ligand": "JZ4"},
     {"protein_atoms": 23, "protein_residues": 3, "ligand_atoms": 10, "ligand_hydrogens": 0,
      "discarded": {"PO4": 2, "BME": 1, "HOH": 3}, "altloc": "A", "altloc_atoms": 9}),
    ({"chains": ["A"], "ligand": None, "keep": ["HOH"]},
     {"protein_atoms": 26, "ligand": None, "kept_hetero": {"HOH": 3},
      "kept_chains": {"HOH": "B"}, "discarded": {"JZ4": 1, "PO4": 2, "BME": 1}}),
    ({"chains": ["A"], "ligand": "JZ4", "altloc": "B"}, {"protein_atoms": 23}),
    ({"chains": ["A"], "ligand": "PO4", "ligand_resid": 166}, {"ligand_atoms": 5}),
]


@pytest.mark.parametrize("params,fields", SELECTED)
def test_a_deposit_splits_into_protein_ligand_and_discard(ws_ctx, monkeypatch, params, fields):
    sel = _select(ws_ctx, monkeypatch, EXCERPT, **params)
    assert {key: getattr(sel, key) for key in fields} == fields


def test_the_protein_written_is_its_atoms_at_one_location(ws_ctx, monkeypatch):
    sel = _select(ws_ctx, monkeypatch, EXCERPT, chains=["A"], ligand="JZ4")
    atoms = _atoms(ws_ctx, sel.artifacts[0].path)
    assert (len(atoms), {ln[16] for ln in atoms}) == (sel.protein_atoms, {" "})


def test_kept_heteroatoms_follow_the_polymer_under_a_chain_of_their_own_numbered_from_one(
        ws_ctx, monkeypatch):
    sel = _select(ws_ctx, monkeypatch, EXCERPT, chains=["A"], ligand=None, keep=["HOH"])
    lines = ws_ctx.workspace.resolve(sel.artifacts[0].path).read_text().splitlines()
    hetero = [ln for ln in lines if ln.startswith("HETATM")]
    assert (lines[lines.index(hetero[0]) - 1], {ln[21] for ln in hetero},
            sorted({int(ln[22:26]) for ln in hetero})) == ("TER", {"B"}, [1, 2, 3])


def test_a_chain_split_at_its_gap_stays_ended_through_mutation_and_atom_building(
        ws_ctx, monkeypatch):
    sel = _select(ws_ctx, monkeypatch, GAPPED, chains=["A"], split_at_gaps=True,
                  mutations=["A:THR21->ALA"])
    lines = ws_ctx.workspace.resolve(sel.artifacts[0].path).read_text().splitlines()
    residues = [(ln[17:20], int(ln[22:26])) if ln.startswith("ATOM") else ln[:3]
                for ln in lines if ln.startswith(("ATOM", "TER"))]
    order = [r for i, r in enumerate(residues) if i == 0 or r != residues[i - 1]]
    assert (sel.ok, order) == (True, [("MET", 1), ("ASN", 2), "TER", ("ALA", 21), "TER"])


def test_a_selection_states_the_deposits_numbering_and_the_ligands_hydrogens(
        ws_ctx, monkeypatch):
    sel = _select(ws_ctx, monkeypatch, EXCERPT, chains=["A"], ligand="JZ4")
    assert (sel.residue_map, sel.system_profile["ligand_hydrogens"],
            sel.system_profile["has_residue_offset"]) == (
        {1: "A:MET1", 2: "A:ASN2", 3: "A:THR21"}, 0, True)


def test_two_ligands_are_each_written_from_their_own_copy_with_the_dictionarys_formula(
        ws_ctx, monkeypatch):
    from myrmidon.engines.structure.prepare import StructureSelectRequest, select_structure

    formulas = {"JZ4": "C9 H12 O", "BME": "C2 H6 O S"}
    monkeypatch.setattr("myrmidon.engines.structure.prepare.ccd_facts",
                        lambda code: {"formula": formulas[code], "name": code}
                        if code in formulas else {})
    path = ws_ctx.workspace.stage("fetch") / "deposit.pdb"
    path.write_text(EXCERPT)
    sel = select_structure(ws_ctx, StructureSelectRequest(
        structure=ws_ctx.workspace.relpath(path), chains=["A"], ligands=["JZ4", "BME"]))
    assert ([lig["file"] for lig in sel.ligands], [lig["ccd"]["formula"] for lig in sel.ligands],
            len(sel.system_profile["ligands"])) == (
        ["JZ4_A167.pdb", "BME_A168.pdb"], ["C9 H12 O", "C2 H6 O S"], 2)


def test_a_selection_records_its_preparation_on_the_ledger(ws_ctx, monkeypatch):
    sel = _select(ws_ctx, monkeypatch, EXCERPT, chains=["A"], ligand="JZ4", keep=["HOH"])
    event = ws_ctx.workspace.ledger.get(sel.provenance_id)
    assert (event.result.phase, event.result.chains, event.result.kept,
            [lig.label for lig in event.result.ligands],
            {lig.path for lig in event.result.ligands} <= {a.path for a in event.outputs}) == (
        "selected", ["A"], {"HOH": 3}, [sel.ligands[0]["label"]], True)


@pytest.fixture
def fetched(ws_ctx, monkeypatch):
    """The excerpt as the PDB serves it, mmCIF with the chain id AB."""
    import httpx

    from myrmidon.engines.structure.prepare import FetchPdbRequest, fetch_pdb

    class Entry:
        content = (FIXTURES / "structure" / "3htb_excerpt.cif").read_bytes()

        def raise_for_status(self):
            return None

    monkeypatch.setattr(httpx, "get", lambda url, **kw: Entry() if url.endswith("/3htb.cif")
                        else (_ for _ in ()).throw(httpx.ConnectError(url)))
    return fetch_pdb(ws_ctx, FetchPdbRequest(pdb_id="3HTB"))


def test_a_fetched_entry_states_its_chains_ligands_and_conditions(fetched):
    assert (fetched.chains, fetched.het_residues, fetched.system_profile["experimental_ph"],
            fetched.system_profile["resolution_a"]) == (["AB"], ["BME", "JZ4", "PO4"], 6.5, 1.81)


@pytest.fixture
def fetched_file(ws_ctx, fetched):
    """The fetched entry's mmCIF file in the study."""
    return ws_ctx.workspace.resolve(fetched.artifacts[0].path)


@pytest.fixture
def deposited(ws_ctx):
    """The excerpt as its PDB file, chain A, in the study."""
    deposit = ws_ctx.workspace.stage("fetch") / "3htb.pdb"
    deposit.write_text(EXCERPT)
    return deposit


def test_an_entry_fetched_as_mmcif_selects_to_the_atoms_its_pdb_file_holds(
        ws_ctx, monkeypatch, fetched_file, deposited):
    written = [[_atoms(ws_ctx, a.path) for a in _select(
        ws_ctx, monkeypatch, path, chains=[chain], ligand="JZ4", keep=["HOH"]).artifacts]
        for path, chain in ((fetched_file, "AB"), (deposited, "A"))]
    assert written[0] == written[1]


def test_interleaved_residues_keep_their_atom_site_rows(ws_ctx, monkeypatch, fetched_file):
    from myrmidon.orchestration.lab import LedgerQueryRequest, query_ledger

    lines = fetched_file.read_text().splitlines()
    # Put the next residue's N before the first residue's alternate CA sites.
    second = next(i for i, line in enumerate(lines) if line.startswith("ATOM 2 "))
    lines.insert(second, lines.pop(next(i for i, line in enumerate(lines)
                                        if line.startswith("ATOM 14 "))))
    path = ws_ctx.workspace.root / "interleaved.cif"
    path.write_text("\n".join(lines) + "\n")
    sel = _select(ws_ctx, monkeypatch, path, chains=["AB"], altloc="B", build_missing_atoms=False)
    answer = query_ledger(ws_ctx, LedgerQueryRequest(
        what="atom_origin", event=sel.provenance_id, output=sel.artifacts[0].path,
        atom="A:MET1.CA"))
    origin, = answer.origins
    assert (origin["row"], origin["serial"], origin["label"], origin["site_label"],
            origin["altloc"]) == (4, 3, "AB:MET1.CA", "A:MET1.CA", "B")


# (the deposit, its chain, how its first residue is labelled, the chains relabelled): a
# chain id wider than PDB's column is written one character wide, its deposited label kept
CHAIN_WIDTHS = [("fetched_file", "AB", "AB:MET1", {"AB": "A"}),
                ("deposited", "A", "A:MET1", {})]


@pytest.mark.parametrize("deposit,chain,first,relabelled", CHAIN_WIDTHS)
def test_a_chain_keeps_its_deposited_label_at_any_width(request, ws_ctx, monkeypatch, deposit,
                                                        chain, first, relabelled):
    sel = _select(ws_ctx, monkeypatch, request.getfixturevalue(deposit), chains=[chain],
                  ligand="JZ4")
    assert (sel.residue_map[1], sel.chain_ids) == (first, relabelled)


def test_a_fetched_component_carries_the_sidecar_a_selected_ligand_does(ws_ctx, monkeypatch):
    import json

    from myrmidon.engines.gromacs.ligand import dictionary_entry
    from myrmidon.engines.structure.prepare import FetchPdbRequest, fetch_pdb
    from myrmidon.knowledge.databases import ccd_table

    entry = {**ccd_table((FIXTURES / "ccd" / "IBP.cif").read_text()),
             "formula": "C13 H18 O2", "reference_charge": 0,
             "source": {"url": "https://example.test/component.cif", "sha256": "abc"}}
    monkeypatch.setattr("myrmidon.engines.structure.prepare.ccd_facts", lambda code: entry)
    made = fetch_pdb(ws_ctx, FetchPdbRequest(component="ibp"))
    path = ws_ctx.workspace.resolve(made.artifacts[0].path)
    sidecar = json.loads(path.with_name(path.name + ".myrmidon.json").read_text())
    assert (made.ok, sidecar["ccd"], sidecar["written_by"],
            sidecar["state"]["deposited"]["hydrogens"], sidecar["hydrogens"], sidecar["source"],
            made.result.ligands[0].sha256, dictionary_entry(path).value) == (
        True, entry, "fetch_pdb", 18, 18, "ccd:IBP:ideal", made.artifacts[0].sha256, entry)


def _moved(text: str, residue: str, by: float = 0.0, renumber: int = 0) -> str:
    """``text`` with ``residue``'s atoms moved ``by`` Å along x, and every residue
    renumbered by ``renumber``."""
    out = []
    for ln in text.splitlines():
        if ln.startswith(("ATOM", "HETATM")):
            x = float(ln[30:38]) + (by if ln[17:20] == residue else 0.0)
            ln = f"{ln[:22]}{int(ln[22:26]) + renumber:4d}{ln[26:30]}{x:8.3f}{ln[38:]}"
        out.append(ln)
    return "\n".join(out) + "\n"


# (how the second deposit differs from the first): the ligand files two selections of one
# study write, each paired with its own sidecar, the first's left as written
@pytest.mark.parametrize("moved,files", [
    (0.0, ["JZ4_A167.pdb", "JZ4_A167.pdb"]),
    (1.5, ["JZ4_A167.pdb", "JZ4_A167_2.pdb"]),
])
def test_a_second_selection_never_overwrites_a_ligand_copy_of_the_first(ws_ctx, monkeypatch,
                                                                         moved, files):
    first = _select(ws_ctx, monkeypatch, EXCERPT, chains=["A"], ligand="JZ4")
    written = (ws_ctx.workspace.stage("select") / "JZ4_A167.pdb").read_text()
    second = _select(ws_ctx, monkeypatch, _moved(EXCERPT, "JZ4", moved), chains=["A"],
                     ligand="JZ4", protein_output="second.pdb")
    stage = ws_ctx.workspace.stage("select")
    assert ([first.ligands[0]["file"], second.ligands[0]["file"]],
            (stage / "JZ4_A167.pdb").read_text() == written,
            [(stage / (f + ".myrmidon.json")).is_file() for f in files],
            second.artifacts[1].path.endswith(files[1])) == (files, True, [True, True], True)


def test_each_selected_construct_keeps_its_own_residue_labels(ws_ctx, monkeypatch):
    from myrmidon.engines.structure.prepare import carry_residue_map, load_residue_map

    root = ws_ctx.workspace.root
    first = _select(ws_ctx, monkeypatch, EXCERPT, chains=["A"], protein_output="a.pdb")
    second = _select(ws_ctx, monkeypatch, _moved(EXCERPT, "", renumber=100), chains=["A"],
                     protein_output="b.pdb")
    built = ws_ctx.workspace.stage("prep") / "system.top"
    carry_residue_map([None, ws_ctx.workspace.resolve(first.artifacts[0].path)], [built])
    assert (load_residue_map(root, beside=built).value, load_residue_map(root).value,
            first.residue_map == second.residue_map) == (
        first.residue_map, second.residue_map, False)


def test_site_ids_are_not_row_numbers(ws_ctx, monkeypatch, fetched_file):
    from myrmidon.orchestration.lab import LedgerQueryRequest, query_ledger

    path = ws_ctx.workspace.root / "sites.cif"
    path.write_text(fetched_file.read_text().replace("ATOM 4 ", "ATOM 01 "))
    selected = _select(ws_ctx, monkeypatch, path, chains=["AB"], build_missing_atoms=False)
    for name, row in (("C", 4), ("N", 1)):
        answer = query_ledger(ws_ctx, LedgerQueryRequest(
            what="atom_origin", event=selected.provenance_id, output=selected.artifacts[0].path,
            atom=f"A:MET1.{name}"))
        origin, = answer.origins
        assert (origin["row"], origin["label"]) == (row, f"AB:MET1.{name}")


def test_repaired_atom_is_created(ws_ctx, monkeypatch):
    from myrmidon.orchestration.lab import LedgerQueryRequest, query_ledger

    backbone = "\n".join(line.replace("MET", "ALA").replace("AALA", " ALA")
                         for line in EXCERPT.splitlines() if line.startswith("ATOM")
                         and int(line[6:11]) in (1, 2, 4, 5))
    selected = _select(ws_ctx, monkeypatch, backbone + "\nEND\n", chains=["A"],
                       build_missing_atoms=True)
    assert selected.built_atoms == {"A:ALA1": ["CB"]}
    output = selected.artifacts[0].path
    answer = query_ledger(ws_ctx, LedgerQueryRequest(
        what="atom_origin", event=selected.provenance_id, output=output, atom="A:ALA1.CB"))
    assert answer.status == "created"
    assert answer.origins == [dict(event=selected.provenance_id, output=output, ordinal=5)]
