from pathlib import Path

import pytest

from myrmidon.engines.gromacs.prep import pdb2gmx_charge, pdb2gmx_decisions

GMX = Path(__file__).parents[3] / "fixtures" / "gromacs"


@pytest.fixture
def link_products(tmp_path):
    from myrmidon.engines.structure.prepare import PdbAtom

    pairs = [(PdbAtom(record='ATOM', serial=1, name='SG', altloc='', resname='CYS',
                      chain='A', resseq=6, icode='', element='S', x=1),
              PdbAtom(record='ATOM', serial=2, name='SG', altloc='', resname='CYS',
                      chain='B', resseq=6, icode='', element='S', x=3))]
    gro, top = tmp_path / 'output.gro', tmp_path / 'output.top'
    gro.write_text('protein\n2\n'
                   '    6CYS     SG    1   0.100   0.000   0.000\n'
                   '    6CYS     SG    2   0.300   0.000   0.000\n1 1 1\n')
    top.write_text('[ moleculetype ]\nProtein 3\n[ atoms ]\n'
                   '1 S 6 CYS SG 1 0 32\n2 S 6 CYS SG 2 0 32\n'
                   '[ bonds ]\n1 2 1\n[ system ]\nprotein\n[ molecules ]\nProtein 1\n')
    return pairs, gro, top


def test_disulfide_verification_distinguishes_repeated_author_residue_numbers(link_products):
    from myrmidon.engines.gromacs.prep import disulfide_evidence

    read = disulfide_evidence(*link_products)
    assert read.value == [True]
    assert read.unread == []


def test_a_readable_topology_without_the_requested_bond_verifies_absence(link_products):
    from myrmidon.engines.gromacs.prep import disulfide_evidence

    pairs, gro, top = link_products
    top.write_text(top.read_text().replace('1 2 1\n', ''))
    assert disulfide_evidence(pairs, gro, top).value == [False]


def test_an_out_of_range_bond_does_not_establish_absence(link_products):
    from myrmidon.engines.gromacs.prep import disulfide_evidence

    pairs, gro, top = link_products
    top.write_text(top.read_text().replace('1 2 1\n', '1 3 1\n'))
    read = disulfide_evidence(pairs, gro, top)
    assert read.value == [None]
    assert read.unread[0].section == 'bonds'


def test_duplicate_output_coordinates_make_disulfide_verification_unavailable(link_products):
    from myrmidon.engines.gromacs.prep import disulfide_evidence

    pairs, gro, top = link_products
    gro.write_text(gro.read_text().replace('0.300', '0.100'))
    read = disulfide_evidence(pairs, gro, top)
    assert read.value == [None]
    assert read.unread[0].section == 'disulfide correspondence'


def test_a_missing_include_cannot_establish_bond_absence(link_products):
    from myrmidon.engines.gromacs.prep import disulfide_evidence

    pairs, gro, top = link_products
    top.write_text(top.read_text().replace('1 2 1\n', '#include "missing.itp"\n'))
    read = disulfide_evidence(pairs, gro, top)
    assert read.value == [None]
    assert read.unread[0].section == 'includes'


def test_a_conditional_bond_does_not_establish_disulfide_application(link_products):
    from myrmidon.engines.gromacs.prep import disulfide_evidence

    pairs, gro, top = link_products
    top.write_text(top.read_text().replace('1 2 1\n', '#ifdef LINK\n1 2 1\n#endif\n'))
    read = disulfide_evidence(pairs, gro, top)
    assert read.value == [None]
    assert read.unread[0].section == 'bonds'


def test_conditional_atom_definitions_leave_disulfide_correspondence_unverified(link_products):
    from myrmidon.engines.gromacs.prep import disulfide_evidence

    pairs, gro, top = link_products
    top.write_text(top.read_text().replace('[ atoms ]\n', '[ atoms ]\n#ifdef ATOMS\n')
                   .replace('[ bonds ]\n', '#endif\n[ bonds ]\n'))
    assert disulfide_evidence(pairs, gro, top).value == [None]


def test_recorded_output_connectivity_verifies_the_interchain_disulfide():
    from myrmidon.engines.gromacs.prep import disulfide_evidence

    reader = _answers()
    sulfurs = [a for a in reader.atoms if a.name == 'SG']
    recorded = GMX / 'pdb2gmx_choices'
    read = disulfide_evidence([tuple(sulfurs)], recorded / 'processed.gro',
                              recorded / 'processed.top')
    assert read.value == [True]


def test_answering_a_link_prompt_does_not_verify_application():
    reader = _answers()
    reader((GMX / 'pdb2gmx_choices' / 'session.txt').read_text())
    assert reader.linked == set()
    assert any(f.id == 'BUILD_CHOICE_UNVERIFIED' and f.details['kind'] == 'disulfide'
               for f in reader.unapplied())


def test_a_verified_link_retains_both_deposited_endpoint_identities():
    reader = _answers()
    recorded = GMX / 'pdb2gmx_choices'
    reader((recorded / 'session.txt').read_text())
    reader.verify(recorded / 'processed.gro', recorded / 'processed.top')
    assert reader.linked == {frozenset(('A:CYS6', 'B:CYS6'))}


def test_automatic_link_reports_are_verified_when_other_choices_are_interactive():
    reader = _answers(disulfides='as_found')
    recorded = GMX / 'pdb2gmx_choices'
    text = (recorded / 'session.txt').read_text().replace(
        'Link CYS-6 SG-48 and CYS-6 SG-206 (y/n) ?y',
        'Linking CYS-6 SG-48 and CYS-6 SG-206...')
    reader(text)
    reader.verify(recorded / 'processed.gro', recorded / 'processed.top')
    assert reader.decisions(text).value['disulfides'] == ['A:CYS6 / B:CYS6']


@pytest.fixture
def recorded_decisions():
    reader = _answers()
    recorded = GMX / 'pdb2gmx_choices'
    text = (recorded / 'session.txt').read_text()
    reader(text)
    reader.verify(recorded / 'processed.gro', recorded / 'processed.top')
    return reader.decisions(text)


def test_the_preparation_profile_keeps_each_applied_terminus_on_its_input_chain(recorded_decisions):
    assert recorded_decisions.value['termini'] == [
        'A:LYS1: start (NH3+)', 'A:TYR20: end (COO-)',
        'B:LYS1: start (NH2)', 'B:TYR20: end (COOH)']


def test_the_preparation_profile_reports_verified_disulfide_endpoints(recorded_decisions):
    assert recorded_decisions.value['disulfides'] == ['A:CYS6 / B:CYS6']


def test_ambiguous_tautomer_reports_are_not_assigned_to_the_processing_chain(recorded_decisions):
    assert recorded_decisions.value['tautomers'] == []
    assert [(u.section, u.count) for u in recorded_decisions.unread] == [('tautomers', 2)]


def _answers(**overrides):
    from myrmidon.engines.gromacs.prep import Pdb2gmxAnswers
    from myrmidon.engines.structure.prepare import read_structure_atoms

    atoms, _ = read_structure_atoms(GMX / 'pdb2gmx_choices' / 'two_chains.pdb').value
    choices = dict(termini={'A': {'start': 'NH3+', 'end': 'COO-'},
                            'B': {'start': 'NH2', 'end': 'COOH'}},
                   disulfides=[('A:CYS6', 'B:CYS6')], merge_chains=[('A', 'B')])
    return Pdb2gmxAnswers(atoms, **(choices | overrides))


@pytest.mark.parametrize(('chain', 'header'), [('A', " 'A'"), ('', '')])
def test_each_segment_of_a_repeated_chain_id_has_its_own_termini(chain, header):
    from myrmidon.engines.gromacs.prep import Pdb2gmxAnswers
    from myrmidon.engines.structure.prepare import parse_pdb_atoms, pdb_atom_line

    lines = []
    for serial, number, residue in [(1, 1, 'LYS'), (2, 2, 'GLY'),
                                     (3, 5, 'ALA'), (4, 6, 'TYR')]:
        lines.append(pdb_atom_line(serial, 'CA', residue, chain, number, '', (0, 0, 0), 'C'))
        if serial in (2, 4):
            lines.append('TER')
    atoms, _, _ = parse_pdb_atoms('\n'.join(lines)).value
    reader = Pdb2gmxAnswers(atoms, termini={chain: {'start': 'NH3+', 'end': 'COO-'}})
    answers = []
    for group, start, end in [(1, 'LYS-1', 'GLY-2'), (2, 'ALA-5', 'TYR-6')]:
        reader(f"Processing chain {group}{header} (2 atoms, 2 residues)\n")
        answers.append(reader(f'Select start terminus type for {start}\n 0: NH3+\n 1: None\n'))
        reader(f'Start terminus {start}: NH3+\n')
        answers.append(reader(f'Select end terminus type for {end}\n 0: COO-\n 1: None\n'))
        reader(f'End terminus {end}: COO-\n')
    assert answers == ['0\n'] * 4
    assert reader.unapplied() == []


@pytest.mark.parametrize('chain', ['A', ''])
def test_adjacent_segments_with_the_same_chain_id_can_be_merged(chain):
    from myrmidon.engines.gromacs.prep import Pdb2gmxAnswers
    from myrmidon.engines.structure.prepare import parse_pdb_atoms, pdb_atom_line

    first = pdb_atom_line(1, 'CA', 'GLY', chain, 2, '', (0, 0, 0), 'C')
    second = pdb_atom_line(2, 'CA', 'ALA', chain, 5, '', (1, 0, 0), 'C')
    atoms, _, _ = parse_pdb_atoms(first + '\nTER\n' + second + '\nTER\n').value
    reader = Pdb2gmxAnswers(atoms, merge_chains='all')
    prompt = (f"Merge chain ending with residue GLY2 (chain id '{chain or ' '}', atom 1 CA) "
              f"and chain starting with residue ALA5 (chain id '{chain or ' '}', atom 2 CA) "
              "into a single moleculetype (keeping termini)? [n/y]")
    assert reader(prompt) == 'y\n'
    reader('Merged chains into joint molecule definitions at 1 places.\n')
    assert reader.unapplied() == []


@pytest.mark.parametrize('ignore_hydrogens', [False, True])
def test_merge_endpoints_use_deposited_serials_after_hydrogen_filtering(ignore_hydrogens):
    from myrmidon.engines.gromacs.prep import Pdb2gmxAnswers
    from myrmidon.engines.structure.prepare import parse_pdb_atoms, pdb_atom_line

    lines = [pdb_atom_line(9, 'H', 'GLY', 'A', 2, '', (0, 0, 0), 'H'),
             pdb_atom_line(10, 'CA', 'GLY', 'A', 2, '', (0, 0, 0), 'C'), 'TER',
             pdb_atom_line(20, 'CA', 'ALA', 'B', 5, '', (1, 0, 0), 'C'), 'TER']
    atoms, _, _ = parse_pdb_atoms('\n'.join(lines)).value
    reader = Pdb2gmxAnswers(atoms, merge_chains='all', ignore_hydrogens=ignore_hydrogens)
    assert reader("Merge chain ending with residue GLY2 (chain id 'A', atom 10 CA) "
                  "and chain starting with residue ALA5 (chain id 'B', atom 20 CA) "
                  "into a single moleculetype (keeping termini)? [n/y]") == 'y\n'


def test_blank_processing_headers_attribute_profile_reports_to_the_current_segment():
    from myrmidon.engines.gromacs.prep import Pdb2gmxAnswers
    from myrmidon.engines.structure.prepare import parse_pdb_atoms, pdb_atom_line

    lines = [pdb_atom_line(1, 'CA', 'HIS', '', 4, '', (0, 0, 0), 'C'), 'TER',
             pdb_atom_line(2, 'CA', 'HIS', '', 15, '', (1, 0, 0), 'C'), 'TER']
    atoms, _, _ = parse_pdb_atoms('\n'.join(lines)).value
    reader = Pdb2gmxAnswers(atoms)
    text = 'Processing chain 2 (1 atoms, 1 residues)\nWill use HISD for residue 15\n'
    reader(text)
    read = reader.decisions(text)
    assert read.value['tautomers'] == [':HIS15 [segment 2]: HISD']
    assert read.unread == []


@pytest.mark.parametrize('water_chain', ['W', 'A', ''])
def test_water_blocks_are_processed_after_polymer_without_terminus_expectations(water_chain):
    from myrmidon.engines.gromacs.prep import Pdb2gmxAnswers
    from myrmidon.engines.structure.prepare import parse_pdb_atoms, pdb_atom_line

    lines = [pdb_atom_line(1, 'CA', 'GLY', 'A', 1, '', (0, 0, 0), 'C'),
             pdb_atom_line(2, 'OW', 'HOH', water_chain, 2, '', (1, 0, 0), 'O'),
             pdb_atom_line(3, 'CA', 'GLY', 'B', 3, '', (2, 0, 0), 'C')]
    atoms, _, _ = parse_pdb_atoms('\n'.join(lines)).value
    reader = Pdb2gmxAnswers(atoms)
    text = ("Processing chain 1 'A' (1 atoms, 1 residues)\n"
            "Processing chain 2 'B' (1 atoms, 1 residues)\n"
            "Processing chain 3 (1 atoms, 1 residues)\n")
    assert reader(text) is None
    assert [a.serial for i in reader.group for a in reader.segments[i]] == [2]
    assert reader.unapplied() == []


@pytest.mark.parametrize('printed_chain', ['W', ' '])
def test_merge_all_does_not_merge_a_water_block_into_a_polymer(printed_chain):
    from myrmidon.engines.gromacs.prep import Pdb2gmxAnswers
    from myrmidon.engines.structure.prepare import parse_pdb_atoms, pdb_atom_line

    lines = [pdb_atom_line(1, 'OW', 'HOH', 'W', 2, '', (0, 0, 0), 'O'),
             pdb_atom_line(2, 'CA', 'GLY', 'B', 3, '', (1, 0, 0), 'C')]
    atoms, _, _ = parse_pdb_atoms('\n'.join(lines)).value
    reader = Pdb2gmxAnswers(atoms, merge_chains='all')
    assert reader(f"Merge chain ending with residue HOH2 (chain id '{printed_chain}', atom 1 OW) "
                  "and chain starting with residue GLY3 (chain id 'B', atom 2 CA) "
                  "into a single moleculetype (keeping termini)? [n/y]") == 'n\n'


@pytest.mark.parametrize('chunk_size', [1, 19, 65536])
def test_each_prompt_of_the_recorded_output_is_answered_with_the_choice_asked(chunk_size):
    reader = _answers()
    text = (GMX / 'pdb2gmx_choices' / 'session.txt').read_text()
    answers = []
    for offset in range(0, len(text), chunk_size):
        answer = reader(text[offset:offset + chunk_size])
        if answer:
            answers.append(answer)
    assert ''.join(answers) == (GMX / 'pdb2gmx_choices' / 'answers.txt').read_text()
    assert {f.id for f in reader.unapplied()} == {'BUILD_CHOICE_UNVERIFIED'}


def test_a_prompt_with_no_answer_stops_the_step_naming_it():
    from myrmidon.engines.gromacs.prep import Pdb2gmxPromptError

    reader = _answers(termini={'A': {'start': 'not-in-menu'}})
    text = (GMX / 'pdb2gmx_choices' / 'session.txt').read_text()
    with pytest.raises(Pdb2gmxPromptError, match='Select start terminus type for LYS-1'):
        reader(text)


def test_a_partial_terminus_menu_is_not_answered():
    reader = _answers()
    assert reader('Select start terminus type for LYS-1\n 0: NH3+\n') is None
    assert reader(' 1: NH2\n 2: 5\'\n 3: None\n') == '0\n'


def test_a_reported_terminus_different_from_the_request_is_not_applied():
    reader = _answers()
    text = (GMX / 'pdb2gmx_choices' / 'session.txt').read_text()
    reader(text.replace('Start terminus LYS-1: NH2', 'Start terminus LYS-1: NH3+'))
    assert any(f.id == 'BUILD_CHOICE_NOT_APPLIED' and f.details == {
        'kind': 'terminus', 'chain': 'B', 'segment': 1, 'side': 'start',
        'requested': 'NH2', 'actual': 'NH3+'} for f in reader.unapplied())


def test_an_unrecognized_complete_selection_prompt_stops_without_a_guess():
    from myrmidon.engines.gromacs.prep import Pdb2gmxPromptError

    reader = _answers()
    with pytest.raises(Pdb2gmxPromptError, match='Select unknown state'):
        reader('Select unknown state\n 0: first\n 1: None\n')


def test_merge_all_without_the_expected_merges_is_not_applied():
    reader = _answers(termini={}, disulfides='as_found', merge_chains='all')
    reader('Merged chains into joint molecule definitions at 0 places.\n')
    assert any(f.id == 'BUILD_CHOICE_NOT_APPLIED' and f.details == {
        'kind': 'chain merge', 'requested': 1, 'offered': 0}
        for f in reader.unapplied())


def test_an_explicit_pair_the_engine_did_not_offer_is_not_applied():
    reader = _answers(termini={}, merge_chains='no')
    assert any(f.id == 'BUILD_CHOICE_NOT_APPLIED' and f.details == {
        'kind': 'disulfide', 'endpoints': ['A:CYS6', 'B:CYS6'], 'offered': False}
        for f in reader.unapplied())


def test_rejecting_disulfides_answers_no_to_the_recorded_pair():
    reader = _answers(disulfides='none')
    answer = reader((GMX / 'pdb2gmx_choices' / 'session.txt').read_text())
    assert answer.splitlines() == ['y', 'n', '0', '0', '1', '1']
    assert reader.linked == set()


@pytest.mark.parametrize(("output", "charge"), [("pdb2gmx_1l2y.out", 1.0),
                                                ("pdb2gmx_1hel.out", 8.0)])
def test_the_charge_pdb2gmx_gives_a_chain_is_read_from_its_output(output, charge):
    assert pdb2gmx_charge((GMX / output).read_text()) == charge


# (a real pdb2gmx's output, what it decided without being asked)
DECISIONS = [
    ("pdb2gmx_1hel.out", {"tautomers": ["A:HIS15: HISD"],
                          "termini": ["A:LYS1: start", "A:LEU129: end"],
                          "disulfides": ["CYS6-CYS127", "CYS30-CYS115", "CYS64-CYS80",
                                         "CYS76-CYS94"]}),
    ("pdb2gmx_1l2y.out", {"tautomers": [], "termini": [], "disulfides": []}),
]


@pytest.mark.parametrize(("output", "decided"), DECISIONS)
def test_what_pdb2gmx_decides_by_itself_is_read_from_its_output(output, decided):
    assert pdb2gmx_decisions((GMX / output).read_text()) == decided


@pytest.mark.parametrize("box", ["invalid 3 3", "3 3", "", "nan 3 3", "inf 3 3"])
def test_water_density_retains_unread_box_rows(tmp_path, box):
    from myrmidon.engines.gromacs.prep import water_density

    path = tmp_path / "system.gro"
    path.write_text("water\n1\n    1SOL     OW    1   0.100   0.200   0.300\n" + box + "\n")
    result = water_density(path)
    assert (result.value[2], [(u.section, u.count) for u in result.unread]) == (
        None, [("box", 1)])


def test_water_density_retains_file_read_failure(tmp_path):
    from myrmidon.engines.gromacs.prep import water_density

    result = water_density(tmp_path / "missing.gro")
    assert (result.value[2], result.unread[0].section) == (None, "structure")
