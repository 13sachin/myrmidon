from pathlib import Path

import pytest

from myrmidon.engines.gromacs.prep import pdb2gmx_charge, pdb2gmx_decisions

GMX = Path(__file__).parents[3] / "fixtures" / "gromacs"


def _answers(**overrides):
    from myrmidon.engines.gromacs.prep import Pdb2gmxAnswers
    from myrmidon.engines.structure import read_structure_atoms

    atoms, _ = read_structure_atoms(GMX / 'pdb2gmx_choices' / 'two_chains.pdb').value
    choices = dict(termini={'A': {'start': 'NH3+', 'end': 'COO-'},
                            'B': {'start': 'NH2', 'end': 'COOH'}},
                   disulfides=[('A:CYS6', 'B:CYS6')], merge_chains=[('A', 'B')])
    return Pdb2gmxAnswers(atoms, **(choices | overrides))


@pytest.mark.parametrize('chain', ['A', ''])
def test_each_segment_of_a_repeated_chain_id_has_its_own_termini(chain):
    from myrmidon.engines.gromacs.prep import Pdb2gmxAnswers
    from myrmidon.engines.structure import parse_pdb_atoms, pdb_atom_line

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
        reader(f"Processing chain {group} '{chain or ' '}' (2 atoms, 2 residues)\n")
        answers.append(reader(f'Select start terminus type for {start}\n 0: NH3+\n 1: None\n'))
        reader(f'Start terminus {start}: NH3+\n')
        answers.append(reader(f'Select end terminus type for {end}\n 0: COO-\n 1: None\n'))
        reader(f'End terminus {end}: COO-\n')
    assert answers == ['0\n'] * 4
    assert reader.unapplied() == []


@pytest.mark.parametrize('chain', ['A', ''])
def test_adjacent_segments_with_the_same_chain_id_can_be_merged(chain):
    from myrmidon.engines.gromacs.prep import Pdb2gmxAnswers
    from myrmidon.engines.structure import parse_pdb_atoms, pdb_atom_line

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
    assert reader.unapplied() == []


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
    assert any(f.id == 'BUILD_CHOICE_NOT_APPLIED' and 'B' in f.message
               and 'NH2' in f.message and 'NH3+' in f.message for f in reader.unapplied())


def test_an_unrecognized_complete_selection_prompt_stops_without_a_guess():
    from myrmidon.engines.gromacs.prep import Pdb2gmxPromptError

    reader = _answers()
    with pytest.raises(Pdb2gmxPromptError, match='Select unknown state'):
        reader('Select unknown state\n 0: first\n 1: None\n')


def test_merge_all_without_the_expected_merges_is_not_applied():
    reader = _answers(termini={}, disulfides='as_found', merge_chains='all')
    reader('Merged chains into joint molecule definitions at 0 places.\n')
    assert any('merge' in f.message for f in reader.unapplied())


def test_an_explicit_pair_the_engine_did_not_offer_is_not_applied():
    reader = _answers(termini={}, merge_chains='no')
    assert any('disulfide' in f.message for f in reader.unapplied())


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
