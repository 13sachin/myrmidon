from pathlib import Path

import pytest

from myrmidon.engines.gromacs.index import rejected_ndx_commands, resolve_repeated_names

GMX = Path(__file__).parents[3] / "fixtures" / "gromacs"


@pytest.mark.parametrize(("output", "skipped"), [
    ("make_ndx_commands", ["r XYZ", "foo bar"]),
    ("make_ndx_missing_group", ["1 | 40", "del 40"]),
])
def test_commands_make_ndx_skipped_are_read_from_its_output(output, skipped):
    sent = (GMX / f"{output}.in").read_text().splitlines()[:-1]
    real = (GMX / f"{output}.out").read_text()
    assert [c for c, _ in rejected_ndx_commands(real, sent)] == skipped


#: groups as make_ndx lists them by default: a ligand's residue and its molecule share a name
#: and atoms, an ion's name is shared by groups that differ
DEFAULT_GROUPS = [("System", [1, 2, 3, 4]), ("Protein", [1, 2]), ("LIG", [3]),
                  ("Other", [3, 4]), ("LIG", [3]), ("CL", [4]), ("CL", [4, 5])]

# (commands, what make_ndx is sent): a quoted name that several default groups share for
# one set of atoms is the first one's number; a name whose groups differ, or that one group
# holds, is sent as written, and so is every command after one that renumbers or renames
QUOTED = [
    (['"Protein" | "LIG"'], ['"Protein" | 2']),
    (['"Protein" | "lig"'], ['"Protein" | 2']),  # GROMACS matches a name whatever its case
    (['"CL"'], ['"CL"']),
    (['"Other"', "name 7 Lig"], ['"Other"', "name 7 Lig"]),
    (['"LIG"', "del 0", '"LIG"'], ["2", "del 0", '"LIG"']),
]


@pytest.mark.parametrize(("commands", "sent"), QUOTED)
def test_a_name_default_groups_repeat_for_one_set_of_atoms_is_sent_as_the_first_number(
        commands, sent):
    assert resolve_repeated_names(commands, DEFAULT_GROUPS)[0] == sent


@pytest.mark.parametrize(("commands", "sent"), QUOTED)
def test_a_name_resolved_to_a_number_is_said(commands, sent):
    assert bool(resolve_repeated_names(commands, DEFAULT_GROUPS)[1]) is (sent != commands)
