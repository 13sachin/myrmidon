"""GROMACS's own tools: index groups as a model writes them."""

import pytest

# (make_ndx commands as a model writes them, the commands the step is given): one string of
# several lines is a command a line; a command quoted whole, in single quotes or in double
# quotes around words, is the writing's quote; a double-quoted name is make_ndx's own; the
# closing 'q' is the step's
AS_WRITTEN = [
    (["r LIG\nname 20 LIG\n"], ["r LIG", "name 20 LIG"]),
    (["'r LIG'", '"r LYS & a NZ"'], ["r LIG", "r LYS & a NZ"]),
    (['"LIG"', '"Protein" | "LIG"'], ['"LIG"', '"Protein" | "LIG"']),
    (["r LIG", "q"], ["r LIG"]),
    (["r LIG\nq"], ["r LIG"]),
]


@pytest.mark.parametrize("written,commands", AS_WRITTEN)
def test_make_ndx_commands_are_read_as_a_model_writes_them(written, commands):
    from myrmidon.tools.gromacs import MakeNdxParams

    assert MakeNdxParams(structure="conf.gro", commands=written).commands == commands
