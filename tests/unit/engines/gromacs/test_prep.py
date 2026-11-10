from pathlib import Path

import pytest

from myrmidon.engines.gromacs.prep import pdb2gmx_charge, pdb2gmx_decisions

GMX = Path(__file__).parents[3] / "fixtures" / "gromacs"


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
