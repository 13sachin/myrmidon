import pytest

from myrmidon.engines.mimic.cpmd_input import parse_cpmd
from myrmidon.engines.mimic.system import qm_elements

# (the &ATOMS block, the atoms read). A species whose element or count cannot be read, or
# counts that do not add up to the coordinates, leave the count unread rather than guessed.
ATOMS = [
    ("*CL_MT_BLYP.psp KLEINMAN-BYLANDER\n LMAX=P\n 1\n 0.0 0.0 0.0\n", {"Cl": 1}),
    ("*h_MT_BLYP.psp\n LMAX=S\n 2 # two\n 1.0 0.0 0.0\n 2.0 0.0 0.0\n", {"H": 2}),
    ("*Xx_MT.psp\n LMAX=S\n 1\n 0.0 0.0 0.0\n", None),
    ("*C_MT_BLYP.psp\n LMAX=P\n 2\n 0.0 0.0 0.0\n", None),
    ("*C_MT_BLYP.psp\n LMAX=P\n two\n 0.0 0.0 0.0\n", None),
]


@pytest.mark.parametrize("block,read", ATOMS)
def test_the_qm_atoms_are_read_atom_by_atom_or_not_at_all(block, read):
    assert qm_elements(parse_cpmd(f"&ATOMS\n{block}&END\n")) == read
