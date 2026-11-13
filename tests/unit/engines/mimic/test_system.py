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


@pytest.mark.parametrize("regime,shape,code", [
    ("qmmm", "cubic", None), ("qmmm", "rectangular", None),
    ("qmmm", "triclinic", "QMMM_BOX_NOT_RECTANGULAR"),
    ("qmmm", "unknown", "QMMM_BOX_UNKNOWN"), ("mm", "triclinic", None),
])
def test_coupled_system_requirements_use_the_box_fact(regime, shape, code):
    from myrmidon.engines.mimic.system import system_requirements
    from myrmidon.knowledge.catalog import SystemFact

    findings = system_requirements(regime, {"box_shape": SystemFact(
        key="box_shape", value=shape, rule="box", read=[], sha256="")})
    assert [f.id for f in findings] == ([code] if code else [])


def test_an_unknown_box_is_disclosed_without_asserting_its_shape():
    from myrmidon.engines.mimic.system import system_requirements
    from myrmidon.knowledge.catalog import SystemFact

    findings = system_requirements("qmmm", {"box_shape": SystemFact(
        key="box_shape", value="unknown", rule="box", read=[], sha256="")})
    assert [(f.id, f.severity) for f in findings] == [("QMMM_BOX_UNKNOWN", "info")]
