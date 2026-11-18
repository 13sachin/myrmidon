from pathlib import Path

import pytest

from myrmidon.core.tool import REGISTRY
from myrmidon.engines.gromacs.itp import parse_itp_atoms

LIGAND = Path(__file__).parents[3] / "fixtures" / "ligand"
PROTEIN_TOP = ('#include "amber99sb-ildn.ff/forcefield.itp"\n[ moleculetype ]\nProtein_chain_A 3\n'
               "[ atoms ]\n1 N3 1 MET N 1 0.1592 14.01\n2 CT 1 MET CA 2 0.0221 12.01\n"
               "3 C 1 MET C 3 0.8187 12.01\n"
               '#include "amber99sb-ildn.ff/tip3p.itp"\n[ system ]\nProtein\n[ molecules ]\n'
               "Protein_chain_A 1\n")
PROTEIN_GRO = ("protein\n    3\n    1MET      N    1   2.000   2.000   2.000\n"
               "    1MET     CA    2   2.100   2.000   2.000\n"
               "    1MET      C    3   2.200   2.000   2.000\n   4.00000   4.00000   4.00000\n")


@pytest.fixture
def files(ws_ctx):
    """A protein and JZ4 as acpype parametrised it, in the study."""
    stage = ws_ctx.workspace.stage("input")
    (stage / "protein.top").write_text(PROTEIN_TOP)
    (stage / "protein.gro").write_text(PROTEIN_GRO)
    (stage / "lig.itp").write_text((LIGAND / "jz4_gaff2_bcc.itp").read_text())
    atoms = parse_itp_atoms((LIGAND / "jz4_gaff2_bcc.itp").read_text()).value
    names = [a["name"] for a in atoms["JZ4"]]
    (stage / "lig.gro").write_text("JZ4\n   22\n" + "".join(
        f"    1  JZ4{name:>5}{i:5d}   2.000   2.000   2.000\n"
        for i, name in enumerate(names, start=1)) + "   3.0 3.0 3.0\n")
    return {k: ws_ctx.workspace.relpath(stage / f"{k}") for k in
            ("protein.top", "protein.gro", "lig.itp", "lig.gro")}


def test_a_ligand_named_by_its_own_fields_is_assembled(ws_ctx, files):
    made = REGISTRY.call("complex_assemble", ws_ctx, {
        "structure": files["protein.gro"], "topology": files["protein.top"],
        "ligand_structure": files["lig.gro"], "ligand_itp": files["lig.itp"]})
    assert (made.ok, made.system_profile["ligand_atoms"]) == (True, 22)


def test_a_ligand_named_in_the_list_of_components_is_assembled(ws_ctx, files):
    made = REGISTRY.call("complex_assemble", ws_ctx, {
        "structure": files["protein.gro"], "topology": files["protein.top"],
        "ligands": [{"structure": files["lig.gro"], "itp": files["lig.itp"]}]})
    assert (made.ok, made.system_profile["ligand_atoms"]) == (True, 22)


def test_assembly_reports_generated_includes_as_artifacts(ws_ctx, files):
    made = REGISTRY.call("complex_assemble", ws_ctx, {
        "structure": files["protein.gro"], "topology": files["protein.top"],
        "ligands": [{"structure": files["lig.gro"], "itp": files["lig.itp"]}]})
    assert {Path(a.path).name for a in made.artifacts if a.role == "itp"} == {
        "complex_atomtypes.itp", "JZ4.itp"}
