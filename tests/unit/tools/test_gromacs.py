"""GROMACS's own tools: a polymer assembled with its components, index groups and restraints,
and the preparation steps.

gmx_genion, its engine calls answered as GROMACS answered them for one acetone built in
water (tests/fixtures/gromacs/README.md, ``build_*``)."""

import shutil
from dataclasses import replace
from pathlib import Path

import pytest

from myrmidon.core.tool import REGISTRY
from myrmidon.engines.gromacs.itp import parse_itp_atoms

LIGAND = Path(__file__).parents[2] / "fixtures" / "ligand"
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


GMX = Path(__file__).parents[2] / "fixtures" / "gromacs"

#: acetate_water.gro's anion, the molecule its first seven atoms are
ACETATE_TOP = ("[ moleculetype ]\nOAC 3\n[ atoms ]\n"
               + "".join(f"{i} X 1 OAC A{i} {i} 0.0 1.0\n" for i in range(1, 8))
               + "[ system ]\nx\n[ molecules ]\nOAC 1\n")
# (the tool, what the call gives beside the structure, the engine program, what it is sent):
# each call reaches its step with its input read as written
DISPATCHED = [
    ("gmx_make_ndx", {"commands": ["'r OAC'", "q"]}, "make_ndx", "r OAC\nq\n"),
    ("gmx_genrestr", {"group": "2", "force_constants": [1000, 1000, 1000],
                      "topology": "01_input/topol.top"}, "genrestr", "2\n"),
]


@pytest.mark.parametrize("name,given,program,sent", DISPATCHED)
def test_an_index_or_restraint_call_reaches_its_step(ws_ctx, engine, name, given, program,
                                                       sent):
    stage = ws_ctx.workspace.stage("input")
    (stage / "conf.gro").write_text((GMX / "acetate_water.gro").read_text())
    (stage / "topol.top").write_text(ACETATE_TOP)
    engine.answer("gromacs", "make_ndx", writes={"-o": GMX / "make_ndx_defaults_acetate_water.ndx"})
    engine.answer("gromacs", "genrestr", writes={"-o": GMX / "genrestr_oac.itp"})
    obs = REGISTRY.call(name, replace(ws_ctx, process=engine),
                        {"structure": "01_input/conf.gro", **given})
    assert (obs.ok, [stdin for _, argv, stdin in engine.calls if argv[1] == program]) == (
        True, [sent])


@pytest.fixture
def solvated(ws_ctx, engine):
    """The solvated acetone and its topology in the study; grompp writing genion's run input,
    genion replacing two waters by one NA and one CL."""
    stage = ws_ctx.workspace.stage("prep")
    shutil.copy(GMX / "build_solvate.gro", stage / "solvated.gro")
    shutil.copy(GMX / "build_solvate.top", stage / "topol.top")
    engine.answer("gromacs", "grompp", writes={"-o": "genion run input\n"})
    engine.answer("gromacs", "genion", stdout=(GMX / "build_genion.out").read_text(),
                  stderr=(GMX / "build_genion.err").read_text(),
                  writes={"-o": GMX / "build_genion.gro", "-p": GMX / "build_genion.top"})
    return ws_ctx


def _genion(ctx, **given):
    return REGISTRY.call("gmx_genion", ctx, {"topology": "01_prep/topol.top", **given})


def test_the_ions_genion_added_are_read_from_its_output(solvated):
    obs = _genion(solvated, structure="01_prep/solvated.gro")
    assert (obs.ok, obs.n_ions_positive, obs.n_ions_negative) == (True, 1, 1)

