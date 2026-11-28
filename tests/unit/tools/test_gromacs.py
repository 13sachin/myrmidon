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


GMX = Path(__file__).parents[2] / "fixtures" / "gromacs"


def _moltype(name, n):
    rows = "".join(f"{i} X 1 {name} A{i} {i} 0.0 1.0\n" for i in range(1, n + 1))
    return f"[ moleculetype ]\n{name} 3\n[ atoms ]\n{rows}\n"


#: acetate_water.gro's molecules: an anion, twenty waters, its sodium
ANION_TOP = (_moltype("OAC", 7) + _moltype("SOL", 3) + _moltype("NA", 1)
             + "[ system ]\nx\n[ molecules ]\nOAC 1\nSOL 20\nNA 1\n")


@pytest.fixture
def restraining(ws_ctx, engine):
    """A study holding acetate in water, its quick engine calls answered by ``engine``, which
    lists the structure's default groups as GROMACS does."""
    stage = ws_ctx.workspace.stage("input")
    (stage / "conf.gro").write_text((GMX / "acetate_water.gro").read_text())
    (stage / "topol.top").write_text(ANION_TOP)
    engine.answer("gromacs", "make_ndx", writes={"-o": GMX / "make_ndx_defaults_acetate_water.ndx"})
    return replace(ws_ctx, process=engine)


def _genrestr(ctx, group):
    return REGISTRY.call("gmx_genrestr", ctx, {
        "structure": "01_input/conf.gro", "topology": "01_input/topol.top", "group": group,
        "force_constants": [1000, 1000, 1000]})


def test_a_name_the_default_groups_repeat_for_one_set_of_atoms_is_sent_as_its_number(
        restraining, engine):
    """GROMACS refuses a name two of its groups hold (genrestr_repeated_name.err)."""
    engine.answer("gromacs", "genrestr", writes={"-o": GMX / "genrestr_oac.itp"})
    _genrestr(restraining, "OAC")
    assert [stdin for e, a, stdin in engine.calls if a[1] == "genrestr"] == ["2\n"]


def test_a_name_sent_as_its_number_is_said(restraining, engine):
    engine.answer("gromacs", "genrestr", writes={"-o": GMX / "genrestr_oac.itp"})
    restrained = _genrestr(restraining, "OAC")
    assert (restrained.ok, restrained.molecule, [f.id for f in restrained.findings]) == (
        True, "OAC", ["NDX_NAME_RESOLVED"])


def test_restraints_not_numbered_from_their_molecules_first_atom_are_refused(
        restraining, engine):
    engine.answer("gromacs", "genrestr", writes={"-o": GMX / "genrestr_na.itp"})
    restrained = _genrestr(restraining, "3")
    assert (restrained.ok, [f.id for f in restrained.findings]) == (
        False, ["GENRESTR_NOT_MOLECULE_NUMBERING"])


def test_a_group_genrestr_does_not_have_comes_back_with_the_ones_it_has(restraining, engine):
    engine.answer("gromacs", "genrestr", returncode=1,
                  stdout=(GMX / "genrestr_absent_group.out").read_text(),
                  stderr=(GMX / "genrestr_absent_group.err").read_text())
    restrained = _genrestr(restraining, "LIG")
    assert (restrained.error.code, "OAC" in {g.name for g in restrained.available_groups}) == (
        "GENRESTR_GROUP_NOT_FOUND", True)


def test_a_group_of_atoms_in_more_than_one_molecule_is_refused(restraining, engine):
    engine.answer("gromacs", "genrestr", writes={"-o": GMX / "genrestr_non_water.itp"})
    restrained = _genrestr(restraining, "6")
    assert (restrained.ok, [f.id for f in restrained.findings]) == (
        False, ["GENRESTR_SPANS_MOLECULES"])


def test_restraints_on_a_layout_that_cannot_be_followed_are_written_unchecked(
        restraining, engine):
    (restraining.workspace.root / "01_input" / "topol.top").write_text(  # OAC's elsewhere
        '#include "elsewhere.itp"\n' + _moltype("SOL", 3) + _moltype("NA", 1)
        + "[ system ]\nx\n[ molecules ]\nOAC 1\nSOL 20\nNA 1\n")
    engine.answer("gromacs", "genrestr", writes={"-o": GMX / "genrestr_oac.itp"})
    restrained = _genrestr(restraining, "2")
    assert (restrained.ok, [f.id for f in restrained.findings]) == (
        True, ["GENRESTR_LAYOUT_UNKNOWN"])


def _make_ndx(ctx, commands):
    return REGISTRY.call("gmx_make_ndx", ctx, {"structure": "01_input/conf.gro",
                                               "commands": commands, "output": "index.ndx"})


def test_a_name_the_default_groups_repeat_for_one_set_of_atoms_is_not_a_finding(
        restraining, engine):
    """The defaults name OAC and NA twice each (make_ndx_renamed_solute.ndx)."""
    engine.answer("gromacs", "make_ndx", stdout=(GMX / "make_ndx_renamed_solute.out").read_text(),
                  writes={"-o": GMX / "make_ndx_renamed_solute.ndx"})
    made = _make_ndx(restraining, ["name 1 Solute"])
    assert (made.ok, made.findings) == (True, [])


def test_a_name_two_groups_of_other_atoms_share_is_a_finding(restraining, engine):
    """GROMACS matches the name whatever its case: water and Water are one name."""
    engine.answer("gromacs", "make_ndx", stdout=(GMX / "make_ndx_renamed_water.out").read_text(),
                  writes={"-o": GMX / "make_ndx_renamed_water.ndx"})
    made = _make_ndx(restraining, ["name 1 water"])
    assert [f.id for f in made.findings] == ["NDX_GROUP_NAME_REPEATED"]


GMX = Path(__file__).parents[2] / "fixtures" / "gromacs"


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


def test_unread_density_is_not_reported_as_a_completed_solvation_check(ws_ctx):
    from myrmidon.tools.gromacs import SolvateParams, solvate_gate

    path = ws_ctx.workspace.stage("input") / "box.gro"
    path.write_text("empty\n0\ninvalid\n")
    findings, checked = solvate_gate(ws_ctx, SolvateParams(
        structure=ws_ctx.workspace.relpath(path), topology="unused.top"))
    assert (checked, [(f.id, f.details.get("section")) for f in findings]) == (
        ["input_files"], [("READER_DATA_UNREAD", "box")])
