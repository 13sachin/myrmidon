from dataclasses import replace
from pathlib import Path

import pytest

from myrmidon.core.tool import REGISTRY

GMX = Path(__file__).parents[3] / "fixtures" / "gromacs"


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
