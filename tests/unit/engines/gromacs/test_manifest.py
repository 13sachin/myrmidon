import shutil
from dataclasses import replace
from pathlib import Path

import pytest
from tests.conftest import planted_system

from myrmidon.core.manifest import Context
from myrmidon.engines.facts import system_manifest
from myrmidon.engines.gromacs.manifest import _restraints, read_templates
from myrmidon.engines.structure import RESIDUE_MAP_FILE

GMX = Path(__file__).parents[3] / "fixtures" / "gromacs"


def test_the_restraints_grompp_inlined_under_posres_are_the_heavy_atoms_pdb2gmx_chose():
    text = (GMX / "grompp_pp_trpcage_posres.top").read_text()
    heavy = {i + 1 for i, atom in enumerate(read_templates(text)["Protein_chain_A"])
             if not atom.name.startswith("H")}
    assert {i for i, _ in _restraints(text)["Protein_chain_A"]} == heavy


@pytest.fixture
def planted(ws_ctx, engine):
    """Two acetones planted with their manifest beside them, and grompp answering any reading
    of them again by refusing it."""
    ctx = replace(ws_ctx, process=engine)
    stage = ctx.workspace.stage("input")
    for name in ("acetone.itp", "posre_act.itp"):
        shutil.copy(ACETONE / name, stage / name)
    shutil.copytree(ACETONE / "amber03.ff", stage / "amber03.ff")
    files = planted_system(ctx, topology=(ACETONE / "two_acetones.top").read_text(),
                           structure=(ACETONE / "two_acetones.gro").read_text())
    engine.answer("gromacs", "grompp", returncode=1,
                  stderr=(GMX / "grompp_include_missing.err").read_text())
    return ctx, {kind: ctx.workspace.resolve(path) for kind, path in files.items()}


def test_a_manifest_is_reused_while_every_file_it_was_read_from_holds(planted, engine):
    ctx, files = planted
    assert (system_manifest(ctx, files).status, engine.calls) == ("resolved", [])


# (a file of the study written after the manifest, what is added to it): any file it was read
# from, an include no context switches on and the deposit's residue map among them, and the
# manifest itself, made unreadable
CHANGED = [
    ("01_input/topol.top", "; edited\n"),
    ("01_input/acetone.itp", "; edited\n"),
    ("01_input/posre_act.itp", "; edited\n"),
    ("01_input/conf.gro", ""),
    (RESIDUE_MAP_FILE, '{"1": "A:ACT1"}'),
    ("01_input/topol.top.system.json", "}"),
]


@pytest.mark.parametrize("path,added", CHANGED)
def test_a_manifest_is_read_again_once_a_file_it_was_read_from_changes(planted, engine, path,
                                                                       added):
    ctx, files = planted
    changed = ctx.workspace.root / path
    changed.write_text((changed.read_text() if changed.exists() else "") + added + "\n")
    system_manifest(ctx, files)
    assert len(engine.argv("gromacs", "grompp")) == 1


@pytest.mark.parametrize("context", [Context(defines=["-DPOSRES_ACT"]),
                                     Context(include_paths=["01_input/amber03.ff"])])
def test_a_manifest_is_read_again_under_another_context(planted, engine, context):
    ctx, files = planted
    system_manifest(ctx, files, context)
    assert len(engine.argv("gromacs", "grompp")) == 1

ACETONE = Path(__file__).parents[3] / "fixtures" / "acetone"
#: grompp -pp on two acetones and two waters, without and with -DPOSRES_ACT
PREPROCESSED = GMX / "grompp_pp_two_acetones.top"
RESTRAINED = GMX / "grompp_pp_two_acetones_posres.top"


@pytest.fixture
def two_acetones(ws_ctx, engine):
    """Two copies of acetone and two waters in the study, its first atom restrained under
    POSRES_ACT, with the files their topology includes."""
    stage = ws_ctx.workspace.stage("input")
    for name in ("acetone.itp", "posre_act.itp"):
        shutil.copy(ACETONE / name, stage / name)
    shutil.copytree(ACETONE / "amber03.ff", stage / "amber03.ff")
    shutil.copy(ACETONE / "two_acetones.top", stage / "topol.top")
    shutil.copy(ACETONE / "two_acetones.gro", stage / "conf.gro")
    return replace(ws_ctx, process=engine), {"topology": stage / "topol.top",
                                             "structure": stage / "conf.gro"}


def _preprocessed(engine, first: Path, then: Path):
    """grompp answering the system's preprocessing with ``first``, the switch's with ``then``."""
    engine.answer("gromacs", "grompp", writes={"-pp": first})
    engine.then("gromacs", "grompp", writes={"-pp": then})


def test_identical_ligands_are_components_of_their_own_and_waters_one_population(
        two_acetones, engine):
    ctx, files = two_acetones
    _preprocessed(engine, PREPROCESSED, RESTRAINED)
    assert [c.id for c in system_manifest(ctx, files).components] == ["ACT#1", "ACT#2",
                                                                      "SOL#1-2"]


def test_each_atom_belongs_to_the_copy_that_holds_it(two_acetones, engine):
    ctx, files = two_acetones
    _preprocessed(engine, PREPROCESSED, RESTRAINED)
    made = system_manifest(ctx, files)
    assert [made.atom(o)[0] for o in (1, 11, 21, 24)] == ["ACT#1", "ACT#2", "SOL#1",
                                                          "SOL#2"]


def test_a_restraint_switch_covers_every_copy_of_its_molecule(two_acetones, engine):
    ctx, files = two_acetones
    _preprocessed(engine, PREPROCESSED, RESTRAINED)
    cover = system_manifest(ctx, files).capabilities["gromacs:define:POSRES_ACT"]
    assert (cover.context.defines, [(c.molecule, c.atoms, c.components) for c in cover.coverage]
            ) == (["-DPOSRES_ACT"], [("ACT", [1], ["ACT#1", "ACT#2"])])


def test_a_switch_the_context_has_on_is_read_against_the_context_with_it_off(
        two_acetones, engine):
    ctx, files = two_acetones
    _preprocessed(engine, RESTRAINED, PREPROCESSED)
    cover = system_manifest(ctx, files, Context(defines=["-DPOSRES_ACT"])).capabilities[
        "gromacs:define:POSRES_ACT"]
    assert [(c.molecule, c.atoms) for c in cover.coverage] == [("ACT", [1])]


@pytest.mark.parametrize("stopped", ["grompp_include_missing.err",
                                     "grompp_coordinate_count.err"])
def test_a_system_grompp_cannot_preprocess_has_no_atoms_and_is_unresolved(
        two_acetones, engine, stopped):
    ctx, files = two_acetones
    engine.answer("gromacs", "grompp", returncode=1, stderr=(GMX / stopped).read_text())
    made = system_manifest(ctx, files)
    assert (made.status, made.n_atoms, made.components) == ("unresolved", 0, [])


def test_a_structure_whose_atom_names_are_not_the_topologys_is_unresolved(two_acetones,
                                                                          engine):
    """grompp reads it, warning; the manifest does not take it for the system's."""
    ctx, files = two_acetones
    gro = files["structure"]
    gro.write_text(gro.read_text().replace("   C1    1", "   CX    1", 1))
    _preprocessed(engine, PREPROCESSED, RESTRAINED)
    made = system_manifest(ctx, files)
    assert (made.correspondence["structure"].status, made.status) == ("unresolved",
                                                                      "unresolved")


def _indexed(two_acetones, engine, groups: str):
    """The two acetones' manifest read with an index file of ``groups`` beside them."""
    ctx, files = two_acetones
    ndx = files["topology"].parent / "index.ndx"
    ndx.write_text(groups)
    _preprocessed(engine, PREPROCESSED, RESTRAINED)
    return system_manifest(ctx, {**files, "index": ndx})


def test_an_included_topology_file_names_its_single_molecule_as_a_group(two_acetones, engine):
    """acetone.itp defines ACT alone: "acetone" names both copies of ACT."""
    ctx, files = two_acetones
    _preprocessed(engine, PREPROCESSED, RESTRAINED)
    assert system_manifest(ctx, files).groups["acetone"] == ["ACT#1", "ACT#2"]


def test_an_index_group_equal_to_whole_components_is_a_group_of_them(two_acetones, engine):
    """An index group holding exactly the first acetone's atoms is a group of that copy."""
    made = _indexed(two_acetones, engine, "[ QMatoms ]\n" + " ".join(map(str, range(1, 11))))
    assert made.groups["QMatoms"] == ["ACT#1"]


def test_an_index_group_of_other_atoms_is_kept_as_spans(two_acetones, engine):
    """An index group cutting through a molecule is kept as its atoms' spans."""
    made = _indexed(two_acetones, engine, "[ carbonyl ]\n2 4 5\n")
    assert made.index_groups["carbonyl"] == [(2, 2), (4, 5)]


def test_a_default_index_group_is_not_ingested(two_acetones, engine):
    """A group make_ndx writes of any system is neither a group nor an index group."""
    made = _indexed(two_acetones, engine, "[ System ]\n" + " ".join(map(str, range(1, 27))))
    assert ("System" in made.groups, "System" in made.index_groups) == (False, False)


def test_an_index_group_named_like_a_group_of_the_system_does_not_shadow_it(two_acetones,
                                                                            engine):
    """A researcher's group named like one the system already has, over other atoms, leaves
    that name the system's group and is said."""
    made = _indexed(two_acetones, engine, "[ acetone ]\n2 4\n")
    assert (made.groups["acetone"], "acetone" in made.index_groups, len(made.findings)) == (
        ["ACT#1", "ACT#2"], False, 1)


def test_an_included_file_named_for_its_molecule_adds_no_group(two_acetones, engine):
    """A file whose name is its molecule's (act.itp defining ACT) names nothing new."""
    ctx, files = two_acetones
    stage = files["topology"].parent
    (stage / "acetone.itp").rename(stage / "ACT_GMX.itp")
    top = files["topology"]
    top.write_text(top.read_text().replace('"acetone.itp"', '"ACT_GMX.itp"'))
    _preprocessed(engine, PREPROCESSED, RESTRAINED)
    assert "ACT_GMX" not in system_manifest(ctx, files).groups


def test_the_manifest_exposes_the_coordinate_box(two_acetones, engine):
    ctx, files = two_acetones
    _preprocessed(engine, PREPROCESSED, RESTRAINED)
    from myrmidon.engines.gromacs.system import box_geometry

    assert system_manifest(ctx, files).view()["box"] == box_geometry(
        files["structure"]).model_dump()


def test_reinterpreting_an_index_keeps_the_solvent_replacement_record(two_acetones, engine):
    from myrmidon.core.manifest import FileRead, SolventReplacement, write_atomically
    from myrmidon.engines.facts import manifest_location

    ctx, files = two_acetones
    _preprocessed(engine, PREPROCESSED, RESTRAINED)
    made = system_manifest(ctx, files)
    made.solvent_replacement = SolventReplacement(
        mapping=FileRead(role="atom_mapping", path="mapping.json", sha256="mapping"))
    write_atomically(manifest_location(ctx.workspace, files["topology"]), made.sealed())
    index = files["structure"].with_suffix(".ndx")
    index.write_text("[ Custom ]\n1 2\n")
    _preprocessed(engine, PREPROCESSED, RESTRAINED)
    assert system_manifest(ctx, {**files, "index": index}).solvent_replacement == (
        made.solvent_replacement)


@pytest.fixture
def insertion_coded_manifest(ws_ctx, tmp_path):
    from myrmidon.core.manifest import Manifest
    from myrmidon.engines.gromacs.manifest import Closure, _read

    labels = ["184A", "188A", "221A"]
    text = "[ moleculetype ]\nProtein_chain_A 3\n[ atoms ]\n" + "".join(
        f"{i} N {label} GLY N {i} 0.0 14.01\n" for i, label in enumerate(labels, 1))
    text += "[ system ]\npeptide\n[ molecules ]\nProtein_chain_A 1\n"
    top, gro = tmp_path / "system.top", tmp_path / "system.gro"
    top.write_text(text)
    gro.write_text("peptide\n3\n" + "".join(
        f"{i:5d}{'GLY':<5}{'N':>5}{i:5d}{.1*i:8.3f}{.2:8.3f}{.3:8.3f}\n"
        for i in range(1, 4)) + "3 3 3\n")
    return _read(ws_ctx, Manifest(), text, [], top, gro, Closure(top, [], []),
                 tmp_path, None, None, {i: f"A:GLY{v}" for i, v in enumerate(labels, 1)})


def test_insertion_coded_residues_keep_verified_atom_correspondence(insertion_coded_manifest):
    made = insertion_coded_manifest
    assert (made.status, made.n_atoms,
            {k: v.status for k, v in made.correspondence.items()}) == (
                "resolved", 3, {"structure": "verified", "deposit": "verified"})


@pytest.mark.parametrize("number,expected", [("12", 12), ("-2A", "-2A"), ("7AB", "7AB")])
def test_template_residue_numbers_keep_integer_or_insertion_tokens(number, expected):
    text = f"[ moleculetype ]\nPeptide 3\n[ atoms ]\n1 N {number} GLY N 1 0 14\n"
    assert read_templates(text)["Peptide"][0].resnr == expected
