import shutil
from dataclasses import replace
from pathlib import Path

import pytest
from tests.conftest import planted_system

from myrmidon.core.manifest import Context
from myrmidon.engines.facts import system_manifest
from myrmidon.engines.gromacs.manifest import _restraints, read_templates
from myrmidon.engines.structure.prepare import RESIDUE_MAP_FILE

GMX = Path(__file__).parents[3] / "fixtures" / "gromacs"


def test_the_restraints_grompp_inlined_under_posres_are_the_heavy_atoms_pdb2gmx_chose():
    text = (GMX / "grompp_pp_trpcage_posres.top").read_text()
    heavy = {i + 1 for i, atom in enumerate(read_templates(text).value["Protein_chain_A"])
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


@pytest.mark.parametrize("change_structure", [False, True])
def test_refreshing_residue_labels_keeps_only_the_same_coordinate_map(two_acetones, engine,
                                                                     change_structure):
    from myrmidon.core.manifest import FileRead, manifest_location, write_atomically

    ctx, files = two_acetones
    _preprocessed(engine, PREPROCESSED, RESTRAINED)
    made = system_manifest(ctx, files)
    made.atom_mappings = [FileRead(role="atom_mapping", path="mapping.json", sha256="mapping")]
    write_atomically(manifest_location(ctx.workspace, files["topology"]), made.sealed())
    (ctx.workspace.root / RESIDUE_MAP_FILE).write_text('{"1": "A:ACT1"}')
    if change_structure:
        structure = files["structure"]
        structure.write_text("changed title\n" + structure.read_text().split("\n", 1)[1])
    _preprocessed(engine, PREPROCESSED, RESTRAINED)
    assert system_manifest(ctx, files).atom_mappings == ([] if change_structure
                                                        else made.atom_mappings)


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
    assert read_templates(text).value["Peptide"][0].resnr == expected


def test_unread_template_atoms_keep_the_row_and_reason():
    read = read_templates("[ moleculetype ]\nPeptide 3\n[ atoms ]\n1 N bad GLY N 1 0 14\n")
    assert [(u.section, u.count, u.first_row, u.reason) for u in read.unread] == [
        ("atoms", 1, "1 N bad GLY N 1 0 14", "invalid residue number")]


def test_atom_count_mismatch_identifies_unpaired_atom_types():
    from myrmidon.core.manifest import Component, TemplateAtom
    from myrmidon.engines.gromacs.manifest import _structure_match

    found = _structure_match([(1, "GLY", "N"), (2, "ALA", "CA")],
        [Component(id="Peptide#1", molecule="Peptide", kind="protein", index=1,
                   start=1, atoms_per_copy=1)],
        {"Peptide": [TemplateAtom(name="N", resname="GLY", resnr=1)]})
    assert found.details == {"structure_atoms": 2, "topology_atoms": 1,
        "structure_unpaired_count": 1, "topology_unpaired_count": 0,
        "structure_unpaired": [{"resname": "ALA", "atom": "CA", "count": 1}],
        "topology_unpaired": []}


@pytest.mark.parametrize("text,section", [
    ("title\ninvalid\n", "atom_count"),
    ("title\n1\ninvalid residue row\n3 3 3\n", "atoms"),
    ("title\n2\n    1GLY      N    1   0.100   0.200   0.300\n3 3 3\n", "atoms"),
])
def test_structure_reader_reports_malformed_gro_data(tmp_path, text, section):
    from myrmidon.engines.gromacs.manifest import _structure_atoms

    path = tmp_path / "structure.gro"
    path.write_text(text)
    result = _structure_atoms(path)
    assert [(u.section, u.count) for u in result.unread] == [(section, 1)]


def test_structure_reader_reports_unsupported_format(tmp_path):
    from myrmidon.engines.gromacs.manifest import _structure_atoms

    path = tmp_path / "structure.xyz"
    path.write_text("0\nempty\n")
    result = _structure_atoms(path)
    assert (result.value, result.unread[0].reason) == (None, "unsupported structure format")


def test_manifest_keeps_structure_read_failure_and_does_not_shift_residue_labels(ws_ctx, tmp_path):
    from myrmidon.core.manifest import Manifest
    from myrmidon.engines.gromacs.manifest import Closure, _read

    text = ("[ moleculetype ]\nPeptide 3\n[ atoms ]\n"
            "1 N 1 GLY N 1 0 14\n2 C 2 ALA CA 2 0 12\n[ bonds ]\n1 2 1\n"
            "[ molecules ]\nPeptide 1\n")
    top, gro = tmp_path / "system.top", tmp_path / "system.gro"
    top.write_text(text)
    gro.write_text("peptide\n2\nunread\n    2ALA     CA    2   0.100   0.200   0.300\n3 3 3\n")
    made = _read(ws_ctx, Manifest(), text, [], top, gro, Closure(top, [], []),
                 tmp_path, None, None, {})
    assert (made.status, [r.number for c in made.components for r in c.residues],
            [f.details["section"] for f in made.findings if not isinstance(f, str)]) == (
                "unresolved", [None, None], ["atoms"])


def test_capability_scan_returns_unread_rows_under_the_switched_context(tmp_path, monkeypatch):
    from myrmidon.engines.gromacs import manifest

    text = ("[ moleculetype ]\nPeptide 3\n[ atoms ]\n1 N 1 GLY N 1 0 14\n"
            "#ifdef POSRES\n[ position_restraints ]\n1 1 1000 1000 1000\n#endif\n")
    top = tmp_path / "system.top"
    top.write_text(text)
    monkeypatch.setattr(manifest, "_preprocess", lambda *args: (
        text.replace("1 N 1 GLY", "1 N invalid GLY"), [], []))
    result = manifest._capabilities(None, top, tmp_path / "system.gro", Context(),
        manifest.Closure(top, [], []), text, [], tmp_path, None, None)
    assert (result.value["gromacs:define:POSRES"].status,
            [(u.section, u.count) for u in result.unread]) == (
                "unresolved", [("atoms (defines: -DPOSRES)", 1)])


def test_structure_reader_counts_missing_atom_rows(tmp_path):
    from myrmidon.engines.gromacs.manifest import _structure_atoms

    path = tmp_path / "structure.gro"
    path.write_text("title\n3\n    1GLY      N    1   0.100   0.200   0.300\n")
    result = _structure_atoms(path)
    assert [(u.section, u.count, u.reason) for u in result.unread] == [
        ("atoms", 2, "missing atom row")]


def test_deposit_count_mismatch_names_residues_without_partners():
    from myrmidon.core.manifest import Component, ResidueLabel
    from myrmidon.engines.gromacs.manifest import _deposit_labels

    component = Component(id="Peptide#1", molecule="Peptide", kind="protein", index=1,
        start=1, atoms_per_copy=2, residues=[
            ResidueLabel(offset=0, resname="GLY", number=1),
            ResidueLabel(offset=1, resname="SER", number=2)])
    result = _deposit_labels([component], {1: "A:GLY1", 2: "A:ALA2A", 3: "A:SER3"})
    assert result.details == {"comparison": "residue_name_alignment", "system_residues": 2,
        "deposit_residues": 3, "system_unpaired_count": 0, "deposit_unpaired_count": 1,
        "system_unpaired": [], "deposit_unpaired": ["A:ALA2A"]}


def test_equal_length_atom_mismatch_keeps_both_identities():
    from myrmidon.core.manifest import Component, TemplateAtom
    from myrmidon.engines.gromacs.manifest import _structure_match

    result = _structure_match([(4, "GLY", "CA")], [
        Component(id="Peptide#1", molecule="Peptide", kind="protein", index=1,
                  start=1, atoms_per_copy=1)],
        {"Peptide": [TemplateAtom(name="N", resname="GLY", resnr=4)]})
    assert result.details == {"mismatch_count": 1, "mismatches": [
        {"ordinal": 1, "topology": {"resname": "GLY", "atom": "N"},
         "structure": {"residue": 4, "resname": "GLY", "atom": "CA"}}]}


def test_present_deposit_map_with_no_polymer_is_a_mismatch():
    from myrmidon.engines.gromacs.manifest import _deposit_labels

    result = _deposit_labels([], {1: "A:GLY1"})
    assert (result.status, result.details.get("deposit_unpaired")) == (
        "unresolved", ["A:GLY1"])


def test_unread_box_keeps_manifest_unresolved_with_source(two_acetones, engine):
    ctx, files = two_acetones
    _preprocessed(engine, PREPROCESSED, RESTRAINED)
    structure = files["structure"]
    lines = structure.read_text().splitlines()
    lines[-1] = "bad box"
    structure.write_text("\n".join(lines) + "\n")
    made = system_manifest(ctx, files)
    assert made.status == "unresolved"
    findings = [f for f in made.findings if getattr(f, "id", None) == "READER_DATA_UNREAD"]
    assert any(f.details["first_row"] == "bad box"
               and f.details["file"] == str(structure) for f in findings)


def test_unread_deposit_map_survives_manifest_serialization(two_acetones, engine):
    import json

    ctx, files = two_acetones
    _preprocessed(engine, PREPROCESSED, RESTRAINED)
    source = ctx.workspace.root / RESIDUE_MAP_FILE
    source.parent.mkdir(exist_ok=True)
    source.write_text('{"bad": "A:ALA184A"}')
    made = system_manifest(ctx, files)
    assert made.status == "unresolved"
    assert made.correspondence["deposit"].status == "unresolved"
    saved = json.loads(made.model_dump_json())
    assert any(isinstance(f, dict) and f.get("details", {}).get("file") == str(source)
               for f in saved["findings"])


def test_rejected_insertion_codes_name_every_unmatched_residue(monkeypatch, request):
    from myrmidon.engines.gromacs import manifest

    fullmatch = manifest.re.fullmatch

    def integer_residues_only(pattern, string, *args, **kwargs):
        if pattern == r"-?\d+[A-Za-z]+":
            return None
        return fullmatch(pattern, string, *args, **kwargs)

    monkeypatch.setattr(manifest.re, "fullmatch", integer_residues_only)
    made = request.getfixturevalue("insertion_coded_manifest")
    assert made.status == "unresolved"
    finding = made.correspondence["deposit"].finding
    assert all(label in finding for label in ("184A", "188A", "221A"))
    unread = [f for f in made.findings if getattr(f, "id", None) == "READER_DATA_UNREAD"]
    assert unread[0].details["count"] == 3
    assert "184A" in unread[0].details["first_row"]


def test_repeated_residue_names_do_not_shift_unmatched_insertion_labels():
    from myrmidon.core.manifest import Component, TemplateAtom
    from myrmidon.engines.gromacs.manifest import _deposit_labels, _residues

    numbers = [184, "184A", 185, 186, 187, 188, "188A", 189, 221, "221A"]
    kept = [n for n in numbers if isinstance(n, int)]
    templates = {"Protein": [TemplateAtom(name="N", resname="GLY", resnr=n) for n in kept]}
    comps = [Component(id="Protein#1", molecule="Protein", kind="protein", index=1,
                       start=1, atoms_per_copy=len(kept))]
    _residues(comps, templates, None)
    read = _deposit_labels(comps, {i: f"A:GLY{n}" for i, n in enumerate(numbers, 1)}, templates)
    assert read.details["deposit_unpaired"] == ["A:GLY184A", "A:GLY188A", "A:GLY221A"]


def _mass_topology(mass="1.008"):
    return ("[ moleculetype ]\nMOL 3\n[ atoms ]\n"
            f"1 x 1 MOL H1 1 0 {mass}\n"
            "2 y 1 MOL C1 1 0 12.011\n3 z 1 MOL N1 1 0 14.007\n"
            "[ molecules ]\nMOL 1\n")


def test_a_component_states_its_elements_from_the_topology_masses():
    from myrmidon.engines.gromacs.manifest import _components

    text = _mass_topology()
    components, _ = _components(text, read_templates(text).value, {})
    assert components[0].elements == {"H": 1, "C": 1, "N": 1}


@pytest.mark.parametrize("mass", ["0", "3.024", "bad"])
def test_a_mass_matching_no_element_leaves_the_elements_unknown(mass):
    from myrmidon.engines.gromacs.manifest import _components

    text = _mass_topology(mass)
    reading = read_templates(text)
    components, _ = _components(text, reading.value, {})
    assert components[0].elements is None
    assert "MOL atom 1 (H1)" in reading.unread[0].first_row
    assert len(reading.value["MOL"]) == 3


@pytest.mark.parametrize("declaration", [
    "x 12.011 0 A 0.3 0.2", "x bonded 12.011 0 A 0.3 0.2",
    "x 6 12.011 0 A 0.3 0.2", "x bonded 6 12.011 0 A 0.3 0.2",
    "x bonded 6 12.011 0 A 1000 20 0.2",
])
def test_omitted_atom_mass_inherits_the_declared_type_mass(declaration):
    text = "[ atomtypes ]\n" + declaration + "\n" + _mass_topology().replace(
        "H1 1 0 1.008", "H1 1 0")
    assert read_templates(text).value["MOL"][0].element == "C"


@pytest.mark.parametrize("mass,element", [("1.008", "H"), ("bad", None), ("3.024", None)])
def test_explicit_atom_mass_takes_precedence_over_type_mass(mass, element):
    text = "[ atomtypes ]\nx 12.011 0 A 0.3 0.2\n" + _mass_topology(mass)
    assert read_templates(text).value["MOL"][0].element == element


@pytest.mark.parametrize("declaration", ["x bad 0 A 0.3 0.2", "x", "y 12.011 0 A 0.3 0.2"])
def test_unread_inherited_mass_retains_atom_evidence(declaration):
    text = "[ atomtypes ]\n" + declaration + "\n" + _mass_topology().replace(
        "H1 1 0 1.008", "H1 1 0")
    reading = read_templates(text)
    assert reading.value["MOL"][0].element is None
    assert any(u.section == "atomic mass" and "MOL atom 1 (H1)" in u.first_row
               for u in reading.unread)


def test_unknown_element_does_not_invalidate_structural_identity(ws_ctx, engine, tmp_path):
    text = _mass_topology("3.024")
    top = tmp_path / "system.top"
    top.write_text(text)
    structure = tmp_path / "system.gro"
    structure.write_text("system\n3\n" + "".join(
        f"{1:5d}{'MOL':<5}{name:>5}{i:5d}{0.1:8.3f}{0.2:8.3f}{0.3:8.3f}\n"
        for i, name in enumerate(["H1", "C1", "N1"], 1)) + "1 1 1\n")
    engine.answer("gromacs", "grompp", writes={"-pp": top})
    from myrmidon.engines.gromacs.manifest import system_manifest as read_system

    made = read_system(replace(ws_ctx, process=engine),
        {"topology": top, "structure": structure}, None, None, tmp_path / "manifest.json")
    assert made.status == "resolved"
    assert made.components[0].elements is None
    assert any(getattr(f, "details", {}).get("section") == "atomic mass"
               for f in made.findings)


_PSEUDO_ION = ("[ atomtypes ]\nIB 0 131.0 0.0 A 0.89 0.42\n"
               "[ moleculetype ]\nPeptide 3\n[ atoms ]\n1 N 1 GLY N 1 0 14.007\n"
               "#ifdef POSRES\n[ position_restraints ]\n1 1 1000 1000 1000\n#endif\n"
               "[ moleculetype ]\nIB+ 1\n[ atoms ]\n1 IB 1 IB+ IB 1 1.0\n"
               "[ system ]\nx\n[ molecules ]\nPeptide 1\n")


@pytest.mark.parametrize("placed, status", [("", "resolved"), ("IB+ 1\n", "unresolved")])
def test_uninstantiated_pseudo_ion_does_not_unresolve_restraint_switches(
        tmp_path, monkeypatch, placed, status):
    from myrmidon.engines.gromacs import manifest

    text = _PSEUDO_ION + placed
    top = tmp_path / "system.top"
    top.write_text(text)
    monkeypatch.setattr(manifest, "_preprocess", lambda *args: (
        text.replace("#ifdef POSRES\n", "").replace("#endif\n", ""), [], []))
    result = manifest._capabilities(None, top, tmp_path / "system.gro", Context(),
        manifest.Closure(top, [], []), text.replace(
            "#ifdef POSRES\n[ position_restraints ]\n1 1 1000 1000 1000\n#endif\n", ""),
        [], tmp_path, None, None)
    assert result.value["gromacs:define:POSRES"].status == status


_JQ1 = (Path(__file__).parents[3] / "fixtures" / "ligand" / "jq1_fragmented_GMX.itp")


@pytest.mark.parametrize("copies, stopping", [
    (1, [("TOPOLOGY_MOLECULE_FRAGMENTED", "JQ1", [49, 4, 4])]), (0, [])])
def test_a_placed_moleculetype_of_several_pieces_stops_a_run(copies, stopping):
    from myrmidon.engines.gromacs.manifest import molecule_pieces

    text = _JQ1.read_text() + f"[ system ]\nx\n[ molecules ]\nJQ1 {copies}\n"
    found = molecule_pieces(text, read_templates(text).value)
    assert [(f.id, f.details["molecule"], f.details["pieces"]) for f in found
            if f.severity == "block"] == stopping


def test_a_directive_the_piece_count_does_not_read_is_said():
    from myrmidon.engines.gromacs.manifest import molecule_pieces

    text = ("[ moleculetype ]\nX 1\n[ atoms ]\n1 C 1 X C1 1 0 12.011\n2 C 1 X C2 1 0 12.011\n"
            "[ bonds ]\n1 2 1\n[ thole_polarization ]\n1 2 1 2 2.6 0.001 0.001\n"
            "[ system ]\nx\n[ molecules ]\nX 1\n")
    assert [f.id for f in molecule_pieces(text, read_templates(text).value)] == [
        "TOPOLOGY_CONNECTIVITY_NOT_CHECKED"]
