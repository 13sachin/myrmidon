from pathlib import Path

import pytest

from myrmidon.engines.mimic.cpmd_input import parse_cpmd
from myrmidon.engines.mimic.qm_region import guessed_elements, region_chemistry, rejected_commands
from myrmidon.engines.mimic.view import MimicView

PREPQM = Path(__file__).parents[3] / "fixtures" / "mimicpy"


@pytest.mark.parametrize("key,value", [
    ("C.pp_name", "C_MT_BLYP.psp"), ("C.pp_bound_name", "C_GIA_DUM_AN_BLYP"),
    ("C.labels", "KLEINMAN-BYLANDER"), ("C.lmax", "P"), ("C.loc", "-"),
    ("H.lmax", "S"), ("N.lmax", None), ("SYSTEM.CHARGE", None),
])
def test_pseudopotential_table_values_are_read_by_element_and_column(key, value):
    from myrmidon.core.contracts import lookup

    assert lookup("pp_info", PREPQM.parent / "mimic_tutorial/pp_info.dat", key) == value


@pytest.mark.parametrize("text", [
    "C C_MT_BLYP - KLEINMAN-BYLANDER P\n",
    "C C_MT_BLYP - KLEINMAN-BYLANDER P - extra\n",
    "C C_MT_BLYP - KLEINMAN-BYLANDER P -\nC other - KLEINMAN-BYLANDER S -\n",
])
def test_unreadable_pseudopotential_rows_are_not_treated_as_unset(tmp_path, text):
    from myrmidon.engines.mimic.qm_region import parse_pp_info

    path = tmp_path / "table.dat"
    path.write_text(text)
    with pytest.raises(ValueError):
        parse_pp_info(path)


def test_pseudopotential_comments_and_repeated_identical_rows_preserve_values(tmp_path):
    from myrmidon.engines.mimic.qm_region import parse_pp_info

    path = tmp_path / "table.dat"
    text = (PREPQM.parent / "acetone/pp_info.dat").read_text()
    path.write_text("# pseudopotentials\n\n" + text + text.splitlines()[0] + " # repeated\n")
    assert parse_pp_info(path) == parse_pp_info(PREPQM.parent / "acetone/pp_info.dat")


@pytest.fixture
def labelled_topology():
    from myrmidon.core.manifest import Manifest, ResidueLabel
    from myrmidon.engines.gromacs.manifest import _components, read_templates

    fixtures = PREPQM.parent
    text = (fixtures / "gromacs/grompp_pp_two_acetones.top").read_text()
    templates = read_templates(text).value
    components, count = _components(text, templates, {"SOL": "solvent"})
    components[0].residues = [ResidueLabel(offset=0, resname="ACT", number=1,
                                          label="A:ACT42A")]
    top = fixtures / "acetone/two_acetones.top"  # every residue number an integer: no copy
    return (MimicView(source=top, topology=top, record=top.parent / "view.json"),
            Manifest(n_atoms=count, components=components, templates=templates).sealed())


def test_raw_residue_selection_shows_the_deposited_label(labelled_topology):
    from myrmidon.engines.mimic.qm_region import raw_selections

    top, manifest = labelled_topology
    rows, _ = raw_selections(manifest, top, ["add resid is 1"], str(top.source.parent), {})
    assert (rows[0]["status"], rows[0]["residues"], rows[0]["spans"]) == (
        "resolved", ["A:ACT42A"], [(1, 10)])


def test_raw_engine_residue_number_differing_from_deposit_is_flagged(labelled_topology):
    from myrmidon.engines.mimic.qm_region import raw_selections

    top, manifest = labelled_topology
    _, findings = raw_selections(manifest, top, ["add resid is 1"], str(top.source.parent), {})
    assert [f.id for f in findings] == ["QM_SELECTION_NUMBERING"]


def test_raw_selection_without_a_manifest_is_explicitly_unverified(labelled_topology):
    from myrmidon.engines.mimic.qm_region import raw_selections

    top, _ = labelled_topology
    rows, findings = raw_selections(None, top, ["add resid is 1"], str(top.source.parent), {})
    assert (rows[0]["status"], [f.id for f in findings]) == (
        "unresolved", ["QM_SELECTION_UNVERIFIED"])


def test_raw_selection_never_labels_mismatched_atom_identities(labelled_topology):
    from myrmidon.engines.mimic.qm_region import raw_selections

    top, manifest = labelled_topology
    manifest.templates["ACT"][0].name = "different"
    rows, findings = raw_selections(manifest.sealed(), top, ["add resid is 1"],
                                    str(top.source.parent), {})
    assert (rows[0]["status"], [f.id for f in findings]) == (
        "unresolved", ["QM_SELECTION_UNVERIFIED"])


def test_the_commands_prepqm_skipped_are_read_from_its_output():
    """prepqm prints an error for a command it cannot apply, skips it and exits 0."""
    commands = (PREPQM / "prepqm_rejected_commands.in").read_text().splitlines()[:-1]
    real = rejected_commands((PREPQM / "prepqm_rejected_commands.out").read_text(), commands)
    assert [cmd for cmd, _ in real] == [
        "rm name is H1", "add resname is LIG", "add resname ACT", "add foo is 3"]


def test_a_command_that_selected_nothing_is_read_as_skipped():
    out = (PREPQM / "prepqm_empty_region.out").read_text()
    assert rejected_commands(out, ["add resname is LIG"])[0][0] == "add resname is LIG"


def test_the_elements_prepqm_guessed_are_read_type_by_type():
    assert guessed_elements((PREPQM / "prepqm_acetone.err").read_text()) == {
        "c": "C", "c3": "C", "o": "O", "hc": "H", "OW_spc": "O", "HW_spc": "H"}


# (selections, charge, multiplicity, valence electrons): a charge the topology sums to, an
# odd count left open, boundary atoms whose pseudopotentials decide it
CHEMISTRY = [
    (["add resname is ACT"], 0, 1, 24),
    (["add resname is ACT"], 1, None, 23),
    (["add-bound resname is ACT"], 0, None, None),
]


@pytest.mark.parametrize("selections,charge,multiplicity,electrons", CHEMISTRY)
def test_a_selection_derives_spin_only_when_its_electrons_decide_it(selections, charge,
                                                                    multiplicity, electrons):
    sections = parse_cpmd((PREPQM / "prepqm_acetone.inp").read_text())
    chemistry, _ = region_chemistry(sections, charge, selections, {})
    assert (chemistry["multiplicity"], chemistry["electrons"]) == (multiplicity, electrons)


def test_a_heavy_atom_left_at_lmax_s_is_said():
    sections = parse_cpmd((PREPQM / "prepqm_acetone.inp").read_text())
    _, findings = region_chemistry(sections, 0, ["add resname is ACT"], {})
    assert "PP_LMAX_ALL_S_ON_HEAVY_ATOMS" in {f.id for f in findings}




def test_preparer_element_guesses_are_compared_on_the_same_atoms():
    from myrmidon.core.manifest import Component, Manifest, TemplateAtom
    from myrmidon.engines.mimic.qm_region import element_guess_findings

    manifest = Manifest(templates={"M": [
        TemplateAtom(name="A", resname="M", resnr=1, atom_type="x", element="N"),
        TemplateAtom(name="B", resname="M", resnr=1, atom_type="y", element="O")]},
        components=[Component(id="M#1", molecule="M", kind="ligand", index=1,
                              start=1, atoms_per_copy=2)], n_atoms=2)
    findings = element_guess_findings(manifest, [1], {"x": "C", "y": "H"})
    assert findings[0].id == "QM_ELEMENT_GUESS_DIFFERS"
    assert findings[0].details["mismatches"] == [
        {"atom": 1, "component": "M#1", "name": "A", "type": "x",
         "manifest": "N", "guessed": "C"}]


def test_an_unknown_manifest_element_cannot_verify_a_preparer_guess():
    from myrmidon.core.manifest import Component, Manifest, TemplateAtom
    from myrmidon.engines.mimic.qm_region import element_guess_findings

    manifest = Manifest(templates={"M": [
        TemplateAtom(name="A", resname="M", resnr=1, atom_type="x")]},
        components=[Component(id="M#1", molecule="M", kind="ligand", index=1,
                              start=1, atoms_per_copy=1)], n_atoms=1)
    findings = element_guess_findings(manifest, [1], {"x": "C"})
    assert findings[0].id == "QM_ELEMENT_GUESS_UNVERIFIED"
    assert findings[0].details["atoms"] == [1]
