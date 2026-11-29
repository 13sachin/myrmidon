from pathlib import Path

import pytest

from myrmidon.engines.mimic.cpmd_input import parse_cpmd
from myrmidon.engines.mimic.partition_record import region_chemistry


def test_partition_chemistry_reader_retains_invalid_json_and_root(tmp_path):
    from myrmidon.engines.mimic.partition_record import _read_chemistry

    path = tmp_path / "region.json"
    for text in ("{", "[]"):
        path.write_text(text)
        reading = _read_chemistry(path)
        assert reading.value == {}
        assert reading.unread[0].section == "region chemistry"
        assert reading.unread[0].first_row == text
    path.unlink()
    assert _read_chemistry(path).unread


@pytest.mark.parametrize("multiplicity,questions", [(None, 1), (1, 0)])
def test_an_unreadable_selection_record_leaves_the_unstated_spin_open(
        ws_ctx, monkeypatch, multiplicity, questions):
    """A selection's record that cannot be read settles nothing a stage does not state."""
    from myrmidon.core import lineage
    from myrmidon.core.simulation import QMRegion, Stage
    from myrmidon.engines.mimic.partition_record import open_chemistry

    ws = ws_ctx.workspace
    ws.resolve("region.json").write_text("{")
    monkeypatch.setattr(lineage, "latest_outputs", lambda *a: {"provenance": "region.json"})
    stage = Stage(name="anneal", kind="energy_minimization", regime="qmmm",
                  qm_region=QMRegion(components=["ligand"], charge=1,
                                     multiplicity=multiplicity))
    left = open_chemistry(ws, [stage], [])
    assert (len(left.questions), [f.id for f in left.findings]) == (
        questions, ["READER_DATA_UNREAD"])


PREPQM = Path(__file__).parents[3] / "fixtures/mimicpy"


# (selections, charge, multiplicity, valence electrons): a charge the topology sums to, an
# odd count left open, boundary atoms whose pseudopotentials decide it
CHEMISTRY = [
    (["add resname is ACT"], 0, 1, 24),
    (["add resname is ACT"], 1, None, 23),
    (["add-bound resname is ACT"], 0, None, None),
]


@pytest.mark.parametrize("selections,charge,multiplicity,electrons", CHEMISTRY)
def test_a_selection_derives_spin_only_when_its_electrons_decide_it(
        selections, charge, multiplicity, electrons, pp_potentials):
    sections = parse_cpmd((PREPQM / "prepqm_acetone.inp").read_text())
    chemistry, _ = region_chemistry(sections, charge, selections, {})
    assert (chemistry["multiplicity"], chemistry["electrons"]) == (multiplicity, electrons)


# (the region's electrons, the multiplicity stated; whether CPMD would run a spin the region
# cannot have): acetone's 24 valence electrons, and 23 with one removed
PARITY = [(24, 1, False), (24, 2, True), (23, 2, False), (23, 1, True), (None, 2, False)]


@pytest.mark.parametrize("electrons,multiplicity,said", PARITY)
def test_a_multiplicity_the_regions_electrons_cannot_have_is_said(electrons, multiplicity,
                                                                 said):
    from myrmidon.engines.mimic.partition_record import region_findings

    found = region_findings(electrons, multiplicity)
    assert ("QM_MULTIPLICITY_PARITY" in {f.id for f in found}) is said


def test_a_heavy_atom_left_at_lmax_s_is_said():
    sections = parse_cpmd((PREPQM / "prepqm_acetone.inp").read_text())
    _, findings = region_chemistry(sections, 0, ["add resname is ACT"], {})
    assert "PP_LMAX_ALL_S_ON_HEAVY_ATOMS" in {f.id for f in findings}


def test_preparer_element_guesses_are_compared_on_the_same_atoms():
    from myrmidon.core.manifest import Component, Manifest, TemplateAtom
    from myrmidon.engines.mimic.partition_record import element_guess_findings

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
    from myrmidon.engines.mimic.partition_record import element_guess_findings

    manifest = Manifest(templates={"M": [
        TemplateAtom(name="A", resname="M", resnr=1, atom_type="x")]},
        components=[Component(id="M#1", molecule="M", kind="ligand", index=1,
                              start=1, atoms_per_copy=1)], n_atoms=1)
    findings = element_guess_findings(manifest, [1], {"x": "C"})
    assert findings[0].id == "QM_ELEMENT_GUESS_UNVERIFIED"
    assert findings[0].details["atoms"] == [1]
