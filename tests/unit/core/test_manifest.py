import pytest

from myrmidon.core.manifest import Manifest, spans

# (atom ordinals, their 1-based inclusive runs): order and repeats do not matter
RUNS = [([1, 2, 3], [(1, 3)]), ([5, 1, 2, 2], [(1, 2), (5, 5)]), ([], [])]


@pytest.mark.parametrize("atoms,runs", RUNS)
def test_atoms_are_spanned_by_their_runs(atoms, runs):
    assert spans(atoms) == runs


def test_an_index_group_is_shown_by_its_atom_count():
    """The view states how many atoms an index group holds, never its spans."""
    made = Manifest(index_groups={"site": [(1, 4), (9, 10)]})
    assert made.view()["index_groups"] == {"site": 6}


def test_integer_residue_numbers_remain_readable_in_saved_manifests():
    made = Manifest.model_validate_json(
        '{"templates":{"Peptide":[{"name":"N","resname":"GLY","resnr":12}]}}')
    assert made.templates["Peptide"][0].resnr == 12


def test_structured_reader_findings_survive_manifest_roundtrip():
    from myrmidon.core.validation import Finding

    made = Manifest(findings=[Finding(id="READER_DATA_UNREAD", message="unread",
                                     details={"section": "atoms", "count": 1})])
    assert Manifest.model_validate_json(made.model_dump_json()).findings == made.findings
