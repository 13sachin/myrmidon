from myrmidon.core.observation import Observation, model_view
from myrmidon.engines.reading import Reading


def test_unread_rows_are_counted_by_section_and_reason():
    read = Reading({})
    read.skip("atoms", "1 N bad GLY N", "invalid residue number")
    read.skip("atoms", "2 C bad GLY C", "invalid residue number")
    assert [(u.section, u.count, u.first_row, u.reason) for u in read.unread] == [
        ("atoms", 2, "1 N bad GLY N", "invalid residue number")]


def test_unread_evidence_survives_model_serialization():
    read = Reading([])
    read.skip("atoms", "1 N bad GLY N", "invalid residue number")
    shown = model_view(Observation(ok=True, summary="read", findings=read.findings("system.top")))
    assert shown["findings"][0]["details"] == {
        "file": "system.top", "section": "atoms", "count": 1,
        "first_row": "1 N bad GLY N", "reason": "invalid residue number"}


def test_combined_readings_keep_each_unread_source():
    read = Reading({})
    read.skip("metadata", "bad", "invalid", file="sidecar.json")
    read.skip("metadata", "bad", "invalid", file="other.json")
    assert [f.details["file"] for f in read.findings("run.tpr")] == [
        "sidecar.json", "other.json"]
    assert [f.details["count"] for f in read.findings("run.tpr")] == [1, 1]
