import pytest

from myrmidon.engines.mimic.atom_mapping import qm_atom_order


@pytest.mark.parametrize("rows,unread", [
    (["2 9 1 2", "2 4 1 1"], False),
    (["2 9 1 1", "2 4 1 1"], True),
    (["2 9 1 2", "2 9 1 1"], True),
    (["2 11 1 2", "2 4 1 1"], True),
    (["3 9 1 2", "2 4 1 1"], True),
    (["2 9 1 2"], True),
    (["2 9 1 2", "2 4 1 1", "2 5 1 3"], True),
])
def test_overlaps_target_ids_are_a_complete_bijection(rows, unread):
    result = qm_atom_order({"MIMIC": ["PATHS", "1", "run", "OVERLAPS", "2", *rows]}, 2, 10)
    assert bool(result.unread) is unread
    assert result.value == ([] if unread else [4, 9])
