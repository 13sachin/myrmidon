from pathlib import Path

import pytest

from myrmidon.engines.gromacs.topology_graph import read_topology_graph

# Recorded grompp output; mutations below exercise the reader's refusal boundary.
SOURCE = (Path(__file__).parents[3] / "fixtures/gromacs/grompp_pp_two_acetones.top").read_text()
BOND = "    2     5     1  1.0920e-01  2.8225e+05"


def test_graph_expands_actual_molecule_order_and_constraints():
    result = read_topology_graph(SOURCE.replace("ACT 2\nSOL 2", "ACT 1\nSOL 2\nACT 1"))
    assert not result.unread
    assert len(result.value.names) == 26
    assert result.value.names[10:16] == ("OW", "HW1", "HW2", "OW", "HW1", "HW2")
    assert result.value.names[16:] == result.value.names[:10]
    first = {(2, 5), (2, 6), (2, 7), (3, 8), (3, 9), (3, 10), (1, 2), (1, 3), (1, 4)}
    assert result.value.edges == first | {(a + 16, b + 16) for a, b in first} | {
        (11, 12), (11, 13), (14, 15), (14, 16)}
    assert result.value.charges[10:16] == (-.82, .41, .41, -.82, .41, .41)


@pytest.mark.parametrize("old,new,section", [
    (BOND, "2 5 99", "bonds"),
    (BOND, "2 11 1", "bonds"),
    (BOND, "2 2 1", "bonds"),
    (BOND, "unread", "bonds"),
    (BOND, "#ifdef X\n2 5 1\n#endif", "connectivity"),
    ("[ bonds ]", "[ virtual_sites2 ]", "virtual_sites2"),
    ("1       1       0.1     0.16330", "1 9 .1 .16", "settles"),
    ("     2        c3", "     1        c3", "atoms"),
    ("SOL 2", "MISSING 2", "molecules"),
    ("SOL 2", "SOL unread", "molecules"),
    ("[ bonds ]", "[ intermolecular_interactions ]\n[ bonds ]", "connectivity"),
])
def test_graph_never_silently_omits_unread_source_connectivity(old, new, section):
    assert old in SOURCE
    result = read_topology_graph(SOURCE.replace(old, new))
    assert result.value is None
    assert section in {u.section for u in result.unread}
