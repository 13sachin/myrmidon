from myrmidon.engines.mimic.layout import resolve_layout


def test_coupled_layout_keeps_unread_cell_and_cutoff():
    result = resolve_layout(8, {"cell_bohr": "invalid", "cutoff_ry": "invalid"})
    assert {f.details["section"] for f in result.findings} == {"cell_bohr", "cutoff_ry"}

