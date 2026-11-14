"""Residue classifications are shared, source-bearing data."""

from myrmidon.knowledge import residues


def test_water_names_are_read_from_the_residue_data(tmp_path, monkeypatch):
    file = tmp_path / "residues.yaml"
    file.write_text("water: [NEW, wat]\n")
    monkeypatch.setattr(residues, "FILE", file)
    residues.water_names.cache_clear()
    try:
        assert residues.water_names() == frozenset({"NEW", "WAT"})
    finally:
        residues.water_names.cache_clear()
