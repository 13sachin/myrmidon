import json

from myrmidon.engines.reading import Reading, Unread
from myrmidon.engines.structure import PdbAtom, write_instances


def test_ligand_sidecar_keeps_unread_valence_evidence(tmp_path):
    atom = PdbAtom(record="HETATM", serial=1, name="C", altloc="", resname="LIG",
                   chain="A", resseq=1, icode="", element="C")
    result = Reading(None, [Unread("valence_form", 1, "row", "conversion failed")])
    records = write_instances(tmp_path, [[atom]], [], {}, "deposit.pdb",
                              valence=lambda path, entry: result)
    sidecar = json.loads((tmp_path / (records[0]["file"] + ".myrmidon.json")).read_text())
    assert sidecar["findings"][0]["details"] == {
        "file": "LIG_A1.pdb", "section": "valence_form", "count": 1,
        "first_row": "row", "reason": "conversion failed"}


def test_residue_map_keeps_valid_labels_and_unread_entries(tmp_path):
    from myrmidon.engines.structure import RESIDUE_MAP_FILE, load_residue_map

    path = tmp_path / RESIDUE_MAP_FILE
    path.parent.mkdir()
    path.write_text('{"1": "A:ALA184A", "bad": "A:GLY188A", "2": null}')
    read = load_residue_map(tmp_path)
    assert read.value == {1: "A:ALA184A"}
    assert len(read.unread) == 2
    assert all(f.details["file"] == str(path) for f in read.findings("map"))


def test_malformed_residue_map_is_distinct_from_absent_map(tmp_path):
    from myrmidon.engines.structure import RESIDUE_MAP_FILE, load_residue_map

    assert not load_residue_map(tmp_path).unread
    path = tmp_path / RESIDUE_MAP_FILE
    path.parent.mkdir()
    for text in ["{", "[]"]:
        path.write_text(text)
        read = load_residue_map(tmp_path)
        assert read.value == {}
        assert read.unread


def test_structure_metadata_failure_preserves_read_evidence(tmp_path, monkeypatch):
    import gemmi

    from myrmidon.engines.structure import read_structure_atoms

    path = tmp_path / "structure.pdb"
    path.write_text("END\n")

    def unread(*args):
        raise ValueError("invalid header")

    monkeypatch.setattr(gemmi, "read_structure", unread)
    read = read_structure_atoms(path)
    atoms, deposit = read.value
    assert atoms == []
    assert deposit.resolution_a is None
    assert read.unread[0].reason == "invalid header"
    assert read.findings(str(path))[0].details["file"] == str(path)


def test_pdb_reader_keeps_valid_atoms_and_reports_invalid_coordinates():
    from myrmidon.engines.structure import parse_pdb_atoms

    atom = PdbAtom(record="ATOM", serial=1, name="CA", altloc="", resname="ALA",
                   chain="A", resseq=184, icode="A", element="C", x=1, y=2, z=3)
    bad = atom.line[:30] + "     bad" + atom.line[38:]
    read = parse_pdb_atoms(atom.line + "\n" + bad)
    assert len(read.value[0]) == 1
    assert read.unread[0].first_row == bad
    assert "coordinate" in read.unread[0].reason


def test_pdb_reader_does_not_silently_drop_invalid_identifiers():
    from myrmidon.engines.structure import parse_pdb_atoms

    read = parse_pdb_atoms("ATOM    bad  CA  ALA A 184A      1.000   2.000   3.000")
    assert read.value[0] == []
    assert read.unread[0].section == "ATOM"


def test_numeric_fields_distinguish_absence_from_invalid_values():
    from myrmidon.engines.structure import _number

    assert _number("", None).value is None
    assert not _number("", None).unread
    for value in ["bad", "nan", "inf"]:
        read = _number(value, None)
        assert read.value is None
        assert read.unread[0].first_row == value
    assert _number("", 0, required=True).unread


def test_atom_count_distinguishes_empty_unread_and_unsupported(tmp_path):
    from myrmidon.engines.structure import atom_count

    source = tmp_path / "system.gro"
    source.write_text("empty\n0\n1 1 1\n")
    assert atom_count(source).value == 0
    assert not atom_count(source).unread
    source.write_text("bad\nnot a count\n")
    assert atom_count(source).value is None
    assert atom_count(source).unread[0].first_row == "not a count"
    unknown = tmp_path / "system.xyz"
    unknown.write_text("unsupported")
    assert "unsupported" in atom_count(unknown).unread[0].reason
    assert atom_count(tmp_path / "missing.pdb").unread


def test_partial_pdb_has_no_asserted_atom_count(tmp_path):
    from myrmidon.engines.structure import atom_count

    source = tmp_path / "system.pdb"
    source.write_text("ATOM    bad  CA  ALA A 184A      1.000   2.000   3.000")
    read = atom_count(source)
    assert read.value is None
    assert read.unread
