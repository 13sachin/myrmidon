"""A supplied input's execution edit preserves all scientific bytes, including unread syntax."""

import json
from hashlib import sha256

import pytest

from myrmidon.engines.mimic.launch import align_mimic_paths, paths_edit


@pytest.mark.parametrize("newline", [b"\n", b"\r\n"])
def test_the_paths_edit_preserves_every_other_byte(tmp_path, newline):
    content = newline.join([b"! supplied", b"&MIMIC", b" PATHS", b" 1", b" /old",
                            b"&END", b"&CPMD", b" UNKNOWN MODE", b"&END", b"&CPMD",
                            b" ! repeated scientific section is preserved", b"&END", b""])
    source = tmp_path / "source.inp"
    source.write_bytes(content)
    run = tmp_path / "run"
    run.mkdir()
    target, _ = align_mimic_paths(source, run, supplied=True,
                                 expected_sha256=sha256(content).hexdigest())
    assert source.read_bytes() == content
    assert target.read_bytes() == content.replace(b" /old", str(run).encode())
    record = json.loads(target.with_name(target.name + ".myrmidon.json").read_text())
    edit = record["execution_edit"]
    assert bytes.fromhex(edit["old_hex"]) == b" /old"
    assert content[edit["offset"]:edit["offset"] + 5] == b" /old"
    assert record["source_sha256"] == sha256(content).hexdigest()
    assert record["sha256"] == sha256(target.read_bytes()).hexdigest()


@pytest.mark.parametrize("content", [b"opaque", b"&MIMIC\nPATHS\n2\na\nb\n&END\n",
    b"&MIMIC\nPATHS\n1\na\nPATHS\n1\nb\n&END\n",
    b"&MIMIC\nPATHS\n1\na\n&END\n&MIMIC\n&END\n",
    b"&MIMIC\nPATHS\n1\n\n&END\n", b"&MIMIC\nPATHS\n1\na\n"])
def test_paths_edit_refuses_ambiguous_transport(tmp_path, content):
    with pytest.raises(ValueError, match="supplied"):
        paths_edit(content, tmp_path)
