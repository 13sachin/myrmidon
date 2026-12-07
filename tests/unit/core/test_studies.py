"""Where studies live: every study under the studies root is found, at any depth."""

import json

from myrmidon.core.studies import iter_workspaces
from myrmidon.core.workspace import META_FILENAME


def test_iter_workspaces_finds_nested_scratch_and_skips_sessions(tmp_path):
    root = tmp_path / "studies"
    for rel in ("alpha", "project/beta", "_scratch/tests/gamma", ".sessions/s1",
                "alpha/01_nvt/nested"):
        (root / rel).mkdir(parents=True)
        (root / rel / META_FILENAME).write_text(json.dumps({"format": 2}))
    (root / "tmp_stray").mkdir()
    (root / "linked").symlink_to(root / "project", target_is_directory=True)

    found = [p.relative_to(root).as_posix() for p in iter_workspaces(root)]

    assert found == ["_scratch/tests/gamma", "alpha", "project/beta"]
    assert list(iter_workspaces(tmp_path / "absent")) == []
