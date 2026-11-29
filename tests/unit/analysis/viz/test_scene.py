"""A viewer's scene as a chain of revisions (analysis/viz/scene.py)."""

import pytest

from myrmidon.analysis.viz.scene import SceneRevision, latest_scene, new_scene_id


def test_scene_revision_conflicts_and_partial_batches(tmp_path):
    """A scene opened, restyled, then given a raw batch whose third command failed: the
    two that ran make an unverified revision, later typed changes stay unverified, a change
    against an earlier revision is refused with the latest, and no revision is rewritten."""
    opened = SceneRevision(scene_id=new_scene_id(tmp_path), backend="vmd")
    styled = opened.amended(preset="paper")
    partial = styled.amended(commands=["color red", "show sticks"])
    restyled = partial.amended(preset="flat")
    for revision in (opened, styled, partial, restyled):
        revision.written(tmp_path)
    latest = latest_scene(tmp_path)
    stale = latest.conflict(1)

    assert ([(r.revision, r.parent_revision, r.verified) for r in (opened, styled, partial,
                                                                  restyled)],
            partial.commands, restyled.commands, latest == restyled,
            latest.conflict(None), latest.conflict(3),
            stale.error.code, stale.scene["revision"], new_scene_id(tmp_path)) == (
        [(0, None, True), (1, 0, True), (2, 1, False), (3, 2, False)],
        ["color red", "show sticks"], ["color red", "show sticks"], True, None, None,
        "VIZ_SCENE_REVISION_STALE", 3, "scene_002")
    with pytest.raises(FileExistsError):
        partial.written(tmp_path)
