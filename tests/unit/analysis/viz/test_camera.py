"""The camera framed on a focal group of atoms (analysis/viz/camera.py)."""

import numpy as np

from myrmidon.analysis.viz.camera import auto_frame_camera


def test_auto_frame_camera_selects_open_hemisphere_and_occluders():
    """A flat ligand, long in y and short in x, lies in the plane z = 0. One two-atom residue
    and a hydrogen stand above it; a wall of three residues stands below. The view is taken
    from above, the side with fewer heavy atoms, and names the residue left there whole."""
    ligand = [(x, y, 0.0) for x in (-1.0, 1.0) for y in (-4.0, 0.0, 4.0)]
    above = [(0.0, 0.0, 6.0), (0.5, 0.0, 7.0), (0.0, 0.5, 5.0)]  # the last a hydrogen
    below = [(x, 0.0, -6.0) for x in (-2.0, -1.0, 0.0, 1.0, 2.0, 2.5)]
    far = [(30.0, 0.0, 6.0)]  # above, outside the cylinder the ligand fills
    coords = np.array(ligand + above + below + far)
    residue_of = np.array([1] * 6 + [2, 2, 3] + [4, 4, 5, 5, 6, 6] + [7])
    heavy = np.ones(len(coords), dtype=bool)
    heavy[8] = False

    pose = auto_frame_camera(coords, [1, 2, 3, 4, 5, 6], residue_of, heavy)
    rotation = np.array(pose.rotation)
    side = np.array(pose.turned(90.0, "side").rotation)

    # the long axis across the screen, the short one up it, and the viewer above the plane
    assert (np.abs(rotation).round(6).tolist(), rotation[2].round(6).tolist(),
            round(float(np.linalg.det(rotation)), 6), pose.center, pose.occluder_spans,
            pose.foreground_atoms, pose.behind_atoms) == (
        [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], [0.0, 0.0, 1.0], 1.0,
        (0.0, 0.0, 0.0), ((7, 8),), 2, 6)
    # the side view looks along the front view's horizontal: its depth axis is the front's -X
    assert (np.allclose(side[2], -rotation[0]), np.allclose(side[1], rotation[1]),
            round(float(np.linalg.det(side)), 6)) == (True, True, 1.0)
