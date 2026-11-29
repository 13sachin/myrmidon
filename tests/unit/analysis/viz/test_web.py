"""A scene as a page that turns it offline (analysis/viz/web.py)."""

import json
import re

from myrmidon.analysis.viz.scene import ModelEntry, SceneRevision
from myrmidon.analysis.viz.web import write_interactive_scene

#: a ligand of two atoms, a residue beside it, and one far from both
ATOMS = """\
ATOM      1  C1  LIG A   1       0.000   0.000   0.000  1.00  0.00           C
ATOM      2  N1  LIG A   1       1.400   0.000   0.000  1.00  0.00           N
ATOM      3  OG  SER A   2       3.000   0.000   0.000  1.00  0.00           O
ATOM      4  CB  SER A   2       4.400   0.000   0.000  1.00  0.00           C
ATOM      5  CA  ALA A   3      30.000   0.000   0.000  1.00  0.00           C
END
"""


def test_interactive_scene_is_offline_self_contained(tmp_path):
    (tmp_path / "a.ent").write_text(ATOMS)
    (tmp_path / "bonds.json").write_text(json.dumps([[1, 2], [3, 4], [4, 5]]))
    scene = SceneRevision(scene_id="scene_001", backend="vmd", bonds="bonds.json",
                          spans={"focus": [(1, 2)]},
                          models=[ModelEntry(id="0", path="a.ent", sha256="0" * 64)])

    page, tcl, cxc = write_interactive_scene(scene, tmp_path, tmp_path)
    text = page.read_text()
    data = json.loads(re.search(r'<script id="scene" type="application/json">(.*?)</script>',
                                text, re.S).group(1))

    # the focus and the residue within the shell of it; the bond to the atom left out is too
    assert (re.findall(r"https?:|//|src=|href=|import\b|fetch\(", text), len(text) < 1_000_000,
            data["frames"][0]["xyz"], data["focus"], data["bonds"],
            tcl.is_file(), cxc.is_file()) == (
        [], True, [[0.0, 0.0, 0.0], [1.4, 0.0, 0.0], [3.0, 0.0, 0.0], [4.4, 0.0, 0.0]],
        [True, True, False, False], [[0, 1], [2, 3]], True, True)
