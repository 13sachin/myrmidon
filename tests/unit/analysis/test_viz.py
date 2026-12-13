"""The viewer (analysis/viz): the camera framed on a focus, the frames a scene is drawn
from, a scene's revisions, each renderer told a revision (VMD and POV-Ray answering with the
markers the script prints and an image a view; a ChimeraX session answering each command),
the sheet of its views, the page that turns it offline, and the steps that drive them."""

import hashlib
import io
import json
import re
import shlex
from pathlib import Path

import numpy as np
import pytest
from tests.conftest import planted_system, prepare_and_run, wait_for, write_study

from myrmidon.analysis.viz.camera import CameraPose, auto_frame_camera
from myrmidon.analysis.viz.chimerax import ChimeraXBackend, CommandResult, VizSession
from myrmidon.analysis.viz.composite import (
    INLINE_BYTE_CAP,
    PanelManifest,
    stitch_contact_sheet,
)
from myrmidon.analysis.viz.export import SceneExportError, export_scene_frames
from myrmidon.analysis.viz.scene import ModelEntry, SceneRevision, latest_scene, new_scene_id
from myrmidon.analysis.viz.session import (
    VizCommandRequest,
    VizOpenRequest,
    open_viz,
    run_viz_command,
)
from myrmidon.analysis.viz.vmd import VmdBackend
from myrmidon.analysis.viz.web import write_interactive_scene
from myrmidon.core.artifacts import ArtifactRef
from myrmidon.core.manifest import Component, Correspondence, Manifest, TemplateAtom
from myrmidon.core.provenance import ProvenanceEvent
from myrmidon.engines.discovery import EngineInfo
from myrmidon.execution.jobs import JobStatusRequest, existing_jobstore, job_status_of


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


mda = pytest.importorskip("MDAnalysis")

#: a three-atom protein and a two-atom ligand in a 30 Å box
SOLUTE_TOPOLOGY = """\
[ moleculetype ]
Protein 3
[ atoms ]
1 CT 1 ALA N  1  0.0 14.01
2 CT 1 ALA CA 2  0.1 12.01
3 CT 1 ALA CB 3 -0.1 12.01
[ moleculetype ]
JZ4 3
[ atoms ]
1 CT 1 JZ4 C1 1  0.05 12.01
2 CT 1 JZ4 C2 2 -0.05 12.01
[ system ]
complex
[ molecules ]
Protein 1
JZ4 1
"""
SOLUTE_STRUCTURE = ("complex\n    5\n"
             "    1ALA      N    1   1.000   1.100   1.000\n"
             "    1ALA     CA    2   1.000   1.000   1.000\n"
             "    1ALA     CB    3   1.100   1.000   1.000\n"
             "    2JZ4     C1    4   1.500   1.000   1.000\n"
             "    2JZ4     C2    5   1.600   1.000   1.000\n"
             "   3.00000   3.00000   3.00000\n")
#: the same atoms with their bonds, as trjconv -conect writes them
SOLUTE_BONDED = """\
CRYST1   30.000   30.000   30.000  90.00  90.00  90.00 P 1           1
ATOM      1  N   ALA     1      10.000  11.000  10.000  1.00  0.00
ATOM      2  CA  ALA     1      10.000  10.000  10.000  1.00  0.00
ATOM      3  CB  ALA     1      11.000  10.000  10.000  1.00  0.00
ATOM      4  C1  JZ4     2      15.000  10.000  10.000  1.00  0.00
ATOM      5  C2  JZ4     2      16.000  10.000  10.000  1.00  0.00
CONECT    1    2
CONECT    2    3
CONECT    4    5
END
"""
SOLUTE_START = np.array([[10.0, 11, 10], [10, 10, 10], [11, 10, 10], [15, 10, 10], [16, 10, 10]])
QUARTER_TURN = np.array([[0.0, 1, 0], [-1, 0, 0], [0, 0, 1]])


def _solute_manifest() -> Manifest:
    atoms = {"Protein": [("N", "ALA"), ("CA", "ALA"), ("CB", "ALA")],
             "JZ4": [("C1", "JZ4"), ("C2", "JZ4")]}
    return Manifest(
        n_atoms=5, closure_verified=True,
        templates={m: [TemplateAtom(name=n, resname=r, resnr=1, charge=0.0) for n, r in rows]
                   for m, rows in atoms.items()},
        components=[Component(id="Protein#1", molecule="Protein", kind="protein", index=1,
                              start=1, atoms_per_copy=3, charge=0.0),
                    Component(id="JZ4#1", molecule="JZ4", kind="ligand", index=1, start=4,
                              atoms_per_copy=2, charge=0.0)],
        groups={"protein": ["Protein#1"], "ligand": ["JZ4#1"]},
        correspondence={"structure": Correspondence(status="verified"),
                        "deposit": Correspondence(status="absent")})


def _planted_solute_run(ctx, structure: str) -> None:
    """A collected run of ``nvt`` on the ledger: the frame it started from, then the complex
    turned and moved, its ligand one box away and split across the boundary."""
    ws = ctx.workspace
    stage = ws.stage("nvt")
    (stage / "nvt.gro").write_text(ws.resolve(structure).read_text())
    (stage / "nvt.tpr").write_text("a run input newer than the reader knows\n")
    moved = SOLUTE_START @ QUARTER_TURN.T + [3.0, 22.0, 1.0]
    moved[3:] += [0.0, 30.0, 0.0]
    moved[4] -= [30.0, 0.0, 0.0]
    u = mda.Universe(str(stage / "nvt.gro"))
    with mda.Writer(str(stage / "nvt.trr"), n_atoms=5) as writer:
        for time, positions in enumerate((SOLUTE_START, moved)):
            u.atoms.positions = positions
            u.trajectory.ts.time = float(time)
            writer.write(u.atoms)

    def ref(name, role):
        return ArtifactRef.from_path(stage / name, role, root=ws.root)

    submitted = ws.ledger.append(ProvenanceEvent(
        tool="stage_run", params={"stage": "nvt"}, knowledge_refs=["stage:nvt"],
        inputs=[ref("nvt.tpr", "tpr")]))
    ws.ledger.append(ProvenanceEvent(
        tool="job_status", knowledge_refs=[f"collects:{submitted}"],
        outputs=[ref("nvt.gro", "structure"), ref("nvt.trr", "trajectory")]))
    ctx.process.answer("gromacs", "trjconv", writes={"-o": SOLUTE_BONDED})


def test_export_resolves_manifest_spans_and_explicit_bonds(ws_ctx):
    files = planted_system(ws_ctx, _solute_manifest(), SOLUTE_TOPOLOGY, SOLUTE_STRUCTURE)
    assert write_study(ws_ctx, {"system_files": [
        {"path": files[kind], "kind": kind} for kind in ("structure", "topology")]}).ok
    _planted_solute_run(ws_ctx, files["structure"])
    root = ws_ctx.workspace.root

    out = export_scene_frames(ws_ctx, stage="nvt",
                              selections={"align_on": "protein", "focus": "ligand"})
    written = [mda.Universe(str(root / f.path)).atoms.positions for f in out.frames]

    # both frames show the complex whole, the protein at the box's centre, as the first has it
    shown = SOLUTE_START - SOLUTE_START[:3].mean(axis=0) + 15.0
    assert (out.spans, json.loads((root / out.bonds).read_text()), out.alignment,
            [(f.frame, f.time_ps) for f in out.frames], out.n_atoms,
            sorted(a.role for a in out.read),
            [bool(np.allclose(w, shown, atol=2e-3)) for w in written]) == (
        {"align_on": [(1, 3)], "focus": [(4, 5)]}, [[1, 2], [2, 3], [4, 5]], "kabsch",
        [(0, 0.0), (1, 1.0)], 5, ["structure", "trajectory"], [True, True])
    with pytest.raises(SceneExportError) as refused:
        export_scene_frames(ws_ctx, stage="nvt", selections={"focus": "pocket"})
    assert (refused.value.finding.id, "ligand" in refused.value.finding.details["candidates"]
            ) == ("VIZ_SELECTION_UNRESOLVED", True)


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


def test_vmd_compiler_emits_camera_and_explicit_bonds(ws_ctx, engine):
    ws = ws_ctx.workspace
    stage = ws.stage("viz")
    ws_ctx.engines.update(vmd=EngineInfo(name="vmd", path="vmd", available=True),
                          povray=EngineInfo(name="povray", path="povray", available=True))
    (stage / "bonds.json").write_text(json.dumps([[1, 2], [2, 3], [4, 5]]))
    scene = SceneRevision(
        scene_id="scene_001", backend="vmd", bonds=ws.relpath(stage / "bonds.json"),
        models=[ModelEntry(id="", path=ws.relpath(stage / "a.ent"), sha256="0" * 64)],
        poses=[CameraPose(name="front", center=(1.0, 2.0, 3.0), half_width_angstrom=10.0,
                          rotation=((0.0, 1.0, 0.0), (-1.0, 0.0, 0.0), (0.0, 0.0, 1.0)))])
    # VMD gave the model another id than its place in the script
    engine.answer("vmd", stdout="VIZ_MODEL 0 7\n",
                  writes={"s.front.pov": "camera {\n  orthographic\n  up <0, 3, 0>\n}\n"})
    engine.answer("povray", writes={"s.front.png": "image"})

    drawn, images = VmdBackend().render_scene(ws_ctx, scene, stage / "s", width=800, height=600)
    script = (stage / "s.tcl").read_text().splitlines()
    engine.answer("vmd", stdout="VIZ_COMMAND_FAILED 3 invalid command name\n")
    ran = VmdBackend().run_raw_commands(
        ws_ctx, scene.amended(commands=["color a", "color b"]), ["color c", "nonsense", "x"])

    assert ([m.id for m in drawn.models], images, ran,
            (stage / "s.front.pov").read_text().splitlines()[2],
            [a for e, a, _ in engine.calls if e == "povray"][0][1:5],
            {
                f"set model(0) [mol new {{{stage / 'a.ent'}}} autobonds off waitfor all]",
                "set bonds {{1} {0 2} {1} {4} {3}}",
                "  molinfo $m set center_matrix [list [transoffset {-1.00000 -2.00000 -3.00000}]]",
                "  molinfo $m set rotate_matrix [list {{0.0000000 1.0000000 0.0000000 0.0000000}"
                " {-1.0000000 0.0000000 0.0000000 0.0000000} {0.0000000 0.0000000 1.0000000"
                " 0.0000000} {0.0000000 0.0000000 0.0000000 1.0000000}}]",
                # 10 Å across half the image: one scaled unit
                "  molinfo $m set scale_matrix [list {{0.1000000 0.0000000 0.0000000 0.0000000}"
                " {0.0000000 0.1000000 0.0000000 0.0000000} {0.0000000 0.0000000 0.1000000"
                " 0.0000000} {0.0000000 0.0000000 0.0000000 1.0000000}}]",
                f"render POV3 {{{stage / 's.front.pov'}}} true"} <= set(script)) == (
        ["7"], [stage / "s.front.png"], (1, "invalid command name"), "  angle 28.0725",
        ["+Is.front.pov", "+Os.front.png", "+W800", "+H600"], True)


class _Session:
    """Lists the models opened so far under the ids it was told to give them, logging for a
    file what ``logs`` holds under its name; a ``save`` writes the image it names."""

    def __init__(self, ids, logs=None, image: bytes = b"image"):
        self.ids, self.opened, self.commands = list(ids), [], []
        self.logs, self.image = logs or {}, image

    def run(self, command: str, timeout: float = 120) -> CommandResult:
        self.commands.append(command)
        words = shlex.split(command)
        notes = []
        if words[0] == "open":
            self.opened.append(self.ids.pop(0))
            notes = [self.logs.get(Path(words[1]).name, "")]
        if words[0] == "save":
            Path(words[1]).write_bytes(self.image)
        listed = [[{"spec": spec} for spec in self.opened]] if command == "info models" else []
        return CommandResult(command, True, None, notes, [], listed)


def test_chimerax_parses_returned_model_ids_and_camera(ws_ctx, monkeypatch):
    ws = ws_ctx.workspace
    stage = ws.stage("viz")
    ws_ctx.engines["chimerax"] = EngineInfo(name="chimerax", path="chimerax", available=True)
    session = _Session(["#2", "#5"])  # ChimeraX numbers a model as it will, not by count
    monkeypatch.setattr(VizSession, "ensure", classmethod(lambda cls, b, d: (session, True)))
    scene = SceneRevision(
        scene_id="scene_001", backend="chimerax",
        models=[ModelEntry(id="", path=ws.relpath(stage / name), sha256="0" * 64)
                for name in ("a.ent", "b.ent")],
        poses=[CameraPose(name="front", center=(1.0, 2.0, 3.0), half_width_angstrom=10.0,
                          rotation=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)))])

    drawn, images = ChimeraXBackend().render_scene(ws_ctx, scene, stage / "s", width=800,
                                                   height=600)

    # the camera's axes are the pose's, its position 4 half-widths out along the view axis
    assert ([m.id for m in drawn.models], images,
            "view matrix camera 1.000000,0.000000,0.000000,1.000000,0.000000,1.000000,"
            "0.000000,2.000000,0.000000,0.000000,1.000000,43.000000" in session.commands,
            "hide #5 cartoons; color #5 cyan target a" in session.commands) == (
        ["#2", "#5"], [stage / "s.front.png"], True, True)


def test_large_system_prefers_vmd_and_chimerax_replaces_overlays(ws_ctx, engine, monkeypatch):
    """A system past the serials ChimeraX reads atoms by is VMD's to open, and refused
    where VMD is not found; an opened scene stays with its renderer. In ChimeraX, a volume
    that replaces another closes the model the first was opened as, and one left as it is
    keeps its id. A figure's supersampling reaches POV-Ray."""
    from myrmidon.analysis.viz.backend import MAX_SERIAL, VizRenderError, select_backend
    from myrmidon.analysis.viz.scene import VolumeOverlay

    ws = ws_ctx.workspace
    stage = ws.stage("viz")
    both = {name: EngineInfo(name=name, path=name, available=True)
            for name in ("chimerax", "vmd", "povray")}
    ws_ctx.engines.update(both)
    scene = SceneRevision(scene_id="scene_001", backend="chimerax", models=[
        ModelEntry(id="", path=ws.relpath(stage / "a.ent"), sha256="0" * 64)])
    chosen = [select_backend(ws_ctx, n_atoms=n).name for n in (MAX_SERIAL, MAX_SERIAL + 1)]
    chosen.append(select_backend(
        ws_ctx, scene.model_copy(update={"backend": "vmd"}), n_atoms=10).name)
    ws_ctx.engines["vmd"] = EngineInfo(name="vmd")
    with pytest.raises(VizRenderError):
        select_backend(ws_ctx, n_atoms=MAX_SERIAL + 1)

    session = _Session(["#1", "#2", "#3"])
    monkeypatch.setattr(VizSession, "ensure", classmethod(lambda cls, b, d: (session, False)))

    def drawn(held, revision, grid):
        return ChimeraXBackend(held).render_scene(ws_ctx, revision.model_copy(update={
            "volume": VolumeOverlay(path=grid, sha256=grid, isovalues=[0.05])}),
            stage / f"r{revision.revision}", width=800, height=600)[0]

    first = drawn(None, scene, "a.cube")
    kept = drawn(first, first.amended(), "a.cube")
    replaced = drawn(kept, kept.amended(), "b.cube")

    ws_ctx.engines.update(both)
    engine.answer("vmd", stdout="VIZ_MODEL 0 0\n")
    engine.answer("povray", writes={"figure.png": "image"})
    VmdBackend().render_scene(ws_ctx, scene, stage / "figure", width=800, height=600,
                              supersample=12)

    assert (chosen, [r.volume.id for r in (first, kept, replaced)],
            [c for c in session.commands if c.startswith(("open", "close #"))],
            [a for e, a, _ in engine.calls if e == "povray"][0][7:9]) == (
        ["chimerax", "vmd", "vmd"], ["#2", "#2", "#3"],
        [f'open "{stage / "a.ent"}"', f'open "{ws.root / "a.cube"}"', "close #2",
         f'open "{ws.root / "b.cube"}"'], ["+A0.1", "+R9"])


Image = pytest.importorskip("PIL.Image")


def test_contact_sheet_respects_inline_byte_cap_and_panel_manifest(tmp_path):
    """Three tiles of noise, which no compression shrinks: the sheet is scaled down to fit,
    and its manifest says where each tile is and what it shows."""
    rng = np.random.default_rng(0)
    tiles = []
    for name in ("overview", "front", "side"):
        Image.fromarray(rng.integers(0, 255, (540, 720, 3), dtype=np.uint8)).save(
            tmp_path / f"{name}.png")
        tiles.append((name, tmp_path / f"{name}.png"))
    front = CameraPose(name="front", center=(0.0, 0.0, 0.0), half_width_angstrom=8.0,
                       rotation=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)))
    scene = SceneRevision(
        scene_id="scene_001", revision=2, backend="vmd", alignment="kabsch", poses=[front],
        models=[ModelEntry(id="0", path="viz/a.ent", sha256="0" * 64, source="nvt@e1",
                           frame=4, time_ps=8.0)])

    manifest = stitch_contact_sheet(tiles, tmp_path / "sheet.png", scene)
    sheet = (tmp_path / "sheet.png").read_bytes()
    width, height = Image.open(tmp_path / "sheet.png").size

    assert (len(sheet) <= INLINE_BYTE_CAP, manifest.size_bytes, manifest.sha256,
            [(t.label, t.pose) for t in manifest.tiles],
            all(x + w <= width and y + h <= height for x, y, w, h in
                (t.box for t in manifest.tiles)),
            (manifest.scene_id, manifest.revision, manifest.alignment,
             manifest.models[0].source, manifest.models[0].frame),
            PanelManifest.model_validate_json((tmp_path / "sheet.panel.json").read_text())) == (
        True, len(sheet), hashlib.sha256(sheet).hexdigest(),
        [("overview", None), ("front", front), ("side", None)], True,
        ("scene_001", 2, "kabsch", "nvt@e1", 4), manifest)


#: a ligand of two atoms, a residue beside it, and one far from both
POCKET_ATOMS = """\
ATOM      1  C1  LIG A   1       0.000   0.000   0.000  1.00  0.00           C
ATOM      2  N1  LIG A   1       1.400   0.000   0.000  1.00  0.00           N
ATOM      3  OG  SER A   2       3.000   0.000   0.000  1.00  0.00           O
ATOM      4  CB  SER A   2       4.400   0.000   0.000  1.00  0.00           C
ATOM      5  CA  ALA A   3      30.000   0.000   0.000  1.00  0.00           C
END
"""


def test_interactive_scene_is_offline_self_contained(tmp_path):
    (tmp_path / "a.ent").write_text(POCKET_ATOMS)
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


#: the complex of tests/conftest.py with its bonds, as trjconv -conect writes them
BONDED = """\
CRYST1   30.000   30.000   30.000  90.00  90.00  90.00 P 1           1
ATOM      1  CA  ALA     1      10.000  10.000  10.000  1.00  0.00
ATOM      2  CB  ALA     1      11.000  10.000  10.000  1.00  0.00
ATOM      3  C1  JZ4     2      15.000  10.000  10.000  1.00  0.00
ATOM      4  C2  JZ4     2      16.000  10.000  10.000  1.00  0.00
CONECT    1    2
CONECT    3    4
END
"""


def test_viz_open_focus_and_expected_revision(ws_ctx, engine, nvt_system, tmp_path):
    _, run = prepare_and_run(ws_ctx, "nvt", {"structure": nvt_system["structure"]})
    wait_for(ws_ctx, run.job_id)
    ws = ws_ctx.workspace
    attempt = existing_jobstore(ws).get(run.job_id).spec.cwd.relative_to(ws.root)
    expected = [("structure", str(attempt / "nvt.gro")), ("trajectory", str(attempt / "nvt.xtc"))]
    collected = {(a.role, a.path): a.sha256 for a in job_status_of(
        ws_ctx, JobStatusRequest(job_id=run.job_id)).artifacts}
    unseen = open_viz(ws_ctx, VizOpenRequest(stage="nvt", focus="ligand"))

    ws_ctx.engines.update(vmd=EngineInfo(name="vmd", path="vmd", available=True),
                          povray=EngineInfo(name="povray", path="povray", available=True))
    Image.fromarray(np.full((54, 72, 3), 200, dtype=np.uint8)).save(tmp_path / "tile.png")
    engine.answer("gromacs", "trjconv", writes={"-o": BONDED})
    engine.answer("vmd", stdout="VIZ_MODEL 0 0\n")
    engine.answer("povray", writes={f"scene_001.r{revision}.{view}.png": tmp_path / "tile.png"
                                    for revision in (0, 1)
                                    for view in ("overview", "front", "side")})
    opened = open_viz(ws_ctx, VizOpenRequest(stage="nvt", focus="ligand"))
    stale = run_viz_command(ws_ctx, VizCommandRequest(expected_revision=4, preset="paper"))
    styled = run_viz_command(ws_ctx, VizCommandRequest(expected_revision=0, preset="paper"))

    # the frames are read from the structure and the compressed trajectory the run left
    assert (unseen.error.code, opened.ok, opened.revision, opened.spans,
            {(a.role, a.path): a.sha256 for a in opened.inputs},
            sorted({a.role for a in opened.artifacts}),
            stale.error.code, stale.scene["revision"],
            (styled.ok, styled.revision, styled.verified)) == (
        "VIZ_RENDERER_UNAVAILABLE", True, 0, {"focus": [(3, 4)]},
        {key: collected[key] for key in expected},
        ["bonds", "panel", "panel_manifest", "scene", "snapshot", "structure"],
        "VIZ_SCENE_REVISION_STALE", 0, (True, 1, True))


#: what ChimeraX 1.12 logs opening a map no level was asked for
OPENED_MAP = ("Opened m.mrc as #9, grid size 24,24,24, pixel 1, shown at level 1.1, step 1, "
              "values float32\n")


@pytest.mark.parametrize(("volume", "spans", "commands", "levels"), [
    # moved by its shift, nm as ChimeraX's Å; contoured where asked; zoned to the focus
    ({"isovalues": [1.47], "density_shift_nm": (-1.5, 2.0, -0.25),
      "density_zone_angstrom": 5.0}, {"focus": [(1, 2)]},
     ["view matrix models #9,1,0,0,-15.0000,0,1,0,20.0000,0,0,1,-2.5000",
      "volume #9 step 1 level 1.47 style mesh color steelblue transparency 0.35",
      "volume zone #9 nearAtoms vizfocus range 5"], [1.47]),
    # no level asked: the one ChimeraX chose is read and held; no focus: zoned to the first model
    ({"density_style": "surface", "density_zone_angstrom": 4.5}, {},
     ["volume #9 step 1 level 1.1 style surface color steelblue transparency 0.65",
      "volume zone #9 nearAtoms #4 range 4.5"], [1.1]),
    # a grid at two isovalues, where its file places it
    ({"isovalues": [0.05, -0.05]}, {},
     ["volume #9 step 1 level 0.05 level -0.05 style mesh color steelblue transparency 0.35"],
     [0.05, -0.05]),
])
def test_chimerax_draws_a_volume_under_the_id_it_gave(ws_ctx, monkeypatch, volume, spans,
                                                      commands, levels):
    from myrmidon.analysis.viz.scene import VolumeOverlay

    stage = ws_ctx.workspace.stage("viz")
    ws_ctx.engines["chimerax"] = EngineInfo(name="chimerax", path="chimerax", available=True)
    session = _Session(["#4", "#7", "#9"], {"m.mrc": OPENED_MAP})  # two models, then the map
    monkeypatch.setattr(VizSession, "ensure", classmethod(lambda cls, b, d: (session, True)))
    scene = SceneRevision(
        scene_id="scene_001", backend="chimerax", spans=spans,
        models=[ModelEntry(id="", path=name, sha256="0" * 64) for name in ("a.ent", "b.ent")],
        volume=VolumeOverlay(path="m.mrc", sha256="0" * 64, **volume))

    drawn, _ = ChimeraXBackend().render_scene(ws_ctx, scene, stage / "s", width=800, height=600)

    assert ([c for c in session.commands if "#9" in c], drawn.volume.id,
            drawn.volume.isovalues) == (commands, "#9", levels)


def test_interactive_scripts_shift_a_volume_or_leave_it_out(tmp_path):
    """ChimeraX's script moves the map as the scene does, under the id a session that opened
    only the scene's models gives it next; VMD's, which moves no volume, does not draw it."""
    from myrmidon.analysis.viz.scene import VolumeOverlay

    (tmp_path / "a.ent").write_text(POCKET_ATOMS)
    scene = SceneRevision(
        scene_id="scene_001", backend="chimerax",
        models=[ModelEntry(id="#5", path="a.ent", sha256="0" * 64)],
        volume=VolumeOverlay(id="#8", path="m.mrc", sha256="0" * 64, isovalues=[1.47],
                             density_shift_nm=(0.9, -0.7, 0.8)))

    _, tcl, cxc = write_interactive_scene(scene, tmp_path, tmp_path)

    assert (cxc.read_text().splitlines()[-3:], "m.mrc" in tcl.read_text()) == (
        [f'open "{tmp_path / "m.mrc"}"',
         "view matrix models #2,1,0,0,9.0000,0,1,0,-7.0000,0,0,1,8.0000",
         "volume #2 step 1 level 1.47 style mesh color steelblue transparency 0.35"], False)


def _tile() -> bytes:
    held = io.BytesIO()
    Image.new("RGB", (72, 54), "white").save(held, "PNG")
    return held.getvalue()


@pytest.mark.parametrize("under_read_root", [False, True])
def test_viz_open_records_the_density_map_it_drew(ws_ctx, monkeypatch, tmp_path,
                                                  under_read_root):
    """A map in the study, and one under a root the session may read: the revision written
    and the result name the file, its hash, the id ChimeraX gave it and how it was drawn."""
    ws = ws_ctx.workspace
    (ws.stage("input") / "a.pdb").write_text(POCKET_ATOMS)
    ws_ctx.config.sandbox.read = [str(tmp_path)]
    held = (tmp_path if under_read_root else ws.stage("input")) / "m.mrc"
    held.write_bytes(b"a map")
    name = str(held) if under_read_root else ws.relpath(held)
    ws_ctx.engines["chimerax"] = EngineInfo(name="chimerax", path="chimerax", available=True)
    session = _Session(["#4", "#9"], image=_tile())
    monkeypatch.setattr(VizSession, "ensure", classmethod(lambda cls, b, d: (session, True)))

    opened = open_viz(ws_ctx, VizOpenRequest(
        structure="01_input/a.pdb", density_map=name, contour_level=1.47,
        density_style="surface", density_shift_nm=[0.9, -0.7, 0.8], density_zone_angstrom=5.0))

    drawn = {"id": "#9", "path": name, "sha256": hashlib.sha256(b"a map").hexdigest(),
             "isovalues": [1.47], "density_style": "surface",
             "density_shift_nm": [0.9, -0.7, 0.8], "density_zone_angstrom": 5.0}
    assert (opened.ok, opened.volume, latest_scene(ws.stage("viz")).volume.model_dump(mode="json"),
            {(a.path, a.sha256) for a in opened.inputs if a.role == "density_map"}) == (
        True, drawn, drawn, {(name, drawn["sha256"])})


@pytest.mark.parametrize(("renderer", "density_map", "code"), [
    ("vmd", "01_input/m.mrc", "VIZ_VOLUME_UNSUPPORTED"),  # VMD shifts and zones no map
    ("chimerax", "../../m.mrc", "ACCESS_OUTSIDE_SESSION"),  # under no root the session reads
])
def test_viz_open_density_map_refusals(ws_ctx, renderer, density_map, code):
    inp = ws_ctx.workspace.stage("input")
    (inp / "a.pdb").write_text(POCKET_ATOMS)
    (inp / "m.mrc").write_bytes(b"a map")
    (ws_ctx.workspace.root.parent / "m.mrc").write_bytes(b"a map")
    ws_ctx.engines.clear()
    ws_ctx.engines.update({name: EngineInfo(name=name, path=name, available=True)
                           for name in ("viz", renderer)})

    obs = open_viz(ws_ctx, VizOpenRequest(structure="01_input/a.pdb", density_map=density_map))

    assert (obs.ok, obs.error.code) == (False, code)
