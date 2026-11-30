"""The viewer steps against real renderers: a recorded coupled run (tests/fixtures/mimic_stage:
benzamidinium in water, 1954 atoms, three frames) and a deposit with insertion codes, two
chains, a ligand and an ion (tests/fixtures/awkward_system), drawn by headless VMD and
POV-Ray, and by ChimeraX where it is installed. No simulation engine runs.
"""

import hashlib
import json
import re
import shutil
import struct
from pathlib import Path

import numpy as np
import pytest

from myrmidon.analysis.viz.composite import INLINE_BYTE_CAP, PanelManifest
from myrmidon.config import MyrmidonConfig
from myrmidon.core.artifacts import ArtifactRef
from myrmidon.core.manifest import Component, Correspondence, Manifest, TemplateAtom
from myrmidon.core.provenance import ProvenanceEvent
from myrmidon.core.tool import REGISTRY, ToolContext
from myrmidon.engines import process
from myrmidon.engines.discovery import EngineInfo, discover
from myrmidon.server.mcp_server import build_backend

mda = pytest.importorskip("MDAnalysis")

FIXTURES = Path(__file__).parent.parent / "fixtures"
DEPOSIT = FIXTURES / "awkward_system" / "1kli_excerpt.pdb"
#: the files' coordinates are written to 0.001 Å; a renderer holds them within this
TOLERANCE_ANGSTROM = 0.003

pytestmark = pytest.mark.timeout(600)


@pytest.fixture
def study(tmp_path):
    import myrmidon.tools as basic

    basic.register_all()
    config = MyrmidonConfig.load().model_copy(update={
        "studies_root": tmp_path / "workspaces", "backend": "local"})
    ctx = ToolContext(config=config, backend=build_backend(config), engines=discover(config))
    assert REGISTRY.call("study_create", ctx, {"name": "viewer", "description": "x"}).ok
    return ctx


def _headless(ctx) -> None:
    """The study drawn by VMD, whatever else the machine has."""
    ctx.engines["chimerax"] = EngineInfo(name="chimerax", hint="left out of this test")


def _recorded_run(ctx) -> "mda.Universe":
    """The recorded stage as the collected run of ``production`` over a system whose
    manifest names its ligand: the run input's own molecules, read by MDAnalysis."""
    from tests.conftest import planted_system, write_study

    ws = ctx.workspace
    stage = ws.root / "11_production"
    shutil.copytree(FIXTURES / "mimic_stage", stage, ignore=shutil.ignore_patterns("README.md"))
    tpr, trr = stage / "production.tpr", stage / "01_production" / "production.trr"
    u = mda.Universe(str(tpr), str(trr))
    templates, components = {}, []
    for moltype in dict.fromkeys(u.atoms.moltypes):
        atoms = u.select_atoms(f"moltype {moltype}")
        one = atoms[atoms.molnums == atoms.molnums[0]]
        templates[moltype] = [TemplateAtom(name=a.name, resname=a.resname, resnr=1,
                                           charge=float(a.charge)) for a in one]
        components.append(Component(
            id=f"{moltype}#1", molecule=moltype, index=1, start=int(atoms.indices[0]) + 1,
            kind="ligand" if moltype == "BEN" else "solvent", atoms_per_copy=len(one),
            copies=len(atoms) // len(one), charge=float(one.charges.sum())))
    (stage / "start.gro").write_text("")
    u.atoms.write(str(stage / "start.gro"))
    files = planted_system(
        ctx, Manifest(n_atoms=len(u.atoms), closure_verified=True, templates=templates,
                      components=components, groups={"ligand": ["BEN#1"]},
                      correspondence={"structure": Correspondence(status="verified"),
                                      "deposit": Correspondence(status="absent")}),
        (stage / "production.pp.top").read_text(), (stage / "start.gro").read_text())
    assert write_study(ctx, {"system_files": [
        {"path": files[kind], "kind": kind} for kind in ("structure", "topology")]}).ok
    submitted = ws.ledger.append(ProvenanceEvent(
        tool="stage_run", params={"stage": "production"}, knowledge_refs=["stage:production"],
        inputs=[ArtifactRef.from_path(tpr, "tpr", root=ws.root)]))
    ws.ledger.append(ProvenanceEvent(
        tool="job_status", knowledge_refs=[f"collects:{submitted}"],
        outputs=[ArtifactRef.from_path(trr, "trajectory", root=ws.root)]))
    return u


def _held_by_vmd(ctx, selection: str, revision: int) -> np.ndarray:
    """The coordinates VMD holds for ``selection`` of the scene's first model, written by a
    command of the scene's own."""
    out = ctx.workspace.stage("viz") / "held.txt"
    out.unlink(missing_ok=True)
    dumped = REGISTRY.call("viz_command", ctx, {"expected_revision": revision, "commands": [
        f'set out [open {{{out}}} w]; set held [atomselect $model(0) "{selection}"]; '
        "foreach xyz [$held get {x y z}] {puts $out $xyz}; close $out"]})
    assert dumped.ok and not dumped.verified, dumped.summary
    return np.loadtxt(out)


@pytest.mark.vmd
def test_headless_pocket_tri_view_and_panel_manifest(study):
    """The ligand of a coupled run framed over its first and last frames: one sheet of
    three views within the inline size, its manifest naming the run and frame drawn, and
    the ligand in VMD the one the trajectory holds."""
    from MDAnalysis.lib.distances import self_distance_array

    _headless(study)
    u = _recorded_run(study)
    root = study.workspace.root

    opened = REGISTRY.call("viz_open", study, {"stage": "production", "focus": "ligand",
                                               "align_on": "ligand", "interactive_html": True})
    assert opened.ok, opened.summary
    sheet = root / opened.image
    manifest = PanelManifest.model_validate_json(sheet.with_suffix(".panel.json").read_text())
    held = _held_by_vmd(study, "index 0 to 17", opened.revision)
    u.trajectory[0]
    ligand = u.atoms[:18]

    assert (opened.spans, opened.alignment, opened.n_atoms, [f["frame"] for f in opened.frames],
            sheet.stat().st_size <= INLINE_BYTE_CAP,
            manifest.sha256 == hashlib.sha256(sheet.read_bytes()).hexdigest(),
            [t.label for t in manifest.tiles], [t.pose is not None for t in manifest.tiles],
            sum(a.role == "interactive_scene" for a in opened.artifacts),
            (manifest.models[0].source.partition("@")[0], manifest.models[0].frame),
            float(np.abs(self_distance_array(held) - self_distance_array(
                ligand.positions, box=u.dimensions)).max()) < TOLERANCE_ANGSTROM) == (
        {"focus": [(1, 18)], "align_on": [(1, 18)]}, "kabsch", 1954, [0, 2], True, True,
        ["overview", "front", "side"], [True, True, True], 3, ("production", 0), True)


@pytest.mark.vmd
def test_a_deposit_with_insertion_codes_is_held_atom_for_atom(study):
    """Two chains, a residue number repeated under an insertion code, an ion and a ligand:
    VMD holds every atom of the file where the file places it, in the file's order."""
    _headless(study)
    shutil.copy(DEPOSIT, study.workspace.stage("input") / DEPOSIT.name)

    opened = REGISTRY.call("viz_open", study, {"structure": f"01_input/{DEPOSIT.name}"})
    assert opened.ok, opened.summary
    held = _held_by_vmd(study, "all", opened.revision)
    placed = mda.Universe(str(DEPOSIT)).atoms.positions

    assert (held.shape, float(np.abs(held - placed).max()) < TOLERANCE_ANGSTROM,
            (study.workspace.root / opened.image).stat().st_size <= INLINE_BYTE_CAP) == (
        placed.shape, True, True)


@pytest.mark.chimerax
def test_chimerax_draws_the_deposit_and_reports_the_ids_it_gave(study):
    shutil.copy(DEPOSIT, study.workspace.stage("input") / DEPOSIT.name)
    try:
        opened = REGISTRY.call("viz_open", study, {"structure": f"01_input/{DEPOSIT.name}"})
        assert opened.ok, opened.summary
        scene = json.loads(next(study.workspace.stage("viz").glob("*.scene.json")).read_text())
        assert (opened.backend, [m["id"].startswith("#") for m in scene["models"]],
                (study.workspace.root / opened.image).stat().st_size <= INLINE_BYTE_CAP) == (
            "chimerax", [True], True)
    finally:
        REGISTRY.call("viz_command", study, {"close_session": True})


def _write_mrc(path: Path, grid: np.ndarray, origin_angstrom: np.ndarray) -> None:
    """``grid[z, y, x]`` as an MRC2014 map of 1 Å voxels whose first lies at
    ``origin_angstrom``; written here because no library the harness depends on places a
    map at an origin off its grid."""
    nz, ny, nx = grid.shape
    data = np.asarray(grid, dtype="<f4")
    header = bytearray(1024)
    struct.pack_into(
        "<10i6f3i3f2i", header, 0, nx, ny, nz, 2, 0, 0, 0, nx, ny, nz,
        float(nx), float(ny), float(nz), 90.0, 90.0, 90.0, 1, 2, 3,
        float(data.min()), float(data.max()), float(data.mean()), 1, 0)
    struct.pack_into("<3f", header, 196, *origin_angstrom)
    header[208:216] = b"MAP \x44\x44\x00\x00"
    path.write_bytes(bytes(header) + data.tobytes())


#: the translation, in nm, that boxed the deposit: its atoms lie this far from the map's frame
BOXED_BY_NM = np.array([0.9, -0.7, 0.8])


@pytest.mark.chimerax
@pytest.mark.parametrize(("style", "level", "shift_nm", "density_at_atom"), [
    # the map moved as the atoms were: its peak, of height 3, lies on the atom it was cut for
    ("surface", 1.5, BOXED_BY_NM, 3.0),
    # moved the other way it lies 28 Å from the atom, which sees none of it
    ("mesh", None, -BOXED_BY_NM, 0.0),
])
def test_chimerax_lays_a_shifted_density_map_over_the_boxed_atoms(
        study, tmp_path, style, level, shift_nm, density_at_atom):
    """A map whose one Gaussian peak lies where the ligand's C1 was before the structure was
    boxed, drawn over the boxed structure opened twice. ChimeraX, asked for the map's value
    at C1, finds the peak there when the map is shifted by the boxing translation and
    nothing when by its negative; it holds the map under the id the scene records, and its
    own script of the scene runs in a ChimeraX started for it."""
    from myrmidon.analysis.viz.chimerax import VizSession

    inp = study.workspace.stage("input")
    for name in ("boxed.pdb", "boxed_again.pdb"):
        shutil.copy(DEPOSIT, inp / name)
    atom = mda.Universe(str(DEPOSIT)).select_atoms("resname BEN and name C1").positions[0]
    z, y, x = np.mgrid[0:48, 0:48, 0:48]
    peak = 3.0 * np.exp(-((x - 24) ** 2 + (y - 24) ** 2 + (z - 24) ** 2) / 8.0)
    maps = tmp_path / "maps"  # outside the study, under a root the session may read
    maps.mkdir()
    study.config.sandbox.read = [str(maps)]
    _write_mrc(maps / "peak.mrc", peak, atom - 10.0 * BOXED_BY_NM - 24.0)
    try:
        opened = REGISTRY.call("viz_open", study, {
            "structures": ["01_input/boxed.pdb", "01_input/boxed_again.pdb"],
            "density_map": str(maps / "peak.mrc"), "contour_level": level,
            "density_style": style, "density_shift_nm": list(shift_nm),
            "density_zone_angstrom": 6.0, "interactive_html": True})
        assert opened.ok, opened.summary
        scene = json.loads(next(study.workspace.stage("viz").glob("*.scene.json")).read_text())
        session = VizSession.attach(study.workspace.state_dir)
        volumes = [m["spec"] for m in session.run("info models").json_values[0]
                   if m["class"] == "Volume"]
        measured = session.run(f"measure mapvalues {volumes[0]} atoms "
                               f"{scene['models'][0]['id']}:BEN@C1 attribute density").text()
        script = tmp_path / "scene.cxc"
        script.write_text(next(study.workspace.stage("viz").glob("*.scene.cxc")).read_text()
                          + f'save "{tmp_path / "script.png"}"\nexit\n')
        ran = process.run(None, "chimerax", [study.engines["chimerax"].path, "--nogui",
                                             "--offscreen", str(script)], timeout=300)

        assert (opened.backend, volumes, scene["volume"]["density_style"],
                scene["volume"]["density_shift_nm"], scene["volume"]["density_zone_angstrom"],
                [0.0 < v < 3.0 for v in scene["volume"]["isovalues"]],
                float(re.search(r"mean (\S+),", measured).group(1)),
                {a.role: a.sha256 for a in opened.inputs}["density_map"],
                0 < (study.workspace.root / opened.image).stat().st_size <= INLINE_BYTE_CAP,
                ran.returncode, (tmp_path / "script.png").stat().st_size > 0) == (
            "chimerax", [scene["volume"]["id"]], style, list(shift_nm), 6.0, [True],
            pytest.approx(density_at_atom, abs=0.01),
            hashlib.sha256((maps / "peak.mrc").read_bytes()).hexdigest(), True, 0, True)
    finally:
        REGISTRY.call("viz_command", study, {"close_session": True})
