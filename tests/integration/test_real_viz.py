"""The viewer steps against real renderers: a recorded coupled run (tests/fixtures/mimic_stage:
benzamidinium in water, 1954 atoms, three frames) and a deposit with insertion codes, two
chains, a ligand and an ion (tests/fixtures/awkward_system), drawn by headless VMD and
POV-Ray, and by ChimeraX where it is installed. No simulation engine runs.
"""

import hashlib
import json
import shutil
import struct
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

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


def _write_mrc(path: Path, grid: np.ndarray, origin_angstrom: tuple[float, float, float]) -> None:
    """Write a minimal valid 3D float32 MRC2014 density map at 1 Å voxel spacing."""
    nz, ny, nx = grid.shape
    data = np.asarray(grid, dtype="<f4")
    header = bytearray(1024)
    struct.pack_into(
        "<10i6f3i3f2i", header, 0,
        nx, ny, nz, 2, 0, 0, 0, nx, ny, nz,
        float(nx), float(ny), float(nz), 90.0, 90.0, 90.0, 1, 2, 3,
        float(data.min()), float(data.max()), float(data.mean()), 1, 0,
    )
    struct.pack_into("<3f", header, 196, *origin_angstrom)
    header[208:212] = b"MAP "
    header[212:216] = b"\x44\x44\x00\x00"
    struct.pack_into("<f", header, 216, float(data.std()))
    path.write_bytes(bytes(header) + data.tobytes(order="C"))


def _helix_ligand_pdb(offset: tuple[float, float, float]) -> str:
    ox, oy, oz = offset
    resnames = ["ALA", "GLU", "LEU", "LYS", "ALA", "GLN", "LEU", "ARG", "ALA", "GLU", "LEU", "LYS"]
    lines: list[str] = []
    serial = 1
    for idx, res in enumerate(resnames, 1):
        ang = np.deg2rad(idx * 100.0)
        ca = np.array([2.3 * np.cos(ang), 2.3 * np.sin(ang), idx * 1.5])
        for name, delta, elem in (
            ("N", (-0.6, -0.5, -0.5), "N"),
            ("CA", (0.0, 0.0, 0.0), "C"),
            ("C", (0.6, 0.5, 0.5), "C"),
            ("O", (0.6, 0.5, 1.7), "O"),
        ):
            pos = ca + np.asarray(delta) + np.array([ox, oy, oz])
            lines.append(
                f"ATOM  {serial:5d}  {name:<3s} {res} A{idx:4d}    "
                f"{pos[0]:8.3f}{pos[1]:8.3f}{pos[2]:8.3f}  1.00  0.00           {elem}"
            )
            serial += 1
    for name, raw, elem in (("C1", (6.0, 8.0, 9.0), "C"), ("O1", (7.2, 8.0, 9.0), "O")):
        pos = np.asarray(raw) + np.array([ox, oy, oz])
        lines.append(
            f"HETATM{serial:5d}  {name:<3s} LIG A  99    "
            f"{pos[0]:8.3f}{pos[1]:8.3f}{pos[2]:8.3f}  1.00  0.00           {elem}"
        )
        serial += 1
    lines.append(f"CONECT{serial - 2:5d}{serial - 1:5d}")
    lines.append("END")
    return "\n".join(lines) + "\n"


@pytest.mark.chimerax
@pytest.mark.parametrize(
    ("extra_params", "expected_vol_id"),
    [
        (
            {
                "structures": ["01_input/box_start.pdb", "01_input/box_end.pdb"],
                "density_style": "mesh",
                "density_shift_nm": [-9.0, -18.0, -27.0],
            },
            "#3",
        ),
        (
            {
                "structure": "01_input/box_start.pdb",
                "reference_structure": "01_input/map_ref.pdb",
                "density_style": "surface",
            },
            "#2",
        ),
    ],
)
def test_chimerax_renders_mrc_density_mesh_and_surface_with_shift_and_zone(
    study, tmp_path, extra_params, expected_vol_id,
):
    inp = study.workspace.stage("input")
    (inp / "box_start.pdb").write_text(_helix_ligand_pdb((10.0, 20.0, 30.0)))
    (inp / "box_end.pdb").write_text(_helix_ligand_pdb((10.2, 20.0, 30.0)))
    (inp / "map_ref.pdb").write_text(_helix_ligand_pdb((100.0, 200.0, 300.0)))

    ext_maps = tmp_path / "external_maps"
    ext_maps.mkdir()
    study.config.sandbox.read = [str(ext_maps)]
    z, y, x = np.mgrid[0:24, 0:24, 0:24].astype(np.float32)
    # Primary Gaussian envelope at map-frame ligand (106, 208, 309) + distant blob cropped by zone
    rho = (
        3.0 * np.exp(-((x - 6.0) ** 2 + (y - 8.0) ** 2 + (z - 9.0) ** 2) / 8.0)
        + 3.0 * np.exp(-((x - 20.0) ** 2 + (y - 20.0) ** 2 + (z - 20.0) ** 2) / 6.0)
    )
    mrc_path = ext_maps / "pocket.mrc"
    _write_mrc(mrc_path, rho, origin_angstrom=(100.0, 200.0, 300.0))
    mrc_sha = hashlib.sha256(mrc_path.read_bytes()).hexdigest()

    call_args = {
        **extra_params,
        "density_map": str(mrc_path),
        "contour_level": 1.47,
        "density_zone_angstrom": 5.0,
        "interactive_html": True,
    }
    try:
        opened = REGISTRY.call("viz_open", study, call_args)
        assert opened.ok, opened.summary
        viz_dir = study.workspace.stage("viz")
        panel_png = next(p for p in viz_dir.glob("scene_001.r0*.png")
                         if not p.name.endswith(".sheet.png"))
        arr = np.asarray(Image.open(panel_png).convert("RGB"))
        blue_pixels = int((arr[:, :, 2].astype(int) - arr[:, :, 0].astype(int) > 20).sum())

        cxc = next(viz_dir.glob("*.scene.cxc"))
        cxc_png = tmp_path / "standalone_cxc.png"
        cxc_check = tmp_path / "verify.cxc"
        cxc_check.write_text(cxc.read_text() + f'save "{cxc_png}" width 400 height 300\nexit\n')
        batch = process.run(
            None, "chimerax",
            [study.engines["chimerax"].path, "--nogui", "--offscreen", str(cxc_check)],
            timeout=120,
        )
        assert (
            opened.backend,
            opened.volume["id"],
            opened.volume["contour_level"],
            opened.volume["density_style"],
            opened.volume["density_zone_angstrom"],
            dict((a.role, a.sha256) for a in opened.inputs)["density_map"],
            (study.workspace.root / opened.image).stat().st_size <= INLINE_BYTE_CAP,
            blue_pixels > 50,
            batch.returncode,
            cxc_png.is_file() and cxc_png.stat().st_size > 1000,
        ) == (
            "chimerax",
            expected_vol_id,
            1.47,
            extra_params["density_style"],
            5.0,
            mrc_sha,
            True,
            True,
            0,
            True,
        )
    finally:
        REGISTRY.call("viz_command", study, {"close_session": True})
