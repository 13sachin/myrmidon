"""The viewer steps against real renderers: a recorded coupled run (tests/fixtures/mimic_stage:
benzamidinium in water, 1954 atoms, three frames) and a deposit with insertion codes, two
chains, a ligand and an ion (tests/fixtures/awkward_system), drawn by headless VMD and
POV-Ray, and by ChimeraX where it is installed. No simulation engine runs.
"""

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from myrmidon.analysis.viz.composite import INLINE_BYTE_CAP, PanelManifest
from myrmidon.config import MyrmidonConfig
from myrmidon.core.artifacts import ArtifactRef
from myrmidon.core.manifest import Component, Correspondence, Manifest, TemplateAtom
from myrmidon.core.provenance import ProvenanceEvent
from myrmidon.core.tool import REGISTRY, ToolContext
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
