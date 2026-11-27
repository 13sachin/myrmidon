import json
from types import SimpleNamespace

from tests.conftest import REGION, coupled_study

from myrmidon.core.tool import REGISTRY
from myrmidon.engines.mimic.batch_job import scan_job
from myrmidon.engines.mimic.preparation import stage_inputs
from myrmidon.engines.registry import Layout
from myrmidon.execution.backend import Resources


def test_frame_scan_launch_uses_the_checked_library_for_every_point(ws_ctx, pp_potentials):
    held = coupled_study(ws_ctx, [{
        "name": "reference", "kind": "single_point", "regime": "qmmm", "qm_region": REGION,
        "scan": {"parameter": "frames", "values": [0, 1]}}])
    prepared = REGISTRY.call("stage_prepare", ws_ctx, {"stage": "reference"})
    assert prepared.ok, prepared.error
    stage = held.method.stage("reference")
    additions, _ = stage_inputs(ws_ctx, held, stage, prepared.files, False)
    inputs = {kind: ws_ctx.workspace.resolve(path)
              for kind, path in (prepared.files | additions).items()}
    inputs["trajectory"] = ws_ctx.workspace.root / "trajectory.trr"
    request = SimpleNamespace(frames=[0, 1], resources=Resources)
    job = scan_job(ws_ctx, stage, inputs, Layout(1, 1, 1), request)
    assert job.spec.argv[2] == str(pp_potentials.resolve())
    assert job.spec.points == ["f00000", "f00001"]
    driver = json.loads((job.spec.cwd / "frames_params.json").read_text())
    record = json.loads(inputs["cpmd_input"].with_name(
        inputs["cpmd_input"].name + ".myrmidon.json").read_text())
    assert driver["pseudopotential_library"] == job.spec.argv[2]
    assert driver["pseudopotentials"] == record["pseudopotentials"]
    assert job.artifacts[0].path == ws_ctx.workspace.relpath(job.spec.cwd / "frames_params.json")
