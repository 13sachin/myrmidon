import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from tests.conftest import REGION, coupled_study
from tests.unit.engines.mimic.test_pp_runtime import record_potentials
from tests.unit.engines.mimic.test_supplied import supplied_stage

from myrmidon.core.tool import REGISTRY
from myrmidon.engines.mimic.job import scan_job
from myrmidon.engines.mimic.preparation import stage_inputs
from myrmidon.engines.registry import Layout
from myrmidon.execution.backend import Resources

FIXTURES = Path(__file__).parents[3] / "fixtures"


def _told_to_read_geometry(tmp_path):
    from myrmidon.engines.mimic.job import _reads_geometry

    source = tmp_path / "restarting.inp"
    source.write_text("&CPMD\n RESTART COORDINATES VELOCITIES WAVEFUNCTION\n&END\n")
    run_dir = tmp_path / "01_hot"
    run_dir.mkdir()
    return source, _reads_geometry(source, run_dir)


def test_a_restarting_input_is_told_to_read_the_snapshots_geometry(tmp_path):
    from myrmidon.engines.mimic.cpmd_input import parse_cpmd

    _, told = _told_to_read_geometry(tmp_path)
    assert parse_cpmd(told.read_text())["CPMD"][0].strip().endswith("GEOFILE")


def test_the_input_as_written_is_left_as_it_was(tmp_path):
    source, _ = _told_to_read_geometry(tmp_path)
    assert "GEOFILE" not in source.read_text()


def test_a_coupled_run_input_outside_the_study_builds_a_job_run_in_the_study(
        ws_ctx, tmp_path, pp_potentials):
    from types import SimpleNamespace as NS

    from myrmidon.engines.mimic.job import build_job
    from myrmidon.engines.registry import Layout
    from myrmidon.execution.backend import Resources

    where = tmp_path / "researcher"
    where.mkdir()
    (where / "run.inp").write_text((FIXTURES / "mimic_stages" / "nve_test_run_real.inp")
                                   .read_text())
    (where / "mimic.tpr").write_text("run input\n")
    prepared = record_potentials(ws_ctx, where / "run.inp")
    job = build_job(ws_ctx, NS(kind="dynamics", name="nve"),
                    {"cpmd_input": where / "run.inp", "tpr": where / "mimic.tpr"},
                    Layout(ntasks=1, partner_ntasks=1),
                    NS(resources=Resources, continue_run=False, snapshot=None))
    assert Path(job.spec.cwd).resolve().is_relative_to(ws_ctx.workspace.root.resolve())
    assert job.spec.argv[2] == str(pp_potentials.resolve())
    assert job.meta["pseudopotential_library"] == str(pp_potentials.resolve())
    import json

    written = json.loads(Path(job.spec.argv[1] + ".myrmidon.json").read_text())
    assert written["pseudopotentials"] == prepared["pseudopotentials"]


def test_a_compiled_seed_job_stages_its_bundle_as_approved(ws_ctx):
    import json

    from myrmidon.core.artifacts import sha256_file
    from myrmidon.engines.mimic.job import build_job
    from myrmidon.engines.registry import Layout
    from myrmidon.execution.seed import prepare_compiled, stage_companions
    from myrmidon.orchestration.tools_stage_run import StageRunParams

    content = b"! keep\r\n&MIMIC\r\nPATHS\r\n1\r\n/old\r\n&END\r\n&CPMD\r\nRESTART ALL\r\n&END\r\n"
    stage = supplied_stage(ws_ctx, content)
    obs = prepare_compiled(ws_ctx, stage, {}, [])
    files = {key: ws_ctx.workspace.resolve(path) for key, path in obs.files.items()}
    request = StageRunParams(stage=stage.name, cores=2, walltime_min=1,
                            layout={"ntasks": 1, "partner_ntasks": 1, "cpus_per_task": 1})
    first = build_job(ws_ctx, stage, files, Layout(1, 1, 1), request)
    second = build_job(ws_ctx, stage, files, Layout(1, 1, 1), request)
    stage_companions(ws_ctx.workspace, stage, files, first.spec.cwd)
    assert first.spec.cwd != second.spec.cwd
    assert len(first.spec.receipt_inputs) == 2
    for file in stage.seed.files:
        original = ws_ctx.workspace.resolve(file.pin.path).read_bytes()
        target = first.spec.cwd / file.destination
        expected = (original.replace(b"/old", str(first.spec.cwd).encode())
                    if file.role == "cpmd_input" else original)
        assert target.read_bytes() == expected
        assert file.role == "companion" or str(target) in first.spec.receipt_inputs
        record = json.loads(target.with_name(target.name + ".myrmidon.json").read_text())
        assert record["source_sha256"] in (file.pin.sha256, sha256_file(files[
            file.role if file.role != "companion" else f"companion:{file.destination}"]))
    assert first.spec.coupled[0].argv[3] == str(first.spec.cwd / "run.tpr")
    assert files["cpmd_input"].read_bytes() == content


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


def test_scan_prechecks_expose_unread_frame_count(ws_ctx):
    from types import SimpleNamespace

    from myrmidon.engines.mimic.job import job_findings

    stage = SimpleNamespace(name="scan", kind="single_point",
                            scan=SimpleNamespace(parameter="frames", values=[0]))
    inputs = {kind: ws_ctx.workspace.root / kind for kind in (
        "cpmd_input", "mdp", "trajectory", "topology", "qm_selection", "structure")}
    findings = job_findings(ws_ctx, stage, inputs, 10)
    assert findings[0].details["file"] == "trajectory"
    assert findings[0].details["section"] == "trajectory frames"


@pytest.mark.parametrize("science", [b"ANNEALING IONS DUAL\n0.99 0.98", b"UNKNOWN SCIENCE",
                                     b"RESTART ALL GEOFILE\nPARRINELLO-RAHMAN NPT"])
def test_a_compiled_seeds_unvalidated_science_is_runnable(ws_ctx, science):
    from myrmidon.engines.mimic.job import job_findings
    from myrmidon.execution.seed import prepare_compiled

    text = b"&MIMIC\nPATHS\n1\n/old\n&END\n&CPMD\n" + science + b"\n&END\n"
    stage = supplied_stage(ws_ctx, text)
    obs = prepare_compiled(ws_ctx, stage, {}, [])
    assert obs.ok
    files = {stage.seed.key(file): ws_ctx.workspace.resolve(obs.files[stage.seed.key(file)])
             for file in stage.seed.files}
    assert not [f for f in job_findings(ws_ctx, stage, files, 1) if f.severity == "block"]
