import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from tests.conftest import REGION, coupled_study
from tests.unit.engines.mimic.test_pp_runtime import record_potentials
from tests.unit.engines.mimic.test_supplied import supplied_stage

from myrmidon.core.simulation import read_protocol
from myrmidon.core.tool import REGISTRY
from myrmidon.engines.mimic.job import job_findings, scan_job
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
    job = build_job(ws_ctx, NS(kind="molecular_dynamics", name="nve"),
                    {"cpmd_input": where / "run.inp", "tpr": where / "mimic.tpr"},
                    Layout(ntasks=1, partner_ntasks=1),
                    NS(resources=Resources, continue_run=False, snapshot=None))
    assert Path(job.spec.cwd).resolve().is_relative_to(ws_ctx.workspace.root.resolve())
    argv = job.spec.coupled[0].argv
    tpr = Path(argv[argv.index("-s") + 1])
    assert tpr.parent == Path(job.spec.cwd)
    assert str(tpr) in job.spec.receipt_inputs
    assert str(where / "mimic.tpr") not in job.spec.receipt_inputs
    (where / "mimic.tpr").write_bytes(b"replacement")
    assert tpr.read_bytes() == b"run input\n"
    assert job.spec.argv[2] == str(pp_potentials.resolve())
    assert job.meta["pseudopotential_library"] == str(pp_potentials.resolve())
    import json

    written = json.loads(Path(job.spec.argv[1] + ".myrmidon.json").read_text())
    assert written["pseudopotentials"] == prepared["pseudopotentials"]


def test_a_coupled_launch_refuses_a_tpr_replaced_after_admission(ws_ctx, monkeypatch):
    from tests.conftest import GROMACS_FIXTURES

    from myrmidon.execution.jobs import existing_jobstore

    coupled_study(ws_ctx, [{"name": "md", "kind": "molecular_dynamics", "regime": "qmmm",
                            "ensemble": "NVE", "steps": 5, "qm_region": REGION}])
    ws_ctx.process.answer("gromacs", "grompp", writes={
        "-o": FIXTURES / "cpmd" / "native_state.tpr",
        "-po": GROMACS_FIXTURES / "mdout_2021.6_defaults.mdp",
        "-pp": GROMACS_FIXTURES / "grompp_pp_acetone_equilibrated.top",
    })
    prepared = REGISTRY.call("stage_prepare", ws_ctx, {"stage": "md"})
    assert prepared.ok, prepared.summary
    ws = ws_ctx.workspace
    source = ws.resolve(prepared.files["tpr"])
    replacement = (FIXTURES / "mimic_stage" / "production.tpr").read_bytes()
    assert source.read_bytes() != replacement
    run_dir = ws.run_dir

    def replace_before_copy(stage, label):
        directory = run_dir(stage, label)
        source.chmod(0o644)
        source.write_bytes(replacement)
        return directory

    monkeypatch.setattr(ws, "run_dir", replace_before_copy)
    submitted = REGISTRY.call("stage_run", ws_ctx, {"stage": "md"})
    assert source.read_bytes() == replacement
    assert not submitted.ok and submitted.error.code == "RECEIPT_INPUT_CHANGED"
    store = existing_jobstore(ws)
    assert store is None or not store.list()


def test_a_compiled_seed_job_stages_its_bundle_as_approved(ws_ctx):
    import json

    from myrmidon.core.artifacts import sha256_file
    from myrmidon.engines.mimic.job import build_job
    from myrmidon.engines.registry import Layout
    from myrmidon.execution.seed import prepare_compiled, stage_companions
    from myrmidon.tools.stage import StageRunParams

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
    assert [(f.id, f.details["science"]) for f in first.findings] == [
        ("SEED_SCIENCE_UNVERIFIED", "unverified")]
    assert files["cpmd_input"].read_bytes() == content


def test_frame_scan_launch_uses_the_checked_library_for_every_point(ws_ctx, pp_potentials):
    coupled_study(ws_ctx, [{
        "name": "reference", "kind": "single_point_calculation", "regime": "qmmm",
        "qm_region": REGION, "scan": {"parameter": "frames", "values": [0, 1]}}])
    prepared = REGISTRY.call("stage_prepare", ws_ctx, {"stage": "reference"})
    assert prepared.ok, prepared.error
    spec = read_protocol(ws_ctx.workspace)
    stage = spec.stage("reference")
    additions, _ = stage_inputs(ws_ctx, spec, stage, prepared.files, False)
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


@pytest.mark.parametrize("science", [b"ANNEALING IONS DUAL\n0.99 0.98", b"UNKNOWN SCIENCE",
                                     b"RESTART ALL GEOFILE\nPARRINELLO-RAHMAN NPT"])
def test_a_compiled_seeds_unvalidated_science_is_runnable(ws_ctx, science):
    from myrmidon.execution.seed import prepare_compiled

    text = b"&MIMIC\nPATHS\n1\n/old\n&END\n&CPMD\n" + science + b"\n&END\n"
    stage = supplied_stage(ws_ctx, text)
    obs = prepare_compiled(ws_ctx, stage, {}, [])
    assert obs.ok
    files = {stage.seed.key(file): ws_ctx.workspace.resolve(obs.files[stage.seed.key(file)])
             for file in stage.seed.files}
    assert not [f for f in job_findings(ws_ctx, stage, files, 1) if f.severity == "block"]


# (what the submission names in place of the prepared seed): a copy whose bytes neither the
# approved seed nor a recorded splice of it states, or a seed file left out, is not what the
# researcher approved
@pytest.mark.parametrize("submitted,refused", [("prepared", False), ("edited_copy", True),
                                               ("missing", True)])
def test_a_compiled_seed_submits_only_its_approved_bytes(ws_ctx, submitted, refused):
    from myrmidon.execution.seed import prepare_compiled

    stage = supplied_stage(ws_ctx, b"&MIMIC\nPATHS\n1\n/old\n&END\n&CPMD\nMAXSTEP\n 10\n&END\n")
    obs = prepare_compiled(ws_ctx, stage, {}, [])
    files = {stage.seed.key(file): ws_ctx.workspace.resolve(obs.files[stage.seed.key(file)])
             for file in stage.seed.files}
    copy = ws_ctx.workspace.root / "elsewhere" / "input.inp"
    copy.parent.mkdir()
    copy.write_bytes(files["cpmd_input"].read_bytes().replace(b" 10", b" 99"))
    files = {"prepared": files, "edited_copy": {**files, "cpmd_input": copy},
             "missing": {k: v for k, v in files.items() if k != "cpmd_input"}}[submitted]
    found = {f.id for f in job_findings(ws_ctx, stage, files, 1)}
    assert ("SEED_INPUT_IDENTITY" in found) is refused


CPMD = FIXTURES / "cpmd"


# (the steps the last run's input asked, an extension, what stops the continuation): the
# last run's log reached 1000 steps, so a continuation with no extension that asked no more
# has nothing left to run
CONTINUATIONS = [("1000", None, ["STAGE_NOTHING_TO_CONTINUE"]), ("2000", None, []),
                 ("1000", 1.0, [])]


@pytest.mark.parametrize("asked,extend_ps,said", CONTINUATIONS)
def test_a_continuation_runs_only_the_steps_its_last_run_left(ws_ctx, asked, extend_ps, said):
    from tests.conftest import planted_segments

    deck = (CPMD / "native_state.inp").read_text()
    planted_segments(ws_ctx, "a", [{
        "cpmd_input": ("02_a/run.inp", deck.replace(" MAXSTEP\n  20", f" MAXSTEP\n  {asked}")),
        "qm_log": ("02_a/cpmd.out", (CPMD / "mimic_nve_finished.out").read_text())}])
    where = ws_ctx.workspace.stage("a")
    (where / "next.inp").write_text(deck)
    (where / "mimic.tpr").write_bytes((CPMD / "native_state.tpr").read_bytes())
    stage = SimpleNamespace(name="a", kind="molecular_dynamics", regime="qmmm", seed=None,
                            scan=None)
    found = job_findings(ws_ctx, stage, {"cpmd_input": where / "next.inp",
                                         "tpr": where / "mimic.tpr"}, 10,
                         extend_ps=extend_ps, continuing=True)
    assert [f.id for f in found if f.id == "STAGE_NOTHING_TO_CONTINUE"] == said


# (the keys the last run's input asked, the steps a continuation runs): that run's log was
# killed at 30 steps and 95.5 K and counts from one, so a continuation runs what that run was
# asked less what it did, back to its last STORE; a ramp and its thermostat climb on from
# 95.5 K to the same target, since the first values would pull the run back to where it began
LEFT = [({"MAXSTEP": "1000"}, "970"), ({"MAXSTEP": "970"}, "940"),
        ({"MAXSTEP": "1000", "STORE": "7"}, "972")]


@pytest.mark.parametrize("asked,left", LEFT)
def test_a_continuation_goes_on_from_where_its_last_run_reached(ws_ctx, asked, left):
    from tests.conftest import planted_segments

    from myrmidon.engines.mimic.cpmd_deck import keyword_value, set_keyword
    from myrmidon.engines.mimic.cpmd_input import parse_cpmd, render_cpmd
    from myrmidon.engines.mimic.pace import _continuing

    heating = (FIXTURES / "mimic_stages" / "heating_run_real.inp").read_text()
    last = parse_cpmd(heating)
    for key, value in asked.items():
        last = set_keyword(last, "CPMD", key, value)
    planted_segments(ws_ctx, "hot", [{
        "cpmd_input": ("02_hot/run.inp", render_cpmd(last)),
        "qm_log": ("02_hot/cpmd.out", (CPMD / "mimic_heating_berendsen.out").read_text())}])
    where = ws_ctx.workspace.stage("hot")
    (where / "next.inp").write_text(heating)
    run_dir = where / "continued"
    run_dir.mkdir()
    continued = parse_cpmd(_continuing(where / "next.inp", run_dir, ws_ctx,
                                       SimpleNamespace(extend_ps=None),
                                       SimpleNamespace(name="hot")).read_text())
    assert [keyword_value(continued, f"&CPMD/{key}") for key in (
        "MAXSTEP", "TEMPERATURE RAMP", "BERENDSEN IONS")] == [left, "95.5 340.0 20", "95.5 5000"]


@pytest.mark.parametrize("record", ["{", "[]"])
def test_a_scan_stops_on_a_stage_input_whose_record_cannot_be_read(ws_ctx, record):
    from myrmidon.core.tool import Refused
    from myrmidon.engines.mimic.job import _caller_keywords

    method = ws_ctx.workspace.stage("scan") / "run.inp"
    method.write_text((CPMD / "native_state.inp").read_text())
    method.with_name(method.name + ".myrmidon.json").write_text(record)
    with pytest.raises(Refused) as stopped:
        _caller_keywords(ws_ctx, method)
    assert stopped.value.findings[0].id == "SCAN_INPUT_RECORD_UNREAD"


# (the run input the supplied tpr dumps as; what stops the coupled seed): a tpr compiled for
# another integrator never connects to CPMD, and the coupled job waits on it
@pytest.mark.parametrize("dump,found", [("dump_s_solvated.out", []),
                                        ("dump_s_acetone.out", ["SEED_PARTNER_INTEGRATOR"])])
def test_a_coupled_seed_runs_only_a_tpr_compiled_for_mimic(ws_ctx, dump, found):
    from myrmidon.execution.seed import prepare_compiled

    stage = supplied_stage(ws_ctx, b"&MIMIC\nPATHS\n1\n/old\n&END\n&CPMD\nMAXSTEP\n 10\n&END\n")
    obs = prepare_compiled(ws_ctx, stage, {}, [])
    files = {stage.seed.key(file): ws_ctx.workspace.resolve(obs.files[stage.seed.key(file)])
             for file in stage.seed.files}
    ws_ctx.process.answer("gromacs", "dump",
                          stdout=(FIXTURES / "gromacs" / dump).read_text())
    assert [f.id for f in job_findings(ws_ctx, stage, files, 1)
            if f.id == "SEED_PARTNER_INTEGRATOR"] == found


# (the stage input's RESTART line; what stops a run from a snapshot): CPMD reads a snapshot's
# GEOMETRY only when its input restarts, else it starts from the coordinates the input states
@pytest.mark.parametrize("restart,found", [("", ["STAGE_SNAPSHOT_UNREAD"]),
                                           (" RESTART COORDINATES GEOFILE\n", [])])
def test_a_run_from_a_snapshot_reads_its_geometry(ws_ctx, restart, found):
    deck = (CPMD / "native_state.inp").read_text().replace("&CPMD\n", "&CPMD\n" + restart, 1)
    where = ws_ctx.workspace.stage("a")
    (where / "run.inp").write_text(deck)
    (where / "mimic.tpr").write_bytes((CPMD / "native_state.tpr").read_bytes())
    (where / "GEOMETRY").write_text((CPMD / "acetone_coupled.GEOMETRY_4atoms").read_text())
    stage = SimpleNamespace(name="a", kind="molecular_dynamics", regime="qmmm", seed=None,
                            scan=None)
    inputs = {"cpmd_input": where / "run.inp", "tpr": where / "mimic.tpr",
              "geometry": where / "GEOMETRY"}
    assert [f.id for f in job_findings(ws_ctx, stage, inputs, 10)
            if f.id == "STAGE_SNAPSHOT_UNREAD"] == found
