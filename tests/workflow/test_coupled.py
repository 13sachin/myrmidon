"""Coupled studies through the stage tools, their runs simulated: a stage continued from its
restart and measured over both segments, and a scan over frames run as a probe then a batch."""

from pathlib import Path

from myrmidon.core.simulation import read_protocol
from myrmidon.core.tool import REGISTRY
from myrmidon.engines.mimic.cpmd_input import parse_cpmd

FIXTURES = Path(__file__).parents[1] / "fixtures"

MD = {"name": "md", "kind": "molecular_dynamics", "ensemble": "NVT", "temperature_k": 300,
      "steps": 100}


def _qmmm(name, **over):
    from tests.conftest import REGION

    return {"name": name, "kind": "molecular_dynamics", "regime": "qmmm", "ensemble": "NVE",
            "steps": 10,
            "qm_region": REGION, **over}


def _ran(ctx, stage, prepare=None, **run):
    """A stage prepared and run to its end: its submission."""
    from tests.conftest import prepare_and_run, wait_for

    _, submitted = prepare_and_run(ctx, stage, prepare, **run)
    done = wait_for(ctx, submitted.job_id)
    assert done.ok, done.summary
    return submitted


def test_a_coupled_stage_continues_from_its_restart(ws_ctx):
    """A fresh stage continues from the restart it left, reads it, and runs a stated length at
    the input's time step. With no length, a stage that reached every step has nothing left."""
    from tests.conftest import coupled_study, wait_for

    from myrmidon.engines.mimic.cpmd_deck import has_keyword, keyword_value
    from myrmidon.knowledge.methods import PS_PER

    coupled_study(ws_ctx, [_qmmm("a")])
    _ran(ws_ctx, "a")
    # its pace is the simulator's: the machine's cache, read by every studies root, keeps none
    assert not ws_ctx.config.pace_file.exists()
    # nor does the study price its later stages from it
    from myrmidon.execution.pace import study_paces

    assert study_paces(ws_ctx.workspace)[0] == []
    finished = REGISTRY.call("stage_run", ws_ctx, {"stage": "a", "continue_run": True})
    assert finished.error.code == "STAGE_NOTHING_TO_CONTINUE"
    submitted = REGISTRY.call("stage_run", ws_ctx, {"stage": "a", "continue_run": True,
                                                    "extend_ps": 1.0})
    assert submitted.ok, submitted.summary
    run_input = Path(submitted.command[1])
    sections = parse_cpmd(run_input.read_text())
    assert has_keyword(sections, "CPMD", "RESTART")
    assert (run_input.parent / "RESTART").is_file()
    step_au = float(keyword_value(sections, "&CPMD/TIMESTEP"))
    assert int(keyword_value(sections, "&CPMD/MAXSTEP")) == round(1.0 / (step_au * PS_PER["au"]))
    assert _harness_lines_unedited(ws_ctx, run_input)
    assert wait_for(ws_ctx, submitted.job_id).ok
    _measured_over_both_segments(ws_ctx, "a")


def _measured_over_both_segments(ctx, stage):
    """A continued stage is measured over every segment: the measuring call joins them, each
    segment's trajectory its input, and what it joined is the stage's."""
    from myrmidon.core.lineage import lineage
    from myrmidon.core.stage_run import StageRun
    from myrmidon.engines.mimic.diagnostics import cpmd_facts

    run = StageRun.of(ctx.workspace, stage)
    segments = [a.path for a in run.files("trajectory")]
    assert len(segments) == 2
    # trjcat answering with a trajectory of the system (the first segment's frames), and
    # trjconv as it answers for a run input it cannot read, which a simulated one is
    ctx.process.answer("gromacs", "trjcat", writes={"-o": ctx.workspace.resolve(segments[0])})
    ctx.process.answer("gromacs", "trjconv", returncode=1, stderr=(
        FIXTURES / "gromacs" / "trjconv_unreadable_tpr.err").read_text())
    measured = REGISTRY.call("observable_measure", ctx, {
        "stage": stage, "property": "rmsd", "selection": "resname ACT"})
    assert measured.ok, measured.summary
    # a coupled stage is measured with the system's classical topology, not its run input
    assert "ANALYSIS_TOPOLOGY_CLASSICAL" in {f.id for f in measured.findings}
    measure = [e for e in ctx.workspace.ledger.events() if e.tool == "observable_measure"][-1]
    assert set(segments) <= {i.path for i in measure.inputs}
    joined = next(o for o in measure.outputs if o.role == "trajectory")
    assert lineage(ctx.workspace).stages_behind(joined.sha256) == {stage}
    logs = [a.path for a in run.files("log")]
    diagnosed = REGISTRY.call("stage_inspect", ctx, {"stage": stage})
    assert (diagnosed.segments, diagnosed.stage_md_steps) == (2, sum(
        cpmd_facts(ctx.workspace.resolve(log).read_text())["md_steps_completed"]
        for log in logs))


def test_single_points_over_frames_run_as_a_probe_then_one_batch(ws_ctx):
    """A coupled single point whose scan names frames: the probe computes the first frame
    alone, one job then computes every frame no run has, each partitioned by prepqm inside the
    job, and every frame's reference forces are recorded."""
    from tests.conftest import REGION, coupled_study, wait_for

    from myrmidon.core.lineage import stage_runs
    from myrmidon.engines.mimic.batch import frames_done

    reference = {"name": "reference", "kind": "single_point_calculation", "regime": "qmmm",
                 "starts_from": "md", "scan": {"parameter": "frames", "values": [0, 1, 2]},
                 "qm_region": REGION}
    coupled_study(ws_ctx, [{**MD, "sampling_ps": 0.025}, reference])
    _ran(ws_ctx, "md")
    prepared = REGISTRY.call("stage_prepare", ws_ctx, {"stage": "reference"})
    assert prepared.ok, prepared.summary
    for frames in ([0], []):
        submitted = REGISTRY.call("stage_run", ws_ctx, {"stage": "reference", "frames": frames})
        assert submitted.ok, submitted.summary
        if not frames:  # the frames a running job computes are taken
            beside = REGISTRY.call("stage_run", ws_ctx, {"stage": "reference"})
            assert beside.error.code == "STAGE_NOTHING_TO_RUN"
        done = wait_for(ws_ctx, submitted.job_id, seconds=60)
        assert done.ok, f"{done.summary}\n{done.log_tail or ''}"
    assert frames_done(ws_ctx, read_protocol(ws_ctx.workspace).stage("reference")) == (
        {0, 1, 2}, [])
    for frames, code in (([], "STAGE_NOTHING_TO_RUN"), ([7], "STAGE_FRAMES_NOT_SCANNED")):
        again = REGISTRY.call("stage_run", ws_ctx, {"stage": "reference", "frames": frames})
        assert again.error.code == code
    forces = [a for outputs, _ in stage_runs(ws_ctx.workspace, "reference")
              for a in outputs if a.role == "fm_reference"]
    assert len(forces) == 3
    _feeds_a_dataset(ws_ctx, "reference")


def _feeds_a_dataset(ctx, stage):
    """A scan's references are a dataset source: each frame's reference paired with the
    trajectory its own directory holds, in frame order, the system files the stage ran on
    the dataset's."""
    from myrmidon.execution.fitting import DatasetCall, resolved_dataset

    request = resolved_dataset(ctx, DatasetCall(name="d", sources=[{"stage": stage}]))
    (source,) = request.sources
    pairs = [(Path(r).parent, Path(t).parent) for r, t in zip(source.references,
                                                              source.trajectories, strict=True)]
    assert len(pairs) == 3 and all(r == t for r, t in pairs) and pairs == sorted(pairs)
    assert all((request.topology, request.coords, request.selection, request.parameters))


def _harness_lines_unedited(ctx, run_input: Path) -> bool:
    """What the harness rewrote in a run's own copy of its input (the &MIMIC PATHS of the run's
    directory, a RESTART line's GEOFILE, a continuation's steps) is no edit by hand."""
    from myrmidon.engines.file_origin import edit_findings

    return edit_findings(ctx, ctx.workspace.relpath(run_input)) == []


def test_a_constant_temperature_coupled_stage_thermostats_its_qm_and_mm_atoms_apart(ws_ctx):
    """A coupled NVT stage renders one Nose-Hoover chain over the QM atoms its partition
    counts first and one over every MM atom after them, each at the stage's temperature."""
    from tests.conftest import coupled_study

    from myrmidon.engines.mimic.cpmd_input import qm_geometry

    coupled_study(ws_ctx, [_qmmm("a"), _qmmm("b", ensemble="NVT", temperature_k=300,
                                             starts_from="a")])
    _ran(ws_ctx, "a")
    prepared = REGISTRY.call("stage_prepare", ws_ctx, {"stage": "b"})
    assert prepared.ok, prepared.summary
    sections = parse_cpmd(ws_ctx.workspace.resolve(prepared.files["cpmd_input"]).read_text())
    qm = qm_geometry(sections).value["n_atoms"]
    rows = [line.split() for line in sections["CPMD"]]
    at = rows.index(["NOSE", "IONS", "LOCAL"])
    assert rows[at + 1:at + 6] == [["2"], ["300", "4000"], ["300", "4000"], ["2"],
                                   ["1", "1", str(qm)]]
    assert rows[at + 6][:2] == ["2", str(qm + 1)]
    assert ["NOSE", "IONS"] not in rows
