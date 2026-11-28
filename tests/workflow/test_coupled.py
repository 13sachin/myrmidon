"""Coupled studies through the stage tools, their runs simulated: what a stage compiles on, what it
starts from, how it continues, and what a run leaves."""

from pathlib import Path

from myrmidon.core.simulation import read_protocol
from myrmidon.core.tool import REGISTRY
from myrmidon.engines.mimic.cpmd_input import parse_cpmd

FIXTURES = Path(__file__).parents[1] / "fixtures"
#: a real mdrun log of a run that blew up at its first step
CRASHED = FIXTURES / "gromacs" / "mdrun_settle_crash.log"


# --- segment chains: a continuation restarts from its predecessor -------------------


# -- what a stage starts from ---------------------------------------------------------------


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


def test_a_continuation_asks_only_what_is_left_of_the_stage(ws_ctx, monkeypatch):
    """A restarted log counts from one, so two runs killed at 30 steps of 1000 leave 970, then
    940, not 970 twice, and each resumes from the last STORE; its walltime is booked for
    those steps."""
    from tests.conftest import coupled_study, wait_for

    from myrmidon.core.lineage import stage_left
    from myrmidon.engines.mimic import pace as pricing
    from myrmidon.engines.mimic.cpmd_deck import keyword_value

    booked: list[int] = []
    priced = pricing.qm_walltime

    def booking(steps, *args):
        booked.append(steps)
        return priced(steps, *args)

    killed = (Path(__file__).parents[1] / "fixtures" / "cpmd" / "mimic_heating_berendsen.out"
              ).read_text()
    coupled_study(ws_ctx, [_qmmm("a", steps=1000)])
    _ran(ws_ctx, "a", {"overrides": {"&CPMD/STORE": "10"}})

    def killed_again():
        log = next(a.path for a in stage_left(ws_ctx.workspace, "a") if a.role == "qm_log")
        ws_ctx.workspace.resolve(log).write_text(killed)
        submitted = REGISTRY.call("stage_run", ws_ctx, {"stage": "a", "continue_run": True})
        assert submitted.ok, submitted.summary
        wait_for(ws_ctx, submitted.job_id)
        return int(keyword_value(parse_cpmd(Path(submitted.command[1]).read_text()),
                                 "&CPMD/MAXSTEP"))

    monkeypatch.setattr(pricing, "qm_walltime", booking)
    assert [killed_again(), killed_again()] == [970, 940] == booked


def test_a_continued_ramp_climbs_on_from_where_the_run_reached(ws_ctx):
    """Its thermostat too: the first values would pull a run at 95 K back to where it started."""
    from tests.conftest import coupled_study

    from myrmidon.core.lineage import stage_left
    from myrmidon.engines.mimic.cpmd_deck import keyword_value
    from myrmidon.engines.mimic.diagnostics import cpmd_facts

    ramp = {"start_k": 50, "to_k": 300, "rate_k_per_au": 0.01}
    coupled_study(ws_ctx, [_qmmm("hot", steps=2000, ensemble="NVT", temperature_k=ramp)])
    _ran(ws_ctx, "hot")
    log = next(a.path for a in stage_left(ws_ctx.workspace, "hot") if a.role == "qm_log")
    reached = cpmd_facts(ws_ctx.workspace.resolve(log).read_text())["final_temperature_k"]
    goes_on = REGISTRY.call("stage_run", ws_ctx, {"stage": "hot", "continue_run": True,
                                                  "extend_ps": 1.0})
    assert goes_on.ok, goes_on.summary
    sections = parse_cpmd(Path(goes_on.command[1]).read_text())
    assert float(keyword_value(sections, "&CPMD/TEMPERATURE RAMP").split()[0]) == reached
    assert keyword_value(sections, "&CPMD/TEMPERATURE RAMP").split()[1] == "300"
    assert float(keyword_value(sections, "&CPMD/BERENDSEN IONS").split()[0]) == reached


def test_a_coupled_stage_continues_from_its_restart(ws_ctx):
    """A fresh stage continues from the restart it left, reads it, and runs a stated length at
    the input's time step. With no length, a stage that reached every step has nothing left."""
    from tests.conftest import coupled_study, wait_for

    from myrmidon.engines.mimic.cpmd_deck import has_keyword, keyword_value
    from myrmidon.knowledge.methods import PS_PER

    coupled_study(ws_ctx, [_qmmm("a")])
    _ran(ws_ctx, "a")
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


def _stopped_and_continued(ws_ctx) -> list[str]:
    """A coupled stage stopped at its walltime and continued to its end: each segment's log."""
    from tests.conftest import coupled_study, prepare_and_run, wait_for

    from myrmidon.core.stage_run import StageRun
    from myrmidon.execution.simulated import Completed, TimedOut

    coupled_study(ws_ctx, [_qmmm("a", steps=100)])
    ws_ctx.backend.outcomes = lambda spec: TimedOut(0.5)
    _, stopped = prepare_and_run(ws_ctx, "a")
    wait_for(ws_ctx, stopped.job_id)
    ws_ctx.backend.outcomes = lambda spec: Completed()
    goes_on = REGISTRY.call("stage_run", ws_ctx, {"stage": "a", "continue_run": True})
    assert goes_on.ok, goes_on.summary
    assert wait_for(ws_ctx, goes_on.job_id).ok
    logs = [a.path for a in StageRun.of(ws_ctx.workspace, "a").files("log")]
    assert len(logs) == 2
    return logs


def _measured(ws_ctx, name):
    """(the observation of the stage's property measured, the inputs its event records)."""
    obs = REGISTRY.call("observable_measure", ws_ctx, {"stage": "a", "property": name})
    assert obs.ok, obs.summary
    return obs, {i.path for i in ws_ctx.workspace.ledger.get(obs.provenance_id).inputs}


def test_a_stage_stopped_at_its_walltime_and_continued_is_measured_over_both_segments(ws_ctx):
    """The temperature a coupled stage ran at is what both segments' logs state, joined: the
    measuring call's inputs name each."""
    logs = _stopped_and_continued(ws_ctx)
    assert set(logs) <= _measured(ws_ctx, "temperature")[1]


def test_a_continued_stages_drift_is_read_from_its_last_segments_log_and_said_so(ws_ctx):
    """Each segment's log counts its steps afresh, so a slope over them joined is no drift."""
    logs = _stopped_and_continued(ws_ctx)
    obs, read = _measured(ws_ctx, "conserved_energy")
    assert ("DELIVERABLE_LAST_SEGMENT" in {f.id for f in obs.findings},
            logs[-1] in read, logs[0] in read) == (True, True, False)


def test_single_points_over_frames_run_as_a_probe_then_one_batch(ws_ctx):
    """A coupled single point whose scan names frames: the probe computes the first frame
    alone, one job then computes every frame no run has, each partitioned by prepqm inside the
    job, and the dataset is collected from all of them."""
    from tests.conftest import REGION, coupled_study, wait_for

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
    _dataset_answers(ws_ctx.process)
    for frames, code in (([], "STAGE_NOTHING_TO_RUN"), ([7], "STAGE_FRAMES_NOT_SCANNED")):
        again = REGISTRY.call("stage_run", ws_ctx, {"stage": "reference", "frames": frames})
        assert again.error.code == code
    collected = REGISTRY.call("dataset_collect", ws_ctx, {"stage": "reference"})
    assert collected.ok, collected.summary
    event = [e for e in ws_ctx.workspace.ledger.events() if e.tool == "dataset_collect"][-1]
    assert len([i for i in event.inputs if i.role.startswith("fmdata")]) == 3


def _dataset_answers(engine):
    """mimicpy answering a dataset's collection as it did for three frames of acetone
    (tests/fixtures/fm/README.md): the conversion written, its frames counted, the trajectory
    aligned with them."""
    engine.answer("mimicpy", "json2h5", writes={"-o": "converted dataset\n"})
    engine.answer("gromacs", "trjcat", writes={"-o": "joined trajectory\n"})
    engine.answer("mimicpy", "h5info",
                  stdout=(FIXTURES / "fm" / "h5info_three_frames.txt").read_text())
    engine.answer("mimicpy", "fmcheck",
                  stdout=(FIXTURES / "fm" / "fmcheck_aligned.txt").read_text())


def _harness_lines_unedited(ctx, run_input: Path) -> bool:
    """What the harness rewrote in a run's own copy of its input (the &MIMIC PATHS of the run's
    directory, a RESTART line's GEOFILE, a continuation's steps) is no edit by hand."""
    from myrmidon.engines.file_origin import edit_findings

    return edit_findings(ctx, ctx.workspace.relpath(run_input)) == []


def test_a_coupled_stage_derives_its_index_without_an_index_tool_call(ws_ctx):
    from tests.conftest import coupled_study

    from myrmidon.core.lineage import stage_files
    from myrmidon.core.mandate import read_mandate, record_approval
    from myrmidon.engines.gromacs.index import ndx_groups

    coupled_study(ws_ctx, [_qmmm("production")])
    ws = ws_ctx.workspace
    index = ws.stage("input") / "system.ndx"
    index.write_text("[ System ]\n1 2 3\n[ Custom ]\n2 3\n")
    from myrmidon.core.simulation import SystemFile, write_protocol

    spec = read_protocol(ws)
    spec.system.files = [f for f in spec.system.files if f.kind != "index"]
    spec.system.files.append(SystemFile(path=ws.relpath(index), kind="index"))
    write_protocol(ws, spec)
    revised = REGISTRY.call("mandate_write", ws_ctx, {"revise": True,
                                                      "reason": "the researcher's own index"})
    assert revised.ok, revised.summary
    record_approval(ws, read_mandate(ws), approver="researcher", via="terminal")
    _ran(ws_ctx, "production")
    groups = dict(ndx_groups(ws.resolve(stage_files(ws, "production")["index"]).read_text()))
    assert groups["Custom"] == [2, 3]
    assert any(name.upper().startswith("QM") for name in groups)
    assert not any(ev.tool == "gmx_make_ndx" for ev in ws.ledger.events())
