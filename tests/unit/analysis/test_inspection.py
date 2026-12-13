import json
from pathlib import Path

import pytest
from tests.conftest import (
    NVT_STAGE,
    approved_study,
    compiles,
    planted_complex,
    prepare_and_run,
    wait_for,
)

import myrmidon.engines.registry  # noqa: F401 — the engines declare a run's roles
from myrmidon.analysis import inspection
from myrmidon.core.artifacts import ArtifactRef
from myrmidon.core.evidence import PreparedForm
from myrmidon.core.provenance import ProvenanceEvent
from myrmidon.core.stage_run import StageRun
from myrmidon.core.validation import Finding
from myrmidon.execution.jobs import JobStatusRequest, job_status_of

GROMACS_PP = "grompp_pp_complex_none.top"


def test_brief_reports_coverage_warnings_predecessor_deltas_without_trajectory_scan(
        ws_ctx, monkeypatch):
    """A stage run after another: the brief names its run, the steps asked and run, the
    warning stream the run left no file for, and the settings that differ from the stage
    it continues; no trajectory is read for it."""
    from tests.conftest import GROMACS_FIXTURES

    files = planted_complex(ws_ctx)
    compiles(ws_ctx.process, GROMACS_FIXTURES / GROMACS_PP)
    approved_study(ws_ctx, files["structure"], files["topology"],
                   [NVT_STAGE, {**NVT_STAGE, "name": "hot", "temperature_k": 310,
                                "steps": 1000}])
    for stage in ("nvt", "hot"):
        _, run = prepare_and_run(ws_ctx, stage, {"structure": files["structure"]})
        wait_for(ws_ctx, run.job_id)
        job_status_of(ws_ctx, JobStatusRequest(job_id=run.job_id))

    def scanned(path):
        raise AssertionError(f"the brief read the trajectory {path}")

    monkeypatch.setattr(inspection, "trajectory_span", scanned)
    brief = inspection.inspect_run(ws_ctx, inspection.RunInspectRequest(stage="hot"))
    assert brief.next_call[0] == {"stage_inspect": {"stage": "hot", "detail": "full"}}
    assert (brief.run_id.startswith("hot@"), brief.md_steps_completed,
            brief.warnings_not_inspected, sorted(brief.settings_delta)) == (
        True, 1000, ["lincs_warnings: WARNING_STREAM_ABSENT"], ["gen_temp", "nsteps", "ref_t"])


# (each run of the stage, its log and whether it ended ok): a rerun that crashed after a run
# collected whole; a stage whose only run crashed, which no measurement can be of
@pytest.mark.parametrize("runs", [
    (("mdrun_npt_completed.log", True), ("mdrun_settle_crash.log", False)),
    (("mdrun_settle_crash.log", False),),
])
def test_the_brief_of_a_stage_whose_latest_run_failed_is_that_runs(ws_ctx, runs):
    """A run that crashed is inspected as itself: its log, its run, its files; a run before
    it, collected whole, is not mixed in."""
    from tests.conftest import GROMACS_FIXTURES

    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.provenance import ProvenanceEvent

    ws = ws_ctx.workspace
    roots = []
    for n, (log, ok) in enumerate(runs):
        path = ws.root / f"md/{n}/md.log"
        path.parent.mkdir(parents=True)
        path.write_text((GROMACS_FIXTURES / log).read_text())
        roots.append(ws.ledger.append(ProvenanceEvent(
            tool="stage_run", params={"stage": "md"}, knowledge_refs=["stage:md"])))
        ws.ledger.append(ProvenanceEvent(
            tool="job_status", ok=ok, outputs=[ArtifactRef.from_path(path, "log", root=ws.root)],
            knowledge_refs=[f"collects:{roots[-1]}"]))
    brief = inspection.inspect_run(ws_ctx, inspection.RunInspectRequest(stage="md"))
    assert (brief.run_id, brief.stage_files) == (f"md@{roots[-1]}",
                                                 {"log": f"md/{len(runs) - 1}/md.log"})


# (the log a run left, the time step its run input records, the requested time the brief
# states): a coupled run's run input is the MM engine's, its log integrates with its own
# step, so the run input's steps are no requested time of it
REQUESTED = [
    ("gromacs/mdrun_npt_completed.log", "0.002", 2.0),
    ("cpmd/mimic_nve_finished.out", "0.001", None),
]


@pytest.mark.parametrize(("log", "dt", "asked"), REQUESTED)
def test_a_requested_time_is_stated_only_where_the_logs_step_is_the_run_inputs(
        ws_ctx, log, dt, asked):
    import json

    from tests.conftest import GROMACS_FIXTURES

    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.provenance import ProvenanceEvent

    ws = ws_ctx.workspace
    (ws.root / "md").mkdir()
    (ws.root / "md/md.tpr").write_text("run input")
    (ws.root / "md/md.tpr.myrmidon.json").write_text(json.dumps(
        {"run_input": {"nsteps": "1000", "dt": dt}}))
    written = ws.root / "md" / Path(log).name
    written.write_text((GROMACS_FIXTURES.parent / log).read_text())
    submitted = ws.ledger.append(ProvenanceEvent(
        tool="stage_run", params={"stage": "md"}, knowledge_refs=["stage:md"],
        inputs=[ArtifactRef.from_path(ws.root / "md/md.tpr", "tpr", root=ws.root)]))
    ws.ledger.append(ProvenanceEvent(
        tool="job_status", outputs=[ArtifactRef.from_path(written, "log", root=ws.root)],
        knowledge_refs=[f"collects:{submitted}"]))
    brief = inspection.inspect_run(ws_ctx, inspection.RunInspectRequest(stage="md"))
    assert brief.coverage.get("requested_ps") == asked


# (the stage before's settings, this stage's, what the brief states changed): a key one
# stage renders and the other does not is a change; a section only one renders (another
# engine's input), and rows of data read as keys, are not compared
CHANGED = [
    ({"define": "-DPOSRES", "nsteps": "50000"}, {"nsteps": "500000"},
     {"define": ["-DPOSRES", None], "nsteps": ["50000", "500000"]}),
    ({"&CPMD/BERENDSEN IONS": "True", "&CPMD/MAXSTEP": "400"},
     {"&CPMD/NOSE IONS": "True", "&CPMD/MAXSTEP": "200"},
     {"&CPMD/BERENDSEN IONS": ["True", None], "&CPMD/MAXSTEP": ["400", "200"],
      "&CPMD/NOSE IONS": [None, "True"]}),
    ({"nsteps": "10000", "tcoupl": "V-rescale"}, {"&CPMD/MAXSTEP": "100", "nsteps": "100"},
     {"nsteps": ["10000", "100"], "tcoupl": ["V-rescale", None]}),
    ({"&ATOMS/1.0 2.0 3.0": "True", "&MIMIC//scratch/run": "True"},
     {"&ATOMS/1.5 2.0 3.0": "True", "&MIMIC/PATHS": "1"}, {"&MIMIC/PATHS": [None, "1"]}),
]


@pytest.mark.parametrize(("before", "after", "changed"), CHANGED)
def test_the_settings_a_stage_changes_are_those_both_render_or_one_drops(before, after,
                                                                         changed):
    from myrmidon.engines.mimic.cpmd_deck import key_section

    sections = {k: key_section(k) for k in {*before, *after}}
    assert inspection.settings_changed(before, after, sections) == changed


def _file(ws, rel: str, text: str, role: str) -> ArtifactRef:
    path = ws.root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return ArtifactRef.from_path(path, role, root=ws.root)


def _prepared(ws, text: str, finding: str) -> ArtifactRef:
    """A ligand parametrised into ``text`` in its neutral form, reporting ``finding``."""
    itp = _file(ws, "lig/lig.itp", text, "itp")
    ws.ledger.append(ProvenanceEvent(
        tool="ligand_parametrize", outputs=[itp],
        findings=[Finding(id=finding, message="the graph was not compared")],
        result=PreparedForm(molecule="LIG", hydrogens=12, net_charge=0, mode="smiles")))
    return itp


def test_run_provenance_binds_to_run_inputs_and_retains_historical_limitations(ws_ctx):
    """The view of a run reads the calls that made what it ran on, and what they reported
    then; a ligand parametrised again later is not this run's."""
    ws = ws_ctx.workspace
    itp = _prepared(ws, "[ moleculetype ]\nLIG 3\n", "LIGAND_GRAPH_NOT_CHECKED")
    tpr = _file(ws, "md/md.tpr", "run input", "tpr")
    (ws.root / "md/md.tpr.myrmidon.json").write_text(json.dumps({"manifest": "f" * 64}))
    ws.ledger.append(ProvenanceEvent(tool="stage_prepare", inputs=[itp], outputs=[tpr],
                                     knowledge_refs=["stage:md"]))
    submission = ws.ledger.append(ProvenanceEvent(
        tool="stage_run", params={"stage": "md"}, inputs=[tpr], knowledge_refs=["stage:md"]))
    ws.ledger.append(ProvenanceEvent(
        tool="job_status", outputs=[_file(ws, "md/md.xtc", "frames", "trajectory"), _file(
            ws, "md/md.log", (Path(__file__).parents[2] / "fixtures/gromacs/mdrun_npt_completed.log"
                              ).read_text(), "log")],
        knowledge_refs=[f"collects:{submission}"]))
    _prepared(ws, "[ moleculetype ]\nLIG 3\n; again\n", "LIGAND_IDENTITY_CHECKED")

    view = inspection.run_provenance(ws, StageRun.resolve(ws, stage="md"))
    assert ([(p["tool"], p["unchecked_domains"]) for p in view.preparation],
            [(s["subject"], s["chosen"], s["by"]) for s in view.intended_states],
            view.run_id, view.manifest_digest) == (
        [("ligand_parametrize", ["LIGAND_GRAPH_NOT_CHECKED"])],
        [("LIG", "12 hydrogens, net charge 0", "model")], f"md@{submission}", "f" * 64)
    brief = inspection.inspect_run(ws_ctx, inspection.RunInspectRequest(stage="md"))
    assert (brief.ok, brief.system["states"]) == (
        True, [{"subject": "LIG", "chosen": "12 hydrogens, net charge 0", "by": "model"}])
    assert (view.availability["simulated"].state,
            view.availability["simulated"].reason_code) == ("unavailable", inspection.NOT_RECORDED)


def test_a_crashed_stage_no_run_of_which_is_recorded_lists_its_files_as_uncollected(ws_ctx):
    import shutil

    from tests.conftest import GROMACS_FIXTURES

    stage = ws_ctx.workspace.stage("md")
    shutil.copy(GROMACS_FIXTURES / "mdrun_settle_crash.log", stage / "crash.log")
    shutil.copy(GROMACS_FIXTURES / "mdrun_settle_crash.err", stage / "crash.stderr")
    brief = inspection.inspect_run(ws_ctx, inspection.RunInspectRequest(stage="md"))
    assert ({f["collected"] for f in brief.stage_files}, brief.ok, brief.error.code) == (
        {False}, False, "GMX_MDRUN_NOT_FINISHED")


def test_an_energy_file_no_engine_here_reads_is_said_unread(ws_ctx):
    """A run's energy file whose terms no engine reads is said, not listed as a file with no
    terms."""
    from tests.conftest import GROMACS_FIXTURES, planted_segments

    planted_segments(ws_ctx, "md", [{
        "log": ("md/0/md.log", (GROMACS_FIXTURES / "mdrun_npt_completed.log").read_text()),
        "energy": ("md/0/md.ene", "energy file")}])
    brief = inspection.inspect_run(ws_ctx, inspection.RunInspectRequest(stage="md"))
    assert [(f.id, f.details["file"]) for f in brief.findings
            if f.id == "ENERGY_TERMS_UNREAD"] == [("ENERGY_TERMS_UNREAD", "md/0/md.ene")]


def test_a_full_brief_lists_a_trajectorys_frames_and_span_and_the_energy_terms(ws_ctx,
                                                                               nvt_system):
    _, run = prepare_and_run(ws_ctx, "nvt", {"structure": nvt_system["structure"]})
    wait_for(ws_ctx, run.job_id)
    job_status_of(ws_ctx, JobStatusRequest(job_id=run.job_id))
    brief = inspection.inspect_run(ws_ctx, inspection.RunInspectRequest(stage="nvt",
                                                                        detail="full"))
    trajectory = next(f for f in brief.stage_files if f["path"].endswith(".xtc"))
    assert (trajectory["frames"], trajectory["time_span_ps"],
            "Density" in brief.available_energy_terms) == (1, [0.0, 0.0], True)



_T_QM = [100.0, 100.0, 100.0, 100.0, 200.0, 200.0, 300.0, 300.0]


# (the values, the fraction a criterion asks, the values the window takes, its first time
# and mean): eight evenly spaced temperatures, the closing quarter and the closing half; one
# value is a window of itself; no series, or a fraction outside (0, 1], is not measured
@pytest.mark.parametrize(("values", "fraction", "used", "from_ps", "mean"), [
    (_T_QM, 0.25, 2, 7.0, 300.0),
    (_T_QM, 0.5, 4, 5.0, 250.0),
    ([310.0], 0.5, 1, 1.0, 310.0),
    (None, 0.5, None, None, None),
    (_T_QM, 1.5, None, None, None),
])
def test_a_quantity_is_measured_over_the_closing_fraction_a_criterion_asks(
        values, fraction, used, from_ps, mean):
    from myrmidon.core.observable import Series

    series = (Series(time_ps=[float(t) for t in range(1, len(values) + 1)], values=values)
              if values is not None else None)
    got = inspection.over_requested_window("qm_temperature", fraction, series, "K")
    assert got["tail_fraction"] == fraction
    assert (got.get("values_used"), got.get("from_ps"), got.get("mean")) == (used, from_ps,
                                                                              mean)
    assert ("not_measured" in got) is (used is None)
    if used:
        assert (got["values"], got["to_ps"], got["units"]["mean"]) == (len(values),
                                                                       float(len(values)), "K")


def plant_live_attempt(ctx):
    """One stage with a collected run and a newer, receipt-bound running attempt."""
    import hashlib
    import os
    import shutil
    import time
    from types import SimpleNamespace

    import MDAnalysis as mda
    from tests.conftest import FIXTURES, planted_segments

    from myrmidon.core.manifest import Component, Manifest, TemplateAtom, write_atomically
    from myrmidon.core.observation import JobState
    from myrmidon.engines.registry import live_sources
    from myrmidon.execution import receipt
    from myrmidon.execution.backend import CoupledCmd, JobSpec
    from myrmidon.execution.collect import live_frame_origins, progress_origin
    from myrmidon.execution.jobstore import open_jobstore

    ws = ctx.workspace
    stage = "production"
    fixture = (FIXTURES / "cpmd/acetone_bomd_running.out").read_text()
    [earlier] = planted_segments(ctx, stage, [{"qm_log": (
        "collected/cpmd.out", fixture.replace("2.81", "98.21"))}])
    cwd = ws.root / "running"
    cwd.mkdir()
    topology = ws.root / "prepared" / "production.tpr"
    topology.parent.mkdir()
    shutil.copyfile(FIXTURES / "mimic_stage/production.tpr", topology)
    atoms = mda.Universe(str(topology)).atoms
    template = [TemplateAtom(name=a.name, resname=a.resname, resnr=int(a.resid)) for a in atoms]
    manifest = Manifest(n_atoms=len(template), templates={"system": template}, components=[
        Component(id="system#1", molecule="system", kind="other", index=1,
                  start=1, atoms_per_copy=len(template))]).sealed()
    (ws.root / "system").mkdir(exist_ok=True)
    write_atomically(ws.root / "system" / f"{manifest.digest}.system.json", manifest)
    sidecar = topology.with_name(topology.name + ".myrmidon.json")
    sidecar.write_text(json.dumps({"layout": "verified", "manifest": manifest.digest}))
    top = ArtifactRef.from_path(topology, "tpr", ws.root)
    preparation = ws.ledger.append(ProvenanceEvent(
        tool="stage_prepare", knowledge_refs=[f"stage:{stage}"], outputs=[top,
            ArtifactRef.from_path(sidecar, "provenance", ws.root)]))
    deck = cwd / "cpmd.inp"
    # The fixture's time base is supplied by its log header.
    deck.write_text("&CPMD\n MOLECULAR DYNAMICS BO\n MAXSTEP\n 500\n&END\n")
    spec = JobSpec(argv=["cpmd.x", str(deck)], cwd=cwd, stdout="cpmd.out",
                   coupled=[CoupledCmd(argv=["gmx", "mdrun", "-s", str(topology),
                                              "-deffnm", stage])],
                   receipt=str(cwd / ".receipt"), receipt_inputs=[str(topology), str(deck)])
    hashes = {str(topology): top.sha256, str(deck): hashlib.sha256(deck.read_bytes()).hexdigest()}
    store = open_jobstore(ws)
    submission = ws.ledger.append(ProvenanceEvent(
        tool="stage_run", params={"stage": stage}, command=spec.argv,
        knowledge_refs=[f"stage:{stage}"], inputs=[top],
        outputs=[ArtifactRef.from_path(deck, "cpmd_input", ws.root)]))
    job_id, _ = store.reserve("simulated", spec, f"stage:{stage}",
                              {"kind": "mimic", "deffnm": stage, "core_h_estimate": 0,
                               "event_id": submission, "input_hashes": hashes},
                              submission, 1.0, set())
    record = store.get(job_id)
    assert live_sources(record)["topology"] == "../prepared/production.tpr"
    frames_path = cwd / f"{stage}.trr"
    store.set_meta(job_id, progress_origin=progress_origin(record),
                   live_frame_origins=live_frame_origins(record, (frames_path.name,)))
    store.attach(job_id, "fixture-handle")
    receipt.started(spec.receipt, spec.receipt_inputs, cwd, record.submitted_at)
    began = Path(spec.receipt) / receipt.BEFORE
    ns = time.time_ns() - 1_000_000_000
    os.utime(began, ns=(ns, ns))
    store.observe(job_id, JobState.RUNNING, None, observed_at=record.submitted_at)
    log = cwd / spec.stdout
    return SimpleNamespace(job_id=job_id, stage=stage, preparation=preparation, log=log,
                           topology=topology, frames=frames_path, earlier=earlier,
                           submitted=hashes, store=store, fixture=fixture, manifest=manifest)


def test_a_live_inspection_identifies_the_attempt_and_preserves_the_active_history(
        ws_ctx, monkeypatch):
    from myrmidon.analysis import trajectory
    from myrmidon.core.observation import JobState, LiveEvidence
    from myrmidon.core.tool import REGISTRY
    from myrmidon.execution.backend import JobStatus

    fixture = plant_live_attempt(ws_ctx)
    fixture.fixture = "".join(line for line in fixture.fixture.splitlines(keepends=True)
                              if "2.359E-05" not in line and "9.846E-06" not in line)
    job = {"job_id": fixture.job_id}
    ambiguous = REGISTRY.call("stage_inspect", ws_ctx, {"stage": fixture.stage})
    assert ambiguous.error.code == "LIVE_ATTEMPT_SELECTION_REQUIRED"
    assert ambiguous.collected_run == f"{fixture.stage}@{fixture.earlier}"
    for conflict in ({"stage": "elsewhere"}, {"run": ambiguous.collected_run}):
        seen = REGISTRY.call("stage_inspect", ws_ctx, job | conflict)
        assert seen.error.code == "LIVE_SELECTOR_CONFLICT"
    assert REGISTRY.call("stage_inspect", ws_ctx, {"job_id": "foreign"}).error.code == (
        "LIVE_JOB_NOT_FOUND")
    assert REGISTRY.call("stage_inspect", ws_ctx, job | {"log": "collected/cpmd.out"}
                         ).error.code == "INVALID_PARAMS"
    fixture.log.write_bytes(b"not a complete line")
    empty = REGISTRY.call("stage_inspect", ws_ctx, job | {"detail": "recent"})
    assert not empty.result.available
    assert empty.result.sources[0]["pending"]
    # Establish a new complete current stream before any valid evidence has been recorded.
    fixture.log.write_text(fixture.fixture)
    with monkeypatch.context() as patched:
        def must_not_scan(*args, **kwargs):
            raise AssertionError("job_status read trajectory data")

        patched.setattr(trajectory, "live_frame_window", must_not_scan)
        patched.setattr(ws_ctx.backend, "poll", lambda *_: JobStatus(state=JobState.RUNNING))
        poll = REGISTRY.call("job_status", ws_ctx, job | {"wait_seconds": 0})
    assert poll.state == "RUNNING" and poll.progress.step == 2
    assert poll.evidence_age_s is not None and poll.scheduler_observed_at
    assert {"qm_temperature", "pair_distance"} <= set(poll.available_properties)
    assert {"stage_inspect": job | {"detail": "recent"}} in poll.next_call
    measure = next(call["observable_measure"] for call in poll.next_call
                   if "observable_measure" in call)
    assert measure["job_id"] == fixture.job_id and measure["property"] in poll.available_properties
    read = REGISTRY.call("stage_inspect", ws_ctx, job | {"detail": "recent"})
    live = read.result
    assert isinstance(live, LiveEvidence) and live.available
    assert live.preparation == [fixture.preparation]
    assert (live.attempt_id, live.stage, live.observation_id) == (
        fixture.job_id, fixture.stage, read.provenance_id)
    assert live.evidence["series"]["qm_temperature"]["values"] == [2.81]
    assert [r["residual"] for r in live.evidence["last_inner"]["iterations"]] == [
        5.153e-5, 3.369e-5, 2.783e-5]
    assert [r["residual"] for r in live.evidence["inner"]["iterations"]] == [
        8.505e-5, 5.018e-5, 4.105e-5]
    record = ws_ctx.workspace.ledger.get(read.provenance_id)
    assert record.kind == "observe" and record.result == live and not record.outputs
    fixture.log.rename(fixture.log.with_suffix(".old"))
    fixture.log.write_text(fixture.fixture)
    rotated = REGISTRY.call("stage_inspect", ws_ctx, job | {"detail": "recent"})
    assert not rotated.result.available
    assert rotated.result.sources == []
    fixture.store.observe(fixture.job_id, JobState.COMPLETED, 0)
    ended = REGISTRY.call("stage_inspect", ws_ctx, job | {"detail": "recent"}).result
    assert not ended.available and ended.state == "COMPLETED"
    assert ended.collection["next_call"] == {"job_status": job | {"wait_seconds": 0}}
    assert not ended.collection["event"]


def test_live_log_rejects_rewritten_header_outside_its_tail(ws_ctx, monkeypatch):
    import hashlib
    import shutil

    from tests.conftest import FIXTURES

    from myrmidon.analysis import trajectory
    from myrmidon.analysis.live import LOG_BYTES
    from myrmidon.core.tool import REGISTRY
    from myrmidon.engines.mimic.reader import AU_TIME_PS

    fixture = plant_live_attempt(ws_ctx)
    header, body = fixture.fixture.split("        INFR", 1)
    fixture.log.write_text(header + "\n" * (20 * LOG_BYTES) + "        INFR" + body)
    args = {"job_id": fixture.job_id, "property": "qm_temperature", "window": {"last_ps": 1.0}}
    read = REGISTRY.call("observable_measure", ws_ctx, args)
    assert read.result.available and read.result.sources[0]["truncated"]
    inspection = REGISTRY.call("stage_inspect", ws_ctx, {"job_id": fixture.job_id,
                                                        "detail": "recent"}).result
    assert inspection.evidence["frame_clock"] == "ionic"
    assert inspection.evidence["step_ps"] == pytest.approx(10 * AU_TIME_PS)
    assert inspection.evidence["clock_reason"] is None
    assert read.result.evidence["steps"] == [2]
    assert read.result.evidence["times_ps"] == pytest.approx([20 * AU_TIME_PS])
    frames = inspection.evidence["frames"]
    assert not frames["available"] and not fixture.frames.exists()
    assert ws_ctx.workspace.relpath(fixture.frames) in frames["omitted_sources"]
    source = read.result.sources[0]
    original = fixture.log.read_bytes()
    gap = source["continuity"]
    assert gap["start_byte"] == source["header_end_byte"]
    assert gap["end_byte"] == source["start_byte"]
    assert gap["sha256"] == hashlib.sha256(original[gap["start_byte"]:gap["end_byte"]]).hexdigest()
    assert source["end_byte"] - source["start_byte"] <= LOG_BYTES
    older = REGISTRY.call("observable_measure", ws_ctx,
                          args | {"before_byte": source["older_before_byte"]}).result
    assert older.sources[0]["end_byte"] == source["start_byte"]

    shutil.copyfile(FIXTURES / "mimic_stage/01_production/production.trr", fixture.frames)
    decode = trajectory.live_frame_window
    marker = b" PROGRAM CPMD STARTED\n"
    position = gap["start_byte"] + 256 * 1024 - 10

    def restart_during_read(*args, **kwargs):
        decoded = decode(*args, **kwargs)
        assert decoded["available"] and decoded["times_ps"][1] == pytest.approx(1000 * AU_TIME_PS)
        with fixture.log.open("r+b") as stream:
            stream.seek(position)
            stream.write(marker)
        return decoded

    with monkeypatch.context() as patched:
        patched.setattr(trajectory, "live_frame_window", restart_during_read)
        during = REGISTRY.call("observable_measure", ws_ctx, {
            "job_id": fixture.job_id, "property": "pair_distance", "pairs": {"C1-C2": [1, 2]},
        }).result
    assert not during.available and not during.sources
    assert fixture.log.stat().st_size == len(original)
    later = REGISTRY.call("observable_measure", ws_ctx, args).result
    assert not later.available and not later.sources

    start = original.index(b"10.0000", original.index(b"TIME STEP FOR IONS:"))
    assert start < source["header_end_byte"] < source["start_byte"]
    with fixture.log.open("r+b") as stream:
        stream.seek(position)
        stream.write(original[position:position + len(marker)])
        stream.seek(start)
        stream.write(b"20.0000")
    updated = REGISTRY.call("observable_measure", ws_ctx, args)
    assert not updated.result.available
    assert not updated.result.sources
