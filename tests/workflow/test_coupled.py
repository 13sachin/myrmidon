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


def test_a_coupled_job_stuck_at_its_first_step_is_seen_cancelled_and_handed_on_with_facts(
        ws_ctx, tmp_path, monkeypatch):
    import json
    import os
    import shutil
    from datetime import UTC, datetime, timedelta
    from types import SimpleNamespace

    import pytest
    from tests.conftest import (
        ACETONE,
        GROMACS_FIXTURES,
        QM_HAMILTONIAN,
        prepare_and_run,
        prepqm_answers,
    )
    from tests.unit.server.agent.test_loop import FakeMessage, FakeResponse, FakeToolCall, scripted

    from myrmidon.analysis import live
    from myrmidon.core import mandate
    from myrmidon.core.artifacts import sha256_file
    from myrmidon.core.lineage import RECOVERY_CANDIDATE_PREFIX, recovery_revision
    from myrmidon.core.observation import JobState
    from myrmidon.core.stage_run import StageRun
    from myrmidon.core.workspace import Workspace
    from myrmidon.engines.mimic.diagnostics import cpmd_facts
    from myrmidon.execution import collect, jobs
    from myrmidon.execution.accounting import spec_core_h
    from myrmidon.execution.backend import JobStatus
    from myrmidon.execution.jobstore import open_jobstore
    from myrmidon.execution.simulated import Completed, SimulatedBackend
    from myrmidon.orchestration import continuation, pipeline
    from myrmidon.orchestration.report import StudyReportRequest, write_study_report
    from myrmidon.server.agent.loop import StopReason
    from myrmidon.server.agent.transcript import Transcript
    from myrmidon.server.agent.workflow import LEAD_EPISODE, WorkflowRunner

    ws = ws_ctx.workspace
    stage, successor = "sample", "followup"
    inputs = ws.stage("input")
    top = inputs / "acetone_equilibrated.top"
    gro = inputs / "acetone_equilibrated.gro"
    shutil.copyfile(ACETONE / top.name, top)
    shutil.copyfile(ACETONE / "acetone.itp", inputs / "acetone.itp")
    shutil.copytree(ACETONE / "amber03.ff", inputs / "amber03.ff")
    rows = (ACETONE / gro.name).read_text().splitlines()
    box_x = float(rows[-1].split()[0])
    for row in range(2, 12):
        line = rows[row]
        x = (float(line[20:28]) + 1.26) % box_x
        rows[row] = f"{line[:20]}{x:8.3f}{line[28:]}"
    gro.write_text("\n".join(rows) + "\n")

    prepqm_answers(ws_ctx.process, "act_table")
    ws_ctx.process.answer("gromacs", "grompp", writes={
        "-o": FIXTURES / "cpmd" / "native_state.tpr",
        "-po": GROMACS_FIXTURES / "mdout_2021.6_defaults.mdp",
        "-pp": GROMACS_FIXTURES / "grompp_pp_acetone_equilibrated.top",
    })
    selected = REGISTRY.call("qm_region", ws_ctx, {
        "topology": ws.relpath(top), "coords": ws.relpath(gro),
        "selections": ["add resname is ACT"], "padding_nm": 0.4,
    })
    assert selected.ok, selected.summary

    question = "How does the solute geometry vary under coupled dynamics?"
    protocol = REGISTRY.call("protocol_write", ws_ctx, {
        "system_files": [{"path": ws.relpath(gro), "kind": "structure"},
                         {"path": ws.relpath(top), "kind": "topology"}],
        "selections": {"solute": {"of": "ligand"}},
        "hamiltonian": QM_HAMILTONIAN,
        "stages": [_qmmm("reference"), _qmmm(stage, steps=20, starts_from=stage),
                   _qmmm(successor, starts_from=stage)],
        "observables": {"solute_rmsd": {"property": "rmsd", "target": "solute",
                                       "over": stage}},
        "active_site": {"kind": "single_state", "state": "solvated", "production": [stage],
                        "primary": [{"stage": stage, "deliverable": "solute_rmsd"}]},
    })
    assert protocol.ok, protocol.summary
    # The default terms: wake at 10 % of the booking with no step, stop at 25 %.
    proposal = REGISTRY.call("mandate_write", ws_ctx, {
        "question": question, "ceiling_core_h": 100.0, "model_fixes": 1, "reruns": 1,
    })
    assert proposal.ok and proposal.status == "ready", proposal.summary
    assert proposal.watch_defaults and proposal.watch == mandate.watch_view(
        mandate.read_mandate(ws))

    episodes = tmp_path / "episodes"

    def unexpected(*args, **kwargs):
        pytest.fail("unexpected model turn")

    def run(lead=unexpected, operator=unexpected, critic=unexpected, *, resume=True):
        return WorkflowRunner(
            "scripted", ws_ctx, transcript_dir=episodes, lead_completion_fn=lead,
            critic_completion_fn=critic, operator_completion_fn=operator,
        ).run(question, resume=resume)

    assert run(scripted(FakeMessage(content="The protocol is ready.")), critic=scripted(
        FakeMessage(content='{"decision":"approve","issues":[]}')), resume=False).awaits_approval
    held = mandate.read_mandate(ws)
    mandate.record_approval(ws, held, approver="researcher", via="terminal")

    _, earlier = prepare_and_run(ws_ctx, "reference")
    reference = {"job_id": earlier.job_id, "wait_seconds": 0}
    assert REGISTRY.call("job_status", ws_ctx, reference).state == JobState.RUNNING
    completed = REGISTRY.call("job_status", ws_ctx, reference)
    assert completed.ok and completed.state == JobState.COMPLETED, completed.summary
    reference_log = next(a.path for a in completed.artifacts if a.role == "qm_log")
    assert cpmd_facts(ws.resolve(reference_log).read_text())["qm_temperature_last_k"] > 0
    prior_spend = jobs.spent_under_mandates(
        ws, {held.digest}, ws_ctx.backend, ws_ctx.config.compute).used
    prepared = REGISTRY.call("stage_prepare", ws_ctx, {"stage": stage})
    assert prepared.ok, prepared.summary
    periodic = selected.periodic
    assert periodic["unwrapped"] and periodic["moved_atoms"] > 0
    whole = ws.resolve(periodic["structure"])
    assert whole.is_file() and whole != gro
    partition = ws.ledger.get(selected.provenance_id)
    (sidecar,) = [a for a in partition.outputs if a.role == "provenance"]
    assert json.loads(ws.resolve(sidecar.path).read_text())["periodic"] == periodic
    compile_args = ws_ctx.process.argv("gromacs", "grompp")[-1]
    compiled_frame = Path(compile_args[compile_args.index("-c") + 1])
    assert sha256_file(compiled_frame) == sha256_file(whole)
    longest = periodic["longest_internal_bond"]
    assert longest["distance_nm"] == pytest.approx(0.152, abs=0.005)
    assert len({atom["serial"] for atom in longest["atoms"]}) == 2

    # Use the simulator's booking and receipts, with delayed cancellation and accounting.
    seconds = 0.0
    epoch = datetime.now(UTC)
    queue_s = 30
    walltime_min = 60
    limit_s = walltime_min * 60
    wake_s, stop_s, stopped_s = 360, 900, 902
    checkpoint = wake_s + 1
    samples = (0, wake_s - 1, wake_s, wake_s + 1, stop_s - 1, stop_s, stop_s + 1)
    residuals = [5.153e-5, 3.369e-5, 2.783e-5]
    fixture = (FIXTURES / "cpmd" / "acetone_bomd_running.out").read_text()
    # The engine's startup output exceeds one bounded read before the first look.
    header = " MPI startup message\n" * 4000 + fixture.split("       NFI", 1)[0]
    assert len(header.encode()) > 64 * 1024
    scf = fixture.split("        INFR", 2)[1].splitlines(keepends=True)
    polls = []
    sends = []
    billed_seconds = None
    completed_seconds = 11
    recovering = False
    accounting_reads = []
    replacement_launches = []

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return (epoch + timedelta(seconds=seconds)).astimezone(tz)

    class PauseReplay(BaseException):
        pass

    def advance_clock(delay):
        nonlocal seconds
        assert delay > 0
        if recovering:
            seconds += delay
            if seconds - queue_s - stopped_s > 60:
                pytest.fail("the simulated replacement or successor did not finish")
            return
        elapsed = seconds - queue_s
        if elapsed >= checkpoint:
            raise PauseReplay
        seconds = queue_s + min(t for t in samples if t > elapsed)

    class Scheduler(SimulatedBackend):
        def submit(self, spec):
            if recovering and spec.cwd.parent == ws.stage(stage):
                replacement = store.get(spec.attempt_id)
                replacement_launches.append(replacement.job_id)
                assert replacement.meta["recovery_parent"] == submission
                assert replacement.spec.attempt_id != job_id
                assert not replacement.meta.get("watch")
                assert not store.cancellations(replacement.job_id)
                assert replacement.meta.get("core_h_billed") is None
                assert spend().in_flight == replacement.meta["core_h_estimate"]
            return super().submit(spec)

        def poll(self, handle, spec, *, timeout=60):
            elapsed = seconds - queue_s
            polls.append(elapsed)
            if elapsed < 0:
                return JobStatus(state=JobState.QUEUED, observed_at=Clock.now(UTC).isoformat())
            status = super().poll(handle, spec, timeout=timeout)
            if status.state == JobState.RUNNING and not recovering:
                log = spec.cwd / spec.stdout
                previous = log.read_text() if log.exists() else ""
                if not previous:
                    text = header + "       NFI   TEMPP           EKS      ECLASSIC"
                    log.write_text(text + "         DIS    TCPU\n        INFR" + "".join(scf[:3]))
                extra = "".join(row for edge, row in ((wake_s, scf[3]), (stop_s, scf[4]))
                                if elapsed >= edge and row not in previous)
                if extra:
                    with log.open("a") as out:
                        out.write(extra)
                if not previous or extra:
                    os.utime(log, (Clock.now(UTC).timestamp(),) * 2)
            return status

        def cancel(self, handle, spec):
            sends.append((handle, seconds - queue_s))
            return super().cancel(handle, spec)

        def elapsed_s(self, handle, spec):
            accounting_reads.append(handle)
            return (billed_seconds if sends and handle == sends[0][0]
                    else super().elapsed_s(handle, spec))

    ws_ctx.backend = Scheduler(lambda spec: Completed(elapsed_s=completed_seconds),
                               clock=lambda: Clock.now(UTC), run_for_s=limit_s,
                               cancel_delay_polls=1)
    ws_ctx.config.compute.unmeasured_walltime_min = walltime_min
    for module in (jobs, collect, live):
        monkeypatch.setattr(module, "datetime", Clock)
    monkeypatch.setattr(pipeline, "time", SimpleNamespace(
        monotonic=lambda: seconds, sleep=advance_clock))

    transcript = Transcript(episodes, episode_id=LEAD_EPISODE)
    asks_before = [e for e in transcript.events() if e.get("phase") == "decision"]
    observations = []
    prompts = []
    decision = {"action": "wait", "reason": "Allow another SCF interval for the first step.",
                "observations": observations}

    def lead(model, messages, tools, **kwargs):
        if not prompts:
            prompt = messages[-1]["content"]
            wake = json.loads(prompt.split("\nWatch record\n", 1)[1])
            prompts.append(wake)
            job_id = wake["job_id"]
            progress = wake["evidence"]["progress"]
            scheduler = wake["evidence"]["scheduler"]
            assert (wake["stage"], wake["job_state"], wake["digest"], wake["terms"]) == (
                stage, "RUNNING", held.digest, ["wake_no_step_share"])
            assert (scheduler["execution_s"], scheduler["requested_limit_s"],
                    scheduler["effective_limit_s"], scheduler["elapsed_share"]) == (
                wake_s, limit_s, limit_s, 0.10)
            assert (progress["attempt_id"], progress["steps_completed"],
                    progress["steps_requested"]) == (job_id, 0, 20)
            schemas = {tool["function"]["name"]: tool["function"]["parameters"] for tool in tools}
            for name in ("stage_inspect", "observable_measure"):
                assert "job_id" in schemas[name]["properties"]
            inspect = {"job_id": job_id, "detail": "recent"}
            assert {"stage_inspect": inspect} in wake["next_calls"]
            frame = {"job_id": job_id, "property": "pair_distance", "pairs": {"C1-C2": [1, 2]}}
            return FakeResponse(FakeMessage(tool_calls=[
                FakeToolCall("stage_inspect", inspect), FakeToolCall("observable_measure", frame)]))

        assert not observations, "unexpected model turn after the recorded wait"
        inspection, measurement = [e["obs"]["result"] for e in transcript.events()
                                   if e["kind"] == "tool_result"]
        for result in (inspection, measurement):
            assert result["attempt_id"] == prompts[0]["job_id"] and result["provisional"]
            observations.append(result["observation_id"])
        assert inspection["available"]
        evidence = inspection["evidence"]
        assert [row["residual"] for row in evidence["inner"]["iterations"]] == residuals
        assert "qm_temperature" not in evidence["series"]
        assert not measurement["available"]
        assert measurement["reason"] == "no trajectory has a verified attempt boundary"
        # A reply in prose around a fenced object, naming an unknown ID, is recorded.
        reply = {**decision, "observations": [*observations, "not-an-id"], "extra": 1}
        return FakeResponse(FakeMessage(
            content=f"Waiting.\n```json\n{json.dumps(reply)}\n```\nThat is all."))

    with pytest.raises(PauseReplay):
        pytest.fail(run(lead).blocker)
    (wake,) = prompts
    decision = {**decision, "notes": ["not-an-id"]}
    job_id = wake["job_id"]
    store = open_jobstore(ws)
    attempt = store.get(job_id)
    submission = attempt.meta["event_id"]
    hashes = attempt.meta["input_hashes"]
    assert hashes and all(sha256_file(Path(path)) == digest for path, digest in hashes.items())
    assert earlier.job_id != job_id and submission == wake["incident"]["submission"]
    assert wake["incident"]["paths"]["log"] == ws.relpath(attempt.spec.cwd / attempt.spec.stdout)
    assert all(ws.ledger.get(ref).result.attempt_id == job_id for ref in observations)
    assert [(e["tool"], e["args"]["job_id"]) for e in transcript.events()
            if e["kind"] == "tool_call"] == [
        ("stage_inspect", job_id), ("observable_measure", job_id),
    ]
    assert attempt.spec.resources.walltime_min == walltime_min
    assert min(polls) < 0 and wake_s - 1 in polls
    assert not sends
    (saved_wake,) = jobs.watch_records(ws, job_id=job_id)
    assert (saved_wake["event_id"], saved_wake["state"], saved_wake["decision"]) == (
        wake["event_id"], "delivered", decision)
    assert store.pending_watch(job_id) is None

    ws_ctx.workspace = ws = Workspace.open(ws.root)
    checkpoint = stop_s + 1
    with pytest.raises(PauseReplay):
        pytest.fail(run().blocker)
    assert sends == [(attempt.handle, stop_s)]
    assert stop_s - 1 in polls
    saved_wake, cancellation = jobs.watch_records(ws, job_id=job_id)
    assert cancellation["terms"] == ["cancel_no_step_share"]
    assert cancellation["event_id"] != saved_wake["event_id"]
    clock = cancellation["evidence"]["scheduler"]
    assert (clock["execution_s"], clock["requested_limit_s"], clock["effective_limit_s"],
            clock["elapsed_share"]) == (stop_s, limit_s, limit_s, 0.25)
    assert cancellation["evidence"]["progress"]["steps_completed"] == 0
    assert cancellation["evidence"]["progress"]["inner"]["iteration"] == 4
    assert cancellation["evidence"]["evidence_age_s"] == pytest.approx(0, abs=1e-5)
    assert cancellation["evidence"]["prior_decisions"] == [
        {"event_id": saved_wake["event_id"], **decision}]
    assert store.get(job_id).state == JobState.RUNNING
    (request,) = store.cancellations(job_id)
    assert (request.observation_ref, request.actor, request.result.disposition) == (
        cancellation["event_id"], "watch", "accepted")
    assert cancellation["cancellation"]["status"] == "pending"
    assert cancellation["incident"]["collection"] is None
    assert [rec.job_id for rec in store.list() if rec.label == f"stage:{stage}"] == [job_id]

    def spend():
        return jobs.spent_under_mandates(ws, {held.digest}, ws_ctx.backend, ws_ctx.config.compute)

    def check_handoff(incident):
        nonlocal billed_seconds
        assert (incident["job_id"], incident["submission"], incident["trigger"]["cause"],
                incident["trigger"]["event_id"]) == (
            job_id, submission, "watch_cancelled", cancellation["event_id"])
        terminal = incident["terminal"]
        assert terminal["state"] == "CANCELLED" and terminal["log"]["status"] == "available"
        assert terminal["facts"]["inner"]["iteration"] == 4
        assert ws.resolve(terminal["log"]["path"]).is_file() and incident["log_tail"]
        assert prepared.provenance_id in {event["event_id"]
                                          for event in incident["preparation"]}
        (earlier_stage,) = incident["earlier_stages"]
        (earlier_attempt,) = earlier_stage["attempts"]
        assert earlier_attempt["job_id"] == earlier.job_id
        assert {row["path"] for row in earlier_attempt["outputs"]} >= {reference_log}
        assert incident["budget"]["reserved_core_h"] == 0
        assert incident["budget"]["used_core_h"] == round(
            prior_spend + attempt.meta["core_h_estimate"], 3)
        assert {row["path"]: row["sha256"] for row in incident["attempt"]["receipt_inputs"]} == {
            ws.relpath(Path(path)): digest for path, digest in hashes.items()
        }
        assert incident["same_stage_siblings"] == []
        assert incident["recovery"]["requires_authorized_preparation"]
        assert incident["recovery"]["operator_wakes_remaining"] == 0
        assert terminal["charge"] == {"billed_core_h": None,
                                      "estimated_core_h": attempt.meta["core_h_estimate"]}
        assert ws.ledger.get(incident["collection"]).ok is False
        assert [e for e in transcript.events() if e.get("phase") == "decision"] == asks_before
        assert len([e for e in transcript.events() if e.get("phase") == "operator"]) == 1
        assert [rec.job_id for rec in store.list() if rec.label == f"stage:{stage}"] == [job_id]
        assert all(sha256_file(Path(path)) == digest for path, digest in hashes.items())

        assert sends == [(attempt.handle, stop_s)]
        assert not store.pending_watch(job_id)
        final_wake, final_stop = jobs.watch_records(ws, job_id=job_id)
        assert final_stop["cancellation"]["confirmed"]
        assert final_stop["incident"]["collection"] == incident["collection"]
        assert final_wake["decision"] == decision
        estimate = attempt.meta["core_h_estimate"]
        assert (final_stop["charge"]["status"], final_stop["charge"]["core_h"]) == (
            "estimated", estimate)

        assert (spend().used, spend().in_flight) == (round(prior_spend + estimate, 3), 0)
        billed_seconds = stopped_s
        settled = spec_core_h(attempt.spec, ws_ctx.config.compute, minutes=billed_seconds / 60)
        reads = accounting_reads.count(attempt.handle)
        assert spend().used == round(prior_spend + settled, 3)
        assert spend().used == round(prior_spend + settled, 3)
        assert accounting_reads.count(attempt.handle) == reads + 1

        return settled

    def check_watch_report(settled):
        report = write_study_report(ws_ctx, StudyReportRequest(), drafted=True)
        data = json.loads(ws.resolve(report.data_path).read_text())
        reported_wake, reported_stop = data["watch_events"]
        assert reported_wake["event_id"] == wake["event_id"]
        assert reported_wake["job_id"] == job_id
        assert reported_wake["incident"]["submission"] == submission
        assert reported_wake["decision"] == decision
        assert reported_stop["event_id"] == cancellation["event_id"]
        assert reported_stop["charge"]["status"] == "settled"
        assert reported_stop["charge"]["billed_core_h"] == settled
        assert reported_wake["incident"]["final_measurement"] is None
        assert {row["event"] for row in data["provisional_observations"]
                if row["attempt_id"] == job_id and row["provisional"]} == set(observations)
        delivered = [e["event_id"] for e in transcript.events()
                     if e.get("phase") == "running_watch"]
        assert delivered == [wake["event_id"]]

    original_tpr = ws.resolve(prepared.files["tpr"])
    original_tpr_hash = sha256_file(original_tpr)

    def inputs_unchanged():
        assert sha256_file(original_tpr) == original_tpr_hash
        assert all(sha256_file(Path(path)) == digest for path, digest in hashes.items())

    prepare_call = {"stage": stage, "recovery": True}
    run_call = {"stage": stage}
    operator_turns = 0
    incident = revision = None
    settled = 0.0

    def operator(model, messages, tools, **kwargs):
        nonlocal incident, operator_turns, recovering, revision, settled
        operator_turns += 1
        phase = next(e for e in reversed(transcript.events()) if e.get("phase") == "operator")
        diagnostic = Transcript(episodes, episode_id=phase["episode_id"])
        results = [e for e in diagnostic.events() if e["kind"] == "tool_result"]
        if operator_turns == 1:
            incident = json.loads(messages[-1]["content"].rsplit("\n", 1)[-1])
            settled = check_handoff(incident)
            check_watch_report(settled)
            inputs_unchanged()

            # Vary only the compiler version label in the TPR header.
            generated = (FIXTURES / "cpmd" / "native_state.tpr").read_bytes()
            regenerated = tmp_path / "regenerated.tpr"
            regenerated.write_bytes(generated.replace(b"VERSION 2021.6", b"VERSION 2021.7", 1))
            ws_ctx.process.answer("gromacs", "grompp", writes={
                "-o": regenerated,
                "-po": GROMACS_FIXTURES / "mdout_2021.6_defaults.mdp",
                "-pp": GROMACS_FIXTURES / "grompp_pp_acetone_equilibrated.top",
            })
        if operator_turns == 2:
            resumed = json.loads(messages[-1]["content"].rsplit("\n", 1)[-1])
            assert resumed["submission"] == submission
            assert resumed["collection"] == incident["collection"]
            assert resumed["recovery"] == {**incident["recovery"], "operator_turns_used": 1}
            assert not resumed["recovery"]["revision_published"]
        if operator_turns <= 2:
            return FakeResponse(FakeMessage(tool_calls=[
                FakeToolCall("stage_prepare", prepare_call, call_id="prepare_replacement")]))
        if operator_turns == 3:
            (preparation,) = results
            assert preparation["ok"], preparation["obs"]
            inputs_unchanged()
            assert [rec.job_id for rec in store.list() if rec.label == f"stage:{stage}"] == [job_id]

            revision = recovery_revision(ws, stage=stage, submission=submission,
                                         mandate_digest=held.digest)
            assert revision is not None
            assert revision["collection"] == incident["collection"]
            assert revision["source_preparation"] == prepared.provenance_id
            revised_tpr = revision["files"]["tpr"]
            assert revision["hashes"][revised_tpr] != original_tpr_hash
            assert revision["hashes"][revised_tpr] == sha256_file(ws.resolve(revised_tpr))
            assert ws.resolve(revised_tpr).is_relative_to(ws.resolve(revision["directory"]))
            assert spend().total == round(prior_spend + settled, 3)
            assert held.ceiling_core_h - spend().total >= attempt.meta["core_h_estimate"]
            recovering = True
            ws_ctx.backend.run_for_s = 0
            return FakeResponse(FakeMessage(tool_calls=[
                FakeToolCall("stage_run", run_call, call_id="submit_replacement")]))
        pytest.fail("unexpected operator turn after submission")

    def synthesize(model, messages, tools, **kwargs):
        assert [e for e in transcript.events() if e.get("phase") == "decision"] == asks_before
        return FakeResponse(FakeMessage(content="The completed runs are ready for analysis."))

    seconds = queue_s + stopped_s
    checkpoint = stopped_s
    rename = Path.rename

    def interrupt_publication(candidate, target):
        if candidate.name.startswith(RECOVERY_CANDIDATE_PREFIX):
            raise KeyboardInterrupt
        return rename(candidate, target)

    with monkeypatch.context() as boundary:
        boundary.setattr(Path, "rename", interrupt_publication)
        interrupted = run(operator=operator)
    (first,) = interrupted.operator_episodes
    assert (first.stop_reason, first.n_turns) == (StopReason.INTERRUPTED, 1)
    assert (first.prompt_tokens, first.completion_tokens) == (100, 50)
    ws_ctx.workspace = ws = Workspace.open(ws.root)
    store = open_jobstore(ws)
    (pending,) = [a for event in ws.ledger.events() for a in event.outputs
                  if a.role == "recovery_revision"]
    assert not ws.resolve(pending.path).exists()
    assert recovery_revision(ws, stage=stage, submission=submission,
                             mandate_digest=held.digest) is None
    saved = continuation.State(ws.state_dir / continuation.RECOVERY_FILE, held.digest)
    assert saved.fixes == 1 and saved.operator_reservations[submission]["turns"] == 1
    assert not saved.reruns and not replacement_launches
    inputs_unchanged()

    result = run(lead=synthesize, operator=operator, critic=scripted(FakeMessage(
        content='{"decision":"needs_researcher","issues":["Analysis remains open."]}')))
    (episode,) = result.operator_episodes
    assert (episode.stop_reason, episode.n_turns, episode.n_tool_calls) == (
        StopReason.COMPLETED, 2, 2), episode.error or result.blocker
    assert first.n_turns + episode.n_turns == operator_turns == 3
    assert episode.tokens_known
    assert (episode.prompt_tokens, episode.completion_tokens) == (200, 100)
    diagnostic = Transcript(episodes, episode_id=episode.episode_id)
    assert [(e["tool"], e["args"]) for e in diagnostic.events() if e["kind"] == "tool_call"] == [
        ("stage_prepare", prepare_call), ("stage_run", run_call),
    ]
    prep_result, submitted = [e for e in diagnostic.events() if e["kind"] == "tool_result"]
    assert prep_result["ok"] and submitted["ok"], submitted["obs"]
    replacement_id = submitted["obs"]["job_id"]
    assert replacement_launches == [replacement_id]
    assert [e["episode_id"] for e in transcript.events() if e.get("phase") == "operator"] == [
        first.episode_id, episode.episode_id,
    ]

    settled_spend = spend()
    account_reads = list(accounting_reads)
    ws_ctx.workspace = ws = Workspace.open(ws.root)
    store = open_jobstore(ws)
    original, replacement = store.get(job_id), store.get(replacement_id)
    assert [rec.job_id for rec in store.list() if rec.label == f"stage:{stage}"] == [
        job_id, replacement_id,
    ]
    (next_job,) = [rec for rec in store.list() if rec.label == f"stage:{successor}"]
    assert original.state == JobState.CANCELLED
    assert replacement.state == next_job.state == JobState.COMPLETED, result.blocker
    assert original.meta["input_hashes"] == hashes
    assert replacement.meta["recovery_parent"] == submission
    assert original.spec.cwd != replacement.spec.cwd
    inputs_unchanged()

    publication = ws.ledger.get(prep_result["provenance_id"])
    (manifest,) = [a for a in publication.outputs if a.role == "recovery_revision"]
    assert sha256_file(ws.resolve(manifest.path)) == manifest.sha256
    assert json.loads(ws.resolve(manifest.path).read_text()) == revision
    assert all(sha256_file(ws.resolve(path)) == digest
               for path, digest in revision["hashes"].items())
    prior_run = StageRun.resolve(ws, stage=stage, run=submission)
    assert prior_run.status == "failed"
    (prior_segment,) = prior_run.segments
    assert prior_segment.collection == incident["collection"]
    assert prior_run.artifact("log").path == incident["terminal"]["log"]["path"]

    replacement_submission = replacement.meta["event_id"]
    recovered_run = StageRun.resolve(ws, stage=stage, run=replacement_submission)
    assert recovered_run.status == "collected"
    (recovered_segment,) = recovered_run.segments
    revised_tpr = revision["files"]["tpr"]
    compiled = next(a for a in recovered_segment.inputs if a.role == "inputs.tpr")
    assert recovered_run.verified(compiled).path == revised_tpr
    for job, tpr_hash in ((original, original_tpr_hash), (replacement, compiled.sha256)):
        argv = job.spec.coupled[0].argv
        tpr = Path(argv[argv.index("-s") + 1])
        assert tpr.is_relative_to(job.spec.cwd)
        assert sha256_file(tpr) == job.meta["input_hashes"][str(tpr)] == tpr_hash

    for job, collected_run, steps in (
        (replacement, recovered_run, 20), (next_job, StageRun.of(ws, successor), 10),
    ):
        (segment,) = collected_run.segments
        assert segment.submission == job.meta["event_id"]
        assert ws.ledger.get(segment.collection).ok
        log = ws.resolve(collected_run.artifact("log").path)
        assert cpmd_facts(log.read_text())["md_steps_completed"] == steps
        collected_run.artifact("trajectory")
        collected_run.artifact("restart")
        assert not jobs.watch_records(ws, job_id=job.job_id)

    next_submission = ws.ledger.get(next_job.meta["event_id"])
    restart = recovered_run.artifact("restart")
    assert any(a.path == restart.path and a.sha256 == restart.sha256
               for a in next_submission.inputs)
    state = continuation.State(ws.state_dir / continuation.RECOVERY_FILE, held.digest)
    assert state.fixes == 1 and set(state.operator_reservations) == {submission}
    assert state.operator_reservations[submission]["turns"] == operator_turns
    assert state.reruns == {submission: 1}
    charges = [spec_core_h(job.spec, ws_ctx.config.compute, minutes=completed_seconds / 60)
               for job in (replacement, next_job)]
    assert [job.meta["core_h_billed"] for job in (original, replacement, next_job)] == [
        settled, *charges,
    ]
    assert spend() == settled_spend == (round(prior_spend + settled + sum(charges), 3), 0)
    assert accounting_reads == account_reads
    assert sends == [(original.handle, stop_s)]
    check_watch_report(settled)
