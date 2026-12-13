"""A coupled stage's run read on CPMD's clock, from an excerpt of a real coupled production
(tests/fixtures/mimic_stage/README.md); the GROMACS half's energy menu and series answered
with their recorded output."""

import json
import shutil
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import pytest
from MDAnalysis.lib.formats.libmdaxdr import TRRFile
from tests.conftest import _qmmm, coupled_study

from myrmidon.analysis.measure import MeasurementSpec, execute_measurement, resolve_measurement
from myrmidon.analysis.segments import engine_reading, joined
from myrmidon.core.artifacts import ArtifactRef
from myrmidon.core.provenance import ProvenanceEvent
from myrmidon.core.stage_run import StageRun
from myrmidon.engines.mimic.collect import diagnose_log
from myrmidon.engines.mimic.reader import AU_TIME_PS
from myrmidon.engines.registry import live_history
from myrmidon.execution.backend import JobSpec, JobState
from myrmidon.execution.jobstore import JobRecord

EXCERPT = Path(__file__).parents[3] / "fixtures" / "mimic_stage" / "coupled_excerpt"
#: the ions' time step the excerpt's log states, 10 a.u., in ps
STEP_PS = 10 * AU_TIME_PS
#: each file of a segment and the role its collection records it under
ROLES = {"qm_production.trr": "trajectory", "qm_production.edr": "energy",
         "cpmd.out": "qm_log", "ENERGIES": "energies", "DIPOLE": "dipole"}


def test_live_cpmd_history_keeps_pending_temperatures_and_scf_iterations_separate(tmp_path):
    log = Path(__file__).parents[3] / "fixtures" / "cpmd" / "acetone_bomd_running.out"
    text = log.read_text()
    before_step, _, _ = text.partition("         2     0.4")
    head = text[:text.index("       NFI   TEMPP")]
    record = JobRecord(job_id="job-coupled", backend="synthetic", handle="coupled",
                       spec=JobSpec(argv=["cpmd"], cwd=tmp_path), state=JobState.RUNNING,
                       submitted_at="synthetic", meta={"kind": "mimic"})

    pending = live_history(record, log_text=before_step, header=head, offset=0)
    assert pending["last_step"] == 1
    assert "qm_temperature" not in pending["series"]
    assert pending["last_inner"]["step"] is None

    recent = live_history(record, log_text=text, header=head, offset=0)
    assert recent["frame_clock"] == "ionic"
    assert recent["last_step"] == 2
    assert recent["step_ps"] == pytest.approx(STEP_PS)
    for prop, expected in (("qm_temperature", 2.81), ("mm_temperature", 0.42)):
        series = recent["series"][prop]
        assert series["steps"] == [2]
        assert series["values"] == [expected]
        assert series["times_ps"] == pytest.approx([2 * STEP_PS])
        assert series["unit"] == "K"
    assert "total_energy" not in recent["series"]
    assert recent["last_inner"]["step"] == 2
    assert recent["last_inner"]["iteration"] == 5
    assert recent["inner"]["iteration"] == 3
    assert recent["inner"]["residual_definition"] == "GEMAX"
    assert [sample["residual"] for sample in recent["inner"]["iterations"]] == [
        8.505e-5, 5.018e-5, 4.105e-5]

    block_start = text.rfind("        INFR")
    active_only = live_history(record, log_text=text[block_start:], header=head,
                               offset=len(text[:block_start].encode()))
    assert active_only["available"]
    assert active_only["last_step"] is None
    assert active_only["inner"] == {**recent["inner"], "limit": None}

    other = text.replace("5.018E-05", "6.018E-05").replace(
        "           3     4.105E-05", "        ODIIS RESET\n           3     4.105E-05")
    reset = live_history(record, log_text=other, header=head, offset=0)
    assert reset["inner"]["iteration"] == recent["inner"]["iteration"]
    assert reset["inner"]["iterations"][1]["residual"] == 6.018e-5
    assert reset["inner"]["markers"][0]["after_samples"] == 2
    assert reset["warnings"]["odiis_resets"] == 1


@pytest.mark.parametrize(("logged", "digest_matches", "expected"), [
    ("", True, STEP_PS), ("", False, None),
    (" TIME STEP FOR IONS: 12.0000\n", True, None),
    (" TIME STEP FOR IONS: 12.0000\n", False, 12 * AU_TIME_PS),
])
def test_live_cpmd_clock_uses_verified_deck_and_ionic_log(
    tmp_path, logged, digest_matches, expected,
):
    deck = tmp_path / "run.inp"
    deck.write_text("&CPMD\n MOLECULAR DYNAMICS BO\n TIMESTEP\n 10.0\n&END\n")
    digest = sha256(deck.read_bytes()).hexdigest() if digest_matches else "different"
    record = JobRecord(
        job_id="job-coupled", backend="synthetic", handle="coupled",
        spec=JobSpec(argv=["cpmd", deck.name], cwd=tmp_path), state=JobState.RUNNING,
        submitted_at="synthetic",
        meta={"kind": "mimic", "input_hashes": {str(deck): digest},
              "progress_origin": {"source": "cpmd.out", "offset": 0}},
    )
    recent = live_history(record, log_text=logged, header=logged, offset=0)
    assert recent["frame_clock"] == "ionic"
    assert recent["step_ps"] == pytest.approx(expected)
    assert not recent["available"]


def test_live_cpmd_tail_cannot_use_an_earlier_invocations_clock(tmp_path):
    log = Path(__file__).parents[3] / "fixtures" / "cpmd" / "acetone_bomd_running.out"
    original = log.read_text()
    before_md, md_header, samples = original.partition("       NFI   TEMPP")
    restarted = before_md.replace("10.0000", "12.0000")
    contents = (original.ljust(16 * 1024, "\n") + restarted + "\n" * (64 * 1024)
                + md_header + samples).encode()
    offset = len(contents) - 64 * 1024
    header = contents[:16 * 1024].decode()
    tail = contents[offset:].decode()
    assert "PROGRAM CPMD STARTED" in restarted
    assert "TIME STEP FOR IONS:" in restarted and "12.0000" in restarted
    assert header.count("TIME STEP FOR IONS:") == 1
    assert "PROGRAM CPMD STARTED" not in tail and "TIME STEP FOR IONS:" not in tail

    deck = tmp_path / "run.inp"
    deck.write_text("&CPMD\n MOLECULAR DYNAMICS BO\n TIMESTEP\n 10.0\n&END\n")
    record = JobRecord(
        job_id="job-coupled", backend="synthetic", handle="coupled",
        spec=JobSpec(argv=["cpmd", deck.name], cwd=tmp_path, stdout="cpmd.out"),
        state=JobState.RUNNING,
        submitted_at="synthetic", meta={
            "kind": "mimic", "input_hashes": {str(deck): sha256(deck.read_bytes()).hexdigest()},
            "progress_origin": {"source": "cpmd.out", "offset": 0},
        },
    )
    path = tmp_path / record.spec.stdout
    path.write_bytes(contents)
    history = live_history(record, log_text=tail, header=header, offset=offset)
    assert history["available"]
    assert history["step_ps"] is None
    assert history["last_time_ps"] is None
    assert history["clock_reason"]
    assert history["series"]["qm_temperature"]["times_ps"] == [None]
    assert history["series"]["qm_temperature"]["steps"] == [2]
    assert history["series"]["qm_temperature"]["values"] == [2.81]

    contiguous = live_history(record, log_text=original + restarted + md_header + samples,
                              header=header, offset=0)
    assert contiguous["step_ps"] == pytest.approx(12 * AU_TIME_PS)
    assert contiguous["series"]["qm_temperature"]["times_ps"] == pytest.approx([24 * AU_TIME_PS])

    uninterrupted = (EXCERPT / "cpmd.out").read_bytes()
    path.write_bytes(uninterrupted)
    start = uninterrupted.index(b"\n", len(uninterrupted) - 64 * 1024) + 1
    header = uninterrupted[:16 * 1024].rsplit(b"\n", 1)[0].decode() + "\n"
    tail = uninterrupted[start:].decode()
    recent = live_history(record, log_text=tail, header=header, offset=start)
    temperatures = recent["series"]["qm_temperature"]
    assert len(temperatures["steps"]) == 64
    assert recent["step_ps"] == pytest.approx(STEP_PS)
    assert temperatures["times_ps"] == pytest.approx([n * STEP_PS for n in temperatures["steps"]])
    changed = live_history(record, log_text=tail, header=header.replace("10.0000", "12.0000"),
                           offset=start)
    assert changed["step_ps"] is None

    # A launch banner split between continuity chunks breaks the clock even if
    # that invocation has not printed a different timestep.
    prefix = uninterrupted[:len(header.encode())] + b"\n" * (256 * 1024 - 10)
    prefix += b" PROGRAM CPMD STARTED\n"
    path.write_bytes(prefix + tail.encode())
    restarted = live_history(record, log_text=tail, header=header, offset=len(prefix))
    assert restarted["step_ps"] is None


def _log_to_step(step: int) -> str:
    """The excerpt's log as a run that ended after ``step`` writes it: every line up to that
    step's own, then the run's closing lines."""
    lines = (EXCERPT / "cpmd.out").read_text().split("\n")
    rows = [i for i, line in enumerate(lines)
            if len(line.split()) == 6 and line.split()[0].isdigit() and "." in line]
    cut = next(i for i in rows if lines[i].split()[0] == str(step))
    return "\n".join(lines[:cut + 1] + lines[rows[-1] + 1:])


def _ran(ctx, segments: list[int]) -> StageRun:
    """The excerpt as the collected run of stage ``production``, a segment per entry, each
    its log cut after the step given and every other file as recorded."""
    ws = ctx.workspace
    for n, step in enumerate(segments, start=1):
        where = ws.stage("production") / f"{n:02d}_production"
        where.mkdir(parents=True)
        for name in ROLES:
            shutil.copy(EXCERPT / name, where / name)
        (where / "cpmd.out").write_text(_log_to_step(step))
        submitted = ws.ledger.append(ProvenanceEvent(
            tool="stage_run", params={"stage": "production", **({"continue_run": True}
                                                                if n > 1 else {})},
            knowledge_refs=["stage:production"]))
        ws.ledger.append(ProvenanceEvent(
            tool="job_status", knowledge_refs=[f"collects:{submitted}"],
            outputs=[ArtifactRef.from_path(where / name, role, root=ws.root)
                     for name, role in ROLES.items()]))
    return StageRun.of(ws, "production")


# (each segment's log cut after this step; the joined frames' times in units of the ions'
# time step, T(QM)'s points measured by name and the last of them, each segment's MM-half
# energy series' last time in time steps, and the findings of the last segment's log that
# its halves disagree)
@pytest.mark.parametrize("segments, frames, qm_points, qm_last, energy, disagree", [
    ([82], [0, 41, 82], 82, 34.4, [82], []),
    ([60, 82], [0, 41, 60, 101, 142], 142, 34.4, [82, 82], []),
    ([60], [0, 41, 82], 60, 32.38, [82], ["COUPLED_HALVES_DISAGREE"]),
], ids=["one_segment_retimed", "two_segments_joined", "halves_disagree"])
def test_a_coupled_stage_is_read_on_cpmds_clock(ws_ctx, tmp_path, segments, frames, qm_points,
                                               qm_last, energy, disagree):
    coupled_study(ws_ctx, [_qmmm("production")])
    ws_ctx.process.answer("gromacs", "energy",
                          stderr=(EXCERPT / "energy_menu.err").read_text(),
                          writes={"-o": EXCERPT / "potential.xvg"})
    run = _ran(ws_ctx, segments)
    trajectory = joined(ws_ctx, run, "trajectory")
    with TRRFile(str(ws_ctx.workspace.resolve(trajectory.path))) as held:
        times = [round(frame.time / STEP_PS, 3) for frame in held]  # stored in single precision
    params = resolve_measurement(ws_ctx, MeasurementSpec(stage="production",
                                                       property="qm_temperature"))
    measured = execute_measurement(ws_ctx, params)
    reader, _ = engine_reading(ws_ctx, "production", Path(run.files("energy")[-1].path),
                               "energy_series")
    energy = [round(reader.energy_series(
        ws_ctx, ws_ctx.workspace.resolve(e.path), ["Potential"], tmp_path
    ).series["Potential"].time_ps[-1] / STEP_PS, 6) for e in run.files("energy")]
    edr = Path(run.files("energy")[-1].path)
    log = ws_ctx.workspace.resolve(run.files("qm_log")[-1].path)
    assert (times, measured.ok, measured.result.frames,
            measured.result.quantities[0].statistics["final"], energy,
            engine_reading(ws_ctx, "production", edr, "energy_terms")[0].name,
            [f.id for f in diagnose_log(ws_ctx, log).findings
             if f.id == "COUPLED_HALVES_DISAGREE"]) == (
        frames, True, qm_points, pytest.approx(qm_last), energy, "cpmd", disagree)


#: (the run input's record, the topology on disk) -> the file a coupled stage is analysed
#: with, or None with the section unread
ANALYSED_WITH = [
    ({"preprocessed": "s/run.pp.top"}, "s/run.pp.top", "s/run.pp.top", []),
    ({"preprocessed": "s/run.pp.top"}, "s/other.pp.top", None, ["analysis topology"]),
    ({"written_by": "stage_prepare"}, "s/run.pp.top", None, ["analysis topology"]),
    ("{", "s/run.pp.top", None, ["analysis topology"]),
]


@pytest.mark.parametrize(("record", "on_disk", "analysed", "unread"), ANALYSED_WITH)
def test_a_coupled_stage_is_analysed_with_the_topology_its_run_inputs_record_names(
        ws_ctx, record, on_disk, analysed, unread):
    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.engines.mimic.reader import analysis_topology

    root = ws_ctx.workspace.root
    (root / "s").mkdir()
    (root / "s/run.tpr").write_bytes(b"run input")
    (root / "s/run.tpr.myrmidon.json").write_text(
        record if isinstance(record, str) else json.dumps(record))
    (root / on_disk).write_text("[ system ]\n")
    run_input = ArtifactRef.from_path(root / "s/run.tpr", "tpr", root=root)
    run = SimpleNamespace(stage="s", file={"run_input": run_input}.get)
    read = analysis_topology(ws_ctx, run)
    assert (read.value and ws_ctx.workspace.relpath(read.value),
            [u.section for u in read.unread]) == (analysed, unread)


@pytest.mark.parametrize("restart,available", [
    ("", True), ("RESTART COORDINATES VELOCITIES WAVEFUNCTION", True),
    ("RESTART ACCUMULATORS", False), ("RESTART ALL", False),
])
def test_native_clock_requires_a_proved_reset_counter(tmp_path, restart, available):
    from myrmidon.engines.mimic.reader import native_frame_times

    log = tmp_path / "cpmd.out"
    log.write_text((EXCERPT / "cpmd.out").read_text())
    found = native_frame_times({"CPMD": ["MOLECULAR DYNAMICS BO", "TIMESTEP", "10", restart]},
                               [1, 11], log)
    assert (found.value is not None, bool(found.unread)) == (available, not available)
    assert ((found.value or {}).get("times") or []) == [10 * 2.418884326505e-5,
                                                       110 * 2.418884326505e-5] * available
