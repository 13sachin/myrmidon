"""Collection and progress of coupled runs, and the reading of a CPMD log's facts and
outcome."""

from __future__ import annotations

import hashlib
import math
import re
from collections import deque
from pathlib import Path

from myrmidon.core.artifacts import ArtifactRef, sha256_cached
from myrmidon.core.observation import (
    MAX_TEMPERATURE_SAMPLES,
    JobState,
    Observation,
    ProgressFact,
    RunProgress,
    TemperatureSample,
    ToolError,
)
from myrmidon.core.stage_run import declare_role
from myrmidon.core.tool import ToolContext
from myrmidon.engines.mimic.cpmd_deck import keyword_value
from myrmidon.engines.mimic.cpmd_input import parse_cpmd, qm_geometry
from myrmidon.engines.mimic.diagnostics import (
    NVE_TRENDS,
    REGION_TRENDS,
    SUBSYSTEM_TAIL,
    _step_ps,
    dipole_facts,
    force_references,
    incomplete_run_note,
    log_facts,
    parse_cpmd_output,
    parse_population_analysis,
    read_local_errors,
    read_progress_lines,
    run_completed,
)
from myrmidon.engines.mimic.job import partner_engine
from myrmidon.engines.mimic.reader import AU_TIME_PS, halves_agree, input_number
from myrmidon.engines.mimic.system import temperature_target
from myrmidon.engines.partner import PartnerCollectionRequest, PartnerCommand, PartnerResources
from myrmidon.engines.reading import Reading
from myrmidon.engines.registry import ProgressLog
from myrmidon.execution.collect import (
    attempt_started,
    collector,
    output_issue,
    progress,
    progress_start_evidence,
    read_progress,
)
from myrmidon.execution.jobstore import JobRecord
from myrmidon.execution.receipt import changed
from myrmidon.text import ERROR_TAIL_LINES, LOG_TAIL_LINES, cut_at_line, tail

#: what CPMD writes a run's restarts as (``RESTART.1``, ``RESTART.2``, ... with ``&CPMD/RESTFILE``
#: above one, written in rotation), and the file whose first line names the latest of them
RESTART_GLOB = "RESTART.[0-9]*"
FIRST_RESTART = "RESTART.1"
LATEST_NAME = "LATEST"

#: a coupled run's reference forces (FMTRAJECTORY*.json), as a fit's dataset reads them
declare_role("force_reference", "outputs", ("fm_reference",), ".json")

_STOPS = re.compile(r"PROGRAM STOPS|ERROR")
_FPE_NOTE = "Note: The following floating-point exceptions are signalling"


def latest_restart(cwd: Path) -> Path | None:
    """The restart a run wrote last: the ``RESTART.<n>`` its ``LATEST`` names on its first line
    (a path, of which the file's name is read in the run's directory); ``RESTART.1`` where
    there is no ``LATEST`` or it names no restart there."""
    try:
        named = Path((cwd / LATEST_NAME).read_text().splitlines()[0].strip()).name
    except (OSError, IndexError):  # No data lost: with no LATEST, CPMD wrote RESTART.1
        named = ""
    for name in (named, FIRST_RESTART):
        if name.startswith("RESTART.") and (cwd / name).is_file():
            return cwd / name
    return None


def cpmd_last_words(local_error: str | None, stdout: str, stderr: str) -> str | None:
    """The current CPMD streams and LocalError messages, without repeated runtime notes."""
    lines = stdout.splitlines()
    stops = [i for i, line in enumerate(lines) if _STOPS.search(line)]
    stderr = "\n".join(dict.fromkeys(
        line for line in stderr.splitlines() if line.strip() and not line.startswith(_FPE_NOTE)))
    words = "\n".join(part for part in (
        local_error, stderr, "\n".join(lines[stops[-1]:]).strip() if stops else "") if part)
    return cut_at_line(words) if words else None


def _submitted_progress_input(record: JobRecord) -> dict:
    from myrmidon.engines.mimic.pace import cpmd_run_input

    reading = Reading({})
    settings = reading.value
    try:
        deck = cpmd_run_input(record)
        if deck is None:
            return {}
        work = Path(record.spec.cwd).resolve()
        deck = deck.resolve()
        if not deck.is_relative_to(work):
            return {}
        settings["input_source"] = deck.relative_to(work).as_posix()
        digest = record.meta.get("input_hashes", {}).get(str(deck))
        data = deck.read_bytes()
        if digest and digest != hashlib.sha256(data).hexdigest():
            reading.skip("CPMD input", deck.name, "the submitted input digest differs")
        else:
            sections = parse_cpmd(data.decode())
            settings["sections"] = sections
            settings["verified"] = bool(digest)
            if digest:
                timestep = input_number(sections, "TIMESTEP", reading)
                if timestep is not None:
                    settings["step_ps"] = timestep * AU_TIME_PS
            for key, keyword in (("requested", "MAXSTEP"), ("scf_limit", "MAXITER"),
                                 ("scf_criterion", "CONVERGENCE ORBITALS")):
                number = input_number(sections, keyword, reading, integer=key != "scf_criterion")
                if number is not None:
                    settings[key] = number
    except (OSError, ValueError) as exc:
        reading.skip("CPMD input", "", f"could not read submitted deck ({type(exc).__name__})")
    settings["unread"] = reading.unread
    return settings


def _mimic_progress_lines(log: ProgressLog, lines: list[tuple[int, str]],
                          samples: deque[TemperatureSample]) -> None:
    if not log.contiguous:
        samples.clear()
    read_progress_lines(log, lines, samples)
    value = log.value
    for issue in log.inputs.get("unread", ()):
        value.facts[f"unread_{issue.section}"] = ProgressFact(
            source=log.inputs.get("input_source"), unavailable_reason=issue.reason)
    if value.step is None or "sections" not in log.inputs:
        return
    for label, subsystem in (("T(QM)", "qm"), ("ionic_temperature", "ions")):
        sample = value.facts.get(label)
        if sample is None:
            continue
        step = (sample.step - value.initial_step
                if sample.step is not None and value.initial_step is not None else None)
        target, reason = temperature_target(log.inputs["sections"], subsystem=subsystem, step=step)
        value.facts[f"target_{label}"] = ProgressFact(
            value=target, unit="K", source=log.inputs["input_source"], step=sample.step,
            unavailable_reason=reason,
        )


@progress("mimic", sources=lambda record: (record.spec.stdout,))
def _mimic_progress(record: JobRecord) -> tuple[RunProgress, str]:
    """Report completed MD work and the unfinished CPMD block separately."""
    # Keep one extra entry to detect overflow without storing the batch in the cursor.
    samples: deque[TemperatureSample] = deque(maxlen=MAX_TEMPERATURE_SAMPLES + 1)
    inputs: dict = {}

    def consume(log: ProgressLog, lines: list[tuple[int, str]]) -> None:
        nonlocal inputs
        inputs = log.inputs
        _mimic_progress_lines(log, lines, samples)

    value = read_progress(record, record.spec.stdout, consume, prepare=_submitted_progress_input)
    if len(samples) > MAX_TEMPERATURE_SAMPLES:
        samples.popleft()
        value.sample_gap = value.sample_gap or "earlier temperature samples omitted from this poll"
    if value.availability == "measured":
        for sample in samples:
            if inputs.get("verified"):
                step = sample.step - value.initial_step if value.initial_step is not None else None
                sample.reference_k, sample.unavailable_reason = temperature_target(
                    inputs["sections"], subsystem="qm", step=step,
                )
                if step is not None and (tick := inputs.get("step_ps")) is not None:
                    sample.time_ps = step * tick
            else:
                sample.unavailable_reason = "the submitted temperature reference is unverified"
            value.temperature_samples.append(sample)
    parts = []
    if value.steps_completed is not None:
        asked = f" of {value.steps_requested}" if value.steps_requested is not None else ""
        parts.append(f"{value.steps_completed}{asked} MD steps completed")
    elif value.step is not None:
        parts.append(f"last MD step {value.step}")
    if value.inner and value.inner.iteration is not None:
        limit = f" of {value.inner.limit}" if value.inner.limit is not None else ""
        parts.append(f"active SCF iteration {value.inner.iteration}{limit}")
    if (temp := value.facts.get("T(QM)")) and temp.value is not None:
        parts.append(f"T(QM) {temp.value} K at step {temp.step}")
    return value, " · ".join(parts)


_RERUN = re.compile(
    r"Rerun (parent|candidate|fitted): (\d+) frames in (\d+(?:\.\d+)?(?:[eE][+-]?\d+)?) s")


def _fit_lines(log: ProgressLog, lines: list[tuple[int, str]]) -> None:
    """MiMiCPy has no log reader. Its reference and closure each rerun the whole
    trajectory, even though the closure statistic uses only the training subset."""
    value = log.value
    frames, passes = log.inputs.get("frames"), log.inputs.get("reruns", 1)
    value.work_unit = "frames"
    value.steps_requested = frames * passes if frames else None
    if log.needs_boundary:
        return
    for _, line in lines:
        if line == "Classical reference rerun completed." and passes == 3:
            done = 1
        elif line.startswith("GROMACS closure check on ") and passes == 3:
            done = 2
        elif match := _RERUN.fullmatch(line):
            name, count, elapsed = match.groups()
            frames = frames or int(count)
            if not frames or int(count) != frames:
                continue
            done = 1 if name == "parent" else passes
            value.steps_requested = frames * passes
            seconds = float(elapsed)
            if math.isfinite(seconds) and seconds > 0:
                value.facts["rerun_seconds_per_frame"] = ProgressFact(
                    value=seconds / frames, unit="s/frame")
        else:
            continue
        if frames:
            value.initial_step = 0
            value.step = value.steps_completed = done * frames
            value.steps_remaining = value.steps_requested - value.steps_completed
            value.availability = "measured"
            value.unavailable_reason = None


def fit_logs(record: JobRecord) -> tuple[str, ...]:
    """The bonded optimizer writes its own log. Timings never change that artifact."""
    return ("fm.log", "reruns.log") if record.meta.get("reruns") == 3 else ("reruns.log",)


def fit_progress(record: JobRecord) -> tuple[RunProgress, str]:
    source, *extra = fit_logs(record)
    value = read_progress(record, source, _fit_lines, prepare=lambda r: {
        key: r.meta[key] for key in ("frames", "reruns") if key in r.meta})
    for name in extra:
        if timing := progress_start_evidence(record, name):
            _fit_lines(ProgressLog(value, inputs=record.meta), list(enumerate(timing.splitlines())))
    line = (f"{value.steps_completed} of {value.steps_requested} frames rerun"
            if value.steps_completed is not None else "")
    return value, line


def fit_history(record, *, log_text: str, header: str, offset: int) -> dict:
    log = ProgressLog(RunProgress(), inputs=record.meta)
    _fit_lines(log, list(enumerate(log_text.splitlines())))
    value = log.value
    return {"available": value.step is not None, "last_step": value.step,
            "steps_requested": value.steps_requested, "work_unit": value.work_unit,
            "series": {}, "sample_start": offset}


def _walltime_progress(value: RunProgress) -> str:
    completed = value.steps_completed
    asked = f" of {value.steps_requested}" if value.steps_requested is not None else ""
    work = (f"{completed}{asked} MD steps completed" if completed is not None else
            f"last complete MD row at step {value.step}" if value.step is not None else
            "Completed MD work unavailable")
    last = value.last_inner
    if last and last.iteration is not None:
        where = f" at step {last.step}" if last.step is not None else ""
        work += f" · last finished SCF block: {last.iteration} iterations{where}"
    if (gemax := value.facts.get("last_SCF_GEMAX")) and gemax.value is not None:
        work += f", GEMAX {gemax.value:g}"
    if (convergence := value.facts.get("last_SCF_converged")) and convergence.value is not None:
        work += ", converged" if convergence.value else ", criterion not reached"
    if value.inner and value.inner.iteration is not None:
        work += f" · active SCF iteration {value.inner.iteration}"
    return work


@collector("mimic")
def _collect_mimic_job(ctx: ToolContext, record: JobRecord, state: JobState,
                       exit_code: int | None) -> Observation:
    """A MiMiC run that has ended: the MM engine's outputs by role, plus the CPMD log,
    the reference outputs it wrote, and — for a run that failed — CPMD's own error
    message and the tail of its log, for the reader."""
    request = _partner_request(record, state, exit_code)
    obs = partner_engine().collect(ctx, request).observation
    # CPMD sets the coupled dynamics' clock.
    obs.progress = None
    if not request.companions and state is JobState.COMPLETED:
        obs.artifacts.clear()
    before = len(obs.artifacts)
    cwd = request.cwd
    root = ctx.workspace.root

    def current(path: Path) -> bool:
        if request.started_at is None and (
                state is not JobState.COMPLETED or exit_code not in (0, None)):
            return path.is_file()  # historical diagnostics without a launch timestamp
        return output_issue(path, cwd, request.started_at) is None

    err = cwd / record.spec.stderr
    local_errors = [p for p in cwd.glob("LocalError-*.log") if current(p)]
    for diagnostic in [*local_errors, *([err] if current(err) else [])]:
        obs.artifacts.append(ArtifactRef.from_path(diagnostic, "log", root=root))
    cpmd_error = read_local_errors(cwd, files=local_errors)
    if cpmd_error and not obs.diagnosis:
        obs.ok = obs.collection_pending = False
        obs.diagnosis = f"CPMD aborted: {cpmd_error}"
        obs.summary = f"{record.job_id} {state.value.lower()}: {obs.diagnosis}"
        if state is JobState.COMPLETED:
            obs.error = ToolError(code="CPMD_ABORTED", message=cpmd_error)
    cpmd_out = cwd / record.spec.stdout
    driver_current = current(cpmd_out)
    text = ""
    tick = None
    if driver_current:
        obs.artifacts.append(ArtifactRef.from_path(cpmd_out, "qm_log", root=root))
        # CPMD's own error file witnesses an abort whatever the exit code says, and a run
        # that ended normally without doing what it was asked — a wavefunction
        # optimisation stopped at its iteration cap, dynamics short of its step count —
        # exits 0 with a RESTART written and is not a success either. The log's tail is
        # what the cause is read from, so a failed run carries it along with the GROMACS
        # half's
        text = cpmd_out.read_text(errors="replace")
        facts = parse_cpmd_output(text)
        if state.value == "COMPLETED":
            from myrmidon.engines.mimic.pace import cpmd_pace, cpmd_run_input
            from myrmidon.execution.pace import record_pace

            deck = cpmd_run_input(record)
            if deck and (not (digest := request.input_hashes.get(str(deck.resolve())))
                         or digest == sha256_cached(deck)):
                asked = keyword_value(parse_cpmd(deck.read_text()), "&CPMD/MAXSTEP")
                if asked and not (facts.get("properties_calculated")
                                  or "wavefunction_converged" in facts):
                    facts["md_steps_requested"] = int(asked)
            pace, pace_findings = cpmd_pace(cpmd_out, deck, record.spec.resources,
                             f"{root.name} {record.label or record.job_id}")
            obs.findings.extend(pace_findings)
            if pace is not None:
                record_pace(ctx.config.pace_file, pace)
        dynamics = not (facts.get("properties_calculated") or "wavefunction_converged" in facts)
        if dynamics:
            tick = _step_ps(text).value
            done, asked = facts.get("md_steps_completed"), facts.get("md_steps_requested")
            if done is not None:
                obs.progress = RunProgress(
                    source=record.spec.stdout, step=done, initial_step=0,
                    steps_completed=done, steps_requested=asked,
                    steps_remaining=max(0, asked - done) if asked is not None else None,
                    time_ps=done * tick if tick is not None else None,
                    work_unit="MD steps", availability="measured")
        work_missing = bool(request.companions and dynamics and (
            facts.get("md_steps_requested") is None or facts.get("md_steps_completed") is None))
        if (obs.ok or obs.collection_pending) and (work_missing or not run_completed(facts)):
            obs.ok = False
            obs.collection_pending = work_missing or not facts.get("finished_normally", False)
            obs.diagnosis = ("CPMD ended before it did what it was asked: "
                             + incomplete_run_note(facts))
            obs.summary = f"{record.job_id} {state.value.lower()}: {obs.diagnosis}"
            obs.error = ToolError(code="CPMD_NOT_FINISHED", message=obs.diagnosis)
    if state is JobState.COMPLETED and (obs.ok or obs.collection_pending) and (
            not driver_current or not request.companions):
        code, reason = (
            ("CPMD_LOG_MISSING", "the coupled run has no CPMD completion log")
            if not driver_current
            else ("MM_OUTPUTS_NOT_FOUND", "the coupled run has no recorded MM outputs")
        )
        obs.ok = False
        obs.collection_pending = True
        hint = f"job_status job_id={record.job_id} when its files are available"
        obs.error = ToolError(code=code, message=reason, hint=hint)
        obs.summary = f"{record.job_id}: {reason}"
    if state is JobState.COMPLETED and (obs.ok or obs.collection_pending):
        _, execution = changed(record.spec.receipt, request.input_hashes)
        program_exit = execution.get("exit_code") if isinstance(execution, dict) else None
        if type(program_exit) is int and program_exit != 0:
            obs.ok = obs.collection_pending = False
            reason = f"scheduler exit {exit_code}, program exit {program_exit}"
            obs.error = ToolError(code="PROGRAM_EXIT_MISMATCH", message=reason)
            obs.summary = f"{record.job_id}: {reason}"
        elif (record.spec.receipt and type(program_exit) is not int
              or exit_code is None and program_exit is None):
            obs.ok = False
            obs.collection_pending = True
            reason = "the coupled launcher has no verified program exit"
            hint = f"job_status job_id={record.job_id} when the receipt arrives"
            obs.error = ToolError(code="PROGRAM_EXIT_UNVERIFIED", message=reason, hint=hint)
            obs.summary = f"{record.job_id}: {reason}"
    if not obs.ok:
        stderr = err.read_text(errors="replace") if current(err) else ""
        words = cpmd_last_words(cpmd_error, text, stderr)
        # The scheduler's timeout or cancellation stays the cause; the engine's own
        # words remain available even when stdout was never written.
        if words and (obs.error is None or obs.error.code == "GMX_MDRUN_FAILED"):
            obs.error = ToolError(code="CPMD_ABORTED", message=words)
        obs.log_tail = "\n".join(part for part in (
            obs.log_tail,
            "--- CPMD error ---" if words else "", words,
            "--- cpmd.err ---" if stderr else "", tail(stderr, ERROR_TAIL_LINES) if stderr else "",
            "--- cpmd.out ---" if text else "", tail(text, ERROR_TAIL_LINES)) if part)
    if state is JobState.TIMEOUT:
        value, _ = _mimic_progress(record)
        if tick is not None and value.steps_completed is not None:
            value.time_ps = value.steps_completed * tick
        reason = record.meta.get("backend_detail") or "scheduler walltime limit reached"
        obs.summary = obs.diagnosis = f"{_walltime_progress(value)}. {reason}"
        obs.progress = value
        if obs.error and obs.error.code == "RUN_WALLTIME_REACHED":
            obs.error.message = obs.diagnosis
    for fm_json in force_references(cwd):
        if current(fm_json):
            obs.artifacts.append(ArtifactRef.from_path(fm_json, "fm_reference", root=root))
    # what the next segment restarts from, and what a decision about it reads. Without
    # these a continuation has nothing to reference, and CPMD stops in ZHRWF when no
    # restart reaches its directory.
    # with restarts written in rotation, the one LATEST names is the state the run ended in;
    # each other is an older state, kept as a backup, never handed to the next segment
    index = cwd / LATEST_NAME
    latest = latest_restart(cwd) if not index.exists() or current(index) else None
    for path in sorted(cwd.glob(RESTART_GLOB)):
        if current(path):
            obs.artifacts.append(ArtifactRef.from_path(
                path, "restart" if path == latest else "restart_backup", root=root))
    for name, role in (
        (LATEST_NAME, "restart_index"), ("ENERGIES", "energies"), ("GEOMETRY", "geometry"),
        ("TRAJECTORY", "qm_trajectory"),
        # the dipole series DIPOLE DYNAMICS writes, and the atomic charges of &PROP CHARGES
        ("DIPOLE", "dipole"), ("CHOUT", "esp_charges"),
    ):
        path = cwd / name
        if current(path):
            artifact = ArtifactRef.from_path(path, role, root=root)
            if artifact.sha256 != request.input_hashes.get(str(path.resolve())):
                obs.artifacts.append(artifact)
    if obs.ok and len(obs.artifacts) != before:
        # the GROMACS half counted its own before the QM half was collected
        obs.summary = obs.summary.replace(
            f"{before} output artifact(s)", f"{len(obs.artifacts)} output artifact(s)"
        )
    return obs


def _partner_request(record: JobRecord, state: JobState,
                     exit_code: int | None) -> PartnerCollectionRequest:
    """Read scheduler evidence without constructing a second scheduler record."""
    resources = record.spec.resources
    prefix = record.meta.get("deffnm")
    return PartnerCollectionRequest(
        cwd=Path(record.spec.cwd), job_id=record.job_id, label=record.label,
        state=state, exit_code=exit_code, stderr=record.spec.stderr,
        argv=tuple(record.spec.argv),
        companions=tuple(PartnerCommand(tuple(p.argv), p.stdout, p.stderr)
                         for p in record.spec.coupled or []),
        prefix=str(prefix) if prefix else None, started_at=attempt_started(record),
        input_hashes=record.meta.get("input_hashes", {}),
        resources=PartnerResources(resources.ntasks, resources.cpus_per_task,
                                   resources.walltime_min, resources.partition))


# Scientific facts and outcome of a CPMD log.
def diagnose_log(ctx: ToolContext, path: Path) -> Observation:
    """The designated reader of a CPMD log, for both run types it can be.

    `ok` is False when the run did not finish normally, when CPMD's error file or a signal
    on stderr witnesses an abort, when the wavefunction did not converge, and when nothing
    at all could be read from the log. The last two matter because a single point that
    stops at its iteration cap exits 0 and writes a RESTART and a reference file that look
    exactly like a good one's. Why a run failed is not classified here: the log's tail goes
    back with the observation for the reader.
    """
    text = path.read_text(errors="replace")
    facts = parse_cpmd_output(text)
    err_path = path.with_suffix(".err")
    err_text = err_path.read_text(errors="replace") if err_path.exists() else ""
    cpmd_error = _abort_message(path, err_text)
    diagnosis = f"CPMD aborted: {cpmd_error}" if cpmd_error else None
    converged = facts.get("wavefunction_converged")
    read_something = _has_steps(facts)
    ok = (
        facts.get("finished_normally", False)
        and diagnosis is None
        and cpmd_error is None
        and converged is not False
        and read_something
    )
    bits = _summary_bits(facts)
    dipole_path = path.parent / "DIPOLE"
    dipole_read = (dipole_facts(text, dipole_path.read_text(errors="replace"),
                                source=str(dipole_path), log_source=str(path))
                   if dipole_path.is_file() else Reading({}))
    dipole = dipole_read.value
    if dipole:
        bits.append(f"QM dipole over {dipole['dipole_steps']} steps: "
                    f"{dipole['dipole_debye_mean']:.3g} ± {dipole['dipole_debye_sd']:.2g} D")
    pop_read = parse_population_analysis(text, source=str(path))
    population = pop_read.value
    if population:
        bits.append(f"population analysis of {len(population['atoms'])} atom(s)" + (
            f", largest atomic spin population {population['max_abs_spin']:.3f} e"
            if "max_abs_spin" in population else ""))
    if converged is False:
        bits.append("wavefunction NOT converged")
    # A log nothing could be read from is not a log that says the run was fine: a
    # "finished normally, no step data parsed" would hide unverified convergence.
    head = (
        "Run finished normally: " if ok
        else ("Nothing could be read from this log: " if not read_something
              else "Run NOT clean: ")
    )
    summary = (
        head
        + (", ".join(bits) if bits else "no step data parsed")
        + (f". {diagnosis}" if diagnosis else "")
        + (". The log's last lines are in log_tail." if not ok else "")
    )
    tail_text = None
    if not ok:
        tail_text = tail(text, LOG_TAIL_LINES)
        if err_text.strip():
            tail_text += "\n--- stderr ---\n" + tail(err_text, 20)
    # what stopped the run, the first cause the log witnesses
    error = None if ok else (
        ToolError(code="CPMD_ABORTED", message=diagnosis) if diagnosis
        else ToolError(code="CPMD_LOG_UNREAD", message=summary) if not read_something
        else ToolError(code="CPMD_WAVEFUNCTION_NOT_CONVERGED", message=summary)
        if converged is False
        else ToolError(code="CPMD_NOT_FINISHED", message=summary))
    # the ionic temperature as the run states it: what a next stage starts from, and each
    # subsystem's apart
    ionic = log_facts(path, text)
    return Observation(
        ok=ok,
        summary=summary,
        error=error,
        # a running log trails the frames written beside it: the halves are compared once
        # the run has ended
        findings=[*dipole_read.findings(str(dipole_path)), *pop_read.findings(str(path)),
                  *(halves_agree(path) if facts.get("finished_normally") else [])],
        final_temperature_k=ionic.get("final_temperature_k"),
        tail_mean_temperature_k=ionic.get("tail_mean_temperature_k"),
        mean_temperature_k=ionic.get("mean_temperature_k"),
        sd_temperature_k=ionic.get("sd_temperature_k"),
        **dipole,
        md_steps_completed=facts.get("md_steps_completed"),
        md_steps_requested=facts.get("md_steps_requested"),
        scf_last_iterations=facts.get("scf_last_iterations"),
        energy_first=facts.get("energy_first"),
        energy_last=facts.get("energy_last"),
        eclassic_last=facts.get("eclassic_last"),
        qm_atoms=_qm_atoms(path.parent) or ionic.get("qm_atoms"),
        t_qm_mean=facts.get("t_qm_mean"),
        t_qm_sd=facts.get("t_qm_sd"),
        t_qm_last=facts.get("t_qm_last"),
        t_mm_mean=facts.get("t_mm_mean"),
        t_mm_sd=facts.get("t_mm_sd"),
        t_mm_last=facts.get("t_mm_last"),
        scf_iterations=facts.get("scf_iterations"),
        gemax_last=facts.get("gemax_last"),
        gemax_criterion=facts.get("gemax_criterion"),
        scf_max_iterations=facts.get("scf_max_iterations"),
        energy_total=facts.get("energy_total"),
        wavefunction_converged=converged,
        ion_temperature_control=facts.get("ion_temperature_control"),
        md_time_ps=facts.get("md_time_ps"),
        eclassic_drift_ha_per_ps=facts.get("eclassic_drift_ha_per_ps"),
        eclassic_fluctuation_ha=facts.get("eclassic_fluctuation_ha"),
        **{key: facts.get(key) for key in NVE_TRENDS},
        **{key: ionic.get(key) for key in REGION_TRENDS if key != "qm_atoms"},
        **{key: ionic.get(key) for key in SUBSYSTEM_TAIL},
        total_spin_density=facts.get("total_spin_density"),
        total_abs_spin_density=facts.get("total_abs_spin_density"),
        population_analysis=population,
        finished_normally=facts.get("finished_normally", False),
        diagnosis=diagnosis,
        cpmd_error=cpmd_error,
        log_tail=tail_text,
    )


def _qm_atoms(run_dir: Path) -> int | None:
    """The QM atoms of the one CPMD input beside a log (``<stage>.inp`` in a run's
    directory), None where there is none, several, or it is unread."""
    decks = list(run_dir.glob("*.inp"))
    if len(decks) != 1:
        return None
    return ((qm_geometry(parse_cpmd(decks[0].read_text(errors="replace"))).value or {})
            .get("n_atoms"))


def _summary_bits(facts: dict) -> list[str]:
    """Observed steps, energies and ionic behavior in a log summary."""
    bits = []
    if facts.get("md_steps_completed") is not None:
        bits.append(f"{facts['md_steps_completed']} MD step(s)")
    if facts.get("scf_last_iterations") is not None:
        bits.append(f"last SCF: {facts['scf_last_iterations']} iterations")
    if facts.get("scf_iterations") is not None:
        bits.append(
            f"wavefunction optimisation: {facts['scf_iterations']} iterations, "
            f"GEMAX {facts.get('gemax_last')}"
            + (f" against {facts['gemax_criterion']}" if facts.get("gemax_criterion") else "")
        )
    if facts.get("energy_total") is not None:
        bits.append(f"total energy = {facts['energy_total']} a.u.")
    elif facts.get("energy_last") is not None:
        bits.append(f"EKS = {facts['energy_last']} a.u.")
    if facts.get("t_qm_last") is not None:
        bits.append(f"T(QM) = {facts['t_qm_last']} K, T(MM) = {facts.get('t_mm_last')} K")
    if facts.get("eclassic_drift_ha_per_ps") is not None:
        bits.append(
            f"NVE over {facts['md_time_ps']:.4g} ps: ECLASSIC drift "
            f"{facts['eclassic_drift_ha_per_ps']:.3g} Ha/ps, fluctuation "
            f"{facts['eclassic_fluctuation_ha']:.2g} Ha")
    elif facts.get("ion_temperature_control"):
        bits.append(f"ions under {facts['ion_temperature_control']}: ECLASSIC not conserved")
    if facts.get("total_spin_density") is not None:
        bits.append(f"integrated spin density {facts['total_spin_density']} e"
                    + (f" (absolute {facts['total_abs_spin_density']} e)"
                       if facts.get("total_abs_spin_density") is not None else ""))
    return bits


def _abort_message(path: Path, err_text: str) -> str | None:
    """Local engine errors take precedence over the first recorded fatal signal."""
    cpmd_error = read_local_errors(path.parent)
    # crashes (signals, MPI aborts) land on stderr, not in the CPMD log
    sig = re.search(r"Caught signal \d+ \([^)]*\)", err_text) if err_text else None
    if sig and not cpmd_error:
        frame = re.search(r"^\s*1\s+0x[0-9a-f]+\s+(\S+?)\(\)", err_text, re.MULTILINE)
        cpmd_error = sig.group(0) + (f" in {frame.group(1)}" if frame else "")
    return cpmd_error


def _has_steps(facts: dict) -> bool:
    """Whether the log states any actual iteration or dynamics step count, or the
    property calculations of a PROPERTIES run, which has neither."""
    return bool(facts.get("properties_calculated")) or any(
        facts.get(key) is not None
        for key in ("md_steps_completed", "scf_last_iterations", "scf_iterations")
    )
