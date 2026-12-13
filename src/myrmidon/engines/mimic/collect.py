"""Collection and progress of coupled runs, and the reading of a CPMD log's facts and
outcome."""

from __future__ import annotations

import re
from pathlib import Path

from myrmidon.core.artifacts import ArtifactRef
from myrmidon.core.observation import JobState, Observation, ToolError
from myrmidon.core.stage_run import declare_role
from myrmidon.core.tool import ToolContext
from myrmidon.core.validation import Finding
from myrmidon.engines.mimic.cpmd_input import parse_cpmd, qm_geometry
from myrmidon.engines.mimic.diagnostics import (
    NVE_TRENDS,
    REGION_TRENDS,
    SUBSYSTEM_TAIL,
    dipole_facts,
    force_references,
    incomplete_run_note,
    log_facts,
    parse_cpmd_output,
    parse_population_analysis,
    read_local_errors,
    run_completed,
)
from myrmidon.engines.mimic.job import partner_engine
from myrmidon.engines.mimic.reader import halves_agree
from myrmidon.engines.partner import PartnerCollectionRequest, PartnerCommand, PartnerResources
from myrmidon.engines.reading import Reading
from myrmidon.execution.collect import collector, progress
from myrmidon.execution.jobstore import JobRecord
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


def cpmd_last_words(cwd: Path) -> str | None:
    """CPMD's own words for a run that stopped, at most the engine error's length: the
    error messages of its ``LocalError-*.log`` (where CPMD 4.3 writes an abort), the lines
    of ``cpmd.err`` (each once, without the Fortran runtime's floating-point note every
    STOP prints), and ``cpmd.out`` from its last line holding "PROGRAM STOPS" or "ERROR" to
    its end; None when none of them says anything."""
    parts = [read_local_errors(cwd) or ""]
    err = cwd / "cpmd.err"
    if err.is_file():
        parts.append("\n".join(dict.fromkeys(
            ln for ln in err.read_text(errors="replace").splitlines()
            if ln.strip() and not ln.startswith(_FPE_NOTE))))
    out = cwd / "cpmd.out"
    if out.is_file():
        lines = out.read_text(errors="replace").splitlines()
        stops = [i for i, ln in enumerate(lines) if _STOPS.search(ln)]
        if stops:
            parts.append("\n".join(lines[stops[-1]:]).strip())
    words = "\n".join(part for part in parts if part)
    return cut_at_line(words) if words else None


@progress("mimic")
def _mimic_progress(record: JobRecord) -> tuple[None, str]:
    """CPMD's own counter for a coupled run in flight: the GROMACS log of a coupled run
    counts nothing and names the nominal step budget."""
    out = Path(record.spec.cwd) / "cpmd.out"
    if not out.exists():
        return None, ""
    facts = parse_cpmd_output(out.read_text(errors="replace"))
    steps, temp = facts.get("md_steps_completed"), facts.get("t_qm_last")
    parts = [f"step {steps}" if steps is not None else "",
             f"T(QM) {temp} K" if temp is not None else ""]
    return None, " · ".join(p for p in parts if p)


@collector("mimic")
def _collect_mimic_job(ctx: ToolContext, record: JobRecord, state: JobState,
                       exit_code: int | None) -> Observation:
    """A MiMiC run that has ended: the MM engine's outputs by role, plus the CPMD log,
    the reference outputs it wrote, and — for a run that failed — CPMD's own error
    message and the tail of its log, for the reader."""
    collected = partner_engine().collect(ctx, _partner_request(record, state, exit_code))
    obs = collected.observation
    # the count the GROMACS half put in its own summary, before the QM half adds to it
    before = len(obs.artifacts)
    if before == 0 and state.value == "COMPLETED":
        # a coupled run that produced no MM outputs is either misconfigured or was
        # collected under the wrong prefix; neither is a success
        obs.findings.append(Finding(
            id="MM_OUTPUTS_NOT_FOUND",
            message=(f"the run completed but no MM outputs were found under "
                     f"'{collected.prefix}.*' in {record.spec.cwd} — the QM side is "
                     "collected below, the GROMACS trajectory and energies are not. "
                     "Measurements from them would have no recorded provenance."),
        ))
    cwd = Path(record.spec.cwd)
    root = ctx.workspace.root
    err = cwd / "cpmd.err"
    for diagnostic in (err, *sorted(cwd.glob("LocalError-*.log"))):
        if diagnostic.is_file():
            obs.artifacts.append(ArtifactRef.from_path(diagnostic, "log", root=root))
    cpmd_error = read_local_errors(cwd)
    if cpmd_error and not obs.diagnosis:
        obs.ok = False
        obs.diagnosis = f"CPMD aborted: {cpmd_error}"
        obs.summary = f"{record.job_id} {state.value.lower()}: {obs.diagnosis}"
    cpmd_out = cwd / "cpmd.out"
    text = ""
    if cpmd_out.is_file():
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

            pace, pace_findings = cpmd_pace(cpmd_out, cpmd_run_input(record), record.spec.resources,
                             f"{root.name} {record.label or record.job_id}")
            obs.findings.extend(pace_findings)
            if pace is not None:
                record_pace(ctx.config.pace_file, pace)
        if obs.ok and not run_completed(facts):
            obs.ok = False
            obs.diagnosis = ("CPMD ended before it did what it was asked: "
                             + incomplete_run_note(facts))
            obs.summary = f"{record.job_id} {state.value.lower()}: {obs.diagnosis}"
    if obs.ok and state is JobState.COMPLETED and (not before or not cpmd_out.is_file()):
        code, reason = (
            ("CPMD_LOG_MISSING", "the coupled run has no CPMD completion log")
            if not cpmd_out.is_file()
            else ("MM_OUTPUTS_NOT_FOUND", "the coupled run has no recorded MM outputs")
        )
        obs.ok = False
        obs.collection_pending = True
        hint = f"job_status job_id={record.job_id} when its files are available"
        obs.error = ToolError(code=code, message=reason, hint=hint)
        obs.summary = f"{record.job_id}: {reason}"
    if not obs.ok:
        words = cpmd_last_words(cwd)
        # The scheduler's timeout or cancellation stays the cause; the engine's own
        # words remain available even when stdout was never written.
        if words and (obs.error is None or obs.error.code == "GMX_MDRUN_FAILED"):
            obs.error = ToolError(code="CPMD_ABORTED", message=words)
        obs.log_tail = "\n".join(part for part in (
            obs.log_tail,
            "--- CPMD error ---" if words else "", words,
            "--- cpmd.err ---" if err.is_file() else "",
            tail(err.read_text(errors="replace"), ERROR_TAIL_LINES) if err.is_file() else "",
            "--- cpmd.out ---" if text else "", tail(text, ERROR_TAIL_LINES)) if part)
    for fm_json in force_references(cwd):
        obs.artifacts.append(ArtifactRef.from_path(fm_json, "fm_reference", root=root))
    # what the next segment restarts from, and what a decision about it reads. Without
    # these a continuation has nothing to reference, and CPMD stops in ZHRWF when no
    # restart reaches its directory.
    # with restarts written in rotation, the one LATEST names is the state the run ended in;
    # each other is an older state, kept as a backup, never handed to the next segment
    latest = latest_restart(cwd)
    for path in sorted(cwd.glob(RESTART_GLOB)):
        if path.is_file():
            obs.artifacts.append(ArtifactRef.from_path(
                path, "restart" if path == latest else "restart_backup", root=root))
    for name, role in (
        (LATEST_NAME, "restart_index"), ("ENERGIES", "energies"), ("GEOMETRY", "geometry"),
        ("TRAJECTORY", "qm_trajectory"),
        # the dipole series DIPOLE DYNAMICS writes, and the atomic charges of &PROP CHARGES
        ("DIPOLE", "dipole"), ("CHOUT", "esp_charges"),
    ):
        path = cwd / name
        if path.exists():
            obs.artifacts.append(ArtifactRef.from_path(path, role, root=root))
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
        prefix=str(prefix) if prefix else None,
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
