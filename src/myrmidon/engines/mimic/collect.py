"""Collection and progress of coupled runs."""

from __future__ import annotations

import re
from pathlib import Path

from myrmidon.core.artifacts import ArtifactRef
from myrmidon.core.observation import JobState, Observation, ToolError
from myrmidon.core.tool import ToolContext
from myrmidon.core.validation import Finding
from myrmidon.engines.mimic.diagnostics import (
    force_references,
)
from myrmidon.engines.mimic.job import partner_engine
from myrmidon.engines.partner import PartnerCollectionRequest, PartnerCommand, PartnerResources
from myrmidon.execution.collect import collector, progress
from myrmidon.execution.jobstore import JobRecord
from myrmidon.text import ERROR_TAIL_LINES, cut_at_line, tail

RESTART_NAME = "RESTART.1"
LATEST_NAME = "LATEST"

_STOPS = re.compile(r"PROGRAM STOPS|ERROR")
_FPE_NOTE = "Note: The following floating-point exceptions are signalling"


def cpmd_last_words(cwd: Path) -> str | None:
    """CPMD's own words for a run that stopped, at most the engine error's length: the
    error messages of its ``LocalError-*.log`` (where CPMD 4.3 writes an abort), the lines
    of ``cpmd.err`` (each once, without the Fortran runtime's floating-point note every
    STOP prints), and ``cpmd.out`` from its last line holding "PROGRAM STOPS" or "ERROR" to
    its end; None when none of them says anything."""
    from myrmidon.engines.mimic.diagnostics import read_local_errors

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
    from pathlib import Path

    from myrmidon.engines.mimic.diagnostics import parse_cpmd_output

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
    from pathlib import Path

    from myrmidon.engines.mimic.diagnostics import (
        incomplete_run_note,
        parse_cpmd_output,
        read_local_errors,
        run_completed,
    )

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
    if cpmd_out.exists():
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
                record_pace(ctx.config.studies_root, pace)
        if obs.ok and not run_completed(facts):
            obs.ok = False
            obs.diagnosis = ("CPMD ended before it did what it was asked: "
                             + incomplete_run_note(facts))
            obs.summary = f"{record.job_id} {state.value.lower()}: {obs.diagnosis}"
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
    for name, role in (
        (RESTART_NAME, "restart"), (LATEST_NAME, "restart_index"),
        ("ENERGIES", "energies"), ("GEOMETRY", "geometry"),
        ("TRAJECTORY", "qm_trajectory"),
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
