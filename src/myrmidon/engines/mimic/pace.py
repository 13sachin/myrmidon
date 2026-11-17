"""Coupled-step rates read from CPMD output and its run input."""

from pathlib import Path

from myrmidon.core.validation import Finding
from myrmidon.engines.reading import Reading
from myrmidon.execution.backend import JobState
from myrmidon.execution.pace import Pace


def cpmd_pace(cpmd_out: Path, run_input: Path | None, resources, where: str
              ) -> tuple[Pace | None, list[Finding]]:
    """The seconds per QM/MM step a coupled run's CPMD log states, for the QM atoms its run
    input holds and the booking it ran on."""
    from myrmidon.engines.mimic.cpmd_input import keyword_value, parse_cpmd, qm_geometry
    from myrmidon.engines.mimic.diagnostics import seconds_per_step

    if run_input is None:
        return None, []
    try:
        seconds = seconds_per_step(cpmd_out.read_text(errors="replace"))
    except OSError as exc:
        unread = Reading(None)
        unread.skip("output", str(cpmd_out), str(exc))
        return None, unread.findings(str(cpmd_out))
    findings = seconds.findings(str(cpmd_out))
    try:
        sections = parse_cpmd(run_input.read_text())
    except OSError as exc:
        unread = Reading(None)
        unread.skip("run input", str(run_input), str(exc))
        return None, findings + unread.findings(str(run_input))
    geometry_reading = qm_geometry(sections, source=str(run_input))
    findings.extend(geometry_reading.findings(str(run_input)))
    geometry, cutoff = geometry_reading.value, keyword_value(sections, "&SYSTEM/CUTOFF")
    if seconds.value is None or not geometry:
        return None, findings  # a step is priced by the QM region it was measured on
    try:
        cutoff_ry = float(cutoff) if cutoff else None
    except ValueError as exc:
        unread = Reading(None)
        unread.skip("&SYSTEM/CUTOFF", cutoff, str(exc))
        findings.extend(unread.findings(str(run_input)))
        cutoff_ry = None
    return Pace(engine="cpmd", atoms=geometry["n_atoms"],
                cores=resources.ntasks * resources.cpus_per_task,
                partition=resources.partition or "", s_per_step=seconds.value, cutoff_ry=cutoff_ry,
                where=where, findings=findings), findings


def cpmd_run_input(rec) -> Path | None:
    """The CPMD input a coupled job ran: the argument after its executable."""
    argv = rec.spec.argv
    found = Path(rec.spec.cwd) / argv[1] if len(argv) > 1 else None
    return found if found is not None and found.is_file() else None


def job_pace(record, where: str) -> tuple[Pace | None, list[Finding]]:
    """Read a completed coupled job's timing and QM region."""
    if record.state is not JobState.COMPLETED:
        return None, []
    return cpmd_pace(Path(record.spec.cwd) / "cpmd.out", cpmd_run_input(record),
                     record.spec.resources, where)
