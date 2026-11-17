"""Rates read from completed or stopped GROMACS runs."""

import re
from pathlib import Path

from myrmidon.core.validation import Finding
from myrmidon.engines.reading import Reading
from myrmidon.execution.backend import JobState
from myrmidon.execution.pace import Pace


def gromacs_pace(log: Path, resources, where: str) -> tuple[Pace | None, list[Finding]]:
    """The pace a completed mdrun log states, for the booking it ran on."""
    from myrmidon.engines.gromacs.parse import run_facts

    try:
        reading = run_facts(log.read_text(errors="replace"))
    except OSError as exc:
        unread = Reading(None)
        unread.skip("log", str(log), str(exc))
        return None, unread.findings(str(log))
    facts = reading.value
    findings = reading.findings(str(log))
    if not facts.get("atoms") or not facts.get("performance_ns_per_day"):
        return None, findings
    return Pace(engine="gromacs", atoms=facts["atoms"],
                cores=resources.ntasks * resources.cpus_per_task,
                partition=resources.partition or "", ns_per_day=facts["performance_ns_per_day"],
                where=where, findings=findings), findings


#: where an mdrun log begins a job's own segment: a fresh start, or a continuation's
SEGMENT_START = re.compile(r"^(Reading checkpoint file|Started mdrun|Input Parameters:)",
                           re.MULTILINE)
STEP_TIME = re.compile(r"^\s+Step\s+Time\s*\n\s*\d+\s+([\d.eE+-]+)", re.MULTILINE)


def stopped_pace(log: Path, resources, where: str) -> tuple[Pace | None, list[Finding]]:
    """The pace a run stopped at its walltime reached: the simulated time this job's own
    segment covered — from the first step block after its start, which a continuation's
    log appends after its parent's — over the walltime it was booked, a slight
    underestimate (start-up counts as running)."""
    from myrmidon.engines.gromacs.parse import run_facts

    try:
        text = log.read_text(errors="replace")
    except OSError as exc:
        unread = Reading(None)
        unread.skip("log", str(log), str(exc))
        return None, unread.findings(str(log))
    reading = run_facts(text)
    facts = reading.value
    findings = reading.findings(str(log))
    if "minimisation_steps" in facts:
        return None, findings  # a minimiser's "Time" counts steps: it measures no dynamics pace
    starts = list(SEGMENT_START.finditer(text))
    times = [float(t) for t in STEP_TIME.findall(text[starts[-1].start() if starts else 0:])]
    covered = times[-1] - times[0] if len(times) > 1 else 0.0
    if not facts.get("atoms") or covered <= 0 or not resources.walltime_min:
        return None, findings
    return Pace(engine="gromacs", atoms=facts["atoms"],
                cores=resources.ntasks * resources.cpus_per_task,
                partition=resources.partition or "",
                ns_per_day=covered / 1000 / (resources.walltime_min / 1440),
                where=where, findings=findings), findings


def job_pace(record, where: str) -> tuple[Pace | None, list[Finding]]:
    """Read this job's completed or timed-out segment."""
    from myrmidon.engines.gromacs.collect import spec_deffnm

    log = Path(record.spec.cwd) / f"{spec_deffnm(record)}.log"
    if record.state is JobState.COMPLETED:
        return gromacs_pace(log, record.spec.resources, where)
    if record.state is JobState.TIMEOUT:
        return stopped_pace(log, record.spec.resources, where)
    return None, []
