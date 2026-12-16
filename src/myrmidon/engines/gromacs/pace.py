"""Rates read from completed or stopped GROMACS runs."""

import re
from pathlib import Path

from myrmidon.core.validation import Finding
from myrmidon.engines.reading import Reading
from myrmidon.execution.backend import JobState
from myrmidon.execution.pace import Pace, booked_minutes

#: the plain steps one evaluation of the density-guided forces costs on a CPU node of many
#: MPI ranks, where spreading the atoms onto the density grid is gathered across the ranks:
#: sized so that an evaluation every second step costs 25 times a plain run. A prior only:
#: a measured density-guided run's pace carries its own slowdown, which corrects it.
DENSITY_GUIDED_STEPS = 48.0
#: the density-guided parameters as a run's log and a run input's dump state them
_GUIDED_BLOCK = re.compile(r"^[ \t]*density-guided-simulation:[ \t]*\n((?:[ \t]+\S+[ \t]*=.*\n?)+)",
                           re.MULTILINE)


def density_guided_slowdown(values) -> float:
    """How many times slower a run of these mdp values (keys as ``mdp.parse_mdp`` spells
    them) goes for its density-guided forces: one evaluation, ``DENSITY_GUIDED_STEPS``
    plain steps' worth, every ``density-guided-simulation-nst`` steps — every step where
    the stage names no interval, GROMACS's default. 1 for a run without them. The values
    are a deck's grompp compiled, or a log's: the interval is an integer."""
    active = str(values.get("density_guided_simulation_active", "no")).strip().lower()
    if active not in ("yes", "true", "on", "1"):
        return 1.0
    every = max(int(values.get("density_guided_simulation_nst", 1)), 1)
    return 1.0 + DENSITY_GUIDED_STEPS / every


def _logged_slowdown(text: str) -> float:
    """The slowdown of the density-guided forces a run's log, or a run input's dump, states
    among its parameters."""
    block = _GUIDED_BLOCK.search(text)
    stated = dict(line.split("=", 1) for line in block.group(1).splitlines()) if block else {}
    return density_guided_slowdown({f"density_guided_simulation_{key.strip()}": value
                                    for key, value in stated.items()})


def size_walltime(ctx, stage, inputs: dict[str, Path], layout, cores: int,
                  extend_ps: float | None = None, continuing: bool = False,
                  frames: list | None = None) -> tuple[int | None, str]:
    """Size GPU jobs from matching log rates and CPU jobs from the plain rate
    adjusted for the density-guided forces in the deck or compiled input."""
    from myrmidon.engines.gromacs import run

    if stage.gpus:
        tpr = inputs.get("tpr")
        if tpr is None:
            return None, "no run input"
        ns = extend_ps / 1000.0 if extend_ps and "checkpoint" in inputs else None
        return run.mdrun_walltime(ctx, tpr, cores, ns, gpus=stage.gpus,
                                  slowdown=_input_slowdown(ctx, inputs))
    minutes, why = run.size_walltime(ctx, stage, inputs, layout, cores, extend_ps, continuing,
                                     frames)
    if not minutes:
        return minutes, why
    slowdown = _input_slowdown(ctx, inputs)
    if slowdown == 1.0:
        return minutes, why
    return (booked_minutes(minutes * slowdown, 0),
            f"{why}; × {slowdown:.3g} for its density-guided forces")


def _input_slowdown(ctx, inputs: dict[str, Path]) -> float:
    from myrmidon.engines.gromacs import mdp
    from myrmidon.engines.gromacs.common import run_gmx

    deck, tpr = inputs.get("mdp"), inputs.get("tpr")
    if deck is not None and deck.is_file():
        return density_guided_slowdown(mdp.parse_mdp_file(deck))
    if tpr is not None:
        return _logged_slowdown(run_gmx(ctx, ["dump", "-s", str(tpr)], tpr.parent).stdout)
    return 1.0


def gromacs_pace(log: Path, resources, where: str) -> tuple[Pace | None, list[Finding]]:
    """The pace a completed mdrun log states, for the booking it ran on."""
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
    if not facts.get("atoms") or not facts.get("performance_ns_per_day"):
        return None, findings
    return Pace(engine="gromacs", atoms=facts["atoms"],
                cores=resources.ntasks * resources.cpus_per_task,
                gpus=resources.gpus, gpu=resources.gpu,
                partition=resources.partition or "", ns_per_day=facts["performance_ns_per_day"],
                slowdown=_logged_slowdown(text), where=where, findings=findings), findings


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
                gpus=resources.gpus, gpu=resources.gpu,
                partition=resources.partition or "",
                ns_per_day=covered / 1000 / (resources.walltime_min / 1440),
                slowdown=_logged_slowdown(text), where=where, findings=findings), findings


def job_pace(record, where: str) -> tuple[Pace | None, list[Finding]]:
    """Read this job's completed or timed-out segment."""
    from myrmidon.engines.gromacs.collect import spec_deffnm

    log = Path(record.spec.cwd) / f"{spec_deffnm(record)}.log"
    if record.state is JobState.COMPLETED:
        return gromacs_pace(log, record.spec.resources, where)
    if record.state is JobState.TIMEOUT:
        return stopped_pace(log, record.spec.resources, where)
    return None, []
