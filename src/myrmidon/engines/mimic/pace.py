"""Coupled-step rates read from CPMD output and its run input."""

import math
from pathlib import Path

from myrmidon.core.tool import ToolContext
from myrmidon.core.validation import Finding
from myrmidon.engines.file_origin import rewrite_for_run
from myrmidon.engines.mimic.cpmd_input import parse_cpmd, render_cpmd
from myrmidon.engines.qm import QMScience
from myrmidon.engines.reading import Reading
from myrmidon.execution.backend import JobState
from myrmidon.execution.pace import Pace


def input_science(sections: dict, valence: int | None, source: str) -> Reading[QMScience]:
    """A CPMD input's step-cost facts: its &DFT FUNCTIONAL, its electrons (``valence``, the
    species' summed potential valences, less its &SYSTEM CHARGE), its cell's volume and its
    atoms' extent in bohr, its &SYSTEM CUTOFF; what it does not state stays None."""
    from myrmidon.engines.mimic.cpmd_input import qm_geometry
    from myrmidon.engines.mimic.cpmd_values import keyword_value

    geometry = qm_geometry(sections, source=source)
    reading: Reading[QMScience] = Reading(QMScience(None, None, None, None), geometry.unread)
    numbers = {}
    for key in ("&SYSTEM/CUTOFF", "&SYSTEM/CHARGE"):
        value = keyword_value(sections, key)
        try:
            numbers[key] = float(value.split()[0]) if value else None
        except ValueError as exc:
            reading.skip(key, value, str(exc), file=source)
            numbers[key] = None
    charge = numbers["&SYSTEM/CHARGE"] if keyword_value(sections, "&SYSTEM/CHARGE") else 0.0
    cell = (geometry.value or {}).get("cell_bohr")
    extent = (geometry.value or {}).get("extent_bohr")
    functional = keyword_value(sections, "&DFT/FUNCTIONAL")
    reading.value = QMScience(
        functional=" ".join(functional.split()) if functional else None,
        n_electrons=(valence - int(charge)) if valence is not None and charge is not None
        else None,
        volume_bohr3=math.prod(cell[:3]) if cell else None, cutoff_ry=numbers["&SYSTEM/CUTOFF"],
        extent_bohr=tuple(extent[:3]) if extent else None,
        basis=f"electrons and cell of {Path(source).name}")
    return reading


def cpmd_pace(cpmd_out: Path, run_input: Path | None, resources, where: str
              ) -> tuple[Pace | None, list[Finding]]:
    """The seconds per QM/MM step a coupled run's CPMD log states, keyed on the functional,
    electrons, cell and cutoff of the run input it ran (its species' valences as the launch
    checked them, kept beside it) and the booking it ran on."""
    from myrmidon.engines.mimic.cpmd_input import qm_geometry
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
    geometry = qm_geometry(sections, source=str(run_input)).value
    if seconds.value is None or not geometry:
        return None, findings  # a step is priced by the QM region it was measured on
    science = input_science(sections, _checked_valence(run_input), str(run_input))
    findings.extend(science.findings(str(run_input)))
    region = science.value
    return Pace(engine="cpmd", atoms=geometry["n_atoms"],
                cores=resources.ntasks * resources.cpus_per_task,
                partition=resources.partition or "", s_per_step=seconds.value,
                cutoff_ry=region.cutoff_ry, functional=region.functional,
                n_electrons=region.n_electrons, qm_box_volume_bohr3=region.volume_bohr3,
                where=where, findings=findings), findings


def _checked_valence(run_input: Path) -> int | None:
    """The summed valences of the species the launch checked, from the run input's sidecar."""
    from myrmidon.engines.file_origin import read_sidecar

    record = read_sidecar(run_input.parent, run_input.name).value or {}
    total = 0
    for row in record.get("pseudopotentials") or [None]:
        metadata = row.get("metadata") if isinstance(row, dict) else None
        if not metadata or not isinstance(row.get("count"), int):
            return None
        total += row["count"] * metadata["valence"]
    return total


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


def size_walltime(ctx: ToolContext, stage, inputs: dict[str, Path], layout, cores: int,
                  extend_ps: float | None = None, continuing: bool = False,
                  frames: list | None = None) -> tuple[int | None, str]:
    """(minutes, why) a coupled stage needs, from its input's MAXSTEP (a continuation: the
    steps its last run left, or those an extension adds) at the seconds per step measured
    here on the same functional, electrons, cell and cutoff, else at the machine's reference
    step scaled to them."""
    from myrmidon.engines.mimic.cpmd_values import keyword_value
    from myrmidon.execution.pace import booked_minutes, read_paces, study_paces
    from myrmidon.execution.qm_pace import qm_walltime
    from myrmidon.knowledge.catalog import load

    if "cpmd_input" not in inputs:
        return None, "no run input"
    sections = parse_cpmd(inputs["cpmd_input"].read_text())
    if extend_ps:
        steps = _steps_of(sections, extend_ps)
    elif continuing:
        steps = _steps_left(ctx, stage, sections, _last_log_facts(ctx, stage))
        if not steps:
            return None, "its last run reached every step it was asked"
    else:
        steps = keyword_value(sections, "&CPMD/MAXSTEP")
    # a wavefunction optimisation's MAXSTEP bounds its iterations; from a cold start it costs
    # several steps' worth of work
    length = (load("cpmd").decomposition.get("single_point_steps", 10)
              if stage.kind == "single_point" else (int(float(steps)) if steps else None))
    if length is None:
        return None, "the input states no MAXSTEP"
    from myrmidon.engines.mimic.batch import frames_to_run, is_scan
    from myrmidon.engines.mimic.pp_runtime import prepared_potentials

    chosen, frame_findings = (frames_to_run(ctx, stage, frames or [])
                              if is_scan(stage) else ([0], []))
    counts = prepared_potentials(ctx, sections, inputs["cpmd_input"].parent)
    science = input_science(sections, counts.value["valence_sum"], str(inputs["cpmd_input"]))
    frame_findings.extend([*counts.findings(str(inputs["cpmd_input"])),
                           *science.findings(str(inputs["cpmd_input"]))])
    paces, pace_findings = study_paces(ctx.workspace)
    minutes, why, _ = qm_walltime(
        engine="cpmd", steps=length, points=[science.value] * max(len(chosen), 1),
        cores=cores, paces=[*paces, *read_paces(ctx.config.studies_root)],
        compute=ctx.config.compute)
    if frame_findings or pace_findings:
        why += "; " + "; ".join(f.message for f in [*frame_findings, *pace_findings])
    least = ctx.config.compute.unmeasured_walltime_min
    return max(booked_minutes(minutes), least), why


def _steps_of(sections: dict, length_ps: float) -> int:
    """The MD steps that make up a length, at the input's own time step."""
    from myrmidon.engines.mimic.cpmd_values import keyword_value
    from myrmidon.knowledge.methods import PS_PER

    step_au = float((keyword_value(sections, "&CPMD/TIMESTEP") or "5").split()[0])
    return max(1, round(length_ps / (step_au * PS_PER["au"])))


def _last_log_facts(ctx, stage) -> dict:
    """What the log of a stage's last run states."""
    from myrmidon.core.lineage import stage_left
    from myrmidon.engines.mimic.diagnostics import cpmd_facts, parse_cpmd_output

    log = next((a.path for a in stage_left(ctx.workspace, stage.name) if a.role == "qm_log"), None)
    text = ctx.workspace.resolve(log).read_text(errors="replace") if log else ""
    return {**parse_cpmd_output(text), **cpmd_facts(text)}


def _steps_left(ctx, stage, sections: dict, facts: dict) -> int:
    """The steps a stage's last run did not reach. A restarted log counts from one, so they are
    what that run was asked less what it did, and a run killed part-way resumes from its last
    STORE, which is what the restart holds."""
    from myrmidon.core.lineage import stage_left
    from myrmidon.engines.mimic.cpmd_values import keyword_value

    last = next((a.path for a in stage_left(ctx.workspace, stage.name)
                 if a.role == "cpmd_input"), None)
    asked = parse_cpmd(ctx.workspace.resolve(last).read_text()) if last else sections
    maximum = keyword_value(asked, "&CPMD/MAXSTEP") or keyword_value(sections, "&CPMD/MAXSTEP")
    done = facts.get("md_steps_completed") or 0
    store = keyword_value(asked, "&CPMD/STORE")
    if store and not facts.get("finished_normally"):
        done -= done % max(1, int(float(store.split()[0])))
    return max(0, int(float(maximum or done)) - done)


def _continuing(run_input: Path, run_dir: Path, ctx, request, stage) -> Path:
    """The run input as a continuation runs it, in the run's own directory, with its sidecar: a
    RESTART line if it has none; the steps it has left, or those an extension adds; a ramp and
    its thermostat from the temperature the last run reached, on to the same target."""
    from myrmidon.engines.mimic.cpmd_values import has_keyword, keyword_value, set_keyword

    sections = parse_cpmd(run_input.read_text())
    if not has_keyword(sections, "CPMD", "RESTART"):
        sections["CPMD"] = [" RESTART COORDINATES VELOCITIES WAVEFUNCTION",
                            *sections.get("CPMD", [])]
    facts = _last_log_facts(ctx, stage)
    steps = (_steps_of(sections, request.extend_ps) if request.extend_ps
             else max(1, _steps_left(ctx, stage, sections, facts)))
    asked = dict(sections)
    sections = set_keyword(sections, "CPMD", "MAXSTEP", str(steps))
    reached = facts.get("final_temperature_k")
    ramp = keyword_value(asked, "&CPMD/TEMPERATURE RAMP")
    if ramp and reached is not None:
        for key, value in (("TEMPERATURE RAMP", ramp),
                           ("BERENDSEN IONS", keyword_value(asked, "&CPMD/BERENDSEN IONS"))):
            if value:
                moved = " ".join([f"{reached:g}", *value.split()[1:]])
                sections = set_keyword(sections, "CPMD", key, moved)
    # what the continuation wrote is the harness's, not an edit
    return rewrite_for_run(run_input, run_dir / run_input.name, render_cpmd(sections),
                           "continuation")
