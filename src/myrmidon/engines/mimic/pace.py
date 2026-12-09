"""Coupled-step rates read from CPMD output and its run input, and what a QM step costs on
this machine: a coupled stage's walltime priced from both."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from myrmidon.config import ComputeDefaults
from myrmidon.core.manifest import Manifest
from myrmidon.core.simulation import SimulationSpec, Stage
from myrmidon.core.tool import ToolContext
from myrmidon.core.validation import Finding
from myrmidon.engines.file_origin import rewrite_for_run
from myrmidon.engines.mimic.cpmd_input import parse_cpmd, qm_geometry, render_cpmd
from myrmidon.engines.qm import PricedSteps, QMEvidence
from myrmidon.engines.reading import Reading
from myrmidon.execution.backend import JobState
from myrmidon.execution.pace import Pace, pace_for
from myrmidon.knowledge.catalog import load


def cpmd_pace(cpmd_out: Path, run_input: Path | None, resources, where: str
              ) -> tuple[Pace | None, list[Finding]]:
    """The seconds per QM/MM step a coupled run's CPMD log states, keyed on the functional,
    electrons, cell and cutoff of the run input it ran (its species' valences as the launch
    checked them, kept beside it) and the booking it ran on."""
    from myrmidon.engines.mimic.diagnostics import seconds_per_step as log_seconds_per_step

    if run_input is None:
        return None, []
    try:
        seconds = log_seconds_per_step(cpmd_out.read_text(errors="replace"))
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
    science = input_region(sections, _checked_valence(run_input), str(run_input))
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
    """Read a coupled job's timing and QM region: a run that completed, or one stopped at its
    walltime or cancelled, whose steps were timed all the same."""
    if record.state not in (JobState.COMPLETED, JobState.TIMEOUT, JobState.CANCELLED):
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
    from myrmidon.engines.mimic.cpmd_deck import keyword_value
    from myrmidon.execution.pace import MARGIN, booked_minutes, read_paces, study_paces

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
              if stage.kind == "single_point_calculation"
              else (int(float(steps)) if steps else None))
    if length is None:
        return None, "the input states no MAXSTEP"
    from myrmidon.engines.mimic.batch import frames_to_run, is_scan
    from myrmidon.engines.mimic.pp_runtime import prepared_potentials

    chosen, frame_findings = (frames_to_run(ctx, stage, frames or [])
                              if is_scan(stage) else ([0], []))
    counts = prepared_potentials(ctx, sections, inputs["cpmd_input"].parent)
    region = input_region(sections, counts.value["valence_sum"], str(inputs["cpmd_input"]))
    frame_findings.extend([*counts.findings(str(inputs["cpmd_input"])),
                           *region.findings(str(inputs["cpmd_input"]))])
    paces, pace_findings = study_paces(ctx.workspace)
    priced = qm_walltime(length, [region.value] * max(len(chosen), 1), cores,
                         [*paces, *read_paces(ctx.config.pace_file)], ctx.config.compute,
                         MARGIN)
    minutes, why = priced.minutes, priced.basis
    if frame_findings or pace_findings:
        why += "; " + "; ".join(f.message for f in [*frame_findings, *pace_findings])
    least = ctx.config.compute.unmeasured_walltime_min
    return max(booked_minutes(minutes), least), why


def _steps_of(sections: dict, length_ps: float) -> int:
    """The MD steps that make up a length, at the input's own time step."""
    from myrmidon.engines.mimic.cpmd_deck import keyword_value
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
    from myrmidon.engines.mimic.cpmd_deck import keyword_value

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
    from myrmidon.engines.mimic.cpmd_deck import has_keyword, keyword_value, set_keyword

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


# What one CPMD step of a QM region costs on this machine, keyed on its functional,
# electrons, cell volume and cutoff: measured on the same, else the machine's reference step
# (``compute.plausible_s_per_step``) scaled by the catalog's plane-wave step model
# (``qm_step_cost``); each point of a cutoff or padding scan at its own region.

#: bohr per nm
NM_BOHR = 18.897261
#: how far a measured cell's volume may lie from a region's for the measurement to stand
#: in, scaled by the step model: prepqm rounds a cell's edge and its ratios to 0.1
VOLUME_TOLERANCE = 0.1


@dataclass(frozen=True)
class Region:
    """A QM region's step-cost facts; an unknown one is None, never estimated from atom
    counts. ``extent_bohr`` is its atoms' extent, from which a padding point's cell follows."""

    functional: str | None
    n_electrons: int | None
    volume_bohr3: float | None
    cutoff_ry: float | None
    extent_bohr: tuple[float, float, float] | None = None
    basis: str = ""


def step_work(n_electrons: int, volume_bohr3: float, cutoff_ry: float) -> float:
    """One step's work over N plane waves (``planewave_prefactor * V * E^(3/2)``, the Gamma
    count CPMD prints) and n electrons: ``n N ln N + n² N`` by the catalog's weights."""
    cost = load("cpmd").decomposition["qm_step_cost"]
    planewaves = cost["planewave_prefactor"] * volume_bohr3 * cutoff_ry ** 1.5
    return planewaves * n_electrons * (cost["fft_weight"] * math.log(planewaves)
                                       + cost["orthogonalisation_weight"] * n_electrons)


def _cores(cores: int, measured_on: int) -> float:
    return (cores / measured_on) ** load("cpmd").decomposition["qm_step_cost"]["cores"]


def seconds_per_step(region: Region, cores: int, paces: list[Pace], compute: ComputeDefaults
                     ) -> tuple[float, str, bool]:
    """(seconds, why, measured): a pace of the same functional, electrons and cutoff and a
    cell within ``VOLUME_TOLERANCE``, scaled to this cell and these cores; else the measured
    region of the same functional and cutoff nearest in step work, scaled by the step work
    to this one; else, nothing of the kind measured here, the reference step scaled by the
    step work, a fact the region lacks taken as the reference's."""
    same = [p for p in paces if p.engine == "cpmd" and p.functional == region.functional
            and p.n_electrons is not None and p.n_electrons == region.n_electrons
            and p.cutoff_ry == region.cutoff_ry and p.qm_box_volume_bohr3 and region.volume_bohr3
            and abs(p.qm_box_volume_bohr3 / region.volume_bohr3 - 1) <= VOLUME_TOLERANCE]
    pace, _ = pace_for(same, "s_per_step", cores)
    if pace is not None and pace.n_electrons and pace.qm_box_volume_bohr3 \
            and region.volume_bohr3 and region.cutoff_ry:
        seconds = (pace.s_per_step * _cores(cores, pace.cores or cores)
                   * step_work(pace.n_electrons, region.volume_bohr3, region.cutoff_ry)
                   / step_work(pace.n_electrons, pace.qm_box_volume_bohr3, region.cutoff_ry))
        return seconds, (f"{seconds:.3g} s/step measured on {pace.n_electrons} electrons, "
                         f"{pace.qm_box_volume_bohr3:.4g} bohr³, {pace.cutoff_ry:g} Ry "
                         f"({pace.where})" + "".join(f"; {f.message}" for f in pace.findings)), True
    known = region.n_electrons and region.volume_bohr3 and region.cutoff_ry
    alike = [p for p in paces if known and p.engine == "cpmd" and p.s_per_step
             and p.functional == region.functional and p.cutoff_ry == region.cutoff_ry
             and p.n_electrons and p.qm_box_volume_bohr3]
    if alike:
        work = step_work(region.n_electrons, region.volume_bohr3, region.cutoff_ry)
        near = min(alike, key=lambda p: (abs(math.log(step_work(
            p.n_electrons, p.qm_box_volume_bohr3, region.cutoff_ry) / work)),
            abs(math.log((p.cores or cores) / cores))))
        seconds = (near.s_per_step * _cores(cores, near.cores or cores) * work
                   / step_work(near.n_electrons, near.qm_box_volume_bohr3, region.cutoff_ry))
        return seconds, (f"{seconds:.3g} s/step scaled by the step work from the nearest region "
                         f"measured here, {near.s_per_step:g} s/step on {near.n_electrons} "
                         f"electrons, {near.qm_box_volume_bohr3:.4g} bohr³, {near.cutoff_ry:g} "
                         f"Ry, {near.cores} cores ({near.where})"), True
    ref = compute.plausible_s_per_step
    n, volume, cutoff = (region.n_electrons or ref.n_electrons,
                         region.volume_bohr3 or ref.volume_bohr3, region.cutoff_ry or ref.cutoff_ry)
    seconds = (ref.s_per_step * _cores(cores, ref.cores) * step_work(n, volume, cutoff)
               / step_work(ref.n_electrons, ref.volume_bohr3, ref.cutoff_ry))
    unknown = [w for w, v in (("electrons", region.n_electrons), ("cell", region.volume_bohr3),
                              ("cutoff", region.cutoff_ry)) if not v]
    return seconds, (
        f"unmeasured here: {seconds:.3g} s/step, the reference {ref.s_per_step:g} s/step "
        f"({ref.n_electrons} electrons, {ref.volume_bohr3:g} bohr³, {ref.cutoff_ry:g} Ry, "
        f"{ref.cores} cores) scaled to {n} electrons, {volume:.4g} bohr³, {cutoff:g} Ry, {cores} "
        "cores by the plane-wave step model (unmeasured weights)"
        + (f"; {', '.join(unknown)} unknown, the reference's" if unknown else "")
        + (f"; {region.functional} not scaled from {ref.functional}" if region.functional
           and region.functional != ref.functional else "")), False


def scan_points(stage: Stage, region: Region) -> list[Region]:
    """The region each point computes: a cutoff scan's cutoffs, a padding scan's cells (the
    atoms' extent plus twice each padding, prepqm's cell); otherwise one region per value."""
    scan = stage.scan
    if scan is None:
        return [region]
    if scan.parameter == "hamiltonian.qm.cutoff_ry":
        return [replace(region, cutoff_ry=float(v)) for v in scan.values]
    if scan.parameter.endswith("qm_region.padding_nm") and region.extent_bohr:
        return [replace(region, volume_bohr3=math.prod(
            e + 2 * float(v) * NM_BOHR for e in region.extent_bohr)) for v in scan.values]
    return [region] * len(scan.values)


def qm_walltime(steps: int, points: list[Region], cores: int, paces: list[Pace],
                compute: ComputeDefaults, margin: float) -> PricedSteps:
    """``steps`` at each point's seconds, with a margin; measured only when every point is."""
    priced = [seconds_per_step(point, cores, paces, compute) for point in points]
    why = f"{steps} steps" + (f" × {len(points)} points" if len(points) > 1 else "")
    return PricedSteps(sum(steps * s / 60 * margin for s, _, _ in priced),
                       "; ".join([why, *dict.fromkeys(w for _, w, _ in priced)]),
                       all(m for *_, m in priced))


@dataclass(frozen=True)
class MimicPricer:
    """A protocol's QM stages priced on their regions and the paces measured here."""

    regions: dict[str, Region]
    paces: list[Pace]

    def price(self, stage: Stage, steps: int, cores: int, compute: ComputeDefaults,
              margin: float) -> PricedSteps:
        region = self.regions.get(stage.name) or Region(None, None, None, None)
        priced = qm_walltime(steps, scan_points(stage, region), cores, self.paces, compute,
                             margin)
        return replace(priced, basis=priced.basis + (f"; {region.basis}" if region.basis
                                                     else ""))


def pricer(ctx: ToolContext | None, spec: SimulationSpec, manifest: Manifest | None,
           rules: Sequence = ()) -> MimicPricer:
    """Each QM stage's region before it is prepared, and the paces measured here: the chosen
    functional and cutoff; its potentials' valences less its charge; its atoms' extent in the
    system's structure plus twice its padding, as prepqm sizes a cell."""
    from myrmidon.engines.mimic.pseudopotentials import qm_values, regions, resolve_species
    from myrmidon.execution.pace import read_paces, study_paces
    from myrmidon.execution.qm_region import atoms_extent_bohr

    qm = qm_values(spec)
    study = ctx is not None and ctx.workspace is not None and bool(qm)
    found = regions(ctx, spec, manifest) if study and ctx else {}
    plan = resolve_species(ctx, spec, qm, found, rules) if study and ctx else None
    structure = next((f.path for f in spec.system.files if f.kind == "structure"), None)
    out: dict[str, Region] = {}
    for stage in spec.stages:
        if stage.qm_region is None or stage.regime == "mm":
            continue
        atoms = found.get(stage.name)
        valence = plan.valence(atoms.core, atoms.caps) if plan and atoms else None
        extent = (atoms_extent_bohr(ctx.workspace.resolve(structure), atoms.ordinals)
                  if ctx and ctx.workspace and atoms and structure else None)
        padding = stage.qm_region.padding_nm or qm.get("qm_cell_padding_nm")
        volume = (math.prod(e + 2 * float(padding) * NM_BOHR for e in extent)
                  if extent and padding else None)
        charge = stage.qm_region.charge
        out[stage.name] = Region(
            qm.get("functional"), valence - charge if valence is not None and charge is not None
            else None, volume, float(qm["cutoff_ry"]) if qm.get("cutoff_ry") else None, extent,
            f"cell from the selected atoms' extent in {structure} and {padding} nm padding per "
            "side" if volume else "")
    paces = ([*study_paces(ctx.workspace)[0], *read_paces(ctx.config.pace_file)]
             if study and ctx else [])
    return MimicPricer(out, paces)


class MimicQM:
    """The QM method capability: its potentials' evidence and its stages' pricer."""

    def evidence(self, ctx: ToolContext, spec: SimulationSpec, manifest: Manifest | None,
                 rules: Sequence = ()) -> QMEvidence:
        from myrmidon.engines.mimic.pseudopotentials import evidence

        return evidence(ctx, spec, manifest, rules)

    def pricer(self, ctx: ToolContext | None, spec: SimulationSpec, manifest: Manifest | None,
               rules: Sequence = ()) -> MimicPricer:
        return pricer(ctx, spec, manifest, rules)


def input_region(sections: dict, valence: int | None, source: str) -> Reading[Region]:
    """A CPMD input's region: its &DFT FUNCTIONAL, its electrons (``valence``, its species'
    summed potential valences, less its &SYSTEM CHARGE), its cell's volume and its atoms'
    extent in bohr, its &SYSTEM CUTOFF; what it does not state stays None."""
    from myrmidon.engines.mimic.cpmd_deck import keyword_value

    geometry = qm_geometry(sections, source=source)
    reading: Reading[Region] = Reading(Region(None, None, None, None), geometry.unread)
    numbers: dict[str, float | None] = {}
    for key in ("&SYSTEM/CUTOFF", "&SYSTEM/CHARGE"):
        value = keyword_value(sections, key)
        try:
            numbers[key] = float(value.split()[0]) if value else None
        except ValueError as exc:
            reading.skip(key, value, str(exc), file=source)
            numbers[key] = None
    charge = numbers["&SYSTEM/CHARGE"] if keyword_value(sections, "&SYSTEM/CHARGE") else 0.0
    cell, extent = ((geometry.value or {}).get(k) for k in ("cell_bohr", "extent_bohr"))
    functional = keyword_value(sections, "&DFT/FUNCTIONAL")
    reading.value = Region(
        " ".join(functional.split()) if functional else None,
        valence - int(charge) if valence is not None and charge is not None else None,
        math.prod(cell[:3]) if cell else None, numbers["&SYSTEM/CUTOFF"],
        tuple(extent[:3]) if extent else None, f"electrons and cell of {Path(source).name}")
    return reading
