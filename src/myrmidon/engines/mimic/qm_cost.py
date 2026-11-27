"""What one CPMD step of a QM region costs on this machine, keyed on its functional,
electrons, cell volume and cutoff: measured on the same, else the machine's reference step
(``compute.plausible_s_per_step``) scaled by the catalog's plane-wave step model
(``qm_step_cost``); each point of a cutoff or padding scan at its own region."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from pathlib import Path

from myrmidon.config import ComputeDefaults
from myrmidon.core.mandate import Mandate, Stage
from myrmidon.core.manifest import Manifest
from myrmidon.core.tool import ToolContext
from myrmidon.engines.qm import PricedSteps, QMEvidence
from myrmidon.engines.reading import Reading
from myrmidon.execution.pace import Pace, pace_for
from myrmidon.knowledge.catalog import load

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
    cell within ``VOLUME_TOLERANCE``, scaled to this cell and these cores; else the reference
    step scaled by the step work, a fact the region lacks taken as the reference's."""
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
    """A mandate's QM stages priced on their regions and the paces measured here."""

    regions: dict[str, Region]
    paces: list[Pace]

    def price(self, stage: Stage, steps: int, cores: int, compute: ComputeDefaults,
              margin: float) -> PricedSteps:
        region = self.regions.get(stage.name) or Region(None, None, None, None)
        priced = qm_walltime(steps, scan_points(stage, region), cores, self.paces, compute,
                             margin)
        return replace(priced, basis=priced.basis + (f"; {region.basis}" if region.basis
                                                     else ""))


def pricer(ctx: ToolContext | None, mandate: Mandate, manifest: Manifest | None
           ) -> MimicPricer:
    """Each QM stage's region before it is prepared, and the paces measured here: the chosen
    functional and cutoff; its potentials' valences less its charge; its atoms' extent in the
    system's structure plus twice its padding, as prepqm sizes a cell."""
    from myrmidon.analysis.qm_region import atoms_extent_bohr
    from myrmidon.engines.mimic.pseudopotentials import qm_values, regions, resolve_species
    from myrmidon.execution.pace import read_paces, study_paces

    qm = qm_values(mandate)
    study = ctx is not None and ctx.workspace is not None and bool(qm)
    found = regions(ctx, mandate, manifest) if study and ctx else {}
    plan = resolve_species(ctx, mandate, qm, found) if study and ctx else None
    structure = next((f.path for f in mandate.system.files if f.kind == "structure"), None)
    out: dict[str, Region] = {}
    for stage in mandate.method.stages:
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
    paces = ([*study_paces(ctx.workspace)[0], *read_paces(ctx.config.studies_root)]
             if study and ctx else [])
    return MimicPricer(out, paces)


class MimicQM:
    """The QM method capability: its potentials' evidence and its stages' pricer."""

    def evidence(self, ctx: ToolContext, mandate: Mandate, manifest: Manifest | None
                 ) -> QMEvidence:
        from myrmidon.engines.mimic.pseudopotentials import evidence

        return evidence(ctx, mandate, manifest)

    def pricer(self, ctx: ToolContext | None, mandate: Mandate, manifest: Manifest | None
               ) -> MimicPricer:
        return pricer(ctx, mandate, manifest)


def input_region(sections: dict, valence: int | None, source: str) -> Reading[Region]:
    """A CPMD input's region: its &DFT FUNCTIONAL, its electrons (``valence``, its species'
    summed potential valences, less its &SYSTEM CHARGE), its cell's volume and its atoms'
    extent in bohr, its &SYSTEM CUTOFF; what it does not state stays None."""
    from myrmidon.engines.mimic.cpmd_input import qm_geometry
    from myrmidon.engines.mimic.cpmd_values import keyword_value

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
