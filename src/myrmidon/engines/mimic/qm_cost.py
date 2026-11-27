"""What one CPMD step of a QM region costs on this machine, keyed on its functional,
electrons, cell volume and cutoff: measured on the same, else the machine's reference step
(``compute.plausible_s_per_step``) scaled by the plane-wave step model of the catalog
(``qm_step_cost``); each point of a cutoff or padding scan at its own region."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from pathlib import Path

from myrmidon.config import ComputeDefaults
from myrmidon.core.mandate import Stage
from myrmidon.engines.qm import PricedSteps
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
    """A QM region's step-cost facts; one unknown is None, never estimated from atom counts.
    ``extent_bohr`` is its atoms' extent, from which a padding point's cell follows."""

    functional: str | None
    n_electrons: int | None
    volume_bohr3: float | None
    cutoff_ry: float | None
    extent_bohr: tuple[float, float, float] | None = None
    basis: str = ""


def _cost() -> dict:
    return load("cpmd").decomposition["qm_step_cost"]


def step_work(n_electrons: int, volume_bohr3: float, cutoff_ry: float) -> float:
    """One step's work: over N plane waves (``planewave_prefactor * V * E^(3/2)``, the
    Gamma-point count CPMD prints) and n electrons, ``n N ln N + n² N`` by the weights."""
    cost = _cost()
    planewaves = cost["planewave_prefactor"] * volume_bohr3 * cutoff_ry ** 1.5
    return planewaves * n_electrons * (cost["fft_weight"] * math.log(planewaves)
                                       + cost["orthogonalisation_weight"] * n_electrons)


def plausible_s_per_step(compute: ComputeDefaults, region: Region, cores: int
                         ) -> tuple[float, str]:
    """(seconds, why) before any step is measured here: the machine's reference step scaled
    by this region's step work over the reference's and to these cores. A fact the region
    lacks is the reference's, and said; another functional is not scaled."""
    ref = compute.plausible_s_per_step
    n = region.n_electrons or ref.n_electrons
    volume = region.volume_bohr3 or ref.volume_bohr3
    cutoff = region.cutoff_ry or ref.cutoff_ry
    seconds = (ref.s_per_step * step_work(n, volume, cutoff)
               / step_work(ref.n_electrons, ref.volume_bohr3, ref.cutoff_ry)
               * (cores / ref.cores) ** _cost()["cores"])
    why = (f"unmeasured here: {seconds:.3g} s/step, scaled from {ref.s_per_step:g} s/step for "
           f"{ref.n_electrons} electrons in {ref.volume_bohr3:g} bohr³ at {ref.cutoff_ry:g} Ry "
           f"on {ref.cores} cores (compute.plausible_s_per_step) to {n} electrons in "
           f"{volume:.4g} bohr³ at {cutoff:g} Ry on {cores} cores by the plane-wave step model "
           "(unmeasured weights)")
    unknown = [word for word, value in (("electrons", region.n_electrons),
                                        ("cell volume", region.volume_bohr3),
                                        ("cutoff", region.cutoff_ry)) if not value]
    if unknown:
        why += f"; {' and '.join(unknown)} unknown here, taken as the reference's"
    if region.functional and region.functional != ref.functional:
        why += f"; {region.functional} is not scaled from the reference's {ref.functional}"
    return seconds, why + "; re-priced once a step is measured"


def measured_s_per_step(paces: list[Pace], region: Region, cores: int
                        ) -> tuple[Pace | None, float]:
    """(the measurement, its seconds per step here): of the same functional, electrons and
    cutoff and a cell within ``VOLUME_TOLERANCE``, scaled to this cell and these cores. A
    record that states no electrons or cell matches no region."""
    if region.volume_bohr3 is None or region.cutoff_ry is None:
        return None, 0.0
    same = [p for p in paces if p.engine == "cpmd" and p.functional == region.functional
            and p.n_electrons is not None and p.n_electrons == region.n_electrons
            and p.cutoff_ry == region.cutoff_ry and p.qm_box_volume_bohr3 is not None
            and abs(p.qm_box_volume_bohr3 / region.volume_bohr3 - 1) <= VOLUME_TOLERANCE]
    pace, _ = pace_for(same, "s_per_step", cores)
    if pace is None or pace.n_electrons is None or pace.qm_box_volume_bohr3 is None:
        return None, 0.0
    cell = (step_work(pace.n_electrons, region.volume_bohr3, region.cutoff_ry)
            / step_work(pace.n_electrons, pace.qm_box_volume_bohr3, region.cutoff_ry))
    return pace, pace.s_per_step * cell * (cores / (pace.cores or cores)) ** _cost()["cores"]


def scan_points(stage: Stage, region: Region) -> list[Region]:
    """The region each point of a stage computes: a cutoff scan's own cutoffs, a padding
    scan's cells from the atoms' extent plus twice each padding (prepqm's cell); one point,
    copied once per value, for a scan of anything else."""
    scan = stage.scan
    if scan is None:
        return [region]
    if scan.parameter == "hamiltonian.qm.cutoff_ry":
        return [replace(region, cutoff_ry=float(v)) for v in scan.values]
    if scan.parameter.endswith("qm_region.padding_nm"):
        extent = region.extent_bohr
        return [replace(region, volume_bohr3=math.prod(e + 2 * float(v) * NM_BOHR for e in extent)
                        if extent else None) for v in scan.values]
    return [region] * len(scan.values)


def qm_walltime(steps: int, points: list[Region], cores: int, paces: list[Pace],
                compute: ComputeDefaults, margin: float) -> PricedSteps:
    """``steps`` per point, each point at the seconds measured on its region, else at the
    reference scaled to it; with a margin."""
    minutes, whys, measured = 0.0, [], True
    for point in points:
        pace, seconds = measured_s_per_step(paces, point, cores)
        if pace is not None:
            why = (f"{seconds:.3g} s/step measured on {point.n_electrons} electrons, "
                   f"{point.volume_bohr3:.4g} bohr³, {point.cutoff_ry:g} Ry ({pace.where})"
                   + "".join(f"; {f.message}" for f in pace.findings))
        else:
            seconds, why = plausible_s_per_step(compute, point, cores)
            measured = False
        minutes += steps * seconds / 60 * margin
        whys.append(why)
    why = f"{steps} steps" + (f" × {len(points)} points" if len(points) > 1 else "")
    return PricedSteps(minutes, "; ".join([why, *dict.fromkeys(whys)]), measured)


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


def input_region(sections: dict, valence: int | None, source: str) -> Reading[Region]:
    """A CPMD input's region: its &DFT FUNCTIONAL, its electrons (``valence``, the summed
    potential valences of its species, less its &SYSTEM CHARGE), its cell's volume and atoms'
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
    cell = (geometry.value or {}).get("cell_bohr")
    extent = (geometry.value or {}).get("extent_bohr")
    functional = keyword_value(sections, "&DFT/FUNCTIONAL")
    reading.value = Region(
        functional=" ".join(functional.split()) if functional else None,
        n_electrons=valence - int(charge) if valence is not None and charge is not None
        else None, volume_bohr3=math.prod(cell[:3]) if cell else None,
        cutoff_ry=numbers["&SYSTEM/CUTOFF"], extent_bohr=tuple(extent[:3]) if extent else None,
        basis=f"electrons and cell of {Path(source).name}")
    return reading
