"""What one QM step costs on this machine: measured on the same functional, electrons, cell
and cutoff, else the machine's reference step scaled by the engine's plane-wave step model
(the catalog's ``qm_step_cost``); a scan's points each at their own region."""

from __future__ import annotations

import math
from dataclasses import replace

from myrmidon.core.mandate import Stage
from myrmidon.engines.qm import QMScience
from myrmidon.execution.pace import MARGIN, Pace, pace_for
from myrmidon.knowledge.catalog import load

#: bohr per nm
NM_BOHR = 18.897261


def _cost(engine: str) -> dict:
    return load(engine).decomposition["qm_step_cost"]


def step_work(n_electrons: int, volume_bohr3: float, cutoff_ry: float, *, engine: str
              ) -> float:
    """One QM step's work in the engine's model: over N plane waves (``planewave_prefactor *
    V * E^(3/2)``) and n electrons, ``fft_weight * n N ln N + orthogonalisation_weight * n² N``."""
    cost = _cost(engine)
    planewaves = cost["planewave_prefactor"] * volume_bohr3 * cutoff_ry ** 1.5
    return planewaves * n_electrons * (cost["fft_weight"] * math.log(planewaves)
                                       + cost["orthogonalisation_weight"] * n_electrons)


def plausible_s_per_step(compute, science: QMScience, cores: int, *, engine: str
                         ) -> tuple[float, str]:
    """(seconds, why) one coupled step plausibly takes before any has been measured here: the
    machine's reference step (``compute.plausible_s_per_step``) scaled by the step work of
    this region's electrons, cell and cutoff over the reference's, and to these cores. A fact
    this region lacks is taken as the reference's and said; another functional is unscaled."""
    ref = compute.plausible_s_per_step
    n = science.n_electrons or ref.n_electrons
    volume = science.volume_bohr3 or ref.volume_bohr3
    cutoff = science.cutoff_ry or ref.cutoff_ry
    seconds = (ref.s_per_step * step_work(n, volume, cutoff, engine=engine)
               / step_work(ref.n_electrons, ref.volume_bohr3, ref.cutoff_ry, engine=engine)
               * (cores / ref.cores) ** _cost(engine)["cores"])
    unknown = [word for word, value in (("electrons", science.n_electrons),
                                        ("cell volume", science.volume_bohr3),
                                        ("cutoff", science.cutoff_ry)) if not value]
    why = (f"unmeasured here: {seconds:.3g} s/step, scaled from {ref.s_per_step:g} s/step for "
           f"{ref.n_electrons} electrons in {ref.volume_bohr3:g} bohr³ at {ref.cutoff_ry:g} Ry "
           f"on {ref.cores} cores (compute.plausible_s_per_step) to {n} electrons in "
           f"{volume:.4g} bohr³ at {cutoff:g} Ry on {cores} cores by the plane-wave step model "
           "(unmeasured weights)")
    if unknown:
        why += f"; {' and '.join(unknown)} unknown here, taken as the reference's"
    if science.functional and science.functional != ref.functional:
        why += f"; {science.functional} is not scaled from the reference's {ref.functional}"
    return seconds, why + "; re-priced once a step is measured"


#: how far a measured cell's volume may lie from a region's for the measurement to stand
#: in, scaled by the step model: prepqm rounds a cell's edge and its ratios to 0.1
VOLUME_TOLERANCE = 0.1


def _same_region(pace: Pace, science: QMScience) -> bool:
    volume = pace.qm_box_volume_bohr3
    return (pace.functional == science.functional and pace.n_electrons is not None
            and pace.n_electrons == science.n_electrons and pace.cutoff_ry == science.cutoff_ry
            and volume is not None and science.volume_bohr3 is not None
            and abs(volume / science.volume_bohr3 - 1) <= VOLUME_TOLERANCE)


def measured_s_per_step(paces: list[Pace], science: QMScience, cores: int, *, engine: str
                        ) -> tuple[Pace | None, float]:
    """(the measurement, the seconds per step it means here), of the same functional,
    electrons and cutoff and a cell within ``VOLUME_TOLERANCE`` — no other measurement
    stands in — scaled to this cell by the step model and to these cores by the engine's
    exponent."""
    same = [p for p in paces if p.engine == engine and _same_region(p, science)]
    pace, _ = pace_for(same, "s_per_step", cores)
    if pace is None or pace.n_electrons is None or pace.qm_box_volume_bohr3 is None \
            or science.volume_bohr3 is None or science.cutoff_ry is None:
        return None, 0.0
    cell = (step_work(pace.n_electrons, science.volume_bohr3, science.cutoff_ry, engine=engine)
            / step_work(pace.n_electrons, pace.qm_box_volume_bohr3, science.cutoff_ry,
                        engine=engine))
    return pace, (pace.s_per_step * cell
                  * (cores / (pace.cores or cores)) ** _cost(engine)["cores"])


def scan_points(stage: Stage, science: QMScience) -> list[QMScience]:
    """The region each point of a stage computes: a cutoff scan's own cutoffs, a padding
    scan's cells from the atoms' extent plus twice each padding; one point otherwise, and as
    many copies of it as a scan of anything else has values."""
    scan = stage.scan
    if scan is None:
        return [science]
    if scan.parameter == "hamiltonian.qm.cutoff_ry":
        return [replace(science, cutoff_ry=float(v)) for v in scan.values]
    if scan.parameter.endswith("qm_region.padding_nm"):
        extent = science.extent_bohr
        return [replace(science, volume_bohr3=math.prod(e + 2 * float(v) * NM_BOHR
                                                        for e in extent) if extent else None)
                for v in scan.values]
    return [science] * len(scan.values)


def qm_seconds(science: QMScience, cores: int, paces: list[Pace], compute, *, engine: str
               ) -> tuple[float, str, bool]:
    """(seconds per step, why, measured) for one region on ``cores``."""
    pace, seconds = measured_s_per_step(paces, science, cores, engine=engine)
    if pace is not None:
        why = (f"{seconds:.3g} s/step measured on {science.n_electrons} electrons, "
               f"{science.volume_bohr3:.4g} bohr³, {science.cutoff_ry:g} Ry ({pace.where})"
               + ("; " + "; ".join(f.message for f in pace.findings) if pace.findings else ""))
        return seconds, why, True
    seconds, why = plausible_s_per_step(compute, science, cores, engine=engine)
    return seconds, why, False


def qm_walltime(*, engine: str, steps: int, points: list[QMScience], cores: int,
                paces: list[Pace], compute, margin: float = MARGIN) -> tuple[float, str, bool]:
    """(minutes, why, measured) a coupled run of ``steps`` per point needs here, each point at
    the seconds measured on its region, else at the reference scaled to it; with a margin."""
    minutes, whys, measured = 0.0, [], True
    for point in points:
        seconds, why, known = qm_seconds(point, cores, paces, compute, engine=engine)
        minutes += steps * seconds / 60 * margin
        whys.append(why)
        measured &= known
    distinct = list(dict.fromkeys(whys))
    why = f"{steps} steps" + (f" × {len(points)} points" if len(points) > 1 else "") + "; "
    return minutes, why + "; ".join(distinct), measured
