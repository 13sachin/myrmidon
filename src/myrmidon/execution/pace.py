"""How fast runs go on this machine, measured: what a stage is priced at.

A completed GROMACS run's log states its atoms and its ns/day. The study's own runs are
the first measure (the same system, the same booking); every run collected anywhere on the
machine is kept in ``studies_root/.pace.json``, the measure for a study that has run
nothing yet, scaled by atoms. Nothing here is a benchmark typed into the repository.

A pace is a measured simulation rate and the evidence supporting it; a stage's price is its walltime
at the pace it runs at, booked with a margin, or the machine's unmeasured floor.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import replace
from pathlib import Path

from pydantic import BaseModel, Field, field_validator

from myrmidon.core.mandate import Hamiltonian, Mandate, Method, Stage, System
from myrmidon.core.validation import Finding
from myrmidon.engines.qm import QMScience
from myrmidon.knowledge.catalog import load
from myrmidon.knowledge.methods import (
    Methods,
    MethodStore,
    Protocol,
    TemplateStore,
    derived,
    effective_step_ps,
    methods_for,
    templates_for,
)


class Pace(BaseModel):
    """A measured rate on this machine: a dynamics stage's ns/day or a QM step's seconds,
    at a system size and a booking."""

    engine: str
    atoms: int = Field(gt=0)
    cores: int = Field(default=0, ge=0)
    partition: str = ""
    ns_per_day: float | None = None
    s_per_step: float | None = None
    cutoff_ry: float | None = None  # a QM step's plane-wave cutoff
    #: a QM step's functional, electrons and cell volume; a record without them matches no
    #: QM region (it is kept as measured, never completed from its atoms)
    functional: str | None = None
    n_electrons: int | None = None
    qm_box_volume_bohr3: float | None = None
    where: str = ""  # the study and the run it was measured on
    findings: list[Finding] = Field(default_factory=list)

    @field_validator("findings", mode="before")
    @classmethod
    def _read_findings(cls, value):
        return [Finding.read(f) for f in value] if isinstance(value, list) else value

PACE_FILE = ".pace.json"

#: the most recent measurements kept per engine and booking
KEEP = 20


def _path(studies_root) -> Path:
    return Path(studies_root).expanduser() / PACE_FILE


def read_paces(studies_root) -> list[Pace]:
    """The machine's measurements, most recent first; none when the cache is unreadable."""
    try:
        rows = json.loads(_path(studies_root).read_text())
        return [Pace.model_validate(r) for r in reversed(rows)]
    except (OSError, ValueError):
        return []


def record_pace(studies_root, pace: Pace) -> None:
    """Add one measurement to the machine's cache, keeping the latest per booking."""
    path = _path(studies_root)
    try:
        rows = json.loads(path.read_text()) if path.is_file() else []
    except (OSError, ValueError):
        rows = []
    # a run collected again is measured once
    rows = [r for r in rows if not (pace.where and r.get("where") == pace.where)]
    rows.append(pace.model_dump(exclude_none=True))
    same = [r for r in rows if (r.get("engine"), r.get("cores"), r.get("partition"))
            == (pace.engine, pace.cores, pace.partition)]
    drop = same[:-KEEP] if len(same) > KEEP else []
    rows = [r for r in rows if r not in drop]
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(rows, indent=1))
        tmp.replace(path)
    except OSError:
        pass  # a cache that cannot be written prices the next study cold, nothing worse


def study_paces(ws) -> tuple[list[Pace], list[Finding]]:
    """The rates this study's jobs measured, read by their owning adapters."""
    from myrmidon.engines.registry import adapters
    from myrmidon.execution.collect import kind_of
    from myrmidon.execution.jobs import existing_jobstore

    readers = {kind: read for owner in adapters() for kind, read in owner.pace_readers.items()}
    store = existing_jobstore(ws)
    out, findings = [], []
    for rec in reversed(store.list() if store is not None else []):
        read = readers.get(kind_of(rec))
        if read is None:
            continue
        pace, read_findings = read(rec, f"{ws.root.name} {rec.label or rec.job_id}")
        findings.extend(read_findings)
        if pace is not None:
            out.append(pace)
    return out, findings


# --- what a stage costs -----------------------------------------------------------------


#: how much longer than the measured pace a booking allows
MARGIN = 1.5
#: bohr per nm
NM_BOHR = 18.897261


class Price(BaseModel):
    stage: str
    core_h: float | None = None
    walltime_min: int | None = None
    basis: str = ""
    measured: bool = False


def pace_for(paces: list[Pace], rate: str, cores: int, *, booking: bool = False
             ) -> tuple[Pace | None, float]:
    """The measurement for a run on ``cores``: one on as many cores first, else the
    nearest, and the factor its rate scales by to that many — linear in cores for a price;
    for a booking, never faster than measured, since runs do not scale perfectly."""
    found = [p for p in paces if getattr(p, rate)]
    same = next((p for p in found if p.cores == cores), None)
    if same is not None or not found:
        return same, 1.0
    near = min(found, key=lambda p: abs(math.log((p.cores or 1) / cores)))
    factor = cores / (near.cores or 1)
    return near, min(factor, 1.0) if booking else factor


def walltime(*, ns: float, atoms: int | None, cores: int, paces: list[Pace], compute,
             margin: float = MARGIN, booking: bool = False) -> tuple[float, str, bool]:
    """(minutes, why, measured) a dynamics run of ``ns`` on ``cores`` needs here, before
    the scheduler's rounding: at the pace measured on this machine, scaled to its atoms
    and cores, with a margin; else at ``compute.plausible_ns_per_day``, the fastest a run
    plausibly goes, so a floor."""
    pace, factor = pace_for(paces, "ns_per_day", cores, booking=booking)
    if pace is not None and atoms:
        rate = pace.ns_per_day * pace.atoms / atoms * factor
        why = (f"{ns:g} ns at {rate:.3g} ns/day: measured {pace.ns_per_day:g} ns/day on "
               f"{pace.atoms} atoms and {pace.cores} core(s) ({pace.where}), scaled to "
               f"{atoms} atoms" + (f" and {cores} cores" if factor != 1 else ""))
        measured = True
    else:
        rate = compute.plausible_ns_per_day
        why = (f"at least: {ns:g} ns at {rate:g} ns/day, the fastest plausible here; "
               "unmeasured on this machine, re-priced after the first stage")
        measured = False
    return ns / rate * 24 * 60 * margin, why, measured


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


def booked_minutes(minutes: float, start: float = 2.0) -> int:
    """A walltime as a scheduler is asked for it: ``start`` minutes to start, in 5-min
    steps; a template's fixed walltime is booked as it states it (``start=0``)."""
    return max(5, 5 * math.ceil((minutes + start) / 5))


def price_stage(mandate: Mandate, stage: Stage, *, templates: TemplateStore,
                methods: Methods, atoms: int | None, paces: list[Pace], compute,
                margin: float = MARGIN, qm: QMScience | None = None) -> Price:
    """A stage's booking, one node of the default partition: its walltime from the
    template's fixed walltime, or from its length at the pace measured on this machine
    (the study's own runs first, then the machine's cache), scaled to the system's atoms
    and the node's cores; unmeasured, at ``compute.plausible_ns_per_day``, the fastest a
    run plausibly goes here, so the price is a floor and says so, and a coupled stage at the
    machine's reference step scaled to its electrons, cell and cutoff, each scan point at its
    own. A walltime is capped at what the
    partition grants."""
    view = stage.model_dump(mode="json")
    chosen = [t for t in templates_for(view, templates) if not t.auxiliary]
    priced_by = next((t for t in chosen if t.pricing.get("throughput")),
                     next((t for t in chosen if t.pricing), None))
    pricing = priced_by.pricing if priced_by is not None else {}
    engine = priced_by.engine if priced_by is not None else ""
    paces = [p for p in paces if p.engine == engine]
    _, billing = compute.billing()
    price = Price(stage=stage.name)
    step_ps = (effective_step_ps(mandate, stage, priced_by, methods, templates)[0]
               if priced_by is not None else methods.step_ps(stage.regime))
    steps = derived(view, mandate, step_ps)["steps"]
    if steps is None and stage.kind == "single_point":
        # from a cold start, several coupled steps' worth of wavefunction optimisation
        steps = (load(engine).decomposition.get("single_point_steps", 10)
                 if pricing.get("throughput") == "s_per_step" else 1)
    start = 2.0
    if "walltime_min" in pricing:
        minutes, start = float(pricing["walltime_min"]), 0.0
        price.basis = f"{minutes:g} min, the template's walltime for a {stage.kind}"
    elif pricing.get("throughput") == "ns_per_day":
        if not steps or not step_ps:
            price.basis = "unpriced: no length"
            return price
        minutes, price.basis, price.measured = walltime(
            ns=steps * step_ps / 1000.0, atoms=atoms, cores=billing.cores_per_node,
            paces=paces, compute=compute, margin=margin)
    elif pricing.get("throughput") == "s_per_step":
        if not steps:
            price.basis = "unpriced: no length"
            return price
        values = {k: v for k, (v, _) in methods.values.get("qm", {}).items()}
        science = qm or QMScience(functional=values.get("functional"), n_electrons=None,
                                  volume_bohr3=None, cutoff_ry=None)
        if science.cutoff_ry is None and values.get("cutoff_ry"):
            science = replace(science, cutoff_ry=float(values["cutoff_ry"]))
        minutes, price.basis, price.measured = qm_walltime(
            engine=engine, steps=steps, points=scan_points(stage, science),
            cores=billing.cores_per_node, paces=paces, compute=compute, margin=margin)
        if not price.measured:
            minutes = max(minutes, compute.unmeasured_walltime_min)
        if science.basis:
            price.basis += f"; {science.basis}"
    else:
        price.basis = "unpriced: no template prices this stage"
        return price
    if stage.scan is not None and pricing.get("throughput") != "s_per_step":
        minutes *= len(stage.scan.values)
        price.basis += f", × {len(stage.scan.values)} scan points"
    price.walltime_min = booked_minutes(minutes, start)
    if billing.max_walltime_min and price.walltime_min > billing.max_walltime_min:
        price.basis += (f", capped at the {billing.max_walltime_min} min the partition grants: "
                        "the stage runs in segments")
        price.walltime_min = billing.max_walltime_min
    price.core_h = round(price.walltime_min / 60 * billing.billed_per_node_h, 3)
    return price


def price_protocol(protocol: Protocol, compute, paces: list) -> dict[str, Price]:
    """Each stage, priced on this machine for a system the protocol does not hold: its price
    wherever a length and a template price it, at the machine's measured paces or its
    unmeasured floor."""
    mandate = Mandate(question=protocol.title, system=System(
        hamiltonian=protocol.hamiltonian or Hamiltonian()), method=Method(
        protocol=protocol.ref, stages=protocol.stages))
    methods = methods_for(mandate, MethodStore.default(), None)
    out = {stage.name: price_stage(mandate, stage, templates=TemplateStore.default(),
                                   methods=methods, atoms=None, paces=paces,
                                   compute=compute) for stage in protocol.stages}
    for stage in protocol.stages:  # a classical step is the force field's, which a system names
        if out[stage.name].core_h is None and methods.step_ps(stage.regime) is None:
            out[stage.name].basis = ("unpriced: its time step is its force field's, which "
                                     "the built system names (protocol_preview prices it)")
    return out
