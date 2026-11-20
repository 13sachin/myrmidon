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
from pathlib import Path

from pydantic import BaseModel, Field, field_validator

from myrmidon.core.mandate import Hamiltonian, Mandate, Method, Stage, System
from myrmidon.core.validation import Finding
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


def plausible_s_per_step(compute, qm_atoms: int | None, cutoff_ry: float | None, cores: int,
                         *, engine: str) -> tuple[float, str]:
    """(seconds, why) one coupled step plausibly takes before any has been measured here: the
    machine's reference step (``compute.plausible_s_per_step``), scaled to this QM region, this
    cutoff and these cores by the exponents the engine's catalog states."""
    scaling = load(engine).decomposition.get("qm_step_scaling", {})
    ref = compute.plausible_s_per_step
    atoms, cutoff = qm_atoms or ref.qm_atoms, cutoff_ry or ref.cutoff_ry
    seconds = (ref.s_per_step
               * (atoms / ref.qm_atoms) ** scaling.get("qm_atoms", 2.0)
               * (cutoff / ref.cutoff_ry) ** scaling.get("cutoff_ry", 1.5)
               * (cores / ref.cores) ** scaling.get("cores", -0.5))
    return seconds, (f"unmeasured here: {seconds:.3g} s/step, scaled from {ref.s_per_step:g} "
                     f"s/step on {ref.qm_atoms} QM atoms at {ref.cutoff_ry:g} Ry and "
                     f"{ref.cores} cores (compute.plausible_s_per_step) to {atoms} QM atoms at "
                     f"{cutoff:g} Ry and {cores} cores; scaling exponents are unmeasured; "
                     "re-priced once a step is measured")


def measured_s_per_step(paces: list[Pace], qm_atoms: int | None, cutoff_ry: float | None,
                        cores: int, *, engine: str) -> tuple[Pace | None, float]:
    """(the measurement, the seconds per step it means on ``cores``), on the same QM region size
    and cutoff — a step's cost grows steeply with both, so no other measurement stands in — and
    scaled to these cores by the exponent the engine's catalog states."""
    same = [p for p in paces if p.engine == engine and p.atoms == qm_atoms
            and p.cutoff_ry == cutoff_ry]
    pace, _ = pace_for(same, "s_per_step", cores)
    if pace is None:
        return None, 0.0
    exponent = load(engine).decomposition.get("qm_step_scaling", {}).get("cores", -0.5)
    return pace, pace.s_per_step * (cores / (pace.cores or cores)) ** exponent


def qm_walltime(*, engine: str, steps: int, qm_atoms: int | None, cutoff_ry: float | None,
                cores: int, paces: list[Pace], compute=None) -> tuple[float | None, str]:
    """(minutes, why) a coupled run of ``steps`` needs here, at the seconds per step measured
    on this region (``measured_s_per_step``); with none, at the machine's reference step scaled
    to this region, so the first coupled run survives to measure the real pace. (None, why) when
    given no machine to scale from."""
    pace, seconds = measured_s_per_step(paces, qm_atoms, cutoff_ry, cores, engine=engine)
    if pace is None:
        if compute is None:
            return None, (f"no coupled step measured here on {qm_atoms} QM atoms at "
                          f"{cutoff_ry} Ry")
        seconds, why = plausible_s_per_step(compute, qm_atoms, cutoff_ry, cores, engine=engine)
        return steps * seconds / 60 * MARGIN, f"{steps} steps; {why}"
    return (steps * seconds / 60 * MARGIN,
            f"{steps} steps at {seconds:.3g} s/step, measured on {qm_atoms} QM atoms at "
            f"{cutoff_ry} Ry ({pace.where})"
            + ("; " + "; ".join(f.message for f in pace.findings) if pace.findings else ""))


def booked_minutes(minutes: float, start: float = 2.0) -> int:
    """A walltime as a scheduler is asked for it: ``start`` minutes to start, in 5-min
    steps; a template's fixed walltime is booked as it states it (``start=0``)."""
    return max(5, 5 * math.ceil((minutes + start) / 5))


def price_stage(mandate: Mandate, stage: Stage, *, templates: TemplateStore,
                methods: Methods, atoms: int | None, paces: list[Pace], compute,
                margin: float = MARGIN, qm_atoms: int | None = None) -> Price:
    """A stage's booking, one node of the default partition: its walltime from the
    template's fixed walltime, or from its length at the pace measured on this machine
    (the study's own runs first, then the machine's cache), scaled to the system's atoms
    and the node's cores; unmeasured, at ``compute.plausible_ns_per_day``, the fastest a
    run plausibly goes here, so the price is a floor and says so, and a coupled stage at the
    machine's reference step scaled to its QM region. A walltime is capped at what the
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
        cutoff = methods.values.get("qm", {}).get("cutoff_ry")
        cutoff_ry = float(cutoff[0]) if cutoff else None
        pace, seconds = measured_s_per_step(paces, qm_atoms, cutoff_ry, billing.cores_per_node,
                                            engine=engine)
        if not steps:
            price.basis = "unpriced: no length"
            return price
        if pace is None:
            seconds, why = plausible_s_per_step(compute, qm_atoms, cutoff_ry,
                                                billing.cores_per_node, engine=engine)
            minutes = max(steps * seconds / 60 * margin, compute.unmeasured_walltime_min)
            price.basis = f"{steps} steps; {why}"
        else:
            minutes = steps * seconds / 60 * margin
            price.basis = f"{steps} steps at {seconds:.3g} s/step ({pace.where})"
            if pace.findings:
                price.basis += "; " + "; ".join(f.message for f in pace.findings)
            price.measured = True
    else:
        price.basis = "unpriced: no template prices this stage"
        return price
    if stage.scan is not None:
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
