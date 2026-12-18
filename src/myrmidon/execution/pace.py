"""How fast runs go on this machine, measured: what a stage is priced at.

A completed GROMACS run's log states its atoms and its ns/day. The study's own runs are
the first measure (the same system, the same booking); every run collected anywhere on the
machine is kept in the machine's pace cache (``config.pace_file``, one shared by every
studies root on it), the measure for a study that has run
nothing yet, scaled by atoms. Nothing here is a benchmark typed into the repository.

A pace is a measured simulation rate and the evidence supporting it; a stage's price is its walltime
at the pace it runs at, booked with a margin, or the machine's unmeasured floor.
"""

from __future__ import annotations

import json
import math
import os
from contextvars import ContextVar
from pathlib import Path

from pydantic import BaseModel, Field, field_validator

from myrmidon.config import PACE_FILE, GPUProfile
from myrmidon.core.simulation import Hamiltonian, SimulationSpec, Stage
from myrmidon.core.validation import Finding
from myrmidon.engines import registry
from myrmidon.engines.qm import QMStepPricer
from myrmidon.errors import ConfigError
from myrmidon.execution.accounting import charge_core_h, describe_booking, estimate_core_h
from myrmidon.execution.backend import Resources
from myrmidon.knowledge.catalog import load
from myrmidon.knowledge.methods import (
    Methods,
    MethodStore,
    Protocol,
    TemplateStore,
    derived,
    effective_step_ps,
    methods_for,
    settled_keys,
    templates_for,
)


class Pace(BaseModel):
    """A measured rate on this machine: a dynamics stage's ns/day or a QM step's seconds,
    at a system size and a booking."""

    engine: str
    atoms: int = Field(gt=0)
    cores: int = Field(default=0, ge=0)
    partition: str = ""
    gpus: int = Field(default=0, ge=0, exclude_if=lambda n: not n)
    gpu: GPUProfile | None = Field(default=None, exclude_if=lambda profile: profile is None)
    ns_per_day: float | None = None
    s_per_step: float | None = None
    s_per_frame: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    cutoff_ry: float | None = None  # a QM step's plane-wave cutoff
    #: a QM step's functional, electrons and cell volume; a record without them matches no
    #: QM region (it is kept as measured, never completed from its atoms)
    functional: str | None = None
    n_electrons: int | None = None
    qm_box_volume_bohr3: float | None = None
    #: how many times slower than without it the measured run went for per-step work its
    #: stage turned on, as its engine takes it (1: none): ``ns_per_day`` × this is the rate
    #: another run is sized from, so a run with such work never prices one without
    slowdown: float = Field(default=1.0, ge=1.0)
    where: str = ""  # the study and the run it was measured on
    findings: list[Finding] = Field(default_factory=list)

    @field_validator("findings", mode="before")
    @classmethod
    def _read_findings(cls, value):
        return [Finding.read(f) for f in value] if isinstance(value, list) else value


#: the most recent measurements kept per engine and booking
KEEP = 20


def _path(cache) -> Path:
    """The pace cache: a file named as such (``config.pace_file``), or a directory's own."""
    path = Path(cache).expanduser()
    return path if path.suffix == ".json" else path / PACE_FILE


def read_paces(cache) -> list[Pace]:
    """The machine's measurements, most recent first; none when the cache is unreadable."""
    try:
        rows = json.loads(_path(cache).read_text())
        return [Pace.model_validate(r) for r in reversed(rows)]
    except (OSError, ValueError):
        return []


#: whether the run being collected ran on this machine: a simulated run's pace is invented,
#: and the cache every studies root reads holds only what was measured
MEASURED_HERE = ContextVar("measured_here", default=True)


def record_pace(cache, pace: Pace) -> None:
    """Add one measurement to the machine's cache, keeping the latest per booking."""
    if not MEASURED_HERE.get():
        return
    path = _path(cache)
    try:
        rows = json.loads(path.read_text()) if path.is_file() else []
    except (OSError, ValueError):
        rows = []
    # a run collected again is measured once
    rows = [r for r in rows if not (pace.where and r.get("where") == pace.where)]
    rows.append(pace.model_dump(exclude_none=True))
    fields = ("engine", "cores", "partition", "gpus", "gpu")
    if pace.gpus:
        fields += ("slowdown",)
    same = [r for r in rows if all(r.get(k) == rows[-1].get(k) for k in fields)]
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
    """The rates this study's jobs measured, read by their owning adapters; a simulated
    job measured none."""
    from myrmidon.engines.registry import adapters
    from myrmidon.execution.collect import kind_of
    from myrmidon.execution.jobs import existing_jobstore
    from myrmidon.execution.simulated import SimulatedBackend

    readers = {kind: read for owner in adapters() for kind, read in owner.pace_readers.items()}
    store = existing_jobstore(ws)
    out, findings = [], []
    for rec in reversed(store.list() if store is not None else []):
        read = readers.get(kind_of(rec))
        if read is None or rec.backend == SimulatedBackend.name:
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
    resources: Resources | None = Field(default=None, exclude_if=lambda r: r is None)


def pace_for(paces: list[Pace], rate: str, cores: int, *, booking: bool = False
             ) -> tuple[Pace | None, float]:
    """The measurement for a run on ``cores``: one on as many cores first, else the
    nearest, and the factor its rate scales by to that many — linear in cores for a price;
    for a booking, never faster than measured, since runs do not scale perfectly. A run
    measured without extra per-step work is taken before one whose rate is corrected for
    it by its engine's estimate."""
    found = [p for p in paces if getattr(p, rate)]
    found = [p for p in found if p.slowdown == 1] or found
    same = next((p for p in found if p.cores == cores), None)
    if same is not None or not found:
        return same, 1.0
    near = min(found, key=lambda p: abs(math.log((p.cores or 1) / cores)))
    factor = cores / (near.cores or 1)
    return near, min(factor, 1.0) if booking else factor


def walltime(*, ns: float, atoms: int | None, cores: int, paces: list[Pace], compute,
             margin: float = MARGIN, booking: bool = False, gpus: int = 0,
             slowdown: float = 1.0) -> tuple[float, str, bool]:
    """(minutes, why, measured) a dynamics run of ``ns`` on ``cores`` needs here, before
    the scheduler's rounding: at the pace measured on this machine, scaled to its atoms
    and cores, with a margin; else at ``compute.plausible_ns_per_day``, the fastest a run
    plausibly goes, so a floor."""
    if gpus:
        partition, node = compute.billing(gpus=gpus)
        # Only use a GPU measurement of the same layout and per-step work.
        paces = [p for p in paces if (p.partition, p.gpus, p.gpu, p.cores, p.slowdown)
                 == (partition, gpus, node.gpu, cores, slowdown)]
    else:
        paces = [p for p in paces if not p.gpus]
    pace, factor = pace_for(paces, "ns_per_day", cores, booking=booking)
    if pace is not None and atoms:
        rate = pace.ns_per_day * (1 if gpus else pace.slowdown) * pace.atoms / atoms * factor
        why = (f"{ns:g} ns at {rate:.3g} ns/day: measured {pace.ns_per_day:g} ns/day on "
               f"{pace.atoms} atoms and {pace.cores} core(s) ({pace.where})"
               + (f", × {pace.slowdown:.3g} without the per-step work that run carried"
                  if not gpus and pace.slowdown != 1 else "") + ", scaled to "
               f"{atoms} atoms" + (f" and {cores} cores" if factor != 1 else ""))
        measured = True
    else:
        rate = compute.plausible_ns_per_day
        why = (f"at least: {ns:g} ns at {rate:g} ns/day, the fastest plausible here; "
               "unmeasured on this machine, re-priced after the first stage")
        measured = False
    return ns / rate * 24 * 60 * margin, why, measured


def booked_minutes(minutes: float, start: float = 2.0) -> int:
    """A walltime as a scheduler is asked for it: ``start`` minutes to start, in 5-min
    steps; a template's fixed walltime is booked as it states it (``start=0``)."""
    return max(5, 5 * math.ceil((minutes + start) / 5))


def price_stage(spec: SimulationSpec, stage: Stage, *, templates: TemplateStore,
                methods: Methods, atoms: int | None, paces: list[Pace], compute,
                margin: float = MARGIN, qm: QMStepPricer | None = None,
                rules: list = ()) -> Price:
    """A stage's booking, one node of the default partition: its walltime from the
    template's fixed walltime, or from its length at the pace measured on this machine
    (the study's own runs first, then the machine's cache), scaled to the system's atoms
    and the node's cores; unmeasured, at ``compute.plausible_ns_per_day``, the fastest a
    run plausibly goes here, so the price is a floor and says so, and a coupled stage at the
    machine's reference step scaled to its electrons, cell and cutoff, each scan point at its
    own. A step the researcher's ``rules`` settle is the step priced. A walltime is capped at
    what the partition grants."""
    view = stage.model_dump(mode="json")
    chosen = templates_for(view, templates)
    priced_by = next((t for t in chosen if t.pricing.get("throughput")),
                     next((t for t in chosen if t.pricing), None))
    pricing = priced_by.pricing if priced_by is not None else {}
    engine = priced_by.engine if priced_by is not None else ""
    paces = [p for p in paces if p.engine == engine]
    price = Price(stage=stage.name)
    try:
        partition, billing = compute.billing(gpus=stage.gpus)
    except ConfigError as exc:
        price.basis = f"unpriced: {exc}"
        return price
    cores, slowdown = billing.cores_per_node, 1.0
    if stage.gpus:
        owner = registry.adapter(engine) if engine else None
        if not billing.gpu or not owner or not owner.gpu_layout:
            price.basis = "unpriced: no GPU layout for this stage and partition"
            return price
        values = {k: v for _, k, v in settled_keys(list(rules), stage.name, priced_by)
                  if not isinstance(v, (list, dict))}
        layout = owner.gpu_layout(stage, billing, values)
        if layout.findings:
            price.basis = f"unpriced: {layout.findings[0].message}"
            return price
        cores = layout.cores
        slowdown = owner.pace_slowdown(values) if owner.pace_slowdown else 1.0
    step_ps = (effective_step_ps(list(rules), stage, priced_by, methods, templates)[0]
               if priced_by is not None else methods.step_ps(stage.regime))
    steps = derived(view, spec, step_ps)["steps"]
    if steps is None and stage.kind == "single_point_calculation":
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
            ns=steps * step_ps / 1000.0, atoms=atoms, cores=cores,
            paces=paces, compute=compute, margin=margin, gpus=stage.gpus, slowdown=slowdown)
    elif pricing.get("throughput") == "s_per_step":
        if not steps:
            price.basis = "unpriced: no length"
            return price
        owner = registry.adapter(engine) if engine else None
        pricer = qm or (owner.qm_method.pricer(None, spec, None)
                        if owner is not None and owner.qm_method is not None else None)
        if pricer is None:
            price.basis = f"unpriced: {engine or 'no engine'} prices no QM step"
            return price
        priced = pricer.price(stage, steps, billing.cores_per_node, compute, margin)
        minutes, price.basis, price.measured = priced.minutes, priced.basis, priced.measured
        if not price.measured:
            minutes = max(minutes, compute.unmeasured_walltime_min)
    else:
        price.basis = "unpriced: no template prices this stage"
        return price
    if stage.scan is not None and pricing.get("throughput") != "s_per_step":
        minutes *= len(stage.scan.values)
        price.basis += f", × {len(stage.scan.values)} scan points"
    price.walltime_min = booked_minutes(minutes, start)
    if stage.gpus and not price.measured:
        price.walltime_min = max(price.walltime_min, compute.unmeasured_walltime_min)
    if billing.max_walltime_min and price.walltime_min > billing.max_walltime_min:
        price.basis += (f", capped at the {billing.max_walltime_min} min the partition grants: "
                        "the stage runs in segments")
        price.walltime_min = billing.max_walltime_min
    if stage.gpus:
        price.resources = Resources(ntasks=layout.ntasks, cpus_per_task=layout.cpus_per_task,
                                    gpus=stage.gpus, gpu=billing.gpu, partition=partition,
                                    walltime_min=price.walltime_min)
        price.core_h = estimate_core_h(price.resources, compute)
        price.basis += f", {describe_booking(price.resources, compute)}"
    else:
        price.core_h = charge_core_h(billing.billed_per_node_h, price.walltime_min, 60)
    return price


def price_protocol(protocol: Protocol, compute, paces: list) -> dict[str, Price]:
    """Each stage, priced on this machine for a system the protocol does not hold: its price
    wherever a length and a template price it, at the machine's measured paces or its
    unmeasured floor."""
    spec = SimulationSpec(protocol=protocol.ref, hamiltonian=protocol.hamiltonian
                          or Hamiltonian(), stages=protocol.stages)
    return price_stages(spec, compute, paces)


def price_stages(spec: SimulationSpec, compute, paces: list, rules=()) -> dict[str, Price]:
    """Price a stage graph before its system is built, including stated time steps."""
    methods = methods_for(spec, MethodStore.default(), None)
    out = {stage.name: price_stage(spec, stage, templates=TemplateStore.default(),
                                   methods=methods, atoms=None, paces=paces,
                                   compute=compute, rules=rules) for stage in spec.stages}
    for stage in spec.stages:  # a classical step is the force field's, which a system names
        if out[stage.name].core_h is None and methods.step_ps(stage.regime) is None:
            out[stage.name].basis = ("unpriced: its time step is its force field's, which "
                                     "the built system names (protocol_preview prices it)")
    return out
