"""Compute accounting: the number every submission must show before it runs.

Estimates are walltime upper bounds — what the scheduler *may* charge — so a
gate can put the number to the researcher before the job exists. An ended job is billed the
same way for the time its backend accounts for, in
``execution/jobs.py::billed_core_h``.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from decimal import Decimal

from myrmidon.config import ComputeDefaults, backend_family
from myrmidon.core.validation import Explanation, Finding, Precondition
from myrmidon.execution.backend import JobSpec, Resources


def cores_booked(resources: Resources, compute: ComputeDefaults) -> int:
    """Cores the scheduler will charge for: the request, rounded up to whole nodes of the
    partition it goes to where that partition allocates nodes whole."""
    _, node = compute.billing(resources.partition, gpus=resources.gpus)
    requested = max(1, resources.ntasks) * max(1, resources.cpus_per_task)
    if node.node_exclusive and node.cores_per_node > 0:
        nodes = math.ceil(requested / node.cores_per_node)
        if resources.gpus:
            nodes = max(nodes, math.ceil(resources.gpus / node.gpus_per_node))
        return nodes * node.cores_per_node
    return requested


def hourly_rate(resources: Resources, compute: ComputeDefaults) -> float:
    """The core-hours charged for one hour of the requested allocation."""
    _, node = compute.billing(resources.partition, gpus=resources.gpus)
    cores = cores_booked(resources, compute)
    if not resources.gpus:
        return cores * (node.billed_per_node_h / node.cores_per_node)
    if node.node_exclusive:
        return (cores // node.cores_per_node) * node.billed_per_node_h
    cpu, gpu = cores * node.cpu_weight, resources.gpus * node.gpu_weight
    return max(cpu, gpu) if node.billing_rule == "max" else cpu + gpu


def charge_core_h(rate: float, duration: float, period: int) -> float:
    """Scale a charge by elapsed or requested time, rounding up to a thousandth of a core-hour."""
    return math.ceil(Decimal(str(rate)) * Decimal(str(duration)) * 1000 / period) / 1000


def remaining_core_h(ceiling: float, charges: Iterable[float]) -> float:
    """Subtract recorded charges without rounding the approved ceiling up."""
    return float(Decimal(str(ceiling)) - sum(Decimal(str(cost)) for cost in charges))


def estimate_core_h(resources: Resources, compute: ComputeDefaults,
                    minutes: float | None = None) -> float:
    """The allocation's hourly charge scaled to requested or elapsed time."""
    minutes = resources.walltime_min if minutes is None else minutes
    return charge_core_h(hourly_rate(resources, compute), minutes, 60)


def describe_booking(resources: Resources, compute: ComputeDefaults) -> str:
    """How a booking's price was arrived at, said the same way by the submission gate and
    the report: "96 core(s) × 120 min on partition batch (whole nodes)"."""
    name, node = compute.billing(resources.partition, gpus=resources.gpus)
    if resources.gpus:
        return (f"{resources.ntasks * resources.cpus_per_task} core(s), {resources.gpus} GPU(s)"
                f" × {resources.walltime_min} min on partition {name}"
                f" at {hourly_rate(resources, compute):g} core-h per hour")
    rate = node.billed_per_node_h / node.cores_per_node
    return (f"{cores_booked(resources, compute)} core(s) × {resources.walltime_min} min"
            + (f" on partition {name}" if name else "")
            + (" (whole nodes)" if node.node_exclusive else "")
            + (f" at {rate:g} per core-hour" if rate != 1 else ""))


def spec_core_h(spec: JobSpec, compute: ComputeDefaults, minutes: float | None = None) -> float:
    """What a whole JobSpec is billed, its coupled programs' ranks included: for its
    walltime, or for the ``minutes`` it ran."""
    resources = _spec_resources(spec)
    return estimate_core_h(resources, compute, minutes)


def spec_booking(spec: JobSpec, compute: ComputeDefaults) -> dict:
    """Snapshot the allocation request and hourly rate for this reservation."""
    resources = _spec_resources(spec)
    partition, _ = compute.billing(resources.partition, gpus=resources.gpus)
    billed_cores = cores_booked(resources, compute)
    return {
        "partition": resources.partition or partition or None,
        "account": resources.account,
        "requested_cpus": spec.resources.ntasks * spec.resources.cpus_per_task,
        "billed_cores": billed_cores,
        **({"requested_gpus": resources.gpus} if resources.gpus else {}),
        "core_h_per_hour": hourly_rate(resources, compute),
    }


def session_booking(spec: JobSpec) -> dict:
    """The booking of a run in the session: its cores, at one core-hour per core per hour,
    on no partition; what it is billed is those cores for the time it ran."""
    resources = _spec_resources(spec)
    cores = max(1, resources.ntasks) * max(1, resources.cpus_per_task)
    return {"partition": None, "account": None,
            "requested_cpus": spec.resources.ntasks * spec.resources.cpus_per_task,
            "billed_cores": cores, "core_h_per_hour": float(cores)}


def _spec_resources(spec: JobSpec) -> Resources:
    resources = spec.resources
    ranks = (spec.mpi_ranks or 0) + sum(cmd.mpi_ranks or 0 for cmd in spec.coupled or [])
    return (resources.model_copy(update={"ntasks": ranks})
            if ranks > resources.ntasks else resources)


def fit_warning(
    res: Resources, compute: ComputeDefaults, backend: str,
) -> Finding | None:
    """Does this machine have the cores the submission is asking for?

    On a scheduler the answer is the scheduler's business: it queues the job until a
    node with room appears, and asking for more cores than the login node has is
    normal. Without one there is no queue — the ranks all start at once on the cores
    that exist, contend for them, and the run takes longer than doing it with fewer.
    That is the workstation's version of the budget gate biting, and it is worth
    saying before the run rather than after.

    Silent when ``cores_per_node`` is 1, the field's default, which means the config
    does not record how big the machine is. ``myrmidon init`` writes the real count.
    """
    if backend_family(backend) != "local" or compute.cores_per_node <= 1:
        return None
    want = max(1, res.ntasks) * max(1, res.cpus_per_task)
    if want <= compute.cores_per_node:
        return None
    return Finding(
        id="LOCAL_OVERSUBSCRIBED",
        message=f"this submission wants {want} cores and the machine has "
        f"{compute.cores_per_node} — with no scheduler to queue behind, the ranks will "
        "contend and the run will be slower than the same work on fewer ranks",
        suggestion="lower the rank count unless the contention is intended",
    )


def budget_warnings(
    res: Resources, compute: ComputeDefaults, backend: str = "slurm", *, basis: str = "",
) -> tuple[float, list[Finding]]:
    """The core-hour gate every submission runs through: the estimate, and the
    finding it produces — a hard refusal above ``block_core_h``, else an info line so the
    number is on record before the job exists; the researcher's approval of the spend is
    the mandate's ceiling (execution/gate.py).

    On a machine with no scheduler it also asks whether the cores being requested
    exist at all (see :func:`fit_warning`)."""
    est = estimate_core_h(res, compute)
    detail = describe_booking(res, compute) + (
        f", billed to account {res.account}" if res.account else "")
    if compute.block_core_h is not None and est > compute.block_core_h:
        w = Precondition(
            id="COMPUTE_BUDGET_EXCEEDED",
            message=f"estimated {est} core-h ({detail}) exceeds the machine's hard limit of "
            f"{compute.block_core_h} core-h — split the job or ask the user to raise the limit",
            suggestion="book less: a shorter run or fewer ranks; the limit is the "
            "researcher's to raise in the machine's configuration",
        )
    else:
        w = Finding(
            id="COMPUTE_ESTIMATE", message=f"estimated {est} core-h ({detail})",
        )
    if basis:
        w.message += f" ({basis})"
        w.details = {"basis": basis}
    if isinstance(w, Precondition):
        w = Explanation.of(w, "The machine cannot accept this charge.",
                           received={"core_h": est}, expected={"max_core_h": compute.block_core_h})
    fit = fit_warning(res, compute, backend)
    return est, [w, *([fit] if fit else []), *walltime_limit(res, compute)]


def walltime_limit(res: Resources, compute: ComputeDefaults) -> list[Finding]:
    """A walltime the partition cannot grant: the scheduler would hold the job pending for
    ever, or refuse it, with nothing run."""
    name, node = compute.billing(res.partition)
    limit = node.max_walltime_min
    if limit is None or res.walltime_min <= limit:
        return []
    return [Explanation.of(Precondition(
        id="WALLTIME_EXCEEDS_PARTITION_LIMIT",
        message=f"{res.walltime_min} min is more than partition {name} grants a job "
        f"({limit} min)",
        suggestion="run the stage in segments that restart from each other, or name a "
        "partition that grants the walltime"),
        "This partition cannot grant the requested time.", received=res.walltime_min,
        expected={"partition": name, "max_walltime_min": limit})]
