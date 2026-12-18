"""Show configured partitions, prices, job limits and in-session limits without polling."""

from dataclasses import replace

from pydantic import BaseModel, Field

from myrmidon.config import ComputeDefaults, backend_family
from myrmidon.console.contract import Action, Out, Thing
from myrmidon.console.session import session
from myrmidon.core.tool import ToolContext
from myrmidon.errors import ConfigError
from myrmidon.orchestration.study import check_doctor

_PAGE = 12
_TARIFF = {"cores_per_node", "node_exclusive", "max_walltime_min", "billed_per_node_h",
           "gpus_per_node", "cpu_weight", "gpu_weight", "billing_rule", "note"}


class MachineRequest(BaseModel, extra="forbid"):
    offset: int = Field(0, ge=0, description=f"First row of up to {_PAGE} partitions by name.")


def _partition(compute: ComputeDefaults, name: str) -> dict:
    node = compute.partitions[name]
    row = dict(name=name, **node.model_dump(include=_TARIFF))
    if node.gpus_per_node:
        try:
            compute.billing(name, gpus=node.gpus_per_node)
        except ConfigError:
            row["gpu_price_known"] = False
        else:
            row["gpu_price_known"] = True
    return row


def machine(ctx: ToolContext, **counters) -> Thing:
    """Read the session's configuration and recorded charges without querying the backend."""
    accounting = session(replace(ctx, backend=None), **counters)

    def state(_):
        config = ctx.config
        compute = config.compute
        family = backend_family(config.backend)
        name, node = compute.billing()
        # Local capacity is independent of the tariff used for billing.
        recorded = compute.recorded_cores()
        cores = node.cores_per_node if name and family != "local" else recorded
        return dict(backend=config.backend, family=family,
                    billing_partition=name or None, node_exclusive=node.node_exclusive,
                    cores_per_node=cores if cores is not None else "unknown",
                    billed_per_node_h=(node.billed_per_node_h if name or recorded is not None
                                       else "unknown"))

    def show(args):
        config = ctx.config
        compute = config.compute
        names = sorted(compute.partitions)
        end = args.offset + _PAGE
        rows = [_partition(compute, name) for name in names[args.offset:end]]
        values = compute.model_dump(include={"block_core_h", "default_partition", "gpu_partition"})
        values.update(session=config.session.model_dump(include={"max_cores", "max_minutes"}),
                      partitions=rows, total=len(names),
                      next_offset=end if end < len(names) else None)
        if backend_family(config.backend) == "slurm":
            values["slurm"] = config.slurm.model_dump(include={"partition", "walltime_min"})
            values["job_count_limit"] = "unknown"
        return Out(values=values, units={"block_core_h": "core-h", "max_minutes": "min",
                                         "walltime_min": "min", "max_walltime_min": "min",
                                         "billed_per_node_h": "core-h per node-hour",
                                         "cpu_weight": "core-h per core-hour",
                                         "gpu_weight": "core-h per GPU-hour"})

    return Thing("machine", {
        "show": Action(__doc__, show, MachineRequest, valid={}, refused={"offset": -1},
                       rules=("State shows CPU pricing when a request names no partition. "
                              "A null billing_partition means machine-wide pricing.",
                              "block_core_h limits a single job. max_walltime_min is the "
                              "partition limit. Null means no limit is recorded.")),
        "check": "Show reads the configuration without testing the scheduler.",
        "preview": "Prices are listed by partition. A job estimate needs a specific request.",
        "diff": "Only the current configuration is available.",
        "explain": "Show includes the billing weights, rule and pricing notes.",
        "try": "Inspecting the machine runs no trial job.",
        "do": "The session can read the machine configuration but cannot change it.",
    }, state={}, ctx=ctx, read_state=state, read_cost=accounting.read_cost,
        steps=(check_doctor.step,), show_paths=False)
