"""Machine limits and tariffs as recorded, without a scheduler or an open study."""

import pytest

from myrmidon.config import MyrmidonConfig
from myrmidon.console import THINGS


@pytest.mark.parametrize("partition,priced,cores,rate", [
    (None, "batch", 24, 48), ("short", "short", 8, 6), ("other", None, 12, 12),
])
def test_submission_partition_and_billing_partition(ctx, partition, priced, cores, rate):
    ctx.config = MyrmidonConfig(
        backend="psij-slurm", slurm=dict(partition=partition, walltime_min=33),
        session=dict(max_cores=3, max_minutes=7),
        compute=dict(cores_per_node=12, block_core_h=80, default_partition="batch", partitions={
            "batch": dict(cores_per_node=24, billed_per_node_h=48, max_walltime_min=720),
            "short": dict(cores_per_node=8, billed_per_node_h=6, node_exclusive=False),
        }))
    answer = THINGS["machine"](ctx).ask("show")
    state = answer.state
    assert (state["backend"], state["family"]) == ("psij-slurm", "slurm")
    assert state["billing_partition"] == priced
    assert (state["cores_per_node"], state["billed_per_node_h"]) == (cores, rate)
    values = answer.out.values
    assert values["slurm"]["partition"] == partition
    assert values["slurm"]["walltime_min"] == 33
    assert values["job_count_limit"] == "unknown"
    assert values["default_partition"] == "batch"
    assert values["block_core_h"] == 80
    assert values["session"] == dict(max_cores=3, max_minutes=7)
    batch, short = values["partitions"]
    assert (batch["name"], batch["cores_per_node"], batch["billed_per_node_h"],
            batch["max_walltime_min"], batch["node_exclusive"]) == ("batch", 24, 48, 720, True)
    assert short["name"] == "short" and short["max_walltime_min"] is None
    assert not short["node_exclusive"] and short["billed_per_node_h"] == 6
    assert answer.out.units["max_walltime_min"] == "min"
    assert answer.out.units["block_core_h"] == "core-h"


@pytest.mark.parametrize("compute,cores,rate", [
    ({}, "unknown", "unknown"), ({"cores_per_node": 16}, 16, 16.0),
])
def test_local_capacity_and_price(ctx, compute, cores, rate):
    ctx.config = MyrmidonConfig(compute=compute)
    thing = THINGS["machine"](ctx)
    answer = thing.ask("show")
    assert answer.state["family"] == "local" and answer.state["billing_partition"] is None
    values = answer.out.values
    assert (answer.state["cores_per_node"], answer.state["billed_per_node_h"]) == (cores, rate)
    assert values["partitions"] == [] and values["block_core_h"] is None
    assert "slurm" not in values
    assert values["session"]["max_minutes"] == ctx.config.session.max_minutes


def test_machine_preserves_each_tariff_and_withholds_launch_settings(ctx, tmp_path):
    ctx.config = MyrmidonConfig(
        backend="slurm", slurm=dict(account="withheld", extra_sbatch_lines=["withheld"]),
        compute=dict(gpu_partition="gpu0", partitions={
            f"gpu{i}": dict(cores_per_node=8, gpus_per_node=2, node_exclusive=False,
                            cpu_weight=0.5, gpu_weight=4, billing_rule="max",
                            gpu=dict(ranks_per_gpu=2, threads_per_rank=3,
                                     launcher=str(tmp_path), srun_args=["withheld"]))
            for i in range(32)}))
    thing = THINGS["machine"](ctx)
    rows = []
    offset = 0
    while offset is not None:
        answer = thing.ask("show", offset=offset)
        assert "withheld" not in repr(answer) and str(tmp_path) not in repr(answer)
        values = answer.out.values
        assert values["gpu_partition"] == "gpu0"
        assert values["total"] == 32
        rows.extend(values["partitions"])
        offset = values["next_offset"]
        assert offset is None or offset == len(rows) > answer.did.arguments["offset"]
    assert [row["name"] for row in rows] == sorted(ctx.config.compute.partitions)
    assert all((row["cpu_weight"], row["gpu_weight"], row["billing_rule"],
                row["gpus_per_node"], row["billed_per_node_h"]) == (0.5, 4, "max", 2, 4)
               for row in rows)


def test_partial_gpu_tariff_is_not_a_gpu_price(ctx):
    ctx.config = MyrmidonConfig(backend="slurm", compute=dict(partitions={
        "shared": dict(cores_per_node=8, node_exclusive=False, gpus_per_node=2,
                       cpu_weight=1, gpu_weight=2),
        "whole": dict(cores_per_node=8, gpus_per_node=2, billed_per_node_h=14),
    }))
    shared, whole = THINGS["machine"](ctx).ask("show").out.values["partitions"]
    assert shared["gpu_price_known"] is False
    assert shared["billing_rule"] is None and shared["gpu_weight"] == 2
    assert whole["gpu_price_known"] is True


@pytest.mark.parametrize("note", [
    "Account withheld. Authorization: Bearer withheld",
    "Route via bEaReR withheld",
    "Proxy-Authorization: Basic withheld",
    "Account withheld. key=withheld",
    "x" * 600 + " Authorization: withheld",
], ids=["header", "bearer", "basic", "assignment", "long"])
def test_private_note(ctx, note):
    ctx.config = MyrmidonConfig(compute=dict(partitions={
        "batch": dict(cores_per_node=4, billed_per_node_h=4, note=note)}))
    answer = THINGS["machine"](ctx).ask("show")
    row, = answer.out.values["partitions"]
    assert row["note"] == {"type": "str", "length": len(note)}
    assert "withheld" not in repr(answer)


@pytest.mark.parametrize("verb", ["show", "describe"])
def test_invalid_tariff(ctx, verb):
    ctx.config = MyrmidonConfig(compute={"cores_per_node": 0})
    answer = THINGS["machine"](ctx).ask(verb)
    finding, = answer.out.findings
    assert finding.id == "RAISED" and finding.suggestion == "machine describe"
    assert answer.next["describe"] is None


@pytest.mark.parametrize("backend,compute,cores,rate", [
    ("local", {}, "unknown", "unknown"),
    ("slurm", {}, "unknown", "unknown"),
    ("local", {"cores_per_node": 8, "default_partition": "batch",
               "partitions": {"batch": {"cores_per_node": 64, "billed_per_node_h": 32}}}, 8, 32),
    ("psij-local", {"default_partition": "batch",
                    "partitions": {"batch": {"cores_per_node": 64, "billed_per_node_h": 32}}},
     "unknown", 32),
], ids=["unrecorded", "fallback", "local", "local-unknown"])
def test_recorded_capacity(ctx, tmp_path, backend, compute, cores, rate):
    path = tmp_path / "config.toml"
    path.write_text(MyrmidonConfig(backend=backend, compute=compute).to_toml())
    ctx.config = MyrmidonConfig.from_file(path)
    state = THINGS["machine"](ctx).ask("show").state
    assert (state["cores_per_node"], state["billed_per_node_h"]) == (cores, rate)


def test_machine_description(ctx, monkeypatch):
    from myrmidon.config import ComputeDefaults, PartitionCompute
    from myrmidon.console.contract import Thing, form
    from myrmidon.console.machine import MachineRequest
    from myrmidon.execution.accounting import budget_warnings, walltime_limit

    owners = (ComputeDefaults.billing, budget_warnings, walltime_limit)
    for owner in owners:
        monkeypatch.setattr(owner, "__doc__", owner.__qualname__)
    thing = THINGS["machine"](ctx)
    show = thing.actions["show"]
    values = thing.ask("describe").out.values
    actions = values["actions"]
    assert {owner.__qualname__ for owner in owners} <= set(actions["show"]["rules"])
    for model, section, field in [(ComputeDefaults, "compute", "block_core_h"),
                                  (PartitionCompute, "partitions", "max_walltime_min")]:
        expected = form(model)["properties"][field]
        assert values[section][field] == {k: v for k, v in expected.items()
                                          if k not in {"title", "default"}}
    partition = values["billing_partition"]
    assert partition["description"] is None
    assert {t["type"] for t in partition["anyOf"]} == {"string", "null"}
    assert show.valid == MachineRequest().model_dump()
    assert show.refused == dict.fromkeys(MachineRequest.model_fields)
    shared = Thing(thing.name, {"show": show}, state={}, ctx=ctx)
    for verb in actions.keys() - set(thing.opened):
        assert actions[verb]["closed"] == shared.actions[verb]
