"""How a partition charges and how long it holds a job, read from what the scheduler states
(execution/billing.py)."""

from pathlib import Path

import pytest

# How a partition charges, as the scheduler states it (execution/billing.py). The fixtures
# are real `sinfo -o "%P|%X|%Y|%Z|%c|%G"` and `scontrol show partition --oneliner` output
# from a site that bills hardware threads at CPU=0.5 (2 × 24 cores, 96 CPUs per node), so
# neither the CPU count nor the core count alone is the price.
# (partition, cores per node, billed per node-hour, nodes whole?, note)
FIXTURES = Path(__file__).resolve().parents[2] / "fixtures" / "slurm"
SCHEDULED = [
    ("batch", 48, 48.0, True, ""),
    ("gpus", 40, 40.0, True, ""),
    ("booster", 48, 48.0, True, ""),
    # mixed node shapes: fewest cores, dearest node — an upper bound
    ("maint", 40, 48.0, True, ""),
]


@pytest.mark.parametrize("name,cores,billed,exclusive,note", SCHEDULED)
def test_a_partition_is_priced_as_its_scheduler_bills_it(name, cores, billed, exclusive, note):
    from myrmidon.execution.billing import parse_partitions

    partitions, default = parse_partitions((FIXTURES / "sinfo_partitions.txt").read_text(),
                                           (FIXTURES / "scontrol_partitions.txt").read_text())
    assert default == "batch"
    node = partitions[name]
    assert (node.cores_per_node, node.billed_per_node_h, node.node_exclusive, node.note) == \
        (cores, billed, exclusive, note)


# Billing rules no fixture above exercises. (sinfo line, scontrol line, the partition)
BILLED = [
    ("acc|1|16|1|16|gpu:x:2,gpu:y:2",
     "PartitionName=acc OverSubscribe=EXCLUSIVE TRESBillingWeights=CPU=1,GRES/gpu=8",
     (16, 48.0, True, "", 4, 1, 8)),
    # no weights: SLURM bills one per CPU
    ("cpu|2|32|1|64|(null)", "PartitionName=cpu OverSubscribe=NO",
     (64, 64.0, False, "", 0, None, None)),
    # GPUs carry their own weight; memory is billed but not priced, and says so
    ("acc|2|16|2|64|gpu:a100:4(S:0-1)",
     "PartitionName=acc OverSubscribe=EXCLUSIVE TRESBillingWeights=CPU=0.5,Mem=0.1G,GRES/gpu=8",
     (32, 64.0, True, "billing weights not priced: mem", 4, 1, 8)),
]


# (sinfo's limit, the partition's QoS, sacctmgr's walls for each QoS, the job's QoS there, the
# longest a job may run). A site may leave every partition `infinite` and hold jobs to a QoS.
WALLS = [
    ("infinite", "part_devel", "part_devel|02:00:00|\nnormal|1-00:00:00|\n", "devel|normal", 120),
    ("infinite", "part_batch", "part_batch||\nnormal|1-00:00:00|\n", "devel|normal", 1440),
    ("infinite", "part_batch", "part_batch||\n", "", None),
    ("1-12:00:00", "", "", "", 2160),
    ("30", "", "", "", 30),
]


@pytest.mark.parametrize("limit,qos,walls,assoc,minutes", WALLS)
def test_a_partitions_time_limit_is_the_least_the_scheduler_holds_a_job_to(limit, qos, walls,
                                                                           assoc, minutes):
    from myrmidon.execution.billing import parse_partitions

    (node,) = parse_partitions(
        f"devel|2|16|2|256|(null)|{limit}",
        f"PartitionName=devel OverSubscribe=EXCLUSIVE TRESBillingWeights=CPU=0.5 QoS={qos}",
        walls, assoc)[0].values()
    assert node.max_walltime_min == minutes


@pytest.mark.parametrize("sinfo,scontrol,expected", BILLED)
def test_a_billing_rule_is_read_as_slurm_applies_it(sinfo, scontrol, expected):
    from myrmidon.execution.billing import parse_partitions

    (node,) = parse_partitions(sinfo, scontrol)[0].values()
    assert (node.cores_per_node, node.billed_per_node_h, node.node_exclusive, node.note,
            node.gpus_per_node, node.cpu_weight, node.gpu_weight) == expected


@pytest.mark.parametrize("partition", [
    {},
    {"accelerated": {"cores_per_node": 16, "billed_per_node_h": 16}},
    {"accelerated": {"cores_per_node": 16, "gpus_per_node": 4, "node_exclusive": False,
                     "billed_per_node_h": 16, "cpu_weight": 1, "billing_rule": "sum"}},
    {"accelerated": {"cores_per_node": 16, "gpus_per_node": 4, "node_exclusive": False,
                     "billed_per_node_h": 16, "cpu_weight": 1, "gpu_weight": 8}},
])
def test_an_unpriced_gpu_cannot_use_the_machine_cpu_fallback(partition):
    from myrmidon.config import ComputeDefaults
    from myrmidon.errors import ConfigError
    from myrmidon.execution.accounting import estimate_core_h
    from myrmidon.execution.backend import Resources

    compute = ComputeDefaults(cores_per_node=16, partitions=partition)
    with pytest.raises(ConfigError):
        estimate_core_h(Resources(gpus=1, partition="accelerated"), compute)


@pytest.mark.parametrize("tariff,launch,rate", [
    ({"node_exclusive": False, "cpu_weight": 1, "gpu_weight": 8, "billing_rule": "sum"},
     {"allocation": "gpus", "offload": {"nb": "gpu", "pme": "cpu"}}, 10),
    ({"node_exclusive": True, "billed_per_node_h": 48},
     {"allocation": "gres", "gpu_type": "fast", "srun_args": ["--gpu-bind=closest"]}, 48),
])
def test_machine_profiles_round_trip_with_their_hourly_charges(tmp_path, tariff, launch, rate):
    from myrmidon.config import MyrmidonConfig
    from myrmidon.execution.accounting import estimate_core_h
    from myrmidon.execution.backend import Resources

    config = MyrmidonConfig(backend="slurm", studies_root=tmp_path, compute={
        "gpu_partition": "accelerated", "partitions": {"accelerated": {
            "cores_per_node": 16, "gpus_per_node": 4, **tariff,
            "gpu": {"ranks_per_gpu": 1, "threads_per_rank": 2, **launch}}}})
    path = tmp_path / "config.toml"
    path.write_text(config.to_toml())
    restored = MyrmidonConfig.from_file(path)
    assert restored == config
    assert estimate_core_h(Resources(gpus=1, cpus_per_task=2), restored.compute) == rate


def test_local_launch_settings_do_not_look_like_a_scheduler_price_change(monkeypatch):
    from types import SimpleNamespace

    from myrmidon.cli.setup import _compute_drift
    from myrmidon.config import GPUProfile, MyrmidonConfig
    from myrmidon.execution import billing

    live, _ = billing.parse_partitions(
        "compute|1|16|1|16|gpu:4",
        "PartitionName=compute OverSubscribe=NO TRESBillingWeights=CPU=1,GRES/gpu=8")
    monkeypatch.setattr(billing, "read_partitions", lambda: (live, None))
    saved = live["compute"].model_copy(update={
        "gpu": GPUProfile(ranks_per_gpu=1, threads_per_rank=2), "billing_rule": "sum"})
    ctx = SimpleNamespace(config=MyrmidonConfig(
        backend="slurm", compute={"gpu_partition": "compute", "partitions": {"compute": saved}}))
    assert _compute_drift(ctx) == []
    live["compute"].gpu_weight = 9
    assert len(_compute_drift(ctx)) == 1
