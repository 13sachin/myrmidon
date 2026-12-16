import pytest

from myrmidon.engines.gromacs.layout import fact_number, resolve_layout


@pytest.mark.parametrize("value", ["invalid", "", "nan", "inf"])
def test_numeric_layout_facts_retain_unread_values(value):
    result = fact_number({"atoms": value}, "atoms")
    assert (result.value, [(u.section, u.first_row) for u in result.unread]) == (
        None, [("atoms", value)])


def test_absent_numeric_layout_fact_is_not_a_parse_failure():
    result = fact_number({}, "atoms")
    assert (result.value, result.unread) == (None, [])


def test_classical_layout_thread_count_divides_the_core_allocation():
    assert resolve_layout(48, {"atoms": 100}).cores == 48


def test_classical_layout_keeps_unread_atom_count():
    result = resolve_layout(8, {"atoms": "invalid"})
    assert [(f.id, f.details["section"]) for f in result.findings] == [
        ("READER_DATA_UNREAD", "atoms")]


def test_layout_unread_evidence_names_the_fact_source():
    from myrmidon.knowledge.catalog import SystemFact

    result = resolve_layout(8, {"atoms": SystemFact(
        key="atoms", value="invalid", rule="atoms", read=["system.gro"])})
    assert result.findings[0].sources == ["system.gro"]


@pytest.mark.parametrize("devices,ranks,threads,integrator,expected", [
    (2, 1, 8, "md", (2, 8)),
    (2, 2, 4, "md", (4, 4)),
    (2, 2, 8, "md", None),
    (3, 1, 1, "md", None),
    (2, 1, 4, "l-bfgs", None),
    (1, 11, 1, "md", None),
])
def test_gpu_layout_uses_the_machine_rank_policy(devices, ranks, threads, integrator, expected):
    from tests.conftest import NVT_STAGE

    from myrmidon.config import PartitionCompute
    from myrmidon.core.simulation import Stage
    from myrmidon.engines.gromacs.layout import gpu_layout

    node = PartitionCompute(cores_per_node=16, gpus_per_node=2, billed_per_node_h=32,
                            gpu={"ranks_per_gpu": ranks, "threads_per_rank": threads})
    found = gpu_layout(Stage(**NVT_STAGE, gpus=devices), node,
                       {"atoms": 100000, "integrator": integrator})
    assert ((found.ntasks, found.cpus_per_task) if not found.findings else None) == expected


def test_a_stage_cannot_request_a_negative_allocation():
    from pydantic import ValidationError
    from tests.conftest import NVT_STAGE

    from myrmidon.core.simulation import Stage

    with pytest.raises(ValidationError) as invalid:
        Stage(**NVT_STAGE, gpus=-1)
    assert [(e["loc"], e["type"]) for e in invalid.value.errors()] == [
        (("gpus",), "greater_than_equal")]
