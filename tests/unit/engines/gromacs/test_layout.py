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
