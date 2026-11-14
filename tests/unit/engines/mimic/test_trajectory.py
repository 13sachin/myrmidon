from myrmidon.engines.mimic.trajectory import parse_energies


def test_energy_temperatures_keep_valid_rows_and_report_unread_rows():
    result = parse_energies("1 0 300\n2 0 broken\n3 0 broken\n4 0\n5 0 nan\n\n")
    assert result.value == {1: 300.0}
    assert sum(row.count for row in result.unread) == 4
    invalid = next(row for row in result.unread if row.count == 2)
    assert invalid.first_row == "2 0 broken"
    assert invalid.section == "ENERGIES"


def test_empty_energy_table_is_not_a_parse_failure():
    result = parse_energies("\n")
    assert result.value == {}
    assert result.unread == []
