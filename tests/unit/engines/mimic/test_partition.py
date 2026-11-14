"""prepqm's output read as what stopped it (tests/fixtures/mimicpy/README.md)."""

from pathlib import Path

from myrmidon.engines.mimic.partition import mimicpy_error

MIMICPY = Path(__file__).parents[3] / "fixtures" / "mimicpy"


def test_mimicpys_error_is_the_last_line_it_printed_without_its_prompt():
    said = mimicpy_error((MIMICPY / "prepqm_sel_bad_comparison.out").read_text(),
                         (MIMICPY / "prepqm_sel_bad_comparison.err").read_text(), "exit 1")
    assert said == "'=>' is not a valid logical operator"


def test_partition_chemistry_reader_retains_invalid_json_and_root(tmp_path):
    from myrmidon.engines.mimic.partition import _read_chemistry

    path = tmp_path / "region.json"
    for text in ("{", "[]"):
        path.write_text(text)
        reading = _read_chemistry(path)
        assert reading.value == {}
        assert reading.unread[0].section == "region chemistry"
        assert reading.unread[0].first_row == text
    path.unlink()
    assert _read_chemistry(path).unread


def test_partition_chemistry_empty_record_is_readable(tmp_path):
    from myrmidon.engines.mimic.partition import _read_chemistry

    path = tmp_path / "region.json"
    path.write_text("{}")
    reading = _read_chemistry(path)
    assert reading.value == {} and not reading.unread
