def test_partition_chemistry_reader_retains_invalid_json_and_root(tmp_path):
    from myrmidon.engines.mimic.partition_record import _read_chemistry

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
    from myrmidon.engines.mimic.partition_record import _read_chemistry

    path = tmp_path / "region.json"
    path.write_text("{}")
    reading = _read_chemistry(path)
    assert reading.value == {} and not reading.unread
