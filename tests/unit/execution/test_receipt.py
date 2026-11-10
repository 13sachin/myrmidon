"""The node receipt written in process, for a job that runs nowhere, reads as the job script's
does."""

from myrmidon.core.artifacts import sha256_file
from myrmidon.execution import receipt


def _started(tmp_path):
    (tmp_path / "data.txt").write_text("first\n")
    expected = {"data.txt": sha256_file(tmp_path / "data.txt")}
    return expected


def test_inputs_unchanged_since_submission_are_not_said(tmp_path):
    expected = _started(tmp_path)
    receipt.started(str(tmp_path / "r"), ["data.txt"], tmp_path, "t0")
    assert receipt.changed(str(tmp_path / "r"), expected)[0] == {}


def test_an_input_edited_before_the_job_started_is_said_with_what_the_node_saw(tmp_path):
    expected = _started(tmp_path)
    (tmp_path / "data.txt").write_text("edited\n")
    receipt.started(str(tmp_path / "r"), ["data.txt"], tmp_path, "t0")
    assert receipt.changed(str(tmp_path / "r"), expected)[0] == {
        "data.txt": sha256_file(tmp_path / "data.txt")}


def test_the_execution_record_holds_when_the_job_started_and_how_it_ended(tmp_path):
    expected = _started(tmp_path)
    receipt.started(str(tmp_path / "r"), ["data.txt"], tmp_path, "t0")
    receipt.finished(str(tmp_path / "r"), ["data.txt"], "sim-1", "t1", 3)
    assert receipt.changed(str(tmp_path / "r"), expected)[1] == {
        "job": "sim-1", "started": "t0", "finished": "t1", "exit_code": 3}
