import json
from types import SimpleNamespace

from myrmidon.core.observation import model_view
from myrmidon.engines.mimic.batch import PREPARED_FILENAME, collect_scan


def test_scan_collection_reports_unread_preparation_metadata(ws_ctx):
    from myrmidon.engines.mimic.batch import _prepared_frames

    run = ws_ctx.workspace.stage("run")
    path = run / PREPARED_FILENAME
    path.write_text('{"frames": [{"index": 0, "prepared": true}, {"index": "bad"}]}')
    reading = _prepared_frames(path)
    assert reading.value == {0: True}
    assert reading.unread[0].section == "prepared frames"
    record = SimpleNamespace(spec=SimpleNamespace(cwd=str(run)), meta={"frames": [0, 1]})
    obs = collect_scan(ws_ctx, record, None, None)
    assert obs.frames[0]["prepared"] is True
    assert obs.frames[1]["prepared"] is None
    unread = [f for f in model_view(obs)["findings"] if f["id"] == "READER_DATA_UNREAD"]
    assert unread[0]["details"]["file"] == ws_ctx.workspace.relpath(path)
    assert unread[0]["details"]["count"] == 1
    saved = json.loads((run / "frames.json").read_text())
    assert saved["findings"][0]["details"] == unread[0]["details"]


def test_preparation_reader_distinguishes_empty_missing_and_invalid(tmp_path):
    from myrmidon.engines.mimic.batch import _prepared_frames

    path = tmp_path / PREPARED_FILENAME
    assert _prepared_frames(path).unread
    for text in ("{", "[]", '{"frames": {}}'):
        path.write_text(text)
        assert _prepared_frames(path).unread
    path.write_text('{"frames": []}')
    reading = _prepared_frames(path)
    assert reading.value == {} and not reading.unread


def test_completed_frames_keep_valid_rows_and_saved_findings(ws_ctx, monkeypatch):
    from myrmidon.core import lineage
    from myrmidon.engines.mimic.batch import frames_done, frames_to_run
    from myrmidon.engines.reading import Unread

    path = ws_ctx.workspace.root / "frames.json"
    finding = Unread("prepared frames", 1, "bad row", "invalid row").finding("prepared.json")
    path.write_text(json.dumps({"frames": [{"index": 0, "ok": True}, {"index": "bad"}],
                                "findings": [finding.model_dump(mode="json")]}))
    monkeypatch.setattr(lineage, "stage_runs", lambda *args: [
        ([SimpleNamespace(path="frames.json")], None)])
    stage = SimpleNamespace(name="reference", scan=SimpleNamespace(values=[0, 1]))
    done, findings = frames_done(ws_ctx, stage)
    assert done == {0}
    assert {f.details["section"] for f in findings} == {"completed frames", "prepared frames"}
    chosen, findings = frames_to_run(ws_ctx, stage, [])
    assert chosen == [1] and len(findings) == 2
    path.write_text("{")
    done, findings = frames_done(ws_ctx, stage)
    assert done == set() and findings[0].details["first_row"] == "{"
    assert frames_to_run(ws_ctx, stage, [1]) == ([1], [])


def test_completed_frame_reader_distinguishes_empty_and_unread(tmp_path):
    from myrmidon.engines.mimic.batch import _completed_frames

    path = tmp_path / "frames.json"
    assert _completed_frames(path).unread
    for text in ('[]', '{"frames": {}}', '{"frames": [], "findings": [null]}'):
        path.write_text(text)
        assert _completed_frames(path).unread
    path.write_text('{"frames": []}')
    reading = _completed_frames(path)
    assert reading.value == (set(), []) and not reading.unread


def test_unread_trajectory_count_retains_the_input_pair(tmp_path):
    from myrmidon.engines.mimic.batch import frames_in

    structure, trajectory = tmp_path / "missing.gro", tmp_path / "missing.trr"
    reading = frames_in(structure, trajectory)
    assert reading.value is None
    assert reading.unread[0].section == "trajectory frames"
    assert str(structure) in reading.unread[0].first_row
    assert str(trajectory) in reading.unread[0].first_row
