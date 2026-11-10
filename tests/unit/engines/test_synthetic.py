import json

from myrmidon.engines.synthetic import mark, written


def test_what_a_simulated_run_said_beside_a_file_is_read_back(tmp_path):
    (tmp_path / "md.cpt").write_text("checkpoint\n")
    mark(tmp_path / "md.cpt", step=250)
    assert (written(tmp_path / "md.cpt") or {}).get("step") == 250


def test_a_sidecar_a_run_wrote_is_no_simulated_runs(tmp_path):
    (tmp_path / "md.cpt").write_text("checkpoint\n")
    (tmp_path / "md.cpt.myrmidon.json").write_text(json.dumps({"step": 250}))
    assert written(tmp_path / "md.cpt") is None
