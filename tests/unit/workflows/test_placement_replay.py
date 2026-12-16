"""Isolation of interpretation inputs and answers."""

import json

from myrmidon.core.study_spec import workflow

placement = workflow("ligand_placement")


def _case(value):
    rows = {name: {"status": "released", "run_id": name + "@event",
                   **{role: {"correlation": [value if name == "z2" else 0.3],
                             "times_ps": [4], "record": "original.json",
                             "ligand_share": [0.2], "receptor_only": [0.1]}
                      for role in ("work", "reserved")},
                   "geometry": {"times_ps": [4], "pocket_rmsd_a": [1.0],
                                "map_displacement_a": [value if name == "z2" else 2.0],
                                "record": "source.json"}}
            for name in ("z1", "z2", "a1", "a2")}
    return {"ligand_placement": {
        "orientation_discrimination": {"status": "complete", "pooled": value},
        "evidence": {"releases": rows},
        "approved": {"assessment": {"placements": {"z": {"kind": "candidate", "work": 0.6,
                                                         "fitted": "fit.pdb"}}}},
        "release_measurements": {"refined": {"pairs": [
            {"left": "a", "right": "z", "rmsd_a": 1.0, "record": "original.json"}]}}},
        "figures": [{"path": "original.png", "value": value}], "claims": [value]}


ORDER = {"z": ["z1", "z2"], "a": ["a1", "a2"]}


def test_only_permitted_rows_reach_both_packet_files(tmp_path):
    absent = tmp_path / "absent.json"
    single = tmp_path / "single.json"
    single.write_text(json.dumps(_case(0.5)))
    incomplete = [(absent, ORDER), (single, {"z": ["z1"], "a": ["a1"]})]
    pair = []
    for i, marker in enumerate((0.923456, 0.723456)):
        source = tmp_path / f"report{i}.json"
        before = json.dumps(_case(marker)).encode()
        source.write_bytes(before)
        pair.append(placement.packets([*incomplete, (source, ORDER)]))
        assert source.read_bytes() == before
    left, right = pair
    assert left["missing"] == "z2"
    assert left["redacted"] == right["redacted"]
    assert left["complete"]["scores.png"] != right["complete"]["scores.png"]
    full, thin = [json.loads(left[k]["evidence.json"]) for k in ("complete", "redacted")]
    assert full["releases"].pop("z2")["work"]["correlation"] == [0.923456]
    assert thin["releases"].pop("z2") == {"status": "missing"}
    assert full["releases"] == thin["releases"]
    assert thin["summary"]["reserved"]["z"]["pooled"] is None
    assert set(left["redacted"]) == {"evidence.json", "scores.png", "motion.png"}
    for packet in (left["redacted"], left["complete"]):
        assert all(b"original" not in data and b"fit.pdb" not in data and b"source.json" not in data
                   for data in packet.values())
    assert placement.packets(incomplete)["unavailable"]
    assert left["complete"]["motion.png"] != right["complete"]["motion.png"]
