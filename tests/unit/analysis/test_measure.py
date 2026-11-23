import json
from types import SimpleNamespace

from tests.conftest import planted_segments

from myrmidon.analysis.measure import _held_to, _refused, execute_measurement, resolve_measurement
from myrmidon.analysis.tools_measure import MeasureParams


def _energy(ctx, rel, times, value):
    """A simulated run's energy file: its series stand in its sidecar."""
    from myrmidon.engines.synthetic import SYNTHETIC

    path = ctx.workspace.root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.with_name(path.name + ".myrmidon.json").write_text(json.dumps(
        {**SYNTHETIC, "time_ps": times, "terms": {"Density": [value] * len(times)}}))
    return {"energy": (rel, f"energy file {value}")}


def test_a_stage_measurement_reads_every_segment(ws_ctx):
    planted_segments(ws_ctx, "md", [_energy(ws_ctx, "md/0/md.edr", [0.0, 1.0, 2.0], 1000.0),
                                    _energy(ws_ctx, "md/1/md.edr", [3.0, 4.0, 5.0], 1010.0)])
    params = resolve_measurement(ws_ctx, MeasureParams(stage="md", property="density"))
    obs = execute_measurement(ws_ctx, params)
    assert {"md/0/md.edr", "md/1/md.edr"} <= {i.path for i in obs.inputs}


def test_an_unread_structure_count_is_exposed_on_the_refusal(ws_ctx):
    path = ws_ctx.workspace.stage("input") / "broken.gro"
    path.write_text("structure\ninvalid\n")
    _, findings = _held_to(ws_ctx, "01_input/broken.gro", SimpleNamespace(n_atoms=3))
    params = _refused(MeasureParams(), "MEASURE_STRUCTURE_UNREAD", "atom count not read")
    params._said = findings
    obs = execute_measurement(ws_ctx, params)
    assert (obs.ok, obs.model_dump()["findings"][0]["details"]["first_row"]) == (False, "invalid")


def test_an_unread_structure_count_is_no_mismatch(ws_ctx):
    path = ws_ctx.workspace.stage("input") / "broken.gro"
    path.write_text("structure\ninvalid\n")
    mismatch, findings = _held_to(ws_ctx, "01_input/broken.gro", SimpleNamespace(n_atoms=3))
    assert (mismatch, findings[0].details["file"]) == ("", str(path))
