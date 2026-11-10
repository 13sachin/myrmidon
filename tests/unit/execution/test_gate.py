"""The submission gate: a real booking on files a simulated run wrote."""

from myrmidon.core.tool import REGISTRY


def test_a_real_booking_on_what_a_simulated_run_wrote_is_refused(ws_ctx, nvt_ran_once):
    """The study ran simulated; its continuation booked for real would run on placeholders."""
    from tests.unit.findings_catalog import blocking

    from myrmidon.execution.local import LocalBackend

    ws_ctx.backend = LocalBackend()
    obs = REGISTRY.call("stage_run", ws_ctx, {"stage": "nvt", "continue_run": True,
                                              "extend_ps": 1.0, "preview": True})
    assert "BOOKING_ON_SYNTHETIC_INPUT" in {f.id for f in blocking(obs)}

