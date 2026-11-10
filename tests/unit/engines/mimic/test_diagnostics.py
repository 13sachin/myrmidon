from pathlib import Path

import pytest

from myrmidon.engines.mimic.diagnostics import parse_cpmd_series

CPMD = Path(__file__).parents[3] / "fixtures" / "cpmd"


def test_a_real_nose_logs_steps_are_read():
    """Hand-checked against the real log."""
    s2 = next(s for s in parse_cpmd_series((CPMD / "nose_steps.out").read_text())
              if s["nfi"] == 2)
    assert (s2["temp_k"], s2["eks"], s2["eclassic"], s2["scf_iters"] >= 15) == (
        pytest.approx(301.6), pytest.approx(-1524.44666), pytest.approx(-1339.54573), True)


def test_a_step_time_the_build_prints_as_zero_is_read_as_absent():
    s2 = next(s for s in parse_cpmd_series((CPMD / "nose_steps.out").read_text())
              if s["nfi"] == 2)
    assert s2["t_qm"] is None
