"""The submission gate: a real booking on files a simulated run wrote."""
import pytest
from tests.conftest import (
    GROMACS_FIXTURES,
    NVT_STAGE,
    approved_study,
    compiles,
    planted_complex,
    prepare_and_run,
    wait_for,
)

from myrmidon.core.tool import REGISTRY


@pytest.fixture
def system(ws_ctx):
    """The protein and ligand in the study under an approved mandate of one NVT stage;
    grompp answering each compile with the -pp it wrote for a stage that restrains nothing."""
    files = planted_complex(ws_ctx)
    compiles(ws_ctx.process, GROMACS_FIXTURES / "grompp_pp_complex_none.top")
    approved_study(ws_ctx, files["structure"], files["topology"], [NVT_STAGE])
    return files


@pytest.fixture
def ran_once(ws_ctx, system):
    _, first = prepare_and_run(ws_ctx, "nvt", {"structure": system["structure"]})
    assert wait_for(ws_ctx, first.job_id).ok
    return system


def test_a_real_booking_on_what_a_simulated_run_wrote_is_refused(ws_ctx, ran_once):
    """The study ran simulated; its continuation booked for real would run on placeholders."""
    from tests.unit.findings_catalog import blocking

    from myrmidon.execution.local import LocalBackend

    ws_ctx.backend = LocalBackend()
    obs = REGISTRY.call("stage_run", ws_ctx, {"stage": "nvt", "continue_run": True,
                                              "extend_ps": 1.0, "preview": True})
    assert "BOOKING_ON_SYNTHETIC_INPUT" in {f.id for f in blocking(obs)}

