"""The registry's gate on a booking tool: whose finding a call may accept, and a check that
raises."""

from typing import ClassVar

from pydantic import BaseModel

from myrmidon.core.observation import Observation
from myrmidon.core.tool import ToolRegistry, precheck, tool
from myrmidon.core.validation import Theirs
from myrmidon.execution.backend import Resources


class Booking(BaseModel):
    RESOURCE_FIELDS: ClassVar[tuple[str, ...]] = ("ntasks",)
    ntasks: int = 1
    preview: bool = False

    def resources(self) -> Resources:
        return Resources(ntasks=self.ntasks)


def _registry(gate, check=lambda ctx, params: []) -> ToolRegistry:
    """A registry of one booking tool, ``spend``, behind ``gate``, checking ``check``."""
    reg = ToolRegistry()
    reg.submission_gate = gate

    @tool("spend", description="x", registry=reg, expensive=True)
    def spend(ctx, params: Booking) -> Observation:
        precheck(ctx, check(ctx, params))
        return Observation(ok=True, summary="submitted")

    return reg


def _budget(ctx, params, name):
    """A budget that is the researcher's to accept."""
    return [Theirs(id="SPEND_THEIRS", message="48 core-h")], ["budget"]


def test_a_persons_call_accepts_a_finding_that_is_theirs(ws_ctx):
    ws_ctx.person = "researcher"
    obs = _registry(_budget).call("spend", ws_ctx, {})
    assert (obs.ok, list(ws_ctx.workspace.ledger.events())[-1].warnings_acknowledged) == (
        True, ["SPEND_THEIRS"])


def test_a_models_call_is_refused_on_a_finding_that_is_the_researchers(ws_ctx):
    ws_ctx.person = None
    obs = _registry(_budget).call("spend", ws_ctx, {})
    assert (obs.ok, obs.error.code) == (False, "SPEND_THEIRS")


def _raises(ctx, params):
    raise OSError("stat failed")


def test_a_booking_tools_check_that_raises_is_a_refusal_never_a_crash(ws_ctx):
    obs = _registry(lambda ctx, params, name: ([], []), _raises).call("spend", ws_ctx, {})
    assert (obs.ok, obs.error.code) == (False, "GATE_RAISED")


def test_a_check_that_raised_is_recorded_as_the_gate_refusing(ws_ctx):
    _registry(lambda ctx, params, name: ([], []), _raises).call("spend", ws_ctx, {})
    assert list(ws_ctx.workspace.ledger.events())[-1].kind == "gate_refused"
