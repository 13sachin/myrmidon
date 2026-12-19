"""Serve one unattended tool channel for the duration of a role assignment."""

from contextlib import contextmanager
from dataclasses import replace
from threading import Event, RLock

from myrmidon.core.observation import failed
from myrmidon.core.study_spec import workflow
from myrmidon.core.tool import REGISTRY, ToolContext
from myrmidon.core.validation import Precondition
from myrmidon.execution.files import PAGE_CHARS
from myrmidon.orchestration import continuation, roles
from myrmidon.orchestration.roles import RoleRequest
from myrmidon.orchestration.spec import pinned_spec
from myrmidon.tools import register_all
from myrmidon.tools.profiles import (
    LEAD_PHASE,
    OPERATOR_STAGE_FIELDS,
    operator_refusal,
    recovery_assignment,
    shown,
    tool_schemas,
)


def register_tools() -> None:
    """Install the server's assignment factory alongside the registered tools."""
    register_all()
    roles.tool_session = tool_session


@contextmanager
def tool_session(ctx: ToolContext, request: RoleRequest, cancel: Event):
    """Stop admitting calls on exit and wait for an admitted call to finish."""
    profile = ctx.config.tool_profile if request.role == "lead" else request.role
    config = ctx.config.model_copy(update={"tool_profile": profile})
    session = replace(ctx, config=config, unattended=True, person=None, recovery=None,
                      page_chars=PAGE_CHARS)
    tools = tool_schemas(REGISTRY, ctx.engines, profile, blinded=ctx.blinded)
    if request.role == "lead":
        pinned = pinned_spec(ctx.workspace)
        owner = workflow(pinned[1].design.kind) if pinned else None
        names = shown(LEAD_PHASE + request.phase, owner)
        tools = [s for s in tools if s["function"]["name"] in names]
    offered = {schema["function"]["name"] for schema in tools}

    dispatch = RLock()
    revoked = Event()

    class Channel:
        def __init__(self):
            self.provenance_ids = []

        def call(self, name: str, arguments: dict):
            with dispatch:
                if revoked.is_set() or cancel.is_set():
                    revoked.set()
                    return REGISTRY.refuse(name, session, arguments, Precondition(
                        id="ASSIGNMENT_REVOKED", message="This assignment has ended.",
                        details=request.binding))
                result = invoke(name, arguments)
                if result.provenance_id:
                    self.provenance_ids.append(result.provenance_id)
                return result

    def invoke(name, arguments):
        if name not in offered:
            return failed("UNKNOWN_TOOL", f"{name} is unavailable for this assignment")
        if request.role != "operator":
            return REGISTRY.call(name, session, arguments)
        lock = (continuation._lock(session.workspace.state_dir / continuation.LOCK_FILENAME)
                if name in OPERATOR_STAGE_FIELDS else None)
        try:
            recovery = recovery_assignment(
                session, request.assigned_stage, request.assigned_recovery,
                request.mandate_digest, name, arguments, lock)
            if reason := operator_refusal(name, arguments, recovery):
                return failed("INVALID_PARAMS", reason)
            return REGISTRY.call(name, replace(session, recovery=recovery), arguments)
        finally:
            if lock:
                lock.close()

    try:
        yield replace(request, tools=request.tools or tuple(tools), channel=Channel(),
                      result_limits=request.result_limits or {"page_chars": session.page_chars})
    finally:
        revoked.set()
        with dispatch:
            pass
