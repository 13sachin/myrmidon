"""Serve one unattended tool channel for the duration of a role assignment."""

from contextlib import contextmanager
from dataclasses import replace
from threading import Event, RLock

from myrmidon.core.study_spec import workflow
from myrmidon.core.tool import REGISTRY, ToolContext, lenient
from myrmidon.core.validation import Precondition
from myrmidon.execution.files import PAGE_CHARS
from myrmidon.execution.jobs import WATCH_CANCEL_EVENT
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

PERSON_ACTIONS = frozenset({"approve", "mandate_approve", "allowance", "allowance_approve",
                            "answer", "inbox_answer"})
PERSON_ONLY = "Only the researcher can perform this action."


def register_tools() -> None:
    """Install the server's assignment factory alongside the registered tools."""
    register_all()
    roles.tool_session = tool_session


def _outside_study(ws, value) -> bool:
    """Check nested inputs before the registry hashes files named by the arguments."""
    if isinstance(value, dict):
        return bool(value.get("study") or value.get("studies")) or any(
            _outside_study(ws, item) for item in value.values())
    if isinstance(value, list):
        return any(_outside_study(ws, item) for item in value)
    if not isinstance(value, str) or not value:
        return False
    try:
        return not ws.resolve(value).resolve().is_relative_to(ws.root)
    except (OSError, ValueError, RuntimeError):
        # A string that cannot name a file (for example a long paragraph).
        return False


@contextmanager
def tool_session(ctx: ToolContext, request: RoleRequest, cancel: Event):
    """Stop admitting calls on exit and wait for an admitted call to finish."""
    profile = ctx.config.tool_profile if request.role == "lead" else request.role
    config = ctx.config.model_copy(update={"tool_profile": profile})
    ws = ctx.workspace
    if ws is None or request.study != ws.root:
        raise ValueError("An assignment requires its own open study.")
    watch = ((request.assigned_job, request.watch_event["event_id"])
             if request.watch_event else None)
    tools = tool_schemas(REGISTRY, ctx.engines, profile, blinded=ctx.blinded)
    if request.role == "lead":
        pinned = pinned_spec(ctx.workspace)
        owner = workflow(pinned[1].design.kind) if pinned else None
        names = shown(LEAD_PHASE + request.phase, owner)
        tools = [s for s in tools if s["function"]["name"] in names]
    offered = frozenset(schema["function"]["name"] for schema in tools)

    dispatch = RLock()
    revoked = Event()
    provenance: list[str] = []
    active = False
    acted = False

    class Channel:
        @property
        def provenance_ids(self):
            return provenance.copy()

        def call(self, name: str, arguments: dict):
            return REGISTRY.call(name, session, arguments)

    def refuse(name, args, reason, code="ASSIGNMENT_SCOPE", **details):
        suggestion = {
            "ASSIGNMENT_REVOKED": "Wait for a new assignment.",
            "PERSON_ONLY": "Ask the researcher to make this decision.",
        }.get(code, "Use a tool offered for your role on the assigned study.")
        finding = Precondition(id=code, message=reason, suggestion=suggestion,
                               details={**request.binding, **details})
        return REGISTRY.refuse(name, session, args if isinstance(args, dict) else {}, finding)

    def scope(name, args, run):
        """Serialize calls and refuse re-entry, including through the registry itself."""
        nonlocal active
        with dispatch:
            if revoked.is_set() or cancel.is_set():
                revoked.set()
                return refuse(name, args, "This assignment has ended.", "ASSIGNMENT_REVOKED")
            if active:
                return refuse(name, args, "A tool cannot dispatch another tool.")
            active = True
            try:
                result = invoke(name, args, run)
                if result.provenance_id:
                    provenance.append(result.provenance_id)
                return result
            finally:
                active = False

    def invoke(name, args, run):
        nonlocal acted
        if name in PERSON_ACTIONS:
            return refuse(name, args, PERSON_ONLY, "PERSON_ONLY", who="researcher")
        if name not in offered or acted:
            return refuse(name, args, f"{name} is unavailable for this assignment.")
        if not isinstance(args, dict):
            return refuse(name, {}, "Tool arguments must be an object.")
        if (name in {"study_list", "study_attention", "study_create"}
                or name in {"study_open", "study_status"} and args.get("path")):
            return refuse(name, args, "Read the assigned study with an empty path.")
        if (args.get("by", "model") != "model" or args.get("said")
                or args.keys() & {"actor", "author", "person", "role"}):
            return refuse(name, args, "Record only your own choices as the model.")
        if _outside_study(ws, lenient(REGISTRY.params_model(name), args)):
            return refuse(name, args, "Name only files of the assigned study.")
        if (name == "job_cancel" and not watch
                or watch and args.get("job_id", watch[0]) != watch[0]):
            return refuse(name, args, "Use only the job assigned for this watch.")
        if request.role == "operator" and name in OPERATOR_STAGE_FIELDS:
            lock = continuation._lock(ws.state_dir / continuation.LOCK_FILENAME)
            try:
                recovery = recovery_assignment(
                    session, request.assigned_stage, request.assigned_recovery,
                    request.mandate_digest, name, args, lock)
                if reason := operator_refusal(name, args, recovery):
                    return refuse(name, args, reason)
                result = run(name, replace(session, recovery=recovery), args)
                acted = name == "stage_run" and result.ok and bool(result.job_id)
                return result
            finally:
                if lock:
                    lock.close()
        token = WATCH_CANCEL_EVENT.set(watch if name == "job_cancel" else None)
        try:
            return run(name, session, args)
        finally:
            WATCH_CANCEL_EVENT.reset(token)

    session = replace(ctx, config=config, unattended=True, person=None, recovery=None,
                      page_chars=PAGE_CHARS, tool_scope=scope, actor=request.role)
    try:
        yield replace(request, tools=request.tools or tuple(tools), channel=Channel(),
                      result_limits=request.result_limits or {"page_chars": session.page_chars})
    finally:
        revoked.set()
        with dispatch:
            pass  # The admitted call has now recorded its result.
