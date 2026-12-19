"""Tool profiles: which tools the model is shown (profiles.yaml)."""

from __future__ import annotations

from dataclasses import replace
from functools import cache
from pathlib import Path

import yaml

from myrmidon.core.observation import failed
from myrmidon.core.study_spec import Workflow, workflow, workflows
from myrmidon.core.tool import (
    REGISTRY,
    STEPS,
    RecoveryAssignment,
    ToolContext,
    ToolRegistry,
    ToolSpec,
)
from myrmidon.errors import MyrmidonError
from myrmidon.execution.files import PAGE_CHARS
from myrmidon.orchestration import continuation, pipeline
from myrmidon.orchestration.roles import RoleRequest
from myrmidon.orchestration.spec import pinned_spec

PROFILES_FILE = Path(__file__).parent / "profiles.yaml"
#: shows every tool whose engines are present
ALL = "all"

OPERATOR_STAGE_FIELDS = {
    "stage_prepare": ("stage", "recovery"),
    "stage_run": ("stage", "walltime_min"),
}


#: the entry of profiles.yaml that lists, per profile, those of its tools sent by name
BY_NAME = "by_name"


@cache
def _file() -> dict:
    return yaml.safe_load(PROFILES_FILE.read_text()) or {}


@cache
def profiles() -> dict[str, tuple[str, ...]]:
    data = _file()
    # Before a lead has chosen a workflow, it can start any study. A workflow with
    # a phase of its own still replaces that phase's default in shown().
    names = {}
    for name, tools in data.items():
        if name == BY_NAME:
            continue
        if isinstance(tools, dict):
            held = workflow(tools["workflow"])
            tools = sorted(set().union(*(held.phase_tools or {}).values())) if held else []
        names[name] = tuple(tools)
    names["operator"] = names["critic"] + names["operator"]
    for held in workflows():
        for phase, tools in (held.phase_tools or {}).items():
            for profile in ("study", LEAD_PHASE + phase):
                if profile in names:
                    names[profile] += tuple(sorted(tools.difference(names[profile])))
    return names


def by_name(profile: str) -> frozenset[str]:
    """Those of a profile's tools a session is sent as name and description, without their
    parameters, until it first calls them; none for a profile that lists none."""
    data = _file()
    brief = data.get(BY_NAME, {}).get(profile)
    if brief is None:
        return frozenset()
    # Writing phases introduce additional workflow tools by name, too.
    return frozenset(brief) | frozenset(profiles()[profile]).difference(data[profile])


def shown(profile: str, workflow: Workflow | None = None, *,
          blinded: bool = False) -> set[str] | None:
    """The tool names a profile shows, or None for every tool. A workflow can replace
    the names of any lead phase it declares."""
    if profile == ALL:
        if not blinded:
            return None
        names = {s.name for s in REGISTRY.specs()}
    else:
        known = profiles()
        if profile not in known:
            raise MyrmidonError(f"tool_profile {profile!r}: no such profile; the profiles are "
                                f"{ALL}, " + ", ".join(sorted(known)))
        names = set(known[profile])
        if profile.startswith(LEAD_PHASE) and workflow and workflow.phase_tools is not None:
            phase = profile.removeprefix(LEAD_PHASE)
            names = set(workflow.phase_tools.get(phase, names))
    if blinded:
        names.difference_update(name for name, step in STEPS.items() if step.external)
    return names


#: the profile a workflow's lead is shown in one phase of its work is this, then the phase
LEAD_PHASE = "lead_"


def lead_phases() -> list[str]:
    """The phases of a workflow's lead in the order it works them, one per ``lead_<phase>``
    profile (tools/profiles.yaml)."""
    return [profile.removeprefix(LEAD_PHASE) for profile in profiles()
            if profile.startswith(LEAD_PHASE)]


def phases_showing(name: str, workflow: Workflow | None = None) -> list[str]:
    """The phases in which the workflow's lead is shown ``name``."""
    return [phase for phase in lead_phases() if name in shown(LEAD_PHASE + phase, workflow)]


def exposed(registry: ToolRegistry, engines: dict, profile: str, *,
            operator_dispatch: bool = False, blinded: bool = False) -> list[ToolSpec]:
    """The tools the model is shown: those the profile shows whose engines are present."""
    names = shown(profile, blinded=blinded)
    if profile == "operator" and not operator_dispatch:
        names -= OPERATOR_STAGE_FIELDS.keys()
    available = registry.available(engines)
    return available if names is None else [s for s in available if s.name in names]


def tool_schemas(registry: ToolRegistry, engines: dict, profile: str, *,
                 blinded: bool = False) -> list[dict]:
    """OpenAI-style tool definitions from the same specs the MCP server shows: the
    profile's tools whose engines are present on this machine."""
    specs = exposed(registry, engines, profile, operator_dispatch=True, blinded=blinded)
    schemas = [
        {
            "type": "function",
            "function": {
                "name": spec.name,
                "description": spec.description,
                "parameters": spec.params_model.model_json_schema(),
            },
        }
        for spec in specs
    ]
    if profile == "operator":
        for schema in schemas:
            fn = schema["function"]
            if (allowed := OPERATOR_STAGE_FIELDS.get(fn["name"])) is None:
                continue
            params = fn["parameters"]
            fields = params["properties"]
            params["properties"] = {name: fields[name] for name in allowed}
            params["additionalProperties"] = False
            if fn["name"] == "stage_prepare":
                params["properties"]["recovery"] = {"type": "boolean", "const": True}
                params["required"] = [*allowed]
                fn["description"] = "Prepare verified inputs for the assigned watch-stopped stage."
            else:
                fn["description"] = "Run the assigned stopped stage once under its mandate."
    return schemas


def recovery_assignment(ctx, stage, submission, mandate_digest, name, args, lock):
    """The existing recovery authority is valid only while its lock is held."""
    if not (lock and stage and submission and mandate_digest):
        return None

    def check() -> str:
        if lock.closed:
            return "recovery requires the assigned lock to be held"
        return pipeline.operator_blocker(
            ctx, mandate_digest, stage, submission, preparing=name == "stage_prepare",
            walltime_min=args.get("walltime_min"))

    return RecoveryAssignment(stage, submission, mandate_digest, check)


def operator_refusal(name, args, assignment):
    if not isinstance(args, dict):
        return "tool arguments must be an object"
    if name == "study_open" and args.get("path"):
        return "read the assigned study with an empty path"
    if name == "decision_record" and args.get("by", "model") != "model":
        return "record only the operator's own decision"
    if name in OPERATOR_STAGE_FIELDS:
        if (assignment is None or args.get("stage") != assignment.stage
                or args.keys() - set(OPERATOR_STAGE_FIELDS[name])):
            return "use only the authorized arguments for the assigned stopped stage"
        if name == "stage_prepare" and args.get("recovery") is not True:
            return "the assigned preparation requires recovery=true"
        return assignment.check()
    return ""


def tool_session(ctx: ToolContext, request: RoleRequest) -> RoleRequest:
    """Offer the registered profile to a runner calling the study in process."""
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

    class Channel:
        def __init__(self):
            self.provenance_ids = []

        def call(self, name: str, arguments: dict):
            result = self._dispatch(name, arguments)
            if result.provenance_id:
                self.provenance_ids.append(result.provenance_id)
            return result

        def _dispatch(self, name, arguments):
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

    return replace(request, tools=tuple(tools), channel=Channel(),
                   result_limits={"page_chars": session.page_chars})
