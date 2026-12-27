"""Serve one unattended tool channel for the duration of a role assignment."""

import hashlib
import json
import re
from collections.abc import Collection
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import replace
from threading import Event, RLock
from typing import Literal

from pydantic import BaseModel, ValidationError

from myrmidon.core.observation import Observation, ToolError
from myrmidon.core.observation import refused as denied
from myrmidon.core.study_spec import workflow
from myrmidon.core.tool import REGISTRY, ToolContext, lenient
from myrmidon.core.validation import Precondition
from myrmidon.execution.files import PAGE_CHARS
from myrmidon.execution.jobs import WATCH_CANCEL_EVENT
from myrmidon.orchestration import continuation, roles
from myrmidon.orchestration.roles import RoleRequest
from myrmidon.orchestration.spec import pinned_spec
from myrmidon.server.relay import advances, repeated_refusals
from myrmidon.tools import register_all
from myrmidon.tools.profiles import (
    LEAD_PHASE,
    OPERATOR_STAGE_FIELDS,
    brief,
    operator_refusal,
    recovery_assignment,
    shown,
    tool_schemas,
)

PERSON_ACTIONS = frozenset({"approve", "mandate_approve", "allowance", "allowance_approve",
                            "answer", "inbox_answer"})
OFFERED_ONLY = "Use a tool offered for your role on the assigned study."
PERSON_ONLY = "Only the researcher can perform this action."
SCHEMA_REMINDER = ('To see the schema already delivered in this assignment, call '
                   'catalog_lookup with kind="schema" and the tool name as query.')
#: what a tool given in outline states after its description
OUTLINE_NOTE = ' Fields in outline; catalog_lookup(kind="schema", query="{name}") explains them.'
#: what a tool given by name states after its purpose
NAMED_NOTE = ' Fields: catalog_lookup(kind="schema").'
#: the end of a description's first sentence, its purpose
_SENTENCE = re.compile(r"(?<!e\.g\.)(?<!i\.e\.)(?<=[.!?])\s+")
LAB_LEVEL_TOOLS = frozenset({"study_list", "study_attention", "study_create"})


def role_skills(config, role: str) -> tuple[str, ...] | None:
    """The skills the settings give a role; None where they list none."""
    held = config.roles.get(role)
    return None if held is None or held.skills is None else tuple(held.skills)


def _unconditional_refusals(request: RoleRequest) -> frozenset[str]:
    """Tools unavailable regardless of the arguments supplied for this assignment."""
    refused = LAB_LEVEL_TOOLS | PERSON_ACTIONS
    return refused if request.watch_event else refused | {"job_cancel"}


class _SchemaLookup(BaseModel, extra="forbid"):
    kind: Literal["schema"]
    query: str


def _complex_schema(schema: dict | bool | None) -> bool:
    return isinstance(schema, dict) and (
        schema.get("type") in ("object", "array")
        or bool(schema.keys() & {"anyOf", "oneOf", "$ref"}))


def _used_definitions(schema: dict, definitions: dict) -> dict:
    """Retain the definitions reachable from the presented schema."""
    used = {}

    def visit(value):
        if isinstance(value, dict):
            if ref := value.get("$ref"):
                key = ref.rsplit("/", 1)[-1]
                if key not in used:
                    used[key] = definitions[key]
                    visit(used[key])
            for child in value.values():
                visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)

    visit(schema)
    return used


def _parameters(name: str, full: dict) -> dict:
    """Defer container structure only when the lookup hint costs less than it saves."""
    shown = deepcopy(full)
    definitions = shown.pop("$defs", {})
    fields = shown["properties"]
    sentence = f'For the full structure, call catalog_lookup(kind="schema", query="{name}").'
    deferred = []
    for key, field in fields.items():
        for branch in field.get("anyOf", [field]):
            if ref := branch.get("$ref"):
                target = definitions[ref.rsplit("/", 1)[-1]]
                if target.get("type") in ("array", "object"):
                    del branch["$ref"]
                    for attr in ("type", "enum", "const"):
                        if attr in target:
                            branch[attr] = target[attr]
            if branch.get("type") in ("array", "object"):
                for attr in ("items", "additionalProperties"):
                    if _complex_schema(branch.get(attr)):
                        del branch[attr]
                # Preserve the shape when a retained map constraint applies to other keys.
                if "properties" in branch and "additionalProperties" not in branch:
                    branch.pop("properties")
                    branch.pop("required", None)
        if field != full["properties"][key]:
            field["description"] = " ".join(filter(None, [field.get("description"), sentence]))
            deferred.append(key)

    def with_definitions():
        used = _used_definitions(shown, definitions)
        return {**shown, "$defs": used} if used else shown.copy()

    # Try restoring fields along with their referenced definitions. A restored definition
    # can also make another field cheaper to retain, so repeat until no restoration saves space.
    size = len(json.dumps(with_definitions()))
    while deferred:
        restored = []
        for key in deferred:
            field = fields[key]
            fields[key] = full["properties"][key]
            candidate_size = len(json.dumps(with_definitions()))
            if candidate_size <= size:
                size = candidate_size
                restored.append(key)
            else:
                fields[key] = field
        if not restored:
            break
        deferred = [key for key in deferred if key not in restored]
    return deepcopy(with_definitions()) if size < len(json.dumps(full)) else deepcopy(full)


def _outline(full: dict) -> dict:
    """The parameters of a tool as each field's name, type and choices. What a field means,
    its default, its bounds and the structure within it are in the full schema."""
    definitions = full.get("$defs", {})

    def shape(field: dict) -> dict:
        if ref := field.get("$ref"):
            field = definitions[ref.rsplit("/", 1)[-1]]
        kept = {key: field[key] for key in ("type", "enum", "const") if key in field}
        items = field.get("items")
        if isinstance(items, dict) and not _complex_schema(items):
            kept["items"] = shape(items)
        branches = [shape(b) for b in field.get("anyOf", ()) if b.get("type") != "null"]
        if len(branches) == 1:
            return branches[0]
        return {**kept, "anyOf": branches} if branches else kept

    return {"type": "object",
            "properties": {key: shape(field) for key, field in full["properties"].items()},
            **({"required": full["required"]} if full.get("required") else {})}


def _catalogue(offered: dict[str, dict], outlines: Collection[str] = (),
               named: Collection[str] = ()) -> tuple[dict, ...]:
    """Keep the original definitions separate from the runner's mutable copies. Those of
    ``outlines`` and ``named`` are given so where that is shorter; a call is read by the full
    parameters either way."""
    entries = []
    for name, function in sorted(offered.items()):
        full = function["parameters"]
        description = function["description"]
        parameters = _parameters(name, full) if "catalog_lookup" in offered else deepcopy(full)
        if name == "catalog_lookup":
            parameters["properties"]["kind"]["enum"].append("schema")
        elif "catalog_lookup" in offered and (name in named or name in outlines):
            if name in named:
                short = {"type": "object", "properties": {}}
                said = _SENTENCE.split(description, maxsplit=1)[0] + NAMED_NOTE
            else:
                short, said = _outline(full), description + OUTLINE_NOTE.format(name=name)
            if len(json.dumps(short)) + len(said) < len(json.dumps(parameters)) + len(description):
                parameters, description = short, said
        entries.append({"type": "function", "function": {
            **function, "description": description, "parameters": parameters}})
    return tuple(entries)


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


class _Gaps:
    """What an assignment asked for and could not have: a refused call, one of a tool the
    role is not given or that does not exist, and a call that fails again for the reason it
    failed before. Failures are counted as the relay's refusal circuit counts them: once
    per turn, since the study last advanced. A gap is a record, and stops nothing."""

    def __init__(self, request: RoleRequest, offered):
        self.request, self.offered = request, offered
        self.since = 0  # the calls of the assignment up to its last advance
        self.calls = 0
        self.failures: list[tuple[int, tuple[str, str]]] = []

    def _turn(self) -> int:
        """The model call that asked; without a metered one, each tool call is its own."""
        return sum(e["kind"] == "relay_reservation"
                   and e["assignment_id"] == self.request.assignment_id
                   for e in self.request.journal.events()) or -self.calls

    def read(self, name: str, result: Observation) -> dict | None:
        """The gap this call leaves, if any."""
        self.calls += 1
        if advances(name, result.kind, result.ok):
            self.since, self.failures = self.calls, []
        code = result.error.code if result.error and not result.ok else ""
        if not code or code == "ASSIGNMENT_REVOKED":
            return None
        key = (name, code)
        self.failures.append((self._turn(), key))
        count = repeated_refusals(self.failures)[key]
        if result.failure == "gate_refused":
            kind = ("refused" if name in self.offered or name in PERSON_ACTIONS else
                    "out_of_role" if REGISTRY.params_model(name) else "unknown_tool")
        elif count > 1:
            kind = "repeated"
        else:
            return None
        return {"kind": kind, "count": count, "since": self.since}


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
    owner = None
    if request.role == "lead":
        pinned = pinned_spec(ctx.workspace)
        owner = workflow(pinned[1].design.kind) if pinned else None
        names = shown(LEAD_PHASE + request.phase, owner)
        tools = [s for s in tools if s["function"]["name"] in names]
    refused = _unconditional_refusals(request)
    offered = {s["function"]["name"]: s["function"] for s in tools
               if s["function"]["name"] not in refused}

    outlines, named = brief(f"{request.role}_{request.phase}", owner)

    gaps = _Gaps(request, offered)
    dispatch = RLock()
    revoked = Event()
    provenance: list[str] = []
    delivered: set[str] = set()
    active = False
    acted = False

    class Channel:
        settled = False

        @property
        def provenance_ids(self):
            return provenance.copy()

        def call(self, name: str, arguments: dict):
            result = REGISTRY.call(name, session, arguments)
            self._note(name, arguments, result)
            return result

        def unavailable(self, name: str, arguments: dict) -> None:
            """Note a call its client turned away itself, of a tool it was not given."""
            if name not in offered:
                finding = Precondition(id="PERSON_ONLY" if name in PERSON_ACTIONS else
                                       "ASSIGNMENT_SCOPE", message=absent(name),
                                       suggestion=OFFERED_ONLY)
                self._note(name, arguments, denied([finding], failure="gate_refused"))

        def _note(self, name: str, arguments: dict, result: Observation) -> None:
            gap = gaps.read(name, result) if request.journal else None
            if request.journal and (not result.ok or request.runner_info):
                recorded = result.model_copy(update=result.recorded_fields)
                details = {}
                if not recorded.ok and recorded.error:
                    error = recorded.error
                    names = error.argument_names or (
                        sorted(arguments) if isinstance(arguments, dict) else [])
                    details["refusal"] = {**error.model_dump(), "argument_names": names}
                if gap:
                    details["gap"] = gap
                data = recorded.model_dump_json().encode()
                request.journal.emit("assignment_tool", assignment_id=request.assignment_id,
                                     name=name, ok=result.ok, provenance_id=result.provenance_id,
                                     result_sha256=hashlib.sha256(data).hexdigest(), **details)

    def absent(name):
        if name in PERSON_ACTIONS:
            return PERSON_ONLY
        return (f"{name} is unavailable for this assignment." if REGISTRY.params_model(name)
                else f"There is no tool named {name}.")

    def refuse(name, args, reason, code="ASSIGNMENT_SCOPE", *, shown=None, **details):
        suggestion = {
            "ASSIGNMENT_REVOKED": "Wait for a new assignment.",
            "PERSON_ONLY": "Ask the researcher to make this decision.",
        }.get(code, OFFERED_ONLY)
        finding = Precondition(id=code, message=reason, suggestion=suggestion,
                               details={**request.binding, **details})
        return REGISTRY.refuse(name, session, args if isinstance(args, dict) else {}, finding,
                               shown=shown)

    def full_schema(name):
        delivered.add(name)
        return deepcopy(offered[name])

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
                if result.failure == "invalid_params" and name in offered:
                    if name in delivered:
                        result.error.hint = f"{result.error.hint}\n{SCHEMA_REMINDER}".lstrip()
                    else:
                        result.tool_schema = full_schema(name)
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
            return refuse(name, args, absent(name))
        if not isinstance(args, dict):
            return refuse(name, {}, "Tool arguments must be an object.")
        if name in {"study_open", "study_status"} and args.get("path"):
            return refuse(name, args, "Read the assigned study with an empty path.")
        if (args.get("by", "model") != "model" or args.get("said")
                or args.keys() & {"actor", "author", "person", "role"}):
            return refuse(name, args, "Record only your own choices as the model.")
        if _outside_study(ws, lenient(REGISTRY.params_model(name), args)):
            return refuse(name, args, "Name only files of the assigned study.")
        if watch and args.get("job_id", watch[0]) != watch[0]:
            return refuse(name, args, "Use only the job assigned for this watch.")
        if name == "catalog_lookup" and args.get("kind") == "schema":
            try:
                lookup = _SchemaLookup.model_validate(args)
            except ValidationError as exc:
                error = ToolError.from_validation(exc)
                return Observation(ok=False, summary=error.message, error=error,
                                   failure="invalid_params")
            target = lookup.query
            if target not in offered:
                choices = sorted(offered)
                example = next((choice for choice in choices if choice != name), name)
                unknown = Precondition(
                    id="UNKNOWN_TOOL", message=f"{target!r} is not an offered tool.",
                    suggestion="Choose an offered tool from " + ", ".join(choices),
                    details=request.binding,
                ).with_call(lookup, kind=lookup.kind, query=example)
                return refuse(name, args, f"{target} is unavailable for this assignment.",
                              shown=unknown)
            return Observation(ok=True, record=False, summary=target,
                               tool_schema=full_schema(target))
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
                      page_chars=PAGE_CHARS, tool_scope=scope, actor=request.role,
                      skills=role_skills(config, request.role))
    channel = Channel()
    try:
        yield replace(request, tools=_catalogue(offered, outlines, named), channel=channel,
                      result_limits=request.result_limits or {"page_chars": session.page_chars})
    finally:
        revoked.set()
        # An admitted action may already have committed. Never replay it on a timeout.
        if dispatch.acquire(timeout=2 * roles.CANCEL_SECONDS):
            channel.settled = True
            dispatch.release()
