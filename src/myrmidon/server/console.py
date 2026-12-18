"""Select the tools for one model session and deliver console answers through the registry."""

import json
import re
from dataclasses import replace
from typing import ClassVar

from pydantic import BaseModel, Field, field_serializer
from pydantic_core import to_jsonable_python

from myrmidon.console import THINGS, ask
from myrmidon.console.contract import shown_arguments
from myrmidon.core.observation import Observation, refused
from myrmidon.core.tool import CALL_RESTRICTED, REGISTRY, ToolContext, ToolRegistry, ToolSpec, books
from myrmidon.core.validation import decide
from myrmidon.orchestration.lab import status_result
from myrmidon.tools.profiles import exposed


class _Request(BaseModel, extra="forbid"):
    @staticmethod
    def preview_only(arguments):
        """Machine reads, including refusals, leave no session, call or delivery record."""
        return arguments.get("thing") == "machine"

    # The answer carries its own access-checked state. A second, unrestricted
    # position read would verify the mandate again, even for a refusal.
    supplies_study_view: ClassVar[bool] = True

    @property
    def unrecorded(self):
        """These reads present their own study state without updating the study."""
        return self.thing in {"status", "stage", "machine"} or (
            self.thing == "design" and getattr(self, "action", "describe") != "do")

    def input_files_for_call(self, ctx):
        """Only the requested step resolves and records the files it consumes."""
        return []


class Describe(_Request):
    thing: str = "session"


class Command(_Request):
    thing: str
    action: str
    arguments: dict = Field(default_factory=dict)

    @classmethod
    def preview_only(cls, arguments):
        return super().preview_only(arguments) or arguments.get("action") in ("check", "preview")

    @field_serializer("arguments")
    def record_arguments(self, arguments):
        return shown_arguments(arguments)


def _share_schemas(actions):
    """Send each argument schema once so the whole form fits in a tool result."""
    references = {}
    for name, action in actions.items():
        if "arguments" in action:
            key = json.dumps(action["arguments"], sort_keys=True)
            if key in references:
                action["arguments"] = {"$ref": references[key]}
            else:
                references[key] = f"#/data/out/values/actions/{name}/arguments"


def _guide(out, unavailable, thing):
    """Keep instructions only for tools offered here. Leave the observed data alone."""
    form = f'command(thing="{thing}", action="describe")' if thing else "describe()"

    def guidance(text, fallback=None):
        if not text:
            return text
        sentences = re.split(r"(?<=\.)\s+", text)
        offered = (s for s in sentences if unavailable.isdisjoint(re.findall(r"\w+", s)))
        return " ".join(offered) or fallback

    out.findings = tuple(f.model_copy(update={
        "message": guidance(f.message, f.means or f.id),
        "suggestion": guidance(f.suggestion, form),
    }) for f in out.findings)
    if error := out.values.get("error"):
        error["message"] = guidance(error["message"], out.findings[0].message)
        error["hint"] = guidance(error.get("hint"), form)
    out.messages = tuple(guidance(m, error["message"] if error else form) for m in out.messages)
    for action in out.values.get("actions", {}).values():
        for prop in action.get("arguments", {}).get("properties", {}).values():
            if isinstance(description := prop.get("description"), str):
                prop["description"] = guidance(description)


def session_tools(ctx: ToolContext, *, registry: ToolRegistry = REGISTRY,
                  profile: str | None = None, phase_tools: set[str] | None = None,
                  counters: dict, operator_dispatch: bool = False,
                  ) -> tuple[ToolRegistry, list[ToolSpec]]:
    """Apply the session's interface within its profile, phase and available engines."""
    specs = exposed(registry, ctx.engines, profile or ctx.config.tool_profile,
                    operator_dispatch=operator_dispatch, blinded=ctx.blinded)
    if phase_tools is not None:
        specs = [s for s in specs if s.name in phase_tools]
    if not ctx.config.session.console:
        return registry, specs

    names = {s.name for s in specs}
    tools = registry.select(names & {"skill_lookup"})
    subjects = (build(ctx) for build in THINGS.values())
    available = {t.name: t for t in subjects if all(s.name in names for s in t.steps)}
    booking = [t.name for t in available.values()
               if "do" in t.opened and (t.delegates_booking or
                                       any(books(registry.get(s.name)) for s in t.steps))]
    forms = [dict(thing=t.name, action=action)
             for t in available.values() for action in t.opened]

    # The supplied registry may itself be a selection of the typed tools.
    restricted = frozenset(s.name for r in (REGISTRY, registry) for s in r.specs()) - names

    def command(context, request):
        token = CALL_RESTRICTED.set(restricted)
        try:
            answer = ask(replace(context, person=None), request.thing, request.action,
                         request.arguments, available=available, **counters)
        finally:
            CALL_RESTRICTED.reset(token)
        _guide(answer.out, unavailable, request.thing if request.thing in available else None)
        data = to_jsonable_python(answer, fallback=dict)
        data["next"]["command"] = forms
        if request.action == "describe":
            _share_schemas(data["out"]["values"].get("actions", {}))
        event = answer.out.values.get("provenance_id")
        data.update(preserve_data=True, provenance_id=event)
        if event is not None:
            data["record"] = False
        values = data["out"]["values"]
        if values.get("ok") is False:
            return Observation(ok=False, failure=values["failure"], error=values["error"],
                               summary=answer.out.messages[0], findings=list(answer.out.findings),
                               **data)
        decision = decide(list(answer.out.findings))
        if not decision.allowed:
            return refused([*decision.blocking, *decision.unapproved, *decision.advisory],
                           failure="gate_refused", **data)
        data.update(summary=f"{answer.did.thing} {answer.did.action}",
                    findings=decision.advisory, kind="observe")
        if request.unrecorded:
            return status_result(**data)
        return Observation(ok=True, **data)

    def describe(context, request):
        return command(context, Command(thing=request.thing, action="describe"))

    actions = ". ".join(f"thing={t.name} action={'|'.join(t.opened)}"
                        for t in available.values())
    spend = f" The do action can book a job for {', '.join(booking)}." if booking else ""
    tools.register(ToolSpec(
        "command", f"{actions}.{spend}", Command,
        needs_workspace=False, expensive=bool(booking), delegates_booking=bool(booking),
        counts_as_work=False), command)
    tools.register(ToolSpec(
        "describe", f"List actions and arguments for thing={'|'.join(available)}.",
        Describe, needs_workspace=False, navigation=True), describe)
    unavailable = {s.name for s in registry.specs()} - {s.name for s in tools.specs()}
    return tools, tools.specs()
