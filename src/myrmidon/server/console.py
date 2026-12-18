"""Select the tools for one model session and deliver console answers through the registry."""

import json
from dataclasses import replace

from pydantic import BaseModel, Field, field_serializer
from pydantic_core import to_jsonable_python

from myrmidon.console import ask
from myrmidon.console.contract import shown_arguments
from myrmidon.core.observation import Observation, refused
from myrmidon.core.tool import REGISTRY, ToolContext, ToolRegistry, ToolSpec
from myrmidon.core.validation import decide
from myrmidon.tools.profiles import exposed


class _Request(BaseModel, extra="forbid"):
    def input_files_for_call(self, ctx):
        """Only the requested step resolves and records the files it consumes."""
        return []


class Describe(_Request):
    thing: str = Field(default="session", description="The thing whose actions to list.")


class Command(_Request):
    thing: str = Field(description="A name listed by describe.")
    action: str = Field(description="An action listed for this thing.")
    arguments: dict = Field(default_factory=dict, description="Fields for this action.")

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
    available = {"session"}
    if "script_run" in names:
        available.add("script")

    def command(context, request):
        answer = ask(replace(context, person=None), request.thing, request.action,
                     request.arguments, available=available, **counters)
        data = to_jsonable_python(answer, fallback=dict)
        if request.action == "describe":
            _share_schemas(data["out"]["values"].get("actions", {}))
        event = answer.out.values.get("provenance_id")
        data.update(preserve_data=True, provenance_id=event, record=event is None)
        values = data["out"]["values"]
        if values.get("ok") is False:
            return Observation(ok=False, failure=values["failure"], error=values["error"],
                               summary=answer.out.messages[0], findings=list(answer.out.findings),
                               **data)
        decision = decide(list(answer.out.findings))
        if not decision.allowed:
            return refused([*decision.blocking, *decision.unapproved, *decision.advisory],
                           failure="gate_refused", **data)
        return Observation(ok=True, summary=f"{answer.did.thing} {answer.did.action}",
                           findings=decision.advisory, kind="observe", **data)

    def describe(context, request):
        return command(context, Command(thing=request.thing, action="describe"))

    tools = registry.select(names & {"skill_lookup"})
    tools.register(ToolSpec(
        "command", "Ask a thing to perform an action. Use describe for its arguments, "
        "open actions and reasons other actions are closed.", Command, needs_workspace=False,
        counts_as_work=False), command)
    tools.register(ToolSpec(
        "describe", "List available things and describe one's actions and arguments.",
        Describe, needs_workspace=False, navigation=True), describe)
    return tools, tools.specs()
