"""A thing offers an action or says why it is closed. Both give an answer."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from difflib import get_close_matches
from types import MappingProxyType

from pydantic import BaseModel, ValidationError

from myrmidon.core.tool import Refused, ToolContext, keys_at
from myrmidon.core.validation import Finding, Precondition

VERBS = frozenset({"show", "describe", "check", "preview", "diff", "explain", "try", "do"})


@dataclass
class Did:
    thing: str
    action: str
    arguments: dict
    defaults: dict[str, str] = field(default_factory=dict)


@dataclass
class Out:
    values: dict = field(default_factory=dict)
    units: dict[str, str] = field(default_factory=dict)
    messages: tuple[str, ...] = ()
    files: tuple[str, ...] = ()
    findings: tuple[Finding, ...] = ()


@dataclass
class Cost:
    core_h_spent: float | str = "not applicable"
    core_h_left: float | str = "not applicable"
    tokens_spent: int | str = "not applicable"
    tokens_left: dict[str, int | str] | str = "not applicable"


def _snapshot(value):
    """Freeze the mappings and sequences of a state as it stands at return."""
    if isinstance(value, BaseModel):
        value = value.model_dump(mode="json")
    if isinstance(value, Mapping):
        return MappingProxyType({key: _snapshot(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(map(_snapshot, value))
    if isinstance(value, set):
        return frozenset(map(_snapshot, value))
    return value


@dataclass(frozen=True)
class Answer:
    did: Did
    out: Out
    state: Mapping
    cost: Cost
    next: Mapping[str, str | None]


class NoArguments(BaseModel, extra="forbid"):
    pass


@dataclass
class Action:
    description: str
    run: Callable[[BaseModel], Out]
    arguments: type[BaseModel] = NoArguments
    rules: tuple[str, ...] = ()
    valid: dict = field(kw_only=True)
    refused: dict = field(kw_only=True)

    def describe(self) -> dict:
        schema = self.arguments.model_json_schema()
        for model in (schema, *schema.get("$defs", {}).values()):
            for prop in model.get("properties", {}).values():
                prop.setdefault("description", None)
        return {"description": self.description, "arguments": schema, "rules": self.rules}


def _defaults(value, path=""):
    """Match each omitted field to the model that supplied it, even inside a list."""
    if isinstance(value, BaseModel):
        for name in type(value).model_fields:
            if name not in value.model_fields_set:
                yield path + name, f"{type(value).__name__}.{name}"
            yield from _defaults(getattr(value, name), path + name + ".")
    elif isinstance(value, (list, tuple, dict)):
        for key, item in (value.items() if isinstance(value, dict) else enumerate(value)):
            yield from _defaults(item, f"{path}{key}.")


@dataclass
class Thing:
    name: str
    actions: dict[str, Action | str]
    state: dict
    ctx: ToolContext
    read_cost: Callable[[str, Out], Cost] | None = None
    details: dict = field(default_factory=dict)

    def __post_init__(self):
        self.actions["describe"] = Action(
            "List actions and their arguments.", self._describe, valid={}, refused={"verb": ""})

    def _describe(self, _) -> Out:
        return Out(values={**self.details, "actions": {
            name: {"closed": action} if isinstance(action, str) else action.describe()
            for name, action in self.actions.items()
        }})

    def _invalid(self, verb, model, issue):
        loc = issue["loc"]
        suggestion = f"{self.name} describe"
        if issue["type"] == "extra_forbidden" and loc:
            near = get_close_matches(str(loc[-1]), keys_at(model, loc[:-1]), n=1, cutoff=0)
            if near:
                key = ".".join(map(str, (*loc[:-1], near[0])))
                suggestion = f"{self.name} {verb} {key}"
        return Precondition(id="INVALID_ARGUMENT", message=issue["msg"], suggestion=suggestion,
                            needs=[".".join(map(str, loc))] if loc else None)

    def ask(self, verb: str, /, **arguments) -> Answer:
        action = self.actions.get(verb, f"Unknown action {verb!r}.")
        did = Did(self.name, verb, arguments)
        try:
            if isinstance(action, str):
                raise Refused([Precondition(
                    id="ACTION_CLOSED", message=action, suggestion=f"{self.name} describe")])
            args = action.arguments.model_validate(arguments, strict=True, extra="forbid")
            defaults = dict(_defaults(args))
            sized = getattr(args, "sized", None)
            resolved = args.model_dump(mode="json")
            if callable(sized):
                args = sized(self.ctx)
                before, resolved = resolved, args.model_dump(mode="json")
                defaults.update(_defaults(args))
                defaults.update({key: sized.__qualname__ for key, value in resolved.items()
                                 if key not in before or before[key] != value})
            did = Did(self.name, verb, resolved, defaults)
            out = action.run(args)
        except Refused as error:
            out = Out(findings=tuple(error.findings))
        except ValidationError as error:
            out = Out(findings=tuple(self._invalid(verb, action.arguments, issue)
                                     for issue in error.errors()))
        cost = self.read_cost(verb, out) if self.read_cost else Cost()
        steps = {name: action if isinstance(action, str) else None
                 for name, action in self.actions.items()}
        return Answer(did, out, _snapshot(self.state), cost, _snapshot(steps))
