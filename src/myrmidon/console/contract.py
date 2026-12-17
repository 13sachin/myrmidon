"""A thing offers an action or says why it is closed. Both give an answer."""

from collections.abc import Callable
from dataclasses import dataclass, field

from pydantic import BaseModel, ValidationError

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


@dataclass
class Answer:
    did: Did
    out: Out
    state: dict
    cost: Cost
    next: dict[str, str | None]


class NoArguments(BaseModel, extra="forbid"):
    pass


@dataclass
class Action:
    description: str
    run: Callable[[BaseModel], Out]
    arguments: type[BaseModel] = NoArguments
    rules: tuple[str, ...] = ()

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
    read_cost: Callable[[str, Out], Cost] | None = None
    details: dict = field(default_factory=dict)

    def __post_init__(self):
        self.actions["describe"] = Action("List actions and their arguments.", self._describe)

    def _describe(self, _) -> Out:
        return Out(values={**self.details, "actions": {
            name: {"closed": action} if isinstance(action, str) else action.describe()
            for name, action in self.actions.items()
        }})

    def ask(self, verb: str, **arguments) -> Answer:
        steps = {name: action if isinstance(action, str) else None
                 for name, action in self.actions.items()}
        action = self.actions.get(verb, f"Unknown action {verb!r}.")
        did = Did(self.name, verb, arguments)
        if isinstance(action, str):
            out = Out(findings=(Precondition(
                id="ACTION_CLOSED", message=action, suggestion=f"{self.name} describe"),))
        else:
            try:
                args = action.arguments.model_validate(arguments)
            except ValidationError as error:
                out = Out(findings=tuple(Precondition(
                    id="INVALID_ARGUMENT", message=issue["msg"], suggestion=f"{self.name} describe",
                    needs=[".".join(map(str, issue["loc"]))] if issue["loc"] else None,
                ) for issue in error.errors()))
            else:
                did = Did(self.name, verb, args.model_dump(mode="json"), dict(_defaults(args)))
                out = action.run(args)
        cost = self.read_cost(verb, out) if self.read_cost else Cost()
        return Answer(did, out, self.state, cost, steps)
