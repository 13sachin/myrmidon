"""A thing offers an action or says why it is closed. Both give an answer."""

import re
import sys
from collections.abc import Callable, Mapping
from contextlib import nullcontext
from dataclasses import dataclass, field
from difflib import get_close_matches
from itertools import islice
from pathlib import Path
from types import MappingProxyType

from pydantic import BaseModel, ValidationError

from myrmidon.core.access import SessionPolicy, visible
from myrmidon.core.artifacts import memory_hashes
from myrmidon.core.tool import Refused, Step, ToolContext
from myrmidon.core.validation import (
    Finding,
    Precondition,
    invalid_fields,
    received_value,
    shown_scalar,
)

STATUS_ROWS = 16

VERBS = frozenset({"show", "describe", "check", "preview", "diff", "explain", "try", "do"})

RESEARCHER_ONLY = dict.fromkeys(("approve", "allowance", "answer"),
                                "Only the researcher can perform this action.")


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

    def view_failed(self):
        self.findings += (Finding(
            id="STUDY_VIEW_FAILED", message="The updated study view is unavailable.",
            suggestion="Inspect the recorded operation before retrying."),)

    @classmethod
    def raised(cls, thing: str, code: str = "RAISED", **values):
        """Keep an unexpected failure inside the answer without exposing a traceback."""
        problem = Precondition(id=code, message=f"The {thing} action could not complete.",
                               suggestion=f"{thing} describe")
        error = dict(code=code, message=problem.message, hint=problem.suggestion)
        return cls(values=dict(ok=False, failure="raised", error=error, **values),
                   messages=(problem.message,), findings=(problem,))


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


_PART = r"""[^\s'"()\[\]{},;`<>]"""
_PATH = re.compile(rf"(?:(?<![\w./#*])|(?<=-[a-zA-Z]))/{_PART}+")
_ANY_PATH = re.compile(rf"(?<!{_PART}){_PART}*/{_PART}+")
_CREDENTIAL = re.compile(r"\b(?:authorization\s*:|bearer\s+|key\s*=)\s*\S", re.I)


def display_value(value, key=""):
    """Withhold the entire value when free text or an assignment carries a credential."""
    if isinstance(value, str) and _CREDENTIAL.search(value):
        return received_value(value, "credential")
    if isinstance(value, str) and "=" in value:
        for part in value.split("=")[:-1]:
            if isinstance(shown_scalar(part + "="), dict):
                return received_value(value, "credential")
    return received_value(value, key)


def _display(arguments, ctx=None, *, show_paths=True):
    """Use study names for paths and withhold environment values wherever repeated."""
    policy = SessionPolicy.of(ctx) if show_paths and ctx and ctx.workspace else None
    env = arguments.get("env")
    hidden = ([v for v in env.values() if isinstance(v, str) and v]
              if isinstance(env, dict) else [])
    alternatives = "|".join(map(re.escape, sorted(hidden, key=len, reverse=True)))
    echoes = re.compile(rf"(?<!\w)(?:{alternatives})(?!\w)") if hidden else None

    def relative(match):
        path = Path(match.group())
        if path == Path(sys.executable):
            return path.name
        if policy and any(root and path.is_relative_to(root)
                          for root in (policy.study, policy.project)) and visible(policy, path):
            return policy.display(path)
        return "<path>"

    def text(value, *, redact=False, full=False):
        value = _PATH.sub(relative, value) if show_paths else _ANY_PATH.sub("<path>", value)
        if redact and echoes:
            value = echoes.sub(lambda m: f"<str length={len(m.group())}>", value)
        if full:
            return value
        bounded = received_value(value)
        return bounded if isinstance(bounded, str) else bounded["preview"] + "…"

    def show(value, path=()):
        if isinstance(value, str):
            # Only the record's own identifiers are structural. A script can return
            # arbitrary data under keys such as "code" and "id".
            identity = path in {("did", "thing"), ("did", "action"),
                                ("out", "error", "code"), ("out", "failure"),
                                ("out", "provenance_id"), ("out", "job_id"),
                                ("state", "event"), ("state", "job_id")}
            if not identity and isinstance(mask := display_value(value), dict) and "type" in mask:
                return mask if path else f"<str length={len(value)}>"
            # Registered schemas keep complete field descriptions and patterns.
            return text(value, redact=not identity, full=path[:2] == ("out", "schema"))
        if isinstance(value, Mapping):
            return {text(k): show(v, (*path, k)) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return type(value)(map(show, value))
        if isinstance(value, Finding):
            fields = {k: show(v) for k, v in vars(value).items() if k != "id"}
            fields["details"] = _bounded(fields["details"])
            return value.model_copy(update=fields)
        return value

    return show


def _bounded(fields):
    return {key: display_value(value, key) for key, value in fields.items()}


def shown_arguments(arguments):
    """The command records the bounded request, leaving the program's inputs intact."""
    return _display(arguments)(_bounded(arguments))


@dataclass(frozen=True)
class Answer:
    did: Did
    out: Out
    state: Mapping
    cost: Cost
    next: Mapping[str, str | None]

    @classmethod
    def present(cls, ctx, did, out, state, cost, steps, *, show_paths=True):
        """Bound the answer after execution, leaving the request and its record intact."""
        show = _display(did.arguments, ctx, show_paths=show_paths)
        request = Did(show(did.thing, ("did", "thing")), show(did.action, ("did", "action")),
                      show(_bounded(did.arguments)), show(did.defaults))
        values = show(out.values, ("out",))
        # Status tables hold identifiers, including the keys of dependency maps.
        # Keep whole entries and count the ones beyond the displayed rows.
        if did.thing == "status" and did.action == "show":
            more = {}
            for key, value in values.items():
                if isinstance(value, (list, dict)) and len(value) > STATUS_ROWS:
                    more[key] = len(value) - STATUS_ROWS
                    values[key] = (value[:STATUS_ROWS] if isinstance(value, list)
                                   else dict(islice(value.items(), STATUS_ROWS)))
            if more:
                values["more"] = more
        else:
            for key, value in values.items():
                if did.thing == "design" and did.action == "describe" and key == "schema":
                    continue
                if did.thing == "stage" and key == "parameters":
                    continue
                if did.thing == "machine" and key == "partitions":
                    continue
                if did.thing == "design" and key in {"stages", "defaults", "origins"}:
                    continue
                if key not in {"actions", "ceilings", "configured", "error"}:
                    values[key] = received_value(value, key)
        result = Out(values, show(out.units), show(out.messages), show(out.files),
                     show(out.findings))
        return cls(request, result, _snapshot(show(state, ("state",))), cost,
                   _snapshot(show(steps)))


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
    partial: Callable[[dict, list], tuple[Finding, ...]] | None = None

    def parse(self, thing, verb, arguments):
        try:
            return self.arguments.model_validate(arguments, strict=True, extra="forbid")
        except ValidationError as error:
            issues = error.errors()
            problems = list(invalid_fields(
                self.arguments, issues, action=f"{thing} {verb}",
                describe=f"{thing} describe"))
            if self.partial:
                problems.extend(self.partial(arguments, issues))
            raise Refused(problems) from error

    def describe(self) -> dict:
        return {"description": self.description, "arguments": form(self.arguments),
                "rules": self.rules}


def form(model: type[BaseModel]) -> dict:
    """Preserve the model's schema and mark every unwritten field description."""
    schema = model.model_json_schema()
    for section in (schema, *schema.get("$defs", {}).values()):
        for prop in section.get("properties", {}).values():
            prop.setdefault("description", None)
    return schema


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
    details: dict | Callable[[], dict] = field(default_factory=dict)
    read_state: Callable[[Out], dict] | None = None
    steps: tuple[Step, ...] = ()
    delegates_booking: bool = False
    show_paths: bool = True

    @property
    def opened(self):
        return sorted(k for k, v in self.actions.items() if isinstance(v, Action))

    def __post_init__(self):
        self.actions.setdefault("describe", Action(
            "List actions and their arguments.", self._describe, valid={}, refused={"verb": ""}))
        closed = f"{self.name} offers only {', '.join(self.opened)}."
        self.actions.update(dict.fromkeys(VERBS - self.actions.keys(), closed))

    def _describe(self, _) -> Out:
        details = self.details() if callable(self.details) else self.details
        return Out(values=dict(details))

    def _actions(self):
        return {
            name: ({"closed": action, "who": "researcher"} if name in RESEARCHER_ONLY
                   else {"closed": action} if isinstance(action, str) else action.describe())
            for name, action in self.actions.items()
        }

    def ask(self, verb: str, /, **arguments) -> Answer:
        did = Did(self.name, verb, arguments)
        with memory_hashes() if verb in ("check", "preview") else nullcontext():
            out = self._dispatch(did)
        try:
            if self.read_state:
                self.state = self.read_state(out)
            cost = self.read_cost(verb, out) if self.read_cost else Cost()
            return Answer.present(self.ctx, did, out, self.state, cost, self._next(),
                                  show_paths=self.show_paths)
        except Exception:
            if out.values.get("provenance_id"):
                out.view_failed()
            else:
                out = Out.raised(self.name)
            return Answer.present(None, did, out, {}, Cost(core_h_left="unknown"), self._next(),
                                  show_paths=False)

    def _next(self):
        return {name: action if isinstance(action, str) else None
                for name, action in self.actions.items()}

    def _dispatch(self, did: Did) -> Out:
        verb = did.action
        action = self.actions.get(verb, f"Unknown action {verb!r}.")
        try:
            if isinstance(action, str):
                opened = self.opened
                near = get_close_matches(verb, opened, n=1, cutoff=0)
                raise Refused([Precondition(
                    id="ACTION_CLOSED", message=action,
                    means=f"{self.name} cannot perform {verb!r}.",
                    details=dict(received=verb, expected=opened, nearest=near[0],
                                 **({"who": "researcher"} if verb in RESEARCHER_ONLY else {})),
                    suggestion=f"{self.name} describe")])
            args = action.parse(self.name, verb, did.arguments)
            defaults = dict(_defaults(args))
            sized = getattr(args, "sized", None)
            resolved = args.model_dump(mode="json")
            if callable(sized):
                args = sized(self.ctx)
                before, resolved = resolved, args.model_dump(mode="json")
                defaults.update(_defaults(args))
                defaults.update({key: sized.__qualname__ for key, value in resolved.items()
                                 if key not in before or before[key] != value})
            did.arguments, did.defaults = resolved, defaults
            out = action.run(args)
            if verb == "describe":
                out.values["actions"] = self._actions()
            return out
        except Refused as error:
            return Out(findings=tuple(error.findings))
        except Exception:
            return Out.raised(self.name)
