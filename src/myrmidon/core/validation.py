"""Findings, and the gate's decision over them.

A finding is one of three kinds, by its class:

- ``Finding``: information — what an engine's check noticed, what the harness assumed, what
  it did, what the model decided on its own knowledge. Recorded on the observation and in the
  ledger, shown in the report and the approval view; the call runs.
- ``Precondition``: the call cannot run as made — a missing input, a value it cannot read,
  the rare physics a silent engine would get wrong. It says what is missing or wrong and
  ``needs`` names the parameters any one of which resolves it; it is the call's error.
- ``Theirs``: a person's decision — the spend outside an approved mandate, an act that is
  theirs. A model's call is refused; a person's at the terminal (``ToolContext.person``)
  accepts it. A caller never acknowledges one.

``severity`` (``info``, ``block``, ``warn``) names the kind in a record a reader matches on.
"""

from __future__ import annotations

import json
import re
from difflib import get_close_matches
from typing import Annotated, Any, ClassVar, Literal, get_args

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    computed_field,
    field_validator,
)

Severity = Literal["block", "warn", "info"]


_PRIVATE = re.compile(
    r"(?:^|_)env(?:ironment)?(?:_|$)|secret|token|pass(?:word|wd|phrase)|pwd|credential|"
    r"auth|cookie|bearer|"
    r"(?:api|access|private|signing)[_. -]?key|^key$", re.I)
_RECEIVED_LIMIT = 512


def received_value(value, key=""):
    """Keep small values intact. Never sample a credential or an environment."""
    if _PRIVATE.search(key):
        length = len(value) if hasattr(value, "__len__") else len(str(value))
        return {"type": type(value).__name__, "length": length}
    if isinstance(value, str) and len(value) > _RECEIVED_LIMIT:
        return {"length": len(value), "preview": value[:_RECEIVED_LIMIT]}
    if isinstance(value, (dict, list, tuple)):
        if len(value) <= _RECEIVED_LIMIT:
            shown = ({k: received_value(v, str(k)) for k, v in value.items()}
                     if isinstance(value, dict) else [received_value(v) for v in value])
            if len(json.dumps(shown, default=str)) <= 2 * _RECEIVED_LIMIT:
                return shown
        return {"type": type(value).__name__, "length": len(value)}
    return value


def shown_scalar(value):
    """Apply the same credential rule to a scalar assignment as to a mapping entry."""
    if isinstance(value, str) and "=" in value:
        key = value.partition("=")[0].strip()
        if _PRIVATE.search(key):
            return received_value(value, key)
    return value


class Finding(BaseModel):
    # a field it does not define — a `severity` among them — is an error, not dropped
    model_config = ConfigDict(extra="forbid")
    #: the kind, by class; `severity` names it in a record
    kind: ClassVar[Severity] = "info"

    id: str  # stable, SCREAMING_SNAKE, e.g. "QM_CELL_NO_VACUUM"
    message: str  # what it sees, with the values
    means: str | None = None  # what that means for the physics or the run
    assumption: str | None = None  # what would be silently assumed, spelled out
    suggestion: str | None = None  # the call that changes the outcome
    sources: list[str] = Field(default_factory=list)  # where the knowledge comes from
    # parameters any one of which, given, resolves the finding
    needs: list[str] | None = None
    details: dict = Field(default_factory=dict)  # structured evidence behind the finding

    @field_validator("details")
    @classmethod
    def _bound_received(cls, details):
        if "received" in details:
            path = str(details.get("field", "")).split(".")
            private = next((p for p in path if _PRIVATE.search(p)), "")
            details["received"] = received_value(details["received"], private)
        return details

    @computed_field
    @property
    def severity(self) -> Severity:
        return self.kind

    @classmethod
    def read(cls, data):
        """A finding read back from a record, as the kind its ``severity`` names."""
        if isinstance(data, Finding):
            return data
        data = dict(data)
        data.pop("holds_claims", None)  # a mark older records carry; no finding holds claims
        kinds = {"block": Precondition, "warn": Theirs, "info": Finding, "": Finding}
        return kinds[data.pop("severity", "")].model_validate(data)


class Precondition(Finding):
    """The call cannot run as made."""

    kind: ClassVar[Severity] = "block"


class Theirs(Finding):
    """A person's to accept."""

    kind: ClassVar[Severity] = "warn"


class Check(BaseModel):
    """One finding a check can raise, as knowledge a reviewer audits: its id, where it was
    learned (a fixture of what an engine did, or the manual that says so), the fixture's
    SHA-256 when its first source is one, whether the call stops on it, and whether a
    researcher's decision may accept it."""

    model_config = ConfigDict(frozen=True)

    id: str
    sources: tuple[str, ...]
    sha256: str = ""
    stops: bool = False
    #: a researcher's decision targeting this id accepts the finding for the evidence its
    #: keys state (``mandate.decisions``), as no caller's acknowledgement can
    decided: bool = False

    def finding(self, message: str, *, means: str = "", suggestion: str = "",
                assumption: str = "") -> Finding:
        return (Precondition if self.stops else Finding)(
            id=self.id, message=message, means=means or None, suggestion=suggestion or None,
            assumption=assumption or None, sources=list(self.sources))


class GateDecision(BaseModel):
    """Outcome of running a gate against the study's approvals."""

    allowed: bool
    blocking: list[Finding]  # block-severity: the call is wrong as made
    unapproved: list[Finding]  # warn-severity with no approval and no person
    approved: list[str]  # warn-severity ids an approval or the person accepted
    advisory: list[Finding]  # info-severity, never refuse


def decide(warnings: list[Finding], person: bool = False) -> GateDecision:
    blocking = [w for w in warnings if w.severity == "block"]
    warns = [w for w in warnings if w.severity == "warn"]
    advisory = [w for w in warnings if w.severity == "info"]
    accepted = {w.id for w in warns} if person else set()
    unapproved = [w for w in warns if w.id not in accepted]
    return GateDecision(
        allowed=not blocking and not unapproved,
        blocking=blocking,
        unapproved=unapproved,
        approved=sorted({w.id for w in warns if w.id in accepted}),
        advisory=advisory,
    )


#: the stage fields whose value is a list: a lock of nothing on one is the empty list
LIST_FIELDS = ("restraints",)


def _locks(value: Any) -> Any:
    """Locks as written, a lock of nothing (None) on a list field read as the empty list."""
    if not isinstance(value, dict):
        return value
    return {path: [] if c is None and path.rpartition(".")[2] in LIST_FIELDS else c
            for path, c in value.items()}


#: what a decision, a proposal or a settlement locks, by stage-field path
Locks = Annotated[dict[str, Any], BeforeValidator(_locks)]


class Explanation(Precondition):
    """Repair evidence for a caller. The event keeps the original finding, if any."""

    original: Precondition | None = Field(default=None, exclude=True)

    @classmethod
    def of(cls, original: Precondition | Theirs, means: str, *, repair: str = "", **details):
        fields = original.model_dump(exclude={"severity"})
        if repair:
            fields["suggestion"] = repair
        elif not original.suggestion and original.needs:
            fields["suggestion"] = f"set {' or '.join(original.needs)}"
        model = ApprovalExplanation if isinstance(original, Theirs) else cls
        return model(**fields | dict(means=means, details={**original.details, **details}),
                     original=original)


class ApprovalExplanation(Theirs):
    """The evidence for a decision that remains the researcher's."""

    original: Theirs = Field(exclude=True)


Explained = Explanation | ApprovalExplanation


def schema_example(schema, definitions):
    """A small instance of the field's JSON schema, including required children."""
    for key in ("const", "default"):
        if schema.get(key) is not None:
            return schema[key]
    for key in ("examples", "enum"):
        if schema.get(key):
            return schema[key][0]
    if "$ref" in schema:
        return schema_example(definitions[schema["$ref"].split("/")[-1]], definitions)
    choices = schema.get("anyOf") or schema.get("oneOf")
    if choices:
        return schema_example(choices[0], definitions)
    kind = schema.get("type")
    if kind == "object":
        return {key: schema_example(schema["properties"][key], definitions)
                for key in schema.get("required", ())}
    if kind == "array":
        if "prefixItems" in schema:
            return [schema_example(item, definitions) for item in schema["prefixItems"]]
        return [schema_example(schema.get("items", {}), definitions)
                for _ in range(schema.get("minItems", 0))]
    if kind == "string":
        pattern = schema.get("pattern", "")
        if pattern.startswith("^(") and pattern.endswith(")$"):
            return pattern[2:-2].split("|")[0]
        return "x" * max(1, schema.get("minLength", 1))
    if kind in ("integer", "number"):
        low = schema.get("minimum", 0)
        if "exclusiveMinimum" in schema:
            low = schema["exclusiveMinimum"] + 1
        if "exclusiveMaximum" in schema and low >= schema["exclusiveMaximum"]:
            low = (schema.get("exclusiveMinimum", 0) + schema["exclusiveMaximum"]) / 2
        return min(low, schema.get("maximum", low))
    if kind == "boolean":
        return False
    return None


def _models_in(annotation) -> list[type[BaseModel]]:
    """Every model an annotation admits, at any depth of its unions and containers."""
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return [annotation]
    return [m for arg in get_args(annotation) for m in _models_in(arg)]


def _model_at(model: type[BaseModel], loc: tuple) -> type[BaseModel] | None:
    """Follow field names and discriminated union tags past list positions."""
    models = [model]
    for part in loc:
        if isinstance(part, int):
            continue
        fields = [m.model_fields[part] for m in models if part in m.model_fields]
        models = ([m for f in fields for m in _models_in(f.annotation)] if fields else
                  [m for m in models if any(part in get_args(f.annotation)
                                            for f in m.model_fields.values())])
    return models[0] if len(models) == 1 else None


def keys_at(model: type[BaseModel], loc: tuple) -> list[str]:
    parent = _model_at(model, loc)
    return list(parent.model_fields) if parent else []


def invalid_fields(request: type[BaseModel] | dict, issues: list, *,
                   action: str, describe: str = ""):
    """Explain each rejected value against the schema that read the request."""
    schema = request if isinstance(request, dict) else request.model_json_schema()

    def expand(node):
        if "$ref" not in node:
            return node
        target = definitions[node["$ref"].split("/")[-1]]
        return {**target, "examples": node["examples"]} if "examples" in node else target

    for issue in issues:
        loc = issue["loc"]
        field = ".".join(map(str, loc))
        node, path = schema, loc
        # A nested model can be published as a string while its validator reads
        # an object. Ask the owner of the rejected field for its own schema.
        if len(loc) > 1 and not isinstance(request, dict) and isinstance(loc[-1], str):
            owner = _model_at(request, loc[:-1])
            if owner and (loc[-1] in owner.model_fields or issue["type"] == "extra_forbidden"):
                node, path = owner.model_json_schema(), loc[-1:]
        definitions = node.get("$defs", {})
        nearest = None
        for i, part in enumerate(path):
            node = expand(node)
            options = [expand(o) for o in node.get("anyOf") or node.get("oneOf") or [node]]
            tag = node.get("discriminator", {}).get("mapping", {}).get(part)
            if tag:
                node = expand({"$ref": tag})
                continue
            if isinstance(part, int):
                array = next((o for o in options if o.get("type") == "array"), {})
                items = array.get("prefixItems", [])
                node = items[part] if part < len(items) else array.get("items", {})
                continue
            parent = next((o for o in options if part in o.get("properties", {})), options[0])
            props = parent.get("properties", {})
            if issue["type"] == "extra_forbidden" and i == len(path) - 1:
                near = get_close_matches(part, props, n=1, cutoff=0)
                nearest = near[0] if near else None
                node = props[nearest] if nearest else parent
            elif part in props:
                node = props[part]
            elif parent.get("patternProperties"):
                node = next((child for pattern, child in parent["patternProperties"].items()
                             if re.search(pattern, part)), parent)
            elif isinstance(parent.get("additionalProperties"), dict):
                node = parent["additionalProperties"]
            else:  # a branch label in a union's validation path
                primitive = {"float": "number", "int": "integer", "str": "string",
                             "bool": "boolean", "list": "array", "dict": "object"}
                kind = primitive.get(part.split("[")[0], part)
                node = next((o for o in options if o.get("title") == part
                             or o.get("type") == kind), parent)
        expected = expand(node)
        details = dict(field=field or "$", expected=expected,
                       received="missing" if issue["type"] == "missing" else issue["input"],
                       example=schema_example(expected, definitions))
        if describe:
            details["received"] = shown_scalar(details["received"])
            # An optional section can require a choice once present, even with no
            # individually required children. Prefer its declared default to an empty form.
            if details["example"] == {} and "default" in expected:
                details["example"] = expected["default"]
        suggestion = describe or f"Correct {field or 'the request'} and retry {action}."
        if nearest:
            details["nearest"] = nearest
            key = ".".join(map(str, (*loc[:-1], nearest)))
            suggestion = f"{action} {key}"
        elif (issue["type"] != "missing" and isinstance(details["received"], str)
              and len(details["received"]) <= _RECEIVED_LIMIT
              and not any(_PRIVATE.search(str(p)) for p in loc)):
            choices = [value for value in expected.get("enum", ()) if isinstance(value, str)]
            if choices:
                details["nearest"], = get_close_matches(details["received"], choices,
                                                        n=1, cutoff=0)
        yield Explanation(id="INVALID_ARGUMENT" if describe else "INVALID_PARAMS",
                          message=issue["msg"],
                          means=f"{action} cannot use {field or 'this request'}.",
                          needs=[field] if field else None, details=details, suggestion=suggestion)


def validation_message(error, findings) -> str:
    """The validator's text unless it would repeat a withheld input."""
    if any(issue["input"] != (received_value(issue["input"]) if issue["type"] == "missing"
                              else finding.details["received"])
           for issue, finding in zip(error.errors(), findings, strict=True)):
        return "\n".join(f"{f.details['field']}: {f.message}" for f in findings)
    return str(error)
