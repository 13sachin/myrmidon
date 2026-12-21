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

from typing import Annotated, Any, ClassVar, Literal

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    PrivateAttr,
    computed_field,
)

Severity = Literal["block", "warn", "info"]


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
    _arguments: dict = PrivateAttr(default_factory=dict)
    _unchecked: tuple[str, ...] = PrivateAttr(default=())
    _required: tuple[str, ...] = PrivateAttr(default=())

    def with_call(self, request: BaseModel, *, unchecked=(), **replace) -> Precondition:
        """Carry the validated values and substitute only the missing or invalid fields."""
        self._arguments = request.model_dump(mode="json", exclude_unset=True) | replace
        self._unchecked = tuple(unchecked)
        self._required = tuple(k for k in replace if k not in (self.needs or ()))
        return self

    def call_form(self, name: str, stopping: list[Finding]) -> str:
        """Give requirements instead of a retry when other arguments remain unresolved."""
        if not self._arguments:
            return ""
        if self._unchecked or len(stopping) > 1:
            needs = [" or ".join(f.needs) for f in stopping if f.needs]
            required = ", ".join([*needs, *self._required])
            check = ", ".join(self._unchecked)
            return f"\nRequired arguments: {required}" + (f". Check: {check}" if check else "")
        args = ", ".join(f"{key}={value!r}" for key, value in self._arguments.items())
        label = "Call form (replace placeholders)" if self.needs else "Example"
        return f"\n{label} `{name}({args})`"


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
