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

from collections.abc import Callable
from dataclasses import dataclass
from typing import Annotated, Any, ClassVar, Literal

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    ValidationInfo,
    computed_field,
    model_validator,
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


@dataclass(frozen=True)
class ChoiceKind:
    """One kind of modeling choice the harness states: the group a list of a study's choices
    files it under, the question it puts for a subject, and the one builder of its
    candidates' labels, which states computed facts and no more. A kind a named scientific
    protocol can settle names its ``protocols`` (the first is the one a call naming no
    state takes, in any run), the sentence that ends its question (``offers``), and
    ``delegated``: the candidate a protocol takes from a statement of the choice, or the
    precondition that sends it back to the researcher."""

    name: str
    group: str
    asks: Callable[[str], str]
    label: Callable[..., str]
    protocols: tuple[str, ...] = ()
    offers: str = ""
    delegated: Callable[[ModelingChoice, str], Candidate | Precondition] | None = None


#: said of a choice settled in a session where no researcher could be asked
NOBODY = "no researcher was reachable in this session"
#: the kinds of modeling choice declared, by name; the owner of a kind declares it
CHOICE_KINDS: dict[str, ChoiceKind] = {}


def declare_choice_kind(kind: ChoiceKind) -> None:
    CHOICE_KINDS[kind.name] = kind


class Candidate(BaseModel):
    """One physical state a choice can take. ``key`` names the outcome from computed facts,
    unique within its choice; ``label`` is what a researcher reads; ``obtained_by`` says how
    the harness arrived at it, in plain notes; ``realised_by`` holds the call parameters
    that produce it, which the harness fills in from the candidate chosen; ``ways`` holds
    the parameters of every way that gives it, any of which, given by hand, is this state;
    ``provenance``, ``protocol`` and ``started_from`` say where it came from."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    key: str
    label: str
    obtained_by: tuple[str, ...] = ()
    realised_by: dict[str, Any] = Field(default_factory=dict)
    ways: tuple[dict[str, Any], ...] = ()
    #: where the state came from: ``reference_drawing``, ``supplied_state``,
    #: ``method_generated``, one per way that gives it
    provenance: tuple[str, ...] = ()
    #: the named method that generated it, when one did
    protocol: str | None = None
    #: the graph that method started from: ``compound_record`` or ``reference_drawing``
    started_from: str | None = None


class ModelingChoice(BaseModel):
    """A modeling choice of a study as the harness states it, on the ledger event of the
    tool that read the system: what it is about, the physical states possible, and the
    facts read, each with its source and no verdict. One candidate: nothing is open."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    kind: str
    subject: str
    #: the study file it is about, by its path as the stating event's outputs record it
    about: str = ""
    phase: Literal["system", "protocol", "run", "analysis"] = "system"
    candidates: tuple[Candidate, ...]
    facts: tuple[str, ...] = ()
    #: whether every way the harness computes the states of this kind by was computed: a
    #: single candidate is the one state possible only then
    complete: bool = True

    @model_validator(mode="before")
    @classmethod
    def _declared(cls, data, info: ValidationInfo):
        # judged where a statement is made from its parts; one already made, or read back
        # from a record, was declared then
        recorded = bool((info.context or {}).get("recorded"))
        if isinstance(data, dict) and data.get("kind") not in CHOICE_KINDS and not recorded:
            raise ValueError(f"'{data.get('kind')}' is no declared kind of choice "
                             f"({', '.join(sorted(CHOICE_KINDS)) or 'none declared'})")
        return data

    @model_validator(mode="after")
    def _distinct(self) -> ModelingChoice:
        keys = [c.key for c in self.candidates]
        if len(set(keys)) != len(keys):
            raise ValueError("two candidates of one choice share a key")
        return self

    @classmethod
    def read(cls, data) -> ModelingChoice:
        """A statement read back from a record: its kind was declared when it was stated."""
        return data if isinstance(data, cls) else cls.model_validate(
            data, context={"recorded": True})

    def candidate(self, key: str | None) -> Candidate | None:
        """The candidate of that key, matched exactly; None for any other words."""
        return next((c for c in self.candidates if key is not None and c.key == key.strip()),
                    None)

    def question(self) -> str:
        """The choice as it is put to a researcher: the question of its kind, each state by
        its label with how the harness arrived at it beneath, then the facts read."""
        kind = CHOICE_KINDS.get(self.kind)
        lines = [kind.asks(self.subject) if kind else f"Which {self.subject}?"]
        if not self.candidates:
            lines.append("  No state of it was computed.")
        for n, c in enumerate(self.candidates, start=1):
            lines.append(f"  {n}. {c.label}")
            lines += [f"       {note}" for note in c.obtained_by]
        closing = [kind.offers] if kind and kind.offers and self.candidates else []
        return "\n".join([*lines, *(f"  {fact}" for fact in self.facts), *closing])


class ChoiceSettlement(BaseModel):
    """Who settled a choice, and why, on the ledger event of the call that depends on it.
    ``chosen`` is a candidate's key, ``custom`` for a state outside the computed candidates,
    or empty for a requirement that has no statement. ``by`` is the researcher (``said``:
    their words, as reported), the model where they delegated it (``said``: the delegating
    words; ``basis``: why this candidate), a named ``protocol`` (``settings``: what it was
    run with; ``said`` empty, as the harness records it, or the words an older record
    carries), or the method, which is the harness's alone."""

    model_config = ConfigDict(extra="forbid")

    choice_id: str
    event: str = ""
    chosen: str = ""
    by: Literal["researcher", "model", "protocol", "method"]
    said: str = ""
    basis: str = ""
    protocol: str = ""
    settings: dict[str, Any] = Field(default_factory=dict)
    references: list[Any] = Field(default_factory=list)
    params: dict[str, Any] = Field(default_factory=dict)
    locks: Locks = Field(default_factory=dict)
    target: str = "*"
    keys: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def _harness_alone(cls, data, info: ValidationInfo):
        # judged where a settlement is made from its parts: what a caller supplies never
        # says "method"; one the harness made, or read back from its record, stands
        if isinstance(data, dict) and data.get("by") == "method" \
                and not (info.context or {}).get("harness"):
            raise ValueError("a choice is settled by the method by the harness alone")
        return data

    @model_validator(mode="after")
    def _whose(self) -> ChoiceSettlement:
        if self.by == "researcher" and not self.said.strip():
            raise ValueError("a choice the researcher settled carries their words in said")
        if self.by == "model" and not (self.said.strip() and self.basis.strip()):
            raise ValueError("a delegated choice carries the delegating words in said and "
                             "why this state in basis")
        if self.by == "protocol" and not self.protocol:
            raise ValueError("a choice a protocol settled carries the protocol's name")
        return self

    @classmethod
    def by_harness(cls, **data) -> ChoiceSettlement:
        """A settlement the harness writes or reads back from its own record: the one way a
        choice is settled by the method."""
        return cls.model_validate(data, context={"harness": True})
