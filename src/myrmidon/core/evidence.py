"""What a consequential choice rests on: its basis, a sentence and the references it cites,
and the study's decisions that state one.

A basis is a claim the model makes, not a permission: it never changes whether a call runs or
what it costs. A reference to the study (an event of its ledger, a file of it) must resolve,
or the call is refused with the reference named; a paper, a database entry or a URL is
recorded as stated and shown as cited; a reference of kind ``researcher`` is the model's
report of what the person said, which makes nothing theirs (only a decision of the mandate
does). References are checked for existence, never for truth."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, model_validator
from pydantic_core import core_schema

from myrmidon.core.artifacts import ArtifactRef
from myrmidon.core.observation import Result
from myrmidon.core.validation import Explanation, Precondition

if TYPE_CHECKING:
    from myrmidon.core.workspace import Workspace


class Reference(BaseModel):
    """One thing a basis rests on."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["event", "file", "source", "researcher", "knowledge"] = Field(
        description="'event': a call of this study's ledger, by its event id or the run id "
        "<stage>@<event id> it started; 'file': a file of the study, by its path; 'source': "
        "a paper, database entry, URL, skill or topic, as cited; "
        "'researcher': what the person said, in their words; 'knowledge': a versioned "
        "method, protocol or template, optionally naming its parameter")
    ref: str = Field(description="the event id, the study path, or the citation as stated; "
        "for knowledge: method:<id>@v<version>, protocol:<id>@v<version>, or "
        "template:<id>@v<version> (or inputset:<id>@v<version>), optionally followed by "
        "#<parameter> from that loaded item")
    claim: str = Field(description="what this supports, one sentence")

    @model_validator(mode="after")
    def _event_of_a_run(self):
        """An event cited by the run it started (``<stage>@<event id>``, as a run is
        named wherever one is shown) is the event after the ``@``."""
        if self.kind == "event" and "@" in self.ref:
            self.ref = self.ref.rpartition("@")[2]
        return self


#: how a call spells a basis
BASIS_FORMS = ("what the choice rests on, always a quoted string: one sentence, or to cite "
               "references a JSON object in that string, {\"says\": one sentence, "
               "\"references\": [{\"kind\", \"ref\", \"claim\"}]}. kind is one of event "
               "(an event id of this study's ledger, or a run id <stage>@<event id>), file "
               "(a path in the study), source (a paper, URL, skill or topic, as cited), "
               "researcher (what they said), knowledge (method:<id>@v<version>, "
               "protocol:<id>@v<version> or template:<id>@v<version>); for example "
               "{\"says\": \"the box density is level\", \"references\": [{\"kind\": "
               "\"event\", \"ref\": \"npt@ev-0a1b2c3d4e5f\", \"claim\": \"the density "
               "over the last half\"}]}. The researcher's verbatim words belong in said, "
               "never inside a reference")


class Basis(BaseModel):
    """Why a choice was made: one sentence, and what it rests on."""

    model_config = ConfigDict(extra="forbid")

    says: str = Field(description="why this choice, one sentence")
    references: list[Reference] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _one_sentence(cls, value):
        """A basis spelled as its sentence alone; an empty or no-value spelling, or text
        meant as a JSON object, is left to fail or to read as no basis."""
        if isinstance(value, str):
            text = value.strip()
            if text and text.lower() not in ("none", "null") and not text.startswith("{"):
                return {"says": text}
        return value

    @classmethod
    def __get_pydantic_core_schema__(cls, source, handler):
        """The model's schema under a wrapper with no name of its own, so that a schema
        naming a basis states its type in place and not by reference."""
        return core_schema.no_info_after_validator_function(lambda basis: basis,
                                                            handler(source))

    @classmethod
    def __get_pydantic_json_schema__(cls, schema, handler):
        """A basis is published as a plain string: a call writes a value of any other
        published type unquoted, and its arguments then do not parse."""
        return {"type": "string", "minLength": 1}


class SelectedLigand(BaseModel):
    """One selected copy, identified by its recorded structure bytes."""

    label: str
    path: str
    sha256: str


#: how far a reader got with a body of evidence
AvailabilityState = Literal[
    "available", "partial", "not_inspected", "unavailable", "unsupported", "stale",
    "not_applicable"]


class CoverageSpan(BaseModel):
    """How much of what was asked a body of evidence covers: the span asked, the span
    observed and its unique length, the steps and frames, over how many segments, and what
    was left out."""

    model_config = ConfigDict(extra="forbid")

    requested_ps: float | None = None
    observed_start_ps: float | None = None
    observed_end_ps: float | None = None
    unique_ps: float | None = None
    executed_steps: int | None = None
    frames: int | None = None
    segments: int = 1
    omitted: list[str] = Field(default_factory=list)


class EvidenceAvailability(BaseModel):
    """Whether a body of evidence was read, and why not where it was not. ``available``
    names the files it was read from, so an empty result read from a file (no warnings in
    a log that was read) is told apart from one never read (no log); every other state
    names its reason, as a code and in words."""

    model_config = ConfigDict(extra="forbid")

    state: AvailabilityState
    reason_code: str = ""
    reason: str = ""
    sources: list[ArtifactRef] = Field(default_factory=list)
    coverage: CoverageSpan | None = None
    next_call: dict[str, Any] | None = None

    @model_validator(mode="after")
    def _accounted(self) -> EvidenceAvailability:
        if self.state == "available":
            if self.reason_code:
                raise ValueError("available evidence states no reason code")
            if not self.sources:
                raise ValueError("available evidence names the files it was read from")
        elif not (self.reason_code and self.reason):
            raise ValueError(f"{self.state} evidence states its reason_code and reason")
        return self


class StructurePreparation(Result):
    """Recorded preparation facts, independent of the tool that produced them."""

    result_type: Literal["structure_preparation"] = "structure_preparation"
    phase: Literal["fetched", "selected"]
    chains: list[str] = Field(default_factory=list)
    ligands: list[SelectedLigand] = Field(default_factory=list)
    kept: dict[str, int] = Field(default_factory=dict)
    n_atoms: int | None = None

    def shown(self) -> dict:
        return {"preparation": self.model_dump(mode="json", exclude={"result_type"},
                                                exclude_none=True)}


class StagePreparation(Result):
    """What the protocol simulated when a stage's run files were compiled: its
    ``simulation_digest`` (core/simulation.py::protocol_digest). A preparation recorded
    before the protocol was its identity reads its ``mandate_digest`` here, which no
    protocol's digest matches, so it reads as prepared under another protocol."""

    result_type: Literal["stage_preparation"] = "stage_preparation"
    stage: str
    protocol_digest: str = Field(validation_alias=AliasChoices("protocol_digest",
                                                               "mandate_digest"))

    def shown(self) -> dict:
        return {"preparation": self.model_dump(exclude={"result_type"})}


class PreparedForm(Result):
    """The form of a molecule a call prepared, who chose it and the basis the call was
    given: what a mandate derives its choice from, read back from the ledger."""

    model_config = ConfigDict(extra="forbid")

    result_type: Literal["prepared_form"] = "prepared_form"
    molecule: str
    hydrogens: int
    net_charge: int
    #: where its state came from: the bonded file, the SMILES given, or Dimorphite-DL on that
    #: SMILES at ``ph``
    mode: str
    ph: float | None = None
    by: Literal["researcher", "model"] = "model"
    said: str = ""
    basis: Basis | None = None

    def shown(self) -> dict:
        form = self.model_dump(mode="json", exclude={"result_type", "basis"}, exclude_none=True)
        return {"prepared_form": form,
                "basis": self.basis.model_dump() if self.basis else "no basis stated"}

    def decision(self) -> StudyDecision:
        """The modeling decision this form is: the molecule's protonation and charge."""
        charge = f"{self.net_charge:+d}" if self.net_charge else "0"
        state = f"{self.hydrogens} hydrogens, net charge {charge}"
        return StudyDecision(category="modeling", subject=self.molecule,
                             choice=state + (f" at pH {self.ph:g}" if self.ph is not None
                                             else ""),
                             by=self.by, said=self.said, basis=self.basis or Basis(says=""))


#: what a decision is about, as a computational biochemist sorts a setup: the chemical and
#: structural model (and the QM/MM partition), the Hamiltonian and its approximations, how
#: the state is relaxed and sampled, how frames are reduced, why a run failed
DecisionCategory = Literal["modeling", "method", "protocol", "analysis", "diagnosis"]


class DecisionRequest(BaseModel):
    """One scientific choice of the study, or a cause ruled out, as a call states it: what it
    is about, what was chosen, who made it (the researcher in their own words, the model, or
    a named default) and the basis it rests on."""

    model_config = ConfigDict(extra="forbid")

    category: DecisionCategory = Field(
        description="modeling (the chemical and structural model, the QM/MM partition), "
        "method (force field, charge model, QM functional, cutoff, coupling, timestep), "
        "protocol (stages, ensembles, lengths, restraints), analysis (discard window, "
        "alignment, atom subset, comparisons), diagnosis (a failure's cause, or one ruled out)")
    subject: str = Field(min_length=1, description="what it is about: a residue, a molecule, "
                         "a parameter, a stage, a window")
    choice: str = Field(min_length=1, description="what was chosen, or ruled out; numbers "
                        "stay in the ledger")
    by: Literal["researcher", "model", "default"] = Field(
        description="researcher (with their words in said), model, or default (a named "
        "default taken as it stands)")
    said: str = Field(default="", description="the researcher's words, verbatim")
    basis: Basis = Field(description=BASIS_FORMS)

    @model_validator(mode="after")
    def _theirs_in_their_words(self):
        if self.by == "researcher" and not self.said.strip():
            raise ValueError("a researcher's decision states what they said, verbatim, in "
                             "'said'")
        return self


class StudyDecision(Result, DecisionRequest):
    """A decision as the study's ledger records it (``DecisionRequest``)."""

    result_type: Literal["study_decision"] = "study_decision"


def study_decisions(events, *, category: str | None = None, forms: bool = True
                    ) -> list[tuple[str, StudyDecision]]:
    """(event id, decision) for each decision the study's ledger records, in order: each
    recorded decision, and (with ``forms``) each prepared molecular form as the modeling
    decision it is."""
    found = []
    for ev in events:
        if not (ev.kind == "call" and ev.ok):
            continue
        result = ev.result
        decision = (result if isinstance(result, StudyDecision)
                    else result.decision() if forms and isinstance(result, PreparedForm)
                    else None)
        if decision is not None and category in (None, decision.category):
            found.append((ev.event_id, decision))
    return found


def resolves(reference: Reference, workspace: Workspace, *,
             knowledge_exists: Callable[[str], bool] | None = None,
             details: dict | None = None) -> bool | None:
    """Whether a reference to the study names something it holds: an event its ledger
    records, a file the path reaches within the study, the directory it was made from or
    the project's other studies (an absolute path elsewhere is no file of the study). None
    for a reference that is not to the study (a source, the researcher's words), which is
    recorded as cited."""
    if reference.kind == "knowledge":
        ref = reference.ref
        if ref.startswith("inputset:"):  # an input set is read as the template it is
            ref = "template:" + ref.removeprefix("inputset:")
        return knowledge_exists(ref) if knowledge_exists is not None else False
    if reference.kind == "event":
        if details is not None:
            details["expected"] = "an event id in this study's ledger"
        return workspace.ledger.get(reference.ref) is not None
    if reference.kind == "file":
        from myrmidon.core.workspace import sibling_file

        searched = []
        found = workspace.resolve(reference.ref, searched=searched)
        roots = [workspace.root, *([workspace.origin] if workspace.origin else [])]
        within = any(found.resolve().is_relative_to(Path(r).resolve()) for r in roots) or (
            sibling_file(workspace.root, workspace.origin, Path(reference.ref)) is not None)
        held = found.is_file() and within
        if not held and details is not None:
            from myrmidon.core.access import SessionPolicy, file_search

            policy = SessionPolicy(workspace.root,
                                   project=Path(workspace.origin) if workspace.origin else None,
                                   studies=workspace.root.parent)
            details.update(file_search(policy, reference.ref, found, searched))
            details["expected"] = "a file of this study, its project or a sibling study"
        return held
    return None


def unresolved(basis: Basis | None, workspace: Workspace, *,
               knowledge_exists: Callable[[str], bool] | None = None) -> list[Precondition]:
    """A refusal for each reference to the study that names nothing it holds."""
    if basis is None:
        return []

    problems = []
    for r in basis.references:
        details = dict(kind=r.kind, received=r.ref,
                       expected=Reference.model_fields["ref"].description)
        if resolves(r, workspace, knowledge_exists=knowledge_exists, details=details) is not False:
            continue
        cited = f" {details['received']!r}" if details["received"] is not None else ""
        reason = Precondition(
            id="BASIS_REFERENCE_UNRESOLVED",
            message=f"the basis cites the {r.kind}{cited}, which this study does not hold",
            suggestion=("cite method:<id>@v<version>, protocol:<id>@v<version>, or "
                        "template:<id>@v<version> (or inputset:<id>@v<version>); append "
                        "#<parameter> "
                        "only for a parameter of that exact loaded version; a skill or a topic "
                        "is cited as kind 'source'"
                        if r.kind == "knowledge" else
                        "cite an event id of this study's ledger or a path of one of its files, "
                        "or give it as kind 'source' when it is outside the study"),
            needs=["basis"])
        problems.append(Explanation.of(reason, "The cited evidence could not be located.",
                                       **details))
    return problems
