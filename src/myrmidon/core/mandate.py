"""The mandate: the researcher's bounds on what the model may book without them.

One document per study, ``mandate.yaml`` (schema 4): the researcher's question, the files that
are the system pinned by their bytes (``system_pins``: the protocol's system files and each
file a stage's seed supplies), what the researcher locked of the protocol, in their words
(``locks``), the most core-hours the study may book (``ceiling_core_h``), and what the harness
may do on its own after a failure (``recovery``). What is simulated is the protocol's
(core/simulation.py): a stage lengthened, a cutoff set after its scan, an observable or a
validation arm added there leaves the approval standing, as long as the pins, the locks and
the ceiling hold at the submission gate (execution/gate.py). The researcher reads it rendered
beside the protocol and the decisions the study's ledger records (:func:`render`) and approves
it once.

Its digest covers the file without the digest and the current contents of every pinned file:
an edited mandate or a replaced system file is a different mandate, and an approval given for
the old digest does not hold for it. An approval is a ledger event (``mandate_approve``)
recorded by the researcher's own act — `myrmidon approve`, a client's dialog, Hermes's
`/approve` — never by a tool the model is handed. The event keeps the protocol as it was
when approved (:func:`protocol_baseline`): the guided design, each stage's planned length and
the protocol file's hash. That record is history; the protocol on disk governs what runs,
under the pins, the locks and the ceiling, and :func:`approval_deviations` says how it has
moved since.

A schema 2 or 3 mandate stated the protocol inside it, with the decisions and the deliverables:
it is history, read with its protocol (core/simulation.py::read_protocol), its digest verified
over the file as written, never written over, revised or booked under
(``MANDATE_SCHEMA_FROZEN``); a schema 1 file is refused (``MANDATE_SCHEMA_UNSUPPORTED``).

Nothing here knows an engine: a lock's keys are spelled as the target that reads them spells
them.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Collection
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, field_validator, model_validator
from pydantic_core import PydanticCustomError

from myrmidon.core import simulation
from myrmidon.core.artifacts import ArtifactRef
from myrmidon.core.evidence import study_decisions
from myrmidon.core.provenance import ProvenanceEvent, ProvenanceLedger
from myrmidon.core.simulation import (
    Pin,
    SimulationSpec,
    _Strict,
    comparison_facts,
    constraint_words,
    field_value,
    file_hash,
    holds,
    lock_path,
    locks_on,
    observable_words,
    pruned,
    read_protocol,
    selection_words,
    spec_of_mandate,
    stage_words,
)
from myrmidon.core.study_spec import workflow
from myrmidon.core.validation import Finding, Locks, Precondition, Theirs
from myrmidon.core.workspace import ALLOWANCE_FILE, MANDATE_FILE, PROTOCOL_FILE
from myrmidon.text import YAML_LOADER

#: the ledger's name for a researcher's approval of a mandate; not a registered tool
APPROVE_EVENT = "mandate_approve"
MANDATE_ROLE = "mandate"
#: a critic's verdict on the proposal before any spend, and the researcher's acceptance of
#: the findings of one that did not approve it, each in the ledger
REVIEW_EVENT = "proposal_review"
REVIEW_ACCEPTED = "proposal_review_accepted"
#: where a study keeps the spec revisions its mandate pins
SPEC_PINS = "spec/"
#: where every revision written is kept, by revision and digest
ARCHIVE_DIR = "mandates"
MAX_QUESTIONS = 3
#: the schema a mandate is written in: the guardrails alone, the protocol a file of its own
SCHEMA = 4


class LockRule(_Strict):
    """What the researcher decided, in their words (``said``), and what it locks: protocol
    fields by path in ``locks`` (``production.duration_ps``, ``nvt.restraints``, or
    ``*.temperature_k`` / ``temperature_k`` for every stage), or engine keys on a target in
    ``keys`` (a stage, a template or input set, a tool's parameter, the backend's booking,
    ``*`` for every parameter file). A constraint is a scalar (equal), a list (one of; a list
    field's value as a whole) or ``{min, max}`` (within)."""

    said: str
    locks: Locks = Field(default_factory=dict)
    target: str = "*"
    keys: dict[str, Any] = Field(default_factory=dict)


_WatchShare = Annotated[float, Field(strict=True, gt=0, le=1, allow_inf_nan=False)]
_PositiveKelvin = Annotated[float, Field(strict=True, gt=0, allow_inf_nan=False)]


class WatchTemperature(_Strict):
    reference: Literal["stage_target", "fixed"] = Field(
        description="Use the submitted stage's target for the same subsystem and sample step, "
        "or give a fixed reference in kelvin.")
    reference_k: _PositiveKelvin | None = Field(
        default=None, description="A positive finite reference in kelvin, required for fixed.")
    deviation_k: _PositiveKelvin = Field(
        description="Wake when the absolute deviation strictly exceeds this value in kelvin.")
    consecutive_samples: int = Field(
        strict=True, ge=1, description="Number of distinct consecutive complete samples.")

    @model_validator(mode="after")
    def _reference_value(self):
        if self.reference == "fixed" and self.reference_k is None:
            raise ValueError("reference_k=None: give a positive finite number in kelvin "
                             "when reference='fixed'")
        if self.reference == "stage_target" and self.reference_k is not None:
            raise ValueError(f"reference_k={self.reference_k!r}: omit it for stage_target "
                             "or set reference='fixed'")
        return self


class WatchTerms(_Strict):
    wake_no_step_share: _WatchShare | None = Field(
        default=None, description="Wake when no new MD step completes for this fraction of "
        "the booking's execution limit, counted from the attempt's start or its last new step.")
    cancel_no_step_share: _WatchShare | None = Field(
        default=None, description="Authorize the running driver to request cancellation at "
        "this fraction of the booking's execution limit with verified zero completed MD steps.")
    cancel_min_execution_s: int | None = Field(
        default=None, strict=True, ge=0, description="No cancellation before this many "
        "seconds of execution, whatever the share: startup and the first steps of a short "
        "booking take this long.")
    wake_on_inner_limit: bool | None = Field(
        default=None, strict=True, description="Wake when the current inner block reaches "
        "its positive submitted iteration limit.")
    wake_qm_temperature: WatchTemperature | None = Field(
        default=None, description="Wake only for a T(QM) deviation from the approved "
        "reference. Applies to a reader that measures T(QM).")

    @model_validator(mode="after")
    def _wake_before_cancel(self):
        wake, cancel = self.wake_no_step_share, self.cancel_no_step_share
        if wake is not None and cancel is not None and wake > cancel:
            raise ValueError(f"wake_no_step_share={wake:g}: use a share at or below "
                             f"cancel_no_step_share={cancel:g}, or remove a term")
        return self


#: the terms a mandate that states none is watched under
DEFAULT_WATCH = WatchTerms(wake_no_step_share=0.1, cancel_no_step_share=0.25,
                           cancel_min_execution_s=900, wake_on_inner_limit=True)


class Recovery(_Strict):
    reruns: int = 1
    model_fixes: int = 2
    deadline_h: float | None = None
    watch: WatchTerms | None = None


class Allowance(_Strict):
    """The project's standing spend approval. Changing its terms never clears past spend."""

    project: Path
    studies_root: Path
    ceiling_core_h: float = Field(ge=0, allow_inf_nan=False)
    max_job_core_h: float = Field(gt=0, allow_inf_nan=False)
    recovery: Recovery = Field(default_factory=Recovery)
    approved_at: datetime | None = Field(default=None, exclude=True)

    @property
    def digest(self) -> str:
        return hashlib.sha256(json.dumps(self.model_dump(mode="json"), sort_keys=True)
                              .encode()).hexdigest()

    def refusal(self, estimate: float, left: float) -> Theirs | None:
        single = estimate > self.max_job_core_h
        if not single and estimate <= left:
            return None
        limit = (f"single-job limit is {self.max_job_core_h:g}" if single
                 else f"project ceiling is {self.ceiling_core_h:g}")
        return Theirs(
            id="ALLOWANCE_MAX_JOB" if single else "ALLOWANCE_CEILING",
            message=f"not submitted: the job needs {estimate:g} core-h, the {limit} core-h "
            f"and the project allowance has {left:g} core-h left",
            details={"remaining_core_h": left, "estimate_core_h": estimate,
                     "max_job_core_h": self.max_job_core_h, "ceiling_core_h": self.ceiling_core_h},
            suggestion="book less or ask the researcher to change the project allowance")

    def approve(self, *, approver: str, origin: str, myrmidon_version: str) -> str:
        ledger = ProvenanceLedger(self.project / ALLOWANCE_FILE)
        ledger.path.parent.mkdir(exist_ok=True)
        return ledger.append(ProvenanceEvent(
            tool="allowance_approve", mandate=self.digest, myrmidon_version=myrmidon_version,
            params={"allowance": self.model_dump(mode="json"), "digest": self.digest,
                    "approver": approver, "origin": origin, "via": "terminal"}))


def allowances(ws) -> list[Allowance]:
    """Verified project approvals, oldest first. Only the last authorizes new work."""
    if not ws or not ws.origin:
        return []
    project = Path(ws.origin)
    ledger = ProvenanceLedger(project / ALLOWANCE_FILE)
    approved = []
    try:
        for event in ledger.events():
            if event.tool == "allowance_approve" and event.ok and event.kind == "call":
                grant = Allowance.model_validate(event.params.get("allowance"))
                if (grant.project != project or grant.digest != event.mandate
                        or grant.digest != event.params.get("digest")):
                    return []
                grant.approved_at = event.timestamp
                approved.append(grant)
    except (ValueError, OSError):
        return []
    return approved if any(ws.root.is_relative_to(a.studies_root) for a in approved) else []


def allowance_studies(ws, grants: list[Allowance]) -> set[Path]:
    """The listed studies whose bookings count against the project allowance."""
    from myrmidon.core.studies import iter_workspaces
    from myrmidon.core.workspace import of_project

    return {path.resolve() for root in {grant.studies_root for grant in grants}
            for path in iter_workspaces(root) if of_project(path, ws.origin)}


def project_allowance(ws) -> Allowance | None:
    """Only listed studies without a mandate or any prior approval may use the allowance."""
    if ws is None or (ws.root / MANDATE_FILE).exists():
        return None
    grants = allowances(ws)
    if not grants or any(event.tool == APPROVE_EVENT for event in ws.ledger.events()):
        return None
    return grants[-1] if ws.root in allowance_studies(ws, grants) else None


class Mandate(_Strict):
    model_config = ConfigDict(populate_by_name=True)

    schema_version: int = Field(default=SCHEMA, alias="schema")
    question: str
    #: the files the approval binds by their bytes: the system's, and each a seed supplies
    system_pins: list[Pin] = Field(default_factory=list)
    locks: list[LockRule] = Field(default_factory=list)
    ceiling_core_h: float = 0.0
    recovery: Recovery = Field(default_factory=Recovery)
    status: Literal["ready", "needs_input"] = "needs_input"
    questions: list[str] = Field(default_factory=list, max_length=MAX_QUESTIONS)
    revision: int = 1
    #: why this revision was written, when it revises an earlier one
    reason: str = ""
    digest: str = ""
    #: a schema 2 or 3 file as written, without its digest: what its approval was given over
    _written: dict | None = PrivateAttr(default=None)

    @field_validator("schema_version")
    @classmethod
    def _supported(cls, value: int) -> int:
        if value < 2:  # the oldest schema read: 2
            raise PydanticCustomError(
                "MANDATE_SCHEMA_UNSUPPORTED",
                "a schema {schema} mandate is not read: a new study writes its own",
                {"schema": value})
        return value

    def body(self) -> dict:
        """The file's fields without the digest: what a field leaves unset is left out, so
        the file says only what was stated; a schema 2 or 3 file as it was written."""
        if self._written is not None:
            return self._written
        return pruned(self.model_dump(mode="json", by_alias=True, exclude={"digest"}),
                      kept=_KEPT)


#: fields a mandate keeps even when empty: the file's own shape
_KEPT = frozenset({"questions", "system_pins", "locks", "reason", "watch"})
#: the fields a schema 2 or 3 file kept even when empty, as its digest was computed
_WRITTEN_KEPT = frozenset({"questions", "files", "stages", "deliverables", "yours", "proposed",
                           "restraints", "reason", "protocol", "description"})


def _of_schema_3(data: dict) -> Mandate:
    """A schema 2 or 3 mandate as the guardrails it states: its system files and every file it
    pins, its researcher's decisions as locks, its ceiling and recovery, its approval state;
    its body as written. ValueError when its protocol does not validate."""
    spec = spec_of_mandate(data)
    system = data.get("system") or {}
    roots = [Pin(path=f["path"], sha256=f.get("sha256") or "") for f in system.get("files") or []]
    decided = (data.get("decisions") or {}).get("yours") or []
    mandate = Mandate(
        schema_version=data["schema"], question=data.get("question", ""),
        system_pins=[*roots, *spec.pins()],
        locks=[LockRule(said=d.get("said", ""), locks=d.get("locks") or {},
                        target=d.get("target", "*"), keys=d.get("keys") or {}) for d in decided],
        ceiling_core_h=(data.get("cost") or {}).get("ceiling_core_h", 0.0),
        recovery=data.get("recovery") or {}, status=data.get("status", "needs_input"),
        questions=data.get("questions") or [], revision=data.get("revision", 1),
        reason=data.get("reason", ""), digest=data.get("digest", ""))
    mandate._written = pruned({k: v for k, v in data.items() if k != "digest"},
                              kept=_WRITTEN_KEPT)
    return mandate


def mandate_of(data: dict) -> Mandate:
    """The mandate a file's mapping states, a schema 2 or 3 one as the guardrails it holds;
    ValueError (a ValidationError among them) when it does not validate."""
    schema = data.get("schema", SCHEMA)
    if isinstance(schema, int) and 2 <= schema < SCHEMA:
        return _of_schema_3(data)
    return Mandate.model_validate(data)


def compute_digest(ws, mandate: Mandate) -> str:
    """sha256 over the file without its digest and the current contents of every pinned file,
    by their own hashes, in the order the file lists them."""
    h = hashlib.sha256(json.dumps(mandate.body(), sort_keys=True).encode())
    for pin in mandate.system_pins:
        h.update(f"\n{pin.path}\0{file_hash(ws, pin.path) or 'missing'}".encode())
    return h.hexdigest()


def pinned_changes(ws, mandate: Mandate) -> list[str]:
    """Each pinned file whose bytes are not the ones the mandate binds, or that is gone."""
    return [pin.path for pin in mandate.system_pins if file_hash(ws, pin.path) != pin.sha256]


def read_mandate(ws) -> Mandate | None:
    """The mandate on disk; None when the study has none or it does not parse."""
    if ws is None:
        return None
    path = ws.root / MANDATE_FILE
    if not path.is_file():
        return None
    try:
        return mandate_of(yaml.load(path.read_text(), Loader=YAML_LOADER) or {})
    except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError):
        return None


def researcher_locks(ws) -> list[LockRule]:
    """The researcher's locks the study's mandate states: what a stage's chemistry, an
    engine's check or a compile defers to as theirs, passed down to it as its rules; empty
    without a mandate."""
    mandate = read_mandate(ws)
    return list(mandate.locks) if mandate is not None else []


def schema_refusal(ws) -> Precondition | None:
    """The study's mandate file, when its schema is older than 4, as the refusal that says
    so: schema 1 is not read, schema 2 and 3 are read as history and never written over,
    revised or booked under. None for schema 4, or no file. The file's own ``schema`` key
    decides, so a file :func:`read_mandate` cannot validate is still named for what it is."""
    path = ws.root / MANDATE_FILE if ws is not None else None
    try:
        schema = (yaml.load(path.read_text(), Loader=YAML_LOADER) or {}).get("schema")
    except (AttributeError, OSError, yaml.YAMLError):
        return None
    if not isinstance(schema, int) or schema >= SCHEMA:
        return None
    return Precondition(
        id="MANDATE_SCHEMA_UNSUPPORTED" if schema < 2 else "MANDATE_SCHEMA_FROZEN",
        message=f"{MANDATE_FILE} is a schema {schema} mandate, "
        + ("which is not read" if schema < 2 else
           "read as history: never written over, revised or booked under"),
        suggestion="study_create a new study, which writes its own mandate")


def write_mandate(ws, mandate: Mandate) -> Mandate:
    """Hash the pinned files, compute the digest, write `mandate.yaml`, and keep a copy of
    the revision under the study's state directory."""
    pins = [p.model_copy(update={"sha256": file_hash(ws, p.path) or ""})
            for p in mandate.system_pins]
    mandate = mandate.model_copy(update={"system_pins": pins})
    mandate = mandate.model_copy(update={"digest": compute_digest(ws, mandate)})
    text = yaml.safe_dump({**mandate.body(), "digest": mandate.digest}, sort_keys=False,
                          allow_unicode=True)
    (ws.root / MANDATE_FILE).write_text(text)
    archive = ws.state_dir / ARCHIVE_DIR
    archive.mkdir(exist_ok=True)
    (archive / f"r{mandate.revision}-{mandate.digest[:12]}.yaml").write_text(text)
    return mandate


class MandateApproval(BaseModel):
    event_id: str
    digest: str
    approver: str
    via: str = ""
    timestamp: datetime | None = None
    revision: int | None = None
    #: the protocol as it was when approved (``protocol_baseline``); None for an approval
    #: recorded before one was kept, whose protocol at that moment is not recoverable
    baseline: dict | None = None


def approvals(ws) -> list[MandateApproval]:
    """Every approval of a mandate this study's ledger records, oldest first."""
    if ws is None:
        return []
    return [MandateApproval(event_id=ev.event_id, digest=str(ev.params.get("digest", "")),
                            approver=str(ev.params.get("approver", "")),
                            via=str(ev.params.get("via", "")), timestamp=ev.timestamp,
                            revision=ev.params.get("revision"),
                            baseline=ev.params.get("baseline"))
            for ev in ws.ledger.events()
            if ev.tool == APPROVE_EVENT and ev.ok and ev.kind == "call"]


def approved_digests(ws) -> set[str]:
    return {a.digest for a in approvals(ws)}


def holding(ws) -> Mandate | None:
    """The mandate on disk when an approval of exactly it holds: it is ready, its digest is
    the one computed now from the file and the pinned files, and that digest was approved."""
    mandate = read_mandate(ws)
    if mandate is None or mandate.status != "ready" or not mandate.digest:
        return None
    if compute_digest(ws, mandate) != mandate.digest:
        return None
    return mandate if mandate.digest in approved_digests(ws) else None


def spend_approval(ws) -> Mandate | Allowance | None:
    """The approval for a job or its recovery. The workflow walk requires holding(ws)."""
    return holding(ws) or project_allowance(ws)


def watch_terms(mandate: Mandate | Allowance) -> WatchTerms | None:
    """The terms a mandate's jobs are watched under: its own, the defaults when it states
    none, None when it turns every term off."""
    terms = DEFAULT_WATCH if mandate.recovery.watch is None else mandate.recovery.watch
    return terms if any(value not in (None, False) for value in dict(terms).values()) else None


def watch_view(mandate: Mandate | Allowance) -> dict:
    """The terms in force as JSON, ``{}`` when every term is off."""
    terms = watch_terms(mandate)
    return terms.model_dump(mode="json", exclude_none=True) if terms is not None else {}


def approved_watch(ws, *, booking_digest: str) -> WatchTerms | None:
    """Watch terms from the current verified approval when it also authorized the booking."""
    held = spend_approval(ws)
    return watch_terms(held) if held is not None and held.digest == booking_digest else None


def why_not_holding(ws) -> str:
    """Why no mandate holds, in one sentence; "" when one does."""
    if (old := schema_refusal(ws)) is not None:
        return old.message
    mandate = read_mandate(ws)
    if mandate is None:
        if ws is not None and (ws.root / MANDATE_FILE).is_file():
            return f"{MANDATE_FILE} does not parse: write it again with mandate_write"
        return ("this study has no mandate: protocol_write, mandate_write, then the "
                "researcher approves it")
    if mandate.status != "ready":
        return "the mandate waits on the researcher's answers to its questions"
    # an approved mandate changes by a revision; a draft is simply written again
    rewrite = ("mandate_write with revise=true and the reason, which the researcher "
               "approves" if mandate.digest in approved_digests(ws) else "mandate_write")
    moved = pinned_changes(ws, mandate)
    if moved:
        return (f"the pinned file(s) {', '.join(moved)} are gone or changed since the mandate "
                f"was written: write it again over the system as it is ({rewrite})")
    if compute_digest(ws, mandate) != mandate.digest:
        return f"{MANDATE_FILE} was edited by hand: write it with {rewrite}"
    if mandate.digest not in approved_digests(ws):
        return (f"mandate revision {mandate.revision} ({mandate.digest[:12]}) is not "
                "approved yet: the researcher approves it")
    return ""


def protocol_baseline(ws) -> dict | None:
    """The study's protocol as an approval keeps it, read from the file as it is now: the
    hash of its bytes (``protocol_sha256``), the guided design with the comparison it
    references (``design``; None where it states none) and each stage's planned length
    (``stages``: name -> ``steps`` and ``duration_ps``). None without a protocol."""
    spec = read_protocol(ws)
    if spec is None:
        return None
    design = spec.guided_design()
    if groups := spec.parallel_groups():
        design = {**(design or {}), "parallel_groups": groups}
    return {"protocol_sha256": file_hash(ws, PROTOCOL_FILE) or "",
            "design": design,
            "matched_starts": [start.stages for comp in spec.comparisons.values()
                               for start in comp.matched_starts],
            "stages": {s.name: {"steps": s.steps, "duration_ps": s.duration_ps}
                       for s in spec.stages}}


def approved_protocol(ws, held: Mandate) -> dict:
    """The protocol baseline recorded at the latest approval of this mandate."""
    return next((a.baseline or {} for a in reversed(approvals(ws))
                 if a.digest == held.digest), {})


def approval_deviations(ws) -> dict:
    """How the protocol on disk differs from the one the applicable approval was given
    over (the latest approval of the mandate on disk, by its digest), as a resumed study and
    its report read it:

    - ``approval``, ``revision``: the approval event compared with ("" and None: none).
    - ``baseline``: ``recorded``; ``not_recorded`` for an approval that kept none, whose
      approved design and lengths are unknown and are never rebuilt from the file as it is
      today; ``not_approved`` without an applicable approval.
    - ``design_changed``, ``protocol_changed``: whether the guided design, and the protocol
      file's bytes, differ from the approved ones; None where no baseline says.
    - ``stage_lengths``: each stage whose planned length changed, with its ``approved``
      and ``current`` ``steps`` and ``duration_ps`` (None for a stage one of them lacks)
      and ``within_locks``, whether the stage as it stands keeps every researcher's lock on
      it. Whether the study still fits its ceiling is the priced protocol's to say."""
    mandate = read_mandate(ws)
    approval = next((a for a in reversed(approvals(ws))
                     if mandate is not None and a.digest == mandate.digest), None)
    out = {"approval": approval.event_id if approval else "",
           "revision": approval.revision if approval else None,
           "baseline": "not_approved" if approval is None else
           "recorded" if approval.baseline else "not_recorded",
           "design_changed": None, "protocol_changed": None, "stage_lengths": []}
    if approval is None or not approval.baseline:
        return out
    approved, current = approval.baseline, protocol_baseline(ws) or {}
    spec, rules = read_protocol(ws), researcher_locks(ws)
    was, now = approved.get("stages") or {}, current.get("stages") or {}
    for name in dict.fromkeys([*was, *now]):
        if was.get(name) == now.get(name):
            continue
        stage = spec.stage(name) if spec is not None else None
        out["stage_lengths"].append({
            "stage": name, "approved": was.get(name), "current": now.get(name),
            "within_locks": stage is None or all(
                holds(field_value(stage, field), constraint)
                for field, constraint, _ in locks_on(spec, rules, name))})
    out["design_changed"] = approved.get("design") != current.get("design")
    out["protocol_changed"] = approved.get("protocol_sha256") != current.get(
        "protocol_sha256")
    return out


def record_approval(ws, mandate: Mandate, *, approver: str, via: str, origin: str = "",
                    myrmidon_version: str = "") -> str:
    """The researcher's yes, in the ledger: the mandate file and every pinned file, hashed,
    under the digest they read, with the protocol as it is at that moment
    (``protocol_baseline``). Returns the event id."""
    inputs = [ArtifactRef.from_path(ws.root / MANDATE_FILE, MANDATE_ROLE, ws.root)]
    for pin in mandate.system_pins:
        path = ws.resolve(pin.path)
        inputs.append(ArtifactRef(path=pin.path, role="system", sha256=pin.sha256,
                                  size_bytes=path.stat().st_size if path.is_file() else 0))
    event = ProvenanceEvent(
        tool=APPROVE_EVENT,
        params={"digest": mandate.digest, "approver": approver, "via": via,
                "origin": origin, "revision": mandate.revision,
                "ceiling_core_h": mandate.ceiling_core_h,
                "baseline": protocol_baseline(ws)},
        inputs=inputs, myrmidon_version=myrmidon_version, kind="call", ok=True,
        timestamp=datetime.now(UTC), mandate=mandate.digest)
    return ws.ledger.append(event)


# --- the locks against the protocol --------------------------------------------------------


def lock_findings(spec: SimulationSpec, locks: list[LockRule]) -> list[str]:
    """What keeps the researcher's locks from binding the protocol as written: a stage it
    does not name, a field a stage does not have, a stage whose value breaks a lock on it."""
    stages = {s.name: s for s in spec.stages}
    out = []
    for rule in locks:
        for path, constraint in rule.locks.items():
            on, field = lock_path(path)
            root = field.split(".")[0]
            if on != "*" and on not in stages:
                out.append(f"\"{rule.said}\" locks {path}: no stage {on!r} in the "
                           f"protocol (stages: {', '.join(stages) or 'none'})")
                continue
            if root not in simulation.LOCKABLE:
                out.append(f"\"{rule.said}\" locks {path}: a stage has no field "
                           f"{root!r} (fields: {', '.join(simulation.LOCKABLE)})")
                continue
            for stage in ([stages[on]] if on != "*" else stages.values()):
                value = field_value(stage, field)
                if on == "*" and value is None:
                    continue  # every stage's lock binds the stages that have the field
                if not holds(value, constraint):
                    if isinstance(value, list | dict):
                        value = json.dumps(simulation._canonical(value), sort_keys=True)
                    out.append(f"\"{rule.said}\" locks {path} to "
                               f"{constraint_words(constraint, field)}, and stage "
                               f"{stage.name} has {value}: make them agree")
    return out


def fitted_pins(ws, mandate: Mandate) -> set[str]:
    """The SHA-256 of each file of the study's one frozen force-matching candidate, which
    the approved mandate holds without pinning it: a calibration whose references, fits or
    evaluation run after approval freezes its candidate after it too. Held only when the
    candidate's revision chain (``fit_chain``) starts from a parent topology the mandate
    pins, by the bytes its first revision read (``fitted_parent``), it was frozen under the
    calibration design the approval was given over (``protocol_baseline``), and every file
    of its bundle holds the bytes it was frozen at; empty otherwise, or where two candidates
    were frozen."""
    from myrmidon.core.artifacts import sha256_cached
    from myrmidon.core.fitting import FrozenEvaluationSummary, digest
    from myrmidon.core.lineage import fit_chain, fitted_parent

    frozen = {ev.result.bundle_manifest_sha256: ev.result for ev in ws.ledger.events()
              if ev.ok and isinstance(ev.result, FrozenEvaluationSummary)}
    approval = next((a for a in reversed(approvals(ws)) if a.digest == mandate.digest), None)
    design = ((approval.baseline or {}).get("design") or {}).get("force_matching") \
        if approval is not None else None
    if len(frozen) != 1 or design is None:
        return set()
    (candidate,) = frozen.values()
    bundle = ws.resolve(candidate.bundle)
    approved = simulation.ForceMatchingDesign.model_validate(design).model_dump(mode="json")
    chain = fit_chain(ws, candidate.topology)
    held = (fitted_parent(ws, chain) in {p.sha256 for p in mandate.system_pins}
            and candidate.design_digest == digest(approved)
            and all((bundle / p).is_file() and sha256_cached(bundle / p) == sha
                    for p, sha in candidate.bundle_files.items())
            and bool(chain) and chain[0].fit == candidate.selected_fit)
    return set(candidate.bundle_files.values()) if held else set()


def unpinned(ws, spec: SimulationSpec, mandate: Mandate) -> list[str]:
    """Each file the protocol holds as the system, or a seed supplies, whose bytes now are
    none the mandate pins, nor a file of its frozen force-matching candidate
    (``fitted_pins``): what an approval of other files does not hold."""
    pinned = {p.sha256 for p in mandate.system_pins} | fitted_pins(ws, mandate)
    held = [*(f.path for f in spec.system.files),
            *(file.pin.path for stage in spec.stages if stage.seed
              for file in stage.seed.files if file.pin is not None)]
    return [path for path in held if file_hash(ws, path) not in pinned]


# --- what a measuring call is held to ------------------------------------------------------


def deliverable_findings(ws, tool: str, params: dict) -> list[Finding]:
    """What a call may measure otherwise than an observable of the protocol states, under a
    holding mandate: the observables of this tool whose first parameter the call shares and
    whose other parameters it sets otherwise — said only when the call matches none of them
    wholly, since a call can measure one exactly and another one never."""
    spec = read_protocol(ws) if ws is not None else None
    if spec is None:
        return []
    return [*_measured_otherwise(ws, spec, tool, params), *_measured_on(ws, spec, tool, params)]


def _matches(d, tool: str, params: dict) -> bool:
    """Whether a call measures observable ``d``: its tool, with every parameter that defines
    it."""
    return (d.tool.split()[0:1] == [tool] and bool(d.params)
            and all(params.get(k) == v for k, v in d.params.items()))


def _measured_on(ws, spec: SimulationSpec, tool: str, params: dict) -> list[Finding]:
    """An observable over a stage the protocol names, measured on a run's output that no run
    of that stage wrote: an ad-hoc run, or another stage's, does not stand in for it."""
    from myrmidon.core.artifacts import consumed_inputs
    from myrmidon.core.lineage import lineage

    mine = [(name, d) for name, d in spec.observables.items()
            if d.over and spec.stage(d.over) is not None and _matches(d, tool, params)]
    if not mine or holding(ws) is None:
        return []
    lin = lineage(ws)
    runs = [(ref.path, lin.stages_behind(ref.sha256))
            for ref in consumed_inputs(params, ws.root, ws.origin)
            if any(ev.event_id in lin.submissions for ev in lin.writers.get(ref.sha256, ()))]
    out = []
    for name, d in mine:
        for path, stages in runs:
            if d.over in stages:
                continue
            made = (f"the run of stage {', '.join(sorted(stages))}" if stages
                    else "a run of no stage the protocol names")
            out.append(Finding(
                id="DELIVERABLE_STAGE_MISMATCH",
                message=f"if this call measures {name!r}, it measures it on {path}, which "
                f"{made} wrote, not stage {d.over}",
                suggestion=f"stage_prepare stage={d.over} writes its run input; run it with "
                f"stage_run stage={d.over} and measure its output"))
    return out


def _measured_otherwise(ws, spec: SimulationSpec, tool: str, params: dict) -> list[Finding]:
    mine = [(name, d) for name, d in spec.observables.items()
            if d.params and d.tool.split()[0:1] == [tool]]
    if not mine:
        return []
    same = [(name, d) for name, d in mine
            if params.get(next(iter(d.params))) == next(iter(d.params.values()))]
    if not same or any(all(params.get(k) == v for k, v in d.params.items()) for _, d in same):
        return []
    if holding(ws) is None:  # what an unapproved study states binds nothing yet
        return []
    out: list[Finding] = []
    for name, d in same:
        differ = [f"{k} {params.get(k)!r}, not {v!r}" for k, v in d.params.items()
                  if params.get(k) != v]
        out.append(Finding(
            id="DELIVERABLE_MEASURED_OTHERWISE",
            message=f"if this call measures {name!r}, it measures it otherwise than the "
            "protocol states: " + "; ".join(differ),
            suggestion="measure it as the protocol states, or protocol_write it otherwise; "
            "a different measurement needs nothing"))
    return out


# --- as the researcher reads it ------------------------------------------------------------


def estimate_words(estimate_core_h: float, unpriced: list[str]) -> str:
    """The protocol's estimate as every approval says it, with the stages it leaves out; ""
    for a protocol nothing prices at all."""
    left = ", ".join(unpriced)
    if estimate_core_h:
        return (f"estimated {estimate_core_h:g} core-h"
                + (f" without {left}, which nothing prices yet" if left else ""))
    return f"not estimated: {left} not priced yet" if left else ""


def cost_words(mandate: Mandate, comp=None, spent=None) -> str:
    """The cost as every approval says it: the ceiling the approval allows at most, the
    protocol's estimate as compiled (``comp``: execution/stage.py::ProtocolCompiled), then what
    the study's jobs used and hold in flight (``spent``: execution/jobs.py::Spend)."""
    used, in_flight = (spent.used, spent.in_flight) if spent is not None else (0.0, 0.0)
    estimate = estimate_words(comp.estimate_core_h, list(comp.unpriced)) if comp else ""
    return (f"at most {mandate.ceiling_core_h:g} core-h; {estimate or 'not priced'}; "
            f"{used:g} core-h used, {in_flight:g} in flight")


#: what a decision is about that the researcher reads first: a charge, a protonation, a force
#: field
_READ_FIRST = re.compile(r"charge|proton|force[ _-]?field", re.IGNORECASE)


def superseded(decided: list) -> list[bool]:
    """Whether each of the study's decisions, oldest first, is followed by a later one of
    the same category and subject: the latest of each stands, the others are its history."""
    latest = {(d.category, d.subject): at for at, d in enumerate(decided)}
    return [latest[d.category, d.subject] != at for at, d in enumerate(decided)]


#: where a sentence ends: a full stop before the next one's capital or number, not the
#: stop of an "e.g." or an "i.e."
_SENTENCE_END = re.compile(r"(?<!\be\.g)(?<!\bi\.e)\.\s+(?=[A-Z0-9])")


def _brief(text: str, limit: int = 140) -> str:
    """The first sentence of ``text``, cut to one line of at most ``limit`` characters."""
    head = _SENTENCE_END.split(text, maxsplit=1)[0].rstrip(".")
    return head if len(head) <= limit else head[:limit - 1].rstrip() + "…"


def _read_by_the_researcher(line: str) -> bool:
    """Whether a method evidence line says what the method covers, its cutoff or a citation:
    not the validation block's header, a value stated nowhere, or a bare preset id."""
    return not (line == "Validation:" or ": not stated" in line
                or re.fullmatch(r"[\w:.-]+@v\d+", line))


def decision_lines(decided: list, indent: str = "  ", detail: bool = False,
                   concise: bool = False) -> list[str]:
    """The study's recorded decisions (each a ``StudyDecision``, oldest first) a line each,
    those whose subject or choice names a charge, a protonation or a force field first:
    the latest decision of each category and subject; with ``detail`` every one, an earlier
    one marked as superseded; ``concise``, each as its choice's first sentence and who made
    it, without the researcher's words or the model's basis."""
    kept = [(d, old) for d, old in zip(decided, superseded(decided), strict=True)
            if detail or not old]
    ordered = sorted(kept, key=lambda k: not _READ_FIRST.search(f"{k[0].subject} {k[0].choice}"))
    if concise:
        return [f"{indent}{d.category}, {d.subject}: {_brief(d.choice)} "
                + ("(you)" if d.by == "researcher" else f"({d.by})")
                + (" [superseded]" if old else "")
                for d, old in ordered]
    return [f"{indent}{d.category}, {d.subject}: {d.choice} ("
            + (f'you: "{d.said}"' if d.by == "researcher" else d.by) + ")"
            + (f" — {d.basis.says}" if d.by != "researcher" and d.basis.says else "")
            + (" [superseded]" if old else "")
            for d, old in ordered]


#: how ``core/manifest.py::selection_key`` keys the atoms of a reference that has no name
_UNNAMED = ("selection:", "atom:")


def _keys(keys: dict[str, Any]) -> str:
    return ", ".join(f"{k} {constraint_words(v)}" for k, v in keys.items())


def design_words(facts: dict) -> list[str]:
    """One comparison's planned design (``comparison_facts``) as the approval states it:
    the length each arm is set to sample from each start with the shortest over the
    longest, and the sign and smallest effect declared, each said to be not declared where
    the comparison states none."""
    by_start: dict[str, list[str]] = {}
    for row in facts["planned"]:
        length = f"{row['length']:g} {row['unit']}" if row["unit"] else "no length stated"
        by_start.setdefault(row["start"], []).append(f"{row['arm']} {length}")
    sampling = []
    for start, arms in by_start.items():
        ratio = facts["shorter_over_longer"][start]
        sampling.append(f"{start}: {', '.join(arms)}" + (
            f" (shorter over longer {ratio:.3g})" if ratio is not None else ""))
    return ["planned sampling: " + "; ".join(sampling),
            "declared before the runs: " + "; ".join(
                f"{word} {'not declared' if facts[key] is None else facts[key]}"
                for word, key in (("expected sign", "expected_sign"),
                                  ("smallest effect that matters", "meaningful_effect")))]


def protocol_lines(spec: SimulationSpec, comp=None, detail: bool = False,
                   pad: str = " " * 14, concise: bool = False) -> list[str]:
    """The protocol as the approval shows it: the system and its parts, how the energy is
    computed, the stages in physical words with their prices, the observables with what
    their stages write for them (``comp``: what the compile said of them; the atoms a
    reference with no name resolved to only with ``detail``), and each
    comparison the protocol states: its observable, arms and contrast, its hypothesis and
    the explanation that competes with it, its matched starts with how independent each is
    and the stage each arm runs on, and the follow-ups it allows; then the guided design,
    where it states one: the state or comparison it answers by and the deliverable each
    production stage or arm is read by. ``concise`` is the researcher's screen: the method's
    evidence without its validation block, a QM region the stage before stated said once,
    and no deliverable's measuring call."""
    lines = [f"PROTOCOL      {spec.protocol or '(no published protocol named)'}",
             f"{pad}system: {spec.system.description or '(no description)'}"]
    if detail and spec.system.files:
        lines.append(pad + "files: " + "  ".join(
            f"{f.source or f.path} [{f.kind}]" for f in spec.system.files))
    for name, sub in spec.system.subsystems.items():
        lines.append(f"{pad}{name}: {sub.kind}, " + (", ".join(sub.names()) or "unnamed")
                     + (f", charge {sub.charge:g}" if sub.charge is not None else ""))
    for name, pin in spec.system.resolved.items():
        if not detail and name.startswith(_UNNAMED):
            continue  # atoms a stage or an observable states inline: no name to read them by
        defined = spec.system.selections.get(name)
        lines.append(f"{pad}{name}: {pin.atoms} atoms"
                     + (f", charge {pin.charge:g}" if pin.charge is not None else "")
                     + (f" ({selection_words(defined)})" if defined else ""))
    if detail and spec.system.manifest:
        lines.append(f"{pad}manifest: {spec.system.manifest.path}")
    ham = spec.hamiltonian
    if ham.mm or ham.qm or ham.coupling:
        lines.append(pad + "energy: " + "; ".join(x for x in (
            f"MM {ham.mm}" if ham.mm else "",
            f"QM {ham.qm.describe()}" if ham.qm else "",
            f"coupled by {ham.coupling.scheme}" if ham.coupling else "") if x))
    lines.extend(pad + line for line in ham.evidence
                 if not concise or _read_by_the_researcher(line))
    prices = getattr(comp, "prices", {}) or {}
    prior_qm = None
    for stage in spec.stages:
        core_h = prices[stage.name].core_h if stage.name in prices else None
        # a price at the machine's reference, no run measured here, is said to be one
        price = "" if detail or core_h is None else (
            f"  [{core_h:g} core-h" + ("" if prices[stage.name].measured else ", unmeasured")
            + "]")
        same_qm = concise and stage.qm_region is not None and stage.qm_region == prior_qm
        if stage.qm_region is not None:
            prior_qm = stage.qm_region
        lines.append(f"{pad}{stage.name}: {stage_words(stage, same_qm=same_qm)}{price}")
        for line in (getattr(comp, "lines", {}) or {}).get(stage.name, []) if detail else []:
            lines.append(f"{pad}    → {line}")
    sampled = comp.sampled_words() if comp is not None else {}
    measured = getattr(comp, "measured", {}) or {}
    lines.append(pad + "deliverables:" + ("" if spec.observables else " (none named)"))
    for name, d in spec.observables.items():
        if d.property:
            lines.append(f"{pad}  {name}: " + observable_words(d, sampled.get(name, "")))
        else:
            how = ", ".join(x for x in (f"by {d.tool}" if d.tool and detail else "",
                                        f"over {d.over}" if d.over else "") if x)
            lines.append(f"{pad}  {name}" + (f" ({how})" if how else ""))
        if detail and d.params:
            lines.append(f"{pad}    measured as "
                         + ", ".join(f"{k} {json.dumps(v)}" for k, v in d.params.items()))
        if (detail or (d.pairs and not concise)) and measured.get(name):
            lines.append(f"{pad}      → {measured[name]}")
    if spec.comparisons:
        lines.append(pad + "comparisons:")
    designs = {facts["comparison"]: facts for facts in comparison_facts(spec)}
    for name, c in spec.comparisons.items():
        effect = (f", expected sign {c.expected_sign}" if c.expected_sign else "") + (
            f", smallest effect that matters {c.meaningful_effect:g}"
            if c.meaningful_effect is not None else "")
        lines += [
            f"{pad}  {name}: {c.observable} of arms {', '.join(c.arms)}; contrast "
            + " minus ".join(c.contrast_arms()) + effect,
            f"{pad}    hypothesis: {c.hypothesis}",
            f"{pad}    competing explanation: {c.competing_explanation}",
            f"{pad}    matched starts: " + "; ".join(
                f"{s.id} ({s.independence.replace('_', ' ')}"
                + (f", of follow-up {s.followup}" if s.followup else "") + ": "
                + ", ".join(f"{arm} on {stage}" for arm, stage in s.stages.items()) + ")"
                for s in c.matched_starts),
            *(f"{pad}    {line}" for line in design_words(designs[name])),
            f"{pad}    follow-ups allowed: " + ("; ".join(
                f"{f.id} when {f.trigger}"
                for f in c.allowed_followups) or "none")]
    held = workflow(spec.workflow.kind) if spec.workflow is not None else None
    if held is not None and held.design_lines is not None:
        lines += held.design_lines(spec.workflow.design, pad)
    fm = spec.force_matching
    if fm is not None:
        e = fm.endpoint
        lines += [
            f"{pad}calibration: {', '.join(fm.targets)} (net charge {fm.net_charge:+d}, "
            f"multiplicity {fm.multiplicity}), fitting {' then '.join(fm.stages)}; "
            f"applies to {fm.applicability}",
            f"{pad}  endpoint: {e.metric} over {e.atoms} ({e.unit}, {e.weighting} weights), "
            f"reduced by {e.required_improvement:.0%} against the parent on selection",
            *(f"{pad}  non-regression: {b.observable} moves at most {b.max_change:g}"
              + (f" {b.unit}" if b.unit else "") + f" ({b.direction})"
              for b in fm.non_regression)]
        if fm.split is not None:
            lines.append(f"{pad}  split: " + "; ".join(
                f"{name} {g.role}" + (f" (conformer {g.conformer})" if g.conformer else "")
                for name, g in fm.split.groups.items()))
    return lines


def _watch_lines(mandate: Mandate, pad: str) -> list[str]:
    terms = watch_terms(mandate)
    if terms is None:
        return [pad + "running-job watch: off"]
    lines = [pad + "running-job watch: " + (
        "bound by this digest" if mandate.recovery.watch is not None else
        "default terms (mandate_write watch changes them; {} turns them off)")]
    if (share := terms.wake_no_step_share) is not None:
        lines.append(f"{pad}  wake at {share * 100:g}% of the execution limit without a new "
                     "MD step since the start or the last step")
    if terms.wake_on_inner_limit:
        lines.append(f"{pad}  wake when the step in progress reaches its inner iteration limit")
    if (t := terms.wake_qm_temperature) is not None:
        reference = f"{t.reference_k:g} K" if t.reference == "fixed" else "the stage's target"
        lines.append(f"{pad}  wake when T(QM) is more than {t.deviation_k:g} K from {reference} "
                     f"in {t.consecutive_samples} consecutive samples")
    if (share := terms.cancel_no_step_share) is not None:
        floor = terms.cancel_min_execution_s
        lines.append(f"{pad}  cancel at {share * 100:g}% with no MD step completed"
                     + (f", not before {floor} s of execution" if floor else ""))
    lines.append(pad + "  applied while a Myrmidon driver runs; otherwise only the scheduler's "
                 "limit applies")
    return lines


def render(mandate: Mandate, spec: SimulationSpec | None = None, *, comp=None, spent=None,
           detail: bool = False, decided: list | None = None, concise: bool = False) -> str:
    """The mandate as the researcher reads it: the question; the GUARDRAILS the approval signs
    — the ceiling against the protocol's estimate and what the study's jobs used and hold in
    flight (``spent``), the pinned system, the locks in the researcher's words —; the PROTOCOL
    as it stands now, compiled and priced (``comp``); the DECISIONS the study's ledger records
    (``decided``, each a ``StudyDecision``: the latest of each category and subject); and
    the revision and short digest the approval binds to. ``detail`` adds what the model and
    an auditor read: the decisions since superseded, each pin's bytes, what each
    lock holds, the recovery terms, the system's files, what the engines are told per stage,
    each stage's price basis, the call that measures each observable and the full digest.
    ``concise`` is a person's screen at the terminal: more than three pins as their count,
    the protocol and the decisions as ``protocol_lines`` and ``decision_lines`` give them
    concise, the revision's reason as its first sentence, and how to read the rest; every
    other rendering (a report's, a client's, the model's) is whole."""
    pad = " " * 14
    lines = [f"QUESTION      {mandate.question}", "",
             f"GUARDRAILS    {cost_words(mandate, comp, spent)}."]
    for name, basis in (getattr(comp, "priced", {}) or {}).items():
        if detail or name in comp.unpriced:
            lines.append(f"{pad}{name}: {basis}")
    pins = mandate.system_pins
    if not pins:
        pinned = "(no files pinned)"
    elif not concise or len(pins) <= 3:
        pinned = "  ".join(p.path + (f" [{p.sha256[:12]}]" if detail else "") for p in pins)
    else:
        shown = ", ".join(Path(p.path).name for p in pins[:3])
        pinned = f"{len(pins)} files pinned ({shown}, +{len(pins) - 3} more)"
    lines.append(pad + "system: " + pinned)
    lines.append(pad + "locks:" + ("" if mandate.locks else " (none: the researcher locked "
                                   "nothing of the protocol)"))
    for rule in mandate.locks:
        held = _keys({**rule.locks, **rule.keys})
        on = "" if rule.target in ("", "*") or not rule.keys else f" ({rule.target})"
        lines.append(f"{pad}  \"{rule.said}\""
                     + (f"  →  {held or 'nothing locked'}{on}" if detail else ""))
    if detail:
        r = mandate.recovery
        deadline = (f"stop and ask after {r.deadline_h:g} h or at the ceiling"
                    if r.deadline_h else "stop and ask at the ceiling")
        lines.append(f"{pad}recovery: {r.reruns} identical rerun(s) of a failed job; up to "
                     f"{r.model_fixes} change(s) by the model outside your locks; {deadline}.")
    lines.extend(_watch_lines(mandate, pad))
    lines.append("")
    lines += (protocol_lines(spec, comp, detail, pad, concise) if spec is not None
              else ["PROTOCOL      (none written: protocol_write states the stages)"])
    lines += ["", "DECISIONS     " + ("recorded in the study" if decided else "(none recorded)")]
    lines += decision_lines(decided or [], pad + "  ", detail, concise)
    if mandate.status == "needs_input":
        lines += ["", "QUESTIONS     " + (mandate.questions[0] if mandate.questions else "")]
        lines += [pad + q for q in mandate.questions[1:]]
    reason = _brief(mandate.reason) if concise else mandate.reason
    lines += ["", f"revision {mandate.revision} · digest "
              + (mandate.digest if detail else mandate.digest[:12])
              + (f" · {reason}" if reason else "")
              + ("  (pass --detail for full files, engine inputs & rationale)" if concise
                 else "")]
    return "\n".join(lines)


def record_review(ws, *, decision: str, issues: list[str], digest: str) -> str:
    """A critic's verdict on the proposal as the mandate on disk stands (``digest`` the
    review's own, of the study it read), in the ledger. Returns the event id."""
    mandate = read_mandate(ws)
    return ws.ledger.append(ProvenanceEvent(
        tool=REVIEW_EVENT, params={"decision": decision, "issues": issues, "digest": digest},
        kind="call", ok=True, timestamp=datetime.now(UTC),
        mandate=mandate.digest if mandate is not None else ""))


def proposal_review(ws, mandate: Mandate, digests: Collection[str] = ()) -> dict | None:
    """The review of this mandate before any spend that stands for it: the latest whose
    findings the researcher accepted (of the study as one of ``digests`` states it, where
    given), else the latest. Its ``decision``, ``findings``, the review's ``digest`` and
    ``event``, ``accepted`` ({reason, approver, event} or None), and ``later``: each review
    after an accepted one that the researcher has not accepted, with its decision, findings,
    digest and event; a later review does not take back an acceptance. None where none
    reviewed it."""
    events = list(ws.ledger.events())
    reviews = [ev for ev in events if ev.tool == REVIEW_EVENT and ev.ok
               and ev.mandate == mandate.digest]
    if not reviews:
        return None
    accepted = {ev.params.get("review"): ev for ev in events
                if ev.tool == REVIEW_ACCEPTED and ev.ok}  # the latest of each review's
    held = next((i for i in range(len(reviews) - 1, -1, -1)
                 if reviews[i].event_id in accepted
                 and (not digests or reviews[i].params.get("digest") in digests)), None)

    def told(ev) -> dict:
        return {"decision": ev.params["decision"], "findings": ev.params["issues"],
                "digest": ev.params["digest"], "event": ev.event_id}

    if held is None:
        return {**told(reviews[-1]), "accepted": None, "later": []}
    said = accepted[reviews[held].event_id]
    return {**told(reviews[held]),
            "accepted": {"reason": said.params["reason"], "approver": said.params["approver"],
                         "event": said.event_id},
            "later": [told(ev) for ev in reviews[held + 1:] if ev.event_id not in accepted]}


def review_accepted(ws, mandate: Mandate, *digests: str) -> bool:
    """Whether the researcher accepted the findings of any review of this mandate before
    spend that was of the study as one of ``digests`` states it (``proposal_review``)."""
    review = proposal_review(ws, mandate, digests) if digests else None
    return review is not None and review["accepted"] is not None


def accept_review(ws, review: dict, *, reason: str, approver: str) -> str:
    """The researcher's decision to proceed past a review's findings, for ``reason``, in the
    ledger with the findings it accepts. Returns the event id."""
    return ws.ledger.append(ProvenanceEvent(
        tool=REVIEW_ACCEPTED, params={"review": review["event"], "digest": review["digest"],
                                      "findings": review["findings"], "reason": reason,
                                      "approver": approver},
        kind="call", ok=True, timestamp=datetime.now(UTC),
        mandate=getattr(read_mandate(ws), "digest", "")))


def review_blocker(review: dict | None, required: bool) -> str:
    """Why a review keeps a mandate from approval: the latest review, where it did not approve
    the mandate and the researcher has not accepted its findings (the latest of the reviews
    after an accepted one, or else the review itself), or none where one is ``required``;
    "" else."""
    if review is None:
        return ("the proposal has not been reviewed: run the workflow to have a critic "
                "review it" if required else "")
    if review["later"]:
        latest = review["later"][-1]
    elif review["accepted"] is None:
        latest = review
    else:
        return ""
    if latest["decision"] == "approve":
        return ""
    return (f"the proposal's review asks for changes ({latest['decision']}): "
            + "; ".join(latest["findings"] or ["no finding stated"])
            + ". Revise the spec, or proceed past them: approve --accept-review REASON")


def over_ceiling(estimate_core_h: float, ceiling_core_h: float) -> str:
    """Why a mandate whose estimate is more than its ceiling cannot be approved as it
    stands, naming both; "" when the ceiling holds the estimate (or none is set)."""
    if not ceiling_core_h or estimate_core_h <= ceiling_core_h:
        return ""
    return (f"its estimate of {estimate_core_h:g} core-h is more than the ceiling of "
            f"{ceiling_core_h:g} core-h: raise the ceiling or shorten the study")


def view(ws, mandate: Mandate | None, comp=None, spent=None, detail: bool = False,
         concise: bool = False) -> dict:
    """What an approval surface shows and checks: the rendering (the researcher's, or with
    ``detail`` the model's and an auditor's; ``concise``, a person's screen), the numbers,
    the digest, and what keeps it from being approved now ("" when nothing does)."""
    blocked = ""
    used, in_flight = (spent.used, spent.in_flight) if spent is not None else (0.0, 0.0)
    if mandate is None:
        why = why_not_holding(ws)
        return {"kind": "mandate", "study": str(ws.root), "text": why, "digest": "",
                "blocked": why}
    if (old := schema_refusal(ws)) is not None:
        blocked = old.message
    elif mandate.status != "ready":
        blocked = "it waits on the researcher's answers: " + " ".join(mandate.questions)
    elif compute_digest(ws, mandate) != mandate.digest:
        blocked = why_not_holding(ws)
    decided = [d for _, d in study_decisions(ws.ledger.events())]
    spec = read_protocol(ws)
    estimate = comp.estimate_core_h if comp is not None else 0.0
    blocked = blocked or over_ceiling(estimate, mandate.ceiling_core_h)
    # a study built from a spec is approved on its proposal's review
    review = proposal_review(ws, mandate)
    blocked = blocked or review_blocker(review, any(
        pin.path.startswith(SPEC_PINS) for pin in mandate.system_pins))
    reviewed = [] if review is None else [
        "", f"REVIEW        {review['decision']} (event {review['event']})",
        *(f"  - {finding}" for finding in review["findings"]),
        *([f"  accepted by {review['accepted']['approver']}: {review['accepted']['reason']}"]
          if review["accepted"] else []),
        *(line for later in review["later"] for line in (
            f"  later review, not accepted: {later['decision']} (event {later['event']})",
            *(f"    - {finding}" for finding in later["findings"])))]
    return {
        "kind": "mandate",
        "study": str(ws.root),
        "question": mandate.question,
        "text": render(mandate, spec, comp=comp, spent=spent, detail=detail,
                       decided=decided, concise=concise)
        + "\n".join(reviewed),
        "watch": watch_view(mandate),
        "digest": mandate.digest,
        "revision": mandate.revision,
        "status": mandate.status,
        "questions": mandate.questions,
        "estimate_core_h": estimate,
        # the stages priced at the machine's reference, no pace of theirs measured here
        "unmeasured": [name for name, p in (getattr(comp, "prices", {}) or {}).items()
                       if p.core_h is not None and not p.measured],
        "estimate": estimate_words(estimate, list(comp.unpriced)) if comp is not None else "",
        "ceiling_core_h": mandate.ceiling_core_h,
        "spent_core_h": round(used + in_flight, 3),
        "used_core_h": used,
        "in_flight_core_h": in_flight,
        "cost": cost_words(mandate, comp, spent),
        "choices": decision_lines([d for d, old in zip(decided, superseded(decided),
                                                       strict=True)
                                   if d.by != "researcher" and not old], ""),
        "approved": mandate.digest in approved_digests(ws),
        "review": review,
        "design_facts": comparison_facts(spec) if spec is not None else [],
        "blocked": blocked,
    }
