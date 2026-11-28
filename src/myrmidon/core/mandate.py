"""The mandate: the researcher's authority to the model, bounded.

One document per study, `mandate.yaml`, in a research proposal's shape: the question, the
system and the files that are it, the method, what the researcher decided and what the model
proposes on their behalf, the deliverables, the cost and its ceiling, and what the harness may
do without them. The researcher reads it rendered as sentences (:func:`render`) and approves
it once; the submission gate reads the same file afterwards.

Its digest covers the file without the digest, the current contents of every file in
``system.files`` and of every file it pins (``system.manifest``, the resolved selections in
``system.resolved``): an edited mandate, a replaced system file or a pinned file whose bytes
changed is a different mandate, and an approval given for the old digest does not hold for
it. A schema 3 mandate names the system's parts by the ids its manifest gives them
(components, groups) and by the selections it defines; a schema 2 file states its
``subsystems`` in the topology's vocabulary and keeps the digest it was approved with; a
schema 1 file is refused (``MANDATE_SCHEMA_UNSUPPORTED``). A schema 2 study is history: read,
its digest verified, never written over, revised or booked under (``MANDATE_SCHEMA_FROZEN``). An
approval is a ledger event (``mandate_approve``) recorded by the researcher's own act —
`myrmidon approve`, a client's dialog, Hermes's `/approve` — never by a tool the model is
handed.

Nothing here knows an engine: a file's kind is the contracts' (core/contracts.py), and a
decision's keys are spelled as the target that reads them spells them.
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import UTC, datetime
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from pydantic_core import PydanticCustomError

from myrmidon.core import simulation
from myrmidon.core.artifacts import ArtifactRef
from myrmidon.core.evidence import PreparedForm, Reference, study_decisions
from myrmidon.core.provenance import ProvenanceEvent
from myrmidon.core.simulation import (
    DEFAULT_RESTRAINED,
    Hamiltonian,
    Pin,
    SimulationSpec,
    Stage,
    SystemSpec,
    _Strict,
    constraint_words,
    field_value,
    file_hash,
    holds,
    lock_path,
    observable_words,
    parameter_set_problems,
    pruned,
    selection_words,
    stage_graph_problems,
    stage_words,
)
from myrmidon.core.validation import Finding, Locks, Precondition
from myrmidon.core.workspace import MANDATE_FILE
from myrmidon.text import YAML_LOADER

#: the ledger's name for a researcher's approval of a mandate; not a registered tool
APPROVE_EVENT = "mandate_approve"
MANDATE_ROLE = "mandate"
#: where every revision written is kept, by revision and digest
ARCHIVE_DIR = "mandates"
MAX_QUESTIONS = 3
#: the schema a mandate is written in: its parts named by the system's manifest
SCHEMA = 3


class System(SystemSpec):
    """The system as a schema 2 or 3 mandate states it, its Hamiltonian among its fields."""

    hamiltonian: Hamiltonian = Field(default_factory=Hamiltonian)


class Method(_Strict):
    """The stages as a schema 2 or 3 mandate states them, under the protocol they follow."""

    protocol: str = ""
    stages: list[Stage] = Field(default_factory=list)

    @model_validator(mode="after")
    def _graph(self) -> Method:
        said = stage_graph_problems(self.stages)
        if said:
            raise ValueError(said[0])
        return self

    def stage(self, name: str | None) -> Stage | None:
        return next((s for s in self.stages if s.name == name), None)



class Decision(_Strict):
    """What the researcher decided, in their words (``said``), and what it locks: stage
    fields by path in ``locks`` (``production.duration_ps``, ``nvt.restraints``, or
    ``*.temperature_k`` / ``temperature_k`` for every stage), or engine keys on a target in
    ``keys`` (a tool's parameter, the backend's booking, ``*`` for every parameter file).
    A constraint is a scalar (equal), a list (one of; a list field's value as a whole) or
    ``{min, max}`` (within)."""

    said: str
    locks: Locks = Field(default_factory=dict)
    target: str = "*"
    keys: dict[str, Any] = Field(default_factory=dict)
    preparations: list[Proposal] = Field(default_factory=list, description=
        "set by the harness: prepared forms held by this decision")


class Proposal(_Strict):
    """What the model proposes on the researcher's behalf, with where it comes from. A
    choice derived from a recorded call (``derived_choice``) names that call's ``event``;
    its ``source`` is the basis the call was given and ``references`` what it rests on."""

    what: str
    derived: bool | None = None  # the harness recomputes this proposal from the current mandate
    # what the proposal would fix, as a decision would lock it: stage fields by path, or
    # keys on a target
    locks: Locks = Field(default_factory=dict)
    target: str = "*"
    keys: dict[str, Any] = Field(default_factory=dict)
    source: str = ""
    event: str = Field(default="", description="set by the harness: the recorded call a "
                       "derived choice comes from, one per molecule a call prepared")
    references: list[Reference] = Field(default_factory=list)
    comments: list[str] = Field(default_factory=list)


Decision.model_rebuild()


def derived_choice(event: ProvenanceEvent, form: PreparedForm) -> Proposal:
    """The state a recorded call prepared a molecule in, as an approval reads it: its
    hydrogens and net charge, who chose it and in which words, and the basis the call was
    given. The mandate associates this record with a locking decision or a proposal."""
    keys = {"net_charge": form.net_charge, **({"ph": form.ph} if form.ph is not None else {})}
    charge = "0" if form.net_charge == 0 else f"{form.net_charge:+d}"
    what = f"{form.molecule}: {form.hydrogens} hydrogens at net charge {charge}" + (
        f' (reported from the researcher: "{form.said}")' if form.by == "researcher" else "")
    return Proposal(
        what=what, target=event.tool, keys=keys, source=form.basis.says if form.basis else "",
        event=event.event_id, references=list(form.basis.references) if form.basis else [])


class Decisions(_Strict):
    yours: list[Decision] = Field(default_factory=list)
    proposed: list[Proposal] = Field(default_factory=list)


#: what a proposal sets that the researcher reads first: a charge, a protonation, a force field
_READ_FIRST = re.compile(r"charge|proton|force[ _-]?field", re.IGNORECASE)


def choices(decisions: Decisions) -> list[str]:
    """The proposed decisions as an approval lists them: their count, then one line each
    with its source, those whose words or the fields they set name a charge, a protonation
    or a force field first. Empty when none was proposed."""
    def first(p: Proposal) -> bool:
        return bool(_READ_FIRST.search(" ".join([p.what, *p.locks, *p.keys])))

    held = [line for d in decisions.yours if d.preparations
            for line in [f'Prepared forms held by your decision: "{d.said}"',
                         *(line for p in d.preparations for line in proposal_lines(p))]]
    ordered = sorted(decisions.proposed, key=lambda p: not first(p))
    if not ordered:
        return held
    n = len(ordered)
    return [*held, f"{n} choice{'' if n == 1 else 's'} made for you:"] + [
        line for p in ordered for line in proposal_lines(p)]



#: how a reference of each kind is shown: checked to exist in the study, or as stated
_AS = {"event": "resolved", "file": "resolved", "knowledge": "loaded version",
       "source": "as cited",
       "researcher": "the researcher's words, as the model reports them"}


def proposal_lines(p: Proposal, indent: str = "  ") -> list[str]:
    """One proposal as an approval shows it: its words and its source; a choice derived from
    a recorded call with its basis, or the words "no basis stated", and each reference it
    rests on, as resolved in the study or as cited."""
    if not p.event:
        return [f"{indent}{p.what}" + (f"  ({p.source})" if p.source else ""),
                *(f"{indent}  rests on {r.kind} {r.ref} ({_AS[r.kind]}): {r.claim}"
                  for r in p.references)]
    return [f"{indent}{p.what}",
            f"{indent}  basis: {p.source}" if p.source else f"{indent}  no basis stated",
            *(f"{indent}  rests on {r.kind} {r.ref} ({_AS[r.kind]}): {r.claim}"
              for r in p.references),
            *(f"{indent}  model comment: {comment}" for comment in p.comments)]


class Cost(_Strict):
    estimate_core_h: float = 0.0
    ceiling_core_h: float = 0.0
    #: stages the estimate leaves out: not priced yet (each one's reason is in the render)
    unpriced: list[str] = Field(default_factory=list)


def estimate_words(cost: Cost) -> str:
    """The estimate as every approval says it, with the stages it leaves out; "" for a
    mandate nothing prices at all."""
    left = ", ".join(cost.unpriced)
    if cost.estimate_core_h:
        return (f"estimated {cost.estimate_core_h:g} core-h"
                + (f" without {left}, which nothing prices yet" if left else ""))
    return f"not estimated: {left} not priced yet" if left else ""


def cost_words(cost: Cost, spent=None) -> str:
    """The cost as every approval says it: the estimate, the ceiling the approval allows at
    most, then what the study's jobs used and hold in flight (``spent``, its ``used`` and
    ``in_flight``: execution/jobs.py::Spend)."""
    used, in_flight = (spent.used, spent.in_flight) if spent is not None else (0.0, 0.0)
    return (f"{estimate_words(cost) or 'not priced'}; at most {cost.ceiling_core_h:g} "
            f"core-h; {used:g} core-h used, {in_flight:g} in flight")


class Recovery(_Strict):
    reruns: int = 1
    model_fixes: int = 2
    deadline_h: float | None = None


class Mandate(_Strict):
    model_config = ConfigDict(populate_by_name=True)

    schema_version: int = Field(default=SCHEMA, alias="schema")
    question: str
    system: System = Field(default_factory=System)
    method: Method = Field(default_factory=Method)
    decisions: Decisions = Field(default_factory=Decisions)
    #: each as the file states it; what it measures is the protocol's (``spec``)
    deliverables: list[dict[str, Any]] = Field(default_factory=list)
    cost: Cost = Field(default_factory=Cost)
    recovery: Recovery = Field(default_factory=Recovery)
    status: Literal["ready", "needs_input"] = "needs_input"
    questions: list[str] = Field(default_factory=list, max_length=MAX_QUESTIONS)
    revision: int = 1
    #: why this revision was written, when it revises an earlier one
    reason: str = ""
    digest: str = ""

    @field_validator("schema_version")
    @classmethod
    def _supported(cls, value: int) -> int:
        if value < 2:  # the oldest schema read: 2
            raise PydanticCustomError(
                "MANDATE_SCHEMA_UNSUPPORTED",
                "a schema {schema} mandate is not read: a new study writes its own",
                {"schema": value})
        return value

    @model_validator(mode="after")
    def _restrained_atoms(self) -> Mandate:
        """A schema 3 restraint named by its target alone holds its heavy atoms, written out;
        a schema 2 file's word keeps what its topology's switches held."""
        if self.schema_version >= 3:
            for stage in self.method.stages:
                stage.restraints = [r if r.atoms else r.model_copy(
                    update={"atoms": DEFAULT_RESTRAINED}) for r in stage.restraints]
        return self

    @model_validator(mode="after")
    def _protocol(self) -> Mandate:
        """Each stage runs on a parameter set the mandate holds, and each deliverable names
        an observable over its stages."""
        said = parameter_set_problems(self.method.stages, self.system.files)
        if said:
            raise ValueError(said[0])
        self.spec()
        return self

    def spec(self) -> SimulationSpec:
        """The protocol the mandate states, holding the mandate's own stages and system
        files: a change to one is a change to the other."""
        from myrmidon.core.simulation import legacy_observable

        system = SystemSpec.model_construct(**{k: getattr(self.system, k)
                                               for k in SystemSpec.model_fields})
        spec = SimulationSpec.model_construct(
            protocol=self.method.protocol, system=system, hamiltonian=self.system.hamiltonian,
            stages=self.method.stages, observables={})
        spec._restrained = DEFAULT_RESTRAINED if self.schema_version >= 3 else ""
        spec.observables = {str(d.get("name", "")): legacy_observable(d, spec)
                            for d in self.deliverables}
        return spec

    def pins(self) -> list[Pin]:
        """Every auxiliary or supplied content pin; system roots are held separately."""
        return self.spec().pins()

    def rules(self) -> list[Decision]:
        """What compiles and checks a stage defer to as settled: the researcher's decisions,
        then each proposal's engine keys under its words (a proposal locks no stage field)."""
        return [*self.decisions.yours,
                *(Decision(said=p.what, target=p.target, keys=p.keys)
                  for p in self.decisions.proposed if p.keys)]

    def body(self) -> dict:
        """The file's fields without the digest, in the order the file has them. What a
        field leaves unset is left out, so the file says only what was stated, and a
        mandate written before a field existed holds the digest it was approved with."""
        body = self.model_dump(mode="json", by_alias=True, exclude={"digest"})
        for stage, dumped in zip(self.method.stages, body["method"]["stages"], strict=True):
            dumped["kind"] = stage._kind_as_written or dumped["kind"]
        if self.schema_version >= 3:
            return _pruned(body)
        for key in ("manifest", "selections", "resolved"):
            body["system"].pop(key, None)
        # a schema 2 file is hashed as it was written: restraints as words, a region's
        # subsystems
        for stage in body["method"]["stages"]:
            stage["restraints"] = [r["target"] for r in stage["restraints"]]
            if stage.get("qm_region"):
                region = stage["qm_region"]
                stage["qm_region"] = {"subsystems": region.pop("components"), **region}
        return _pruned(body)


#: fields a mandate keeps even when empty: the file's own shape
_KEPT = frozenset({"questions", "files", "stages", "deliverables", "yours", "proposed",
                   "restraints", "reason", "protocol", "description"})


def _pruned(value):
    return pruned(value, kept=_KEPT)


def lock_findings(mandate: Mandate) -> list[str]:
    """What keeps the decisions' locks from binding the method as written: a stage the
    method does not name, a field a stage does not have, a stage whose value breaks a lock
    on it."""
    stages = {s.name: s for s in mandate.method.stages}
    out = []
    for decision in mandate.decisions.yours:
        for path, constraint in decision.locks.items():
            on, field = lock_path(path)
            root = field.split(".")[0]
            if on != "*" and on not in stages:
                out.append(f"\"{decision.said}\" locks {path}: no stage {on!r} in the "
                           f"method (stages: {', '.join(stages) or 'none'})")
                continue
            if root not in simulation.LOCKABLE:
                out.append(f"\"{decision.said}\" locks {path}: a stage has no field "
                           f"{root!r} (fields: {', '.join(simulation.LOCKABLE)})")
                continue
            for stage in ([stages[on]] if on != "*" else stages.values()):
                value = field_value(stage, field)
                if on == "*" and value is None:
                    continue  # every stage's lock binds the stages that have the field
                if not holds(value, constraint):
                    out.append(f"\"{decision.said}\" locks {path} to {constraint_words(constraint)}"
                               f", and stage {stage.name} has {value}: make them agree")
    return out


def compute_digest(ws, mandate: Mandate) -> str:
    """sha256 over the file without its digest and the current contents of every system
    file and every pinned file, by their own hashes, in the order the file lists them."""
    h = hashlib.sha256(json.dumps(mandate.body(), sort_keys=True).encode())
    for f in mandate.system.files:
        h.update(f"\n{f.path}\0{file_hash(ws, f.path) or 'missing'}".encode())
    for pin in mandate.pins():
        h.update(f"\n{pin.path}\0{file_hash(ws, pin.path) or 'missing'}".encode())
    return h.hexdigest()


def pinned_changes(ws, mandate: Mandate) -> list[str]:
    """Each pinned file whose bytes are not the ones the mandate binds, or that is gone."""
    return [pin.path for pin in mandate.pins() if file_hash(ws, pin.path) != pin.sha256]



def read_mandate(ws) -> Mandate | None:
    """The mandate on disk; None when the study has none or it does not parse."""
    if ws is None:
        return None
    path = ws.root / MANDATE_FILE
    if not path.is_file():
        return None
    try:
        return Mandate.model_validate(yaml.load(path.read_text(), Loader=YAML_LOADER) or {})
    except (OSError, ValueError, yaml.YAMLError):
        return None


def schema_refusal(ws) -> Precondition | None:
    """The study's mandate file, when its schema is older than 3, as the refusal that says
    so: schema 1 is not read, schema 2 is read as history and never written over, revised
    or booked under. None for schema 3, or no file. The file's own ``schema`` key decides,
    so a file :func:`read_mandate` cannot validate is still named for what it is."""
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
    """Hash the system files, compute the digest, write `mandate.yaml`, and keep a copy of
    the revision under the study's state directory."""
    files = [f.model_copy(update={"sha256": file_hash(ws, f.path) or ""})
             for f in mandate.system.files]
    mandate = mandate.model_copy(update={
        "system": mandate.system.model_copy(update={"files": files})})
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


def approvals(ws) -> list[MandateApproval]:
    """Every approval of a mandate this study's ledger records, oldest first."""
    if ws is None:
        return []
    return [MandateApproval(event_id=ev.event_id, digest=str(ev.params.get("digest", "")),
                            approver=str(ev.params.get("approver", "")),
                            via=str(ev.params.get("via", "")), timestamp=ev.timestamp)
            for ev in ws.ledger.events()
            if ev.tool == APPROVE_EVENT and ev.ok and ev.kind == "call"]


def approved_digests(ws) -> set[str]:
    return {a.digest for a in approvals(ws)}


def holding(ws) -> Mandate | None:
    """The mandate on disk when an approval of exactly it holds: it is ready, its digest is
    the one computed now from the file and the system files, and that digest was approved."""
    mandate = read_mandate(ws)
    if mandate is None or mandate.status != "ready" or not mandate.digest:
        return None
    if compute_digest(ws, mandate) != mandate.digest:
        return None
    return mandate if mandate.digest in approved_digests(ws) else None


def why_not_holding(ws) -> str:
    """Why no mandate holds, in one sentence; "" when one does."""
    if (old := schema_refusal(ws)) is not None:
        return old.message
    mandate = read_mandate(ws)
    if mandate is None:
        if ws is not None and (ws.root / MANDATE_FILE).is_file():
            return f"{MANDATE_FILE} does not parse: write it again with mandate_write"
        return "this study has no mandate: mandate_write, then the researcher approves it"
    if mandate.status != "ready":
        return "the mandate waits on the researcher's answers to its questions"
    # an approved mandate changes by a revision; a draft is simply written again
    rewrite = ("mandate_write with revise=true and the reason, which the researcher "
               "approves" if mandate.digest in approved_digests(ws) else "mandate_write")
    changed = [f.path for f in mandate.system.files if file_hash(ws, f.path) != f.sha256]
    if changed:
        return (f"the system file(s) {', '.join(changed)} changed since the mandate was "
                f"written: write it again over the system as it is ({rewrite})")
    moved = pinned_changes(ws, mandate)
    if moved:
        return (f"the pinned file(s) {', '.join(moved)} are gone or changed since the mandate "
                f"was written: write it again ({rewrite})")
    if compute_digest(ws, mandate) != mandate.digest:
        return f"{MANDATE_FILE} was edited by hand: write it with {rewrite}"
    if mandate.digest not in approved_digests(ws):
        return (f"mandate revision {mandate.revision} ({mandate.digest[:12]}) is not "
                "approved yet: the researcher approves it")
    return ""


def record_approval(ws, mandate: Mandate, *, approver: str, via: str, origin: str = "",
                    myrmidon_version: str = "") -> str:
    """The researcher's yes, in the ledger: the mandate file and every system file, hashed,
    under the digest they read. Returns the event id."""
    inputs = [ArtifactRef.from_path(ws.root / MANDATE_FILE, MANDATE_ROLE, ws.root)]
    for f in mandate.system.files:
        path = ws.resolve(f.path)
        inputs.append(ArtifactRef(path=f.path, role=f.kind, sha256=f.sha256,
                                  size_bytes=path.stat().st_size if path.is_file() else 0))
    for pin in mandate.pins():
        path = ws.resolve(pin.path)
        role = next((file.role for stage in mandate.method.stages
                     for file in (stage.seed.files if stage.seed else []) if file.pin == pin),
                    "manifest" if pin.digest else "selection")
        inputs.append(ArtifactRef(path=pin.path, role=role,
                                  sha256=pin.sha256,
                                  size_bytes=path.stat().st_size if path.is_file() else 0))
    event = ProvenanceEvent(
        tool=APPROVE_EVENT,
        params={"digest": mandate.digest, "approver": approver, "via": via,
                "origin": origin, "revision": mandate.revision,
                "ceiling_core_h": mandate.cost.ceiling_core_h},
        inputs=inputs, myrmidon_version=myrmidon_version, kind="call", ok=True,
        timestamp=datetime.now(UTC), mandate=mandate.digest)
    return ws.ledger.append(event)



def _keys(keys: dict[str, Any]) -> str:
    return ", ".join(f"{k} {constraint_words(v)}" for k, v in keys.items())


def _on(target: str) -> str:
    return "" if target in ("", "*") else f" ({target})"


def deliverable_findings(ws, tool: str, params: dict) -> list[Finding]:
    """What a call may measure otherwise than a deliverable of the holding mandate states:
    the deliverables of this tool whose first parameter the call shares and whose other
    parameters it sets otherwise — said only when the call matches none of them wholly,
    since a call can measure one deliverable exactly and another one never."""
    mandate = read_mandate(ws) if ws is not None else None
    if mandate is None:
        return []
    return [*_measured_otherwise(ws, mandate, tool, params),
            *_measured_on(ws, mandate, tool, params)]


def _matches(d, tool: str, params: dict) -> bool:
    """Whether a call measures observable ``d``: its tool, with every parameter that defines
    it."""
    return (d.tool.split()[0:1] == [tool] and bool(d.params)
            and all(params.get(k) == v for k, v in d.params.items()))


def _measured_on(ws, mandate: Mandate, tool: str, params: dict) -> list[Finding]:
    """A deliverable over a stage the method names, measured on a run's output that no run
    of that stage wrote: an ad-hoc run, or another stage's, does not stand in for it."""
    from myrmidon.core.artifacts import consumed_inputs
    from myrmidon.core.lineage import lineage

    spec = mandate.spec()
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
                    else "a run of no stage the mandate names")
            out.append(Finding(
                id="DELIVERABLE_STAGE_MISMATCH",
                message=f"if this call measures {name!r}, it measures it on {path}, which "
                f"{made} wrote, not stage {d.over}",
                suggestion=f"stage_prepare stage={d.over} writes its run input; run it with "
                f"stage_run stage={d.over} and measure its output"))
    return out


def _measured_otherwise(ws, mandate: Mandate, tool: str, params: dict) -> list[Finding]:
    mine = [(name, d) for name, d in mandate.spec().observables.items()
            if d.params and d.tool.split()[0:1] == [tool]]
    if not mine:
        return []
    same = [(name, d) for name, d in mine
            if params.get(next(iter(d.params))) == next(iter(d.params.values()))]
    if not same or any(all(params.get(k) == v for k, v in d.params.items()) for _, d in same):
        return []
    if holding(ws) is None:  # what an unapproved mandate states binds nothing yet
        return []
    out: list[Finding] = []
    for name, d in same:
        differ = [f"{k} {params.get(k)!r}, not {v!r}" for k, v in d.params.items()
                  if params.get(k) != v]
        out.append(Finding(
            id="DELIVERABLE_MEASURED_OTHERWISE",
            message=f"if this call measures {name!r}, it measures it otherwise than the "
            "approved mandate states: " + "; ".join(differ),
            suggestion="measure it as the mandate states, or revise the mandate with the "
            "reason; a different measurement needs nothing"))
    return out


def render(mandate: Mandate, spent=None,
           compiled: dict[str, list[str]] | None = None,
           priced: dict[str, str] | None = None,
           measured: dict[str, str] | None = None, detail: bool = False,
           core_h: dict[str, float | None] | None = None,
           sampled: dict[str, str] | None = None, decided: list | None = None) -> str:
    """The mandate as the researcher reads it: the question, the system, the stages in
    physical words with their prices (``core_h``), the decisions in the researcher's words and
    those the study's ledger records (``decided``, each a ``StudyDecision``), the
    deliverables with what their stages write for them (``sampled``), the cost against the
    ceiling with what the study's jobs used and hold in flight (``spent``), and the revision
    and short digest the approval binds to. ``detail`` adds what the model and an auditor
    read: the system's files, what the engines are told per stage (``compiled``), each
    stage's price basis (``priced``), the locks each decision sets, the call that measures
    each deliverable (``measured``), the recovery terms and the full digest, as the caller
    compiled them."""
    pad = " " * 14
    priced = priced or {}
    lines = [f"QUESTION      {mandate.question}", ""]
    lines.append(f"SYSTEM        {mandate.system.description or '(no description)'}")
    if detail and mandate.system.files:
        lines.append(pad + "files: " + "  ".join(
            f"{f.source or f.path} [{f.kind}]" for f in mandate.system.files))
    for name, sub in mandate.system.subsystems.items():
        lines.append(f"{pad}{name}: {sub.kind}, " + (", ".join(sub.names()) or "unnamed")
                     + (f", charge {sub.charge:g}" if sub.charge is not None else ""))
    for name, pin in mandate.system.resolved.items():
        defined = mandate.system.selections.get(name)
        lines.append(f"{pad}{name}: {pin.atoms} atoms"
                     + (f", charge {pin.charge:g}" if pin.charge is not None else "")
                     + (f" ({selection_words(defined)})" if defined else ""))
    if detail and mandate.system.manifest:
        lines.append(f"{pad}manifest: {mandate.system.manifest.path}")
    ham = mandate.system.hamiltonian
    if ham.mm or ham.qm or ham.coupling:
        lines.append(pad + "energy: " + "; ".join(x for x in (
            f"MM {ham.mm}" if ham.mm else "",
            f"QM {ham.qm.describe()}" if ham.qm else "",
            f"coupled by {ham.coupling.scheme}" if ham.coupling else "") if x))
    lines.extend(pad + line for line in ham.evidence)
    lines.append("")
    method = mandate.method.protocol or "(no published protocol named)"
    lines.append(f"METHOD        {method}")
    for stage in mandate.method.stages:
        price = ("" if detail or (core_h or {}).get(stage.name) is None
                 else f"  [{core_h[stage.name]:g} core-h]")
        lines.append(f"{pad}{stage.name}: {stage_words(stage)}{price}")
        for line in (compiled or {}).get(stage.name, []) if detail else []:
            lines.append(f"{pad}    → {line}")
    lines.append("")
    yours = mandate.decisions.yours
    proposed = mandate.decisions.proposed
    lines.append("DECISIONS     yours" + ("" if yours else "      (none recorded)"))
    for d in yours:
        locked = _keys({**d.locks, **d.keys})
        lines.append(f"{pad}  \"{d.said}\""
                     + (f"  →  {locked or 'nothing locked'}" + (_on(d.target) if d.keys
                                                                 else "") if detail else ""))
    if detail:
        for d in yours:
            if d.preparations:
                lines.append(f'{pad}  prepared under "{d.said}"')
                lines += [pad + line for p in d.preparations for line in proposal_lines(p)]
        lines.append(pad + "proposed" + ("" if proposed else "   (none)"))
        for p in proposed:
            source = f"  ({p.source})" if p.source and not p.event else ""
            said = "".join(x for x in (f"  →  would lock {_keys(p.locks)}" if p.locks else "",
                                       f"  →  {_keys(p.keys)}" if p.keys else ""))
            lines.append(f"{pad}  {p.what}{said}{_on(p.target)}{source}")
            lines += [pad + line for line in proposal_lines(p)[1:]]
    else:
        lines += [pad + line for line in choices(mandate.decisions)] or [
            pad + "no choices made for you"]
    if decided:
        lines.append(pad + "recorded in the study")
    for d in decided or []:
        who = f'you: "{d.said}"' if d.by == "researcher" else d.by
        lines.append(f"{pad}  {d.category}, {d.subject}: {d.choice} ({who})")
    lines.append("")
    observables = mandate.spec().observables
    lines.append("DELIVERABLES  " + ("" if observables else "(none named)"))
    for name, d in observables.items():
        if d.property:
            lines.append(f"{pad}{name}: "
                         + observable_words(d, (sampled or {}).get(name, "")))
        else:
            how = ", ".join(x for x in (f"by {d.tool}" if d.tool and detail else "",
                                        f"over {d.over}" if d.over else "") if x)
            lines.append(f"{pad}{name}" + (f" ({how})" if how else ""))
        if detail and d.params:
            lines.append(f"{pad}  measured as "
                         + ", ".join(f"{k} {json.dumps(v)}" for k, v in d.params.items()))
        if (detail or d.pairs) and (measured or {}).get(name):
            lines.append(f"{pad}    → {measured[name]}")
    lines.append("")
    lines.append(f"COST          {cost_words(mandate.cost, spent)}.")
    for name, basis in priced.items():
        if detail or name in mandate.cost.unpriced:
            lines.append(f"{pad}{name}: {basis}")
    if detail:
        r = mandate.recovery
        deadline = f"stop and ask after {r.deadline_h:g} h or at the ceiling" \
            if r.deadline_h else "stop and ask at the ceiling"
        lines += ["", f"RECOVERY      {r.reruns} identical rerun(s) of a failed job; up to "
                  f"{r.model_fixes} change(s) by the model outside your decisions; {deadline}."]
    if mandate.status == "needs_input":
        lines += ["", "QUESTIONS     " + (mandate.questions[0] if mandate.questions else "")]
        lines += [pad + q for q in mandate.questions[1:]]
    lines += ["", f"revision {mandate.revision} · digest "
              + (mandate.digest if detail else mandate.digest[:12])
              + (f" · {mandate.reason}" if mandate.reason else "")]
    return "\n".join(lines)


def view(ws, mandate: Mandate | None, spent=None,
         compiled: dict[str, list[str]] | None = None,
         priced: dict[str, str] | None = None,
         measured: dict[str, str] | None = None, detail: bool = False,
         core_h: dict[str, float | None] | None = None,
         sampled: dict[str, str] | None = None) -> dict:
    """What an approval surface shows and checks: the rendering (the researcher's, or with
    ``detail`` the model's and an auditor's), the numbers, the digest, and what keeps it
    from being approved now ("" when nothing does)."""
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
    return {
        "kind": "mandate",
        "study": str(ws.root),
        "question": mandate.question,
        "text": render(mandate, spent, compiled, priced, measured, detail=detail,
                       core_h=core_h, sampled=sampled,
                       decided=[d for _, d in study_decisions(ws.ledger.events(),
                                                              forms=False)]),
        "digest": mandate.digest,
        "revision": mandate.revision,
        "status": mandate.status,
        "questions": mandate.questions,
        "estimate_core_h": mandate.cost.estimate_core_h,
        "estimate": estimate_words(mandate.cost),
        "ceiling_core_h": mandate.cost.ceiling_core_h,
        "spent_core_h": round(used + in_flight, 3),
        "used_core_h": used,
        "in_flight_core_h": in_flight,
        "cost": cost_words(mandate.cost, spent),
        "choices": choices(mandate.decisions),
        "approved": mandate.digest in approved_digests(ws),
        "blocked": blocked,
    }

