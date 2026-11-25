"""Tool registry: the single choke point where rigor is enforced.

Tools are pure functions ``(ToolContext, params) -> Observation`` registered
once with a pydantic params model. The registry — not the tool — handles:

- parameter validation against the schema,
- the one gate: a call that books resources is held to the researcher's approved mandate
  (execution/gate.py); a tool checks its own preconditions inline (`precheck`),
- provenance recording for every call, inputs included, with the ids of the findings
  it surfaced (knowledge that lives in gates, parsers and diagnostics, not in a store).

The same registry backs both the MCP server and the native agent loop.
"""

from __future__ import annotations

import json
import time
import types
import typing
from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import BaseModel, ValidationError

import myrmidon
from myrmidon.core.artifacts import ArtifactRef, consumed_inputs
from myrmidon.core.contracts import Contract, check_outputs, layout_records
from myrmidon.core.mandate import deliverable_findings
from myrmidon.core.mandate import holding as holding_mandate
from myrmidon.core.observation import Observation, ToolError, refused
from myrmidon.core.provenance import (
    CALL_EVENT,
    CALL_FINDINGS,
    CALL_INPUTS,
    CALL_MANDATE,
    ProvenanceEvent,
    new_event_id,
)
from myrmidon.core.validation import (
    CHOICE_KINDS,
    NOBODY,
    ChoiceSettlement,
    Finding,
    Precondition,
    decide,
)
from myrmidon.errors import MyrmidonError, UnknownToolError

ToolFn = Callable[["ToolContext", BaseModel], Observation]


class Refused(MyrmidonError):
    """A tool's own check stopped the call: the findings, the stopping ones first."""

    def __init__(self, findings: list[Finding]):
        super().__init__("; ".join(f.message for f in findings))
        self.findings = findings


class Collected(Exception):
    """What a booking tool's own checks found, handed to the registry before anything
    runs, so it judges them with the submission gate in one decision."""

    def __init__(self, findings: list[Finding]):
        self.findings = findings


#: how ``precheck`` acts in this call: None, it judges; "collect", it hands its findings
#: to the registry (a booking tool, before the gate); "judged", the registry already has
CALL_CHECKS: ContextVar[str | None] = ContextVar("CALL_CHECKS", default=None)


def precheck(ctx: ToolContext, found: list[Finding]) -> None:
    """A tool's own preconditions, checked inline before it acts: a block stops the call
    (raised, and recorded by the registry as refused); a warn is a person's to accept and
    stops a model's call; everything else rides on the result as a finding. A tool that
    books calls it first: the registry collects its findings and judges them with the
    submission gate."""
    mode = CALL_CHECKS.get()
    if mode == "collect":
        raise Collected(found)
    if mode == "judged":
        return
    stopping = [f for f in found if f.severity == "block"
                or (f.severity == "warn" and not getattr(ctx, "person", None))]
    if stopping:
        raise Refused([*stopping, *(f for f in found if f not in stopping)])
    noticed = CALL_FINDINGS.get()
    if noticed is not None:
        noticed.extend(found)

#: the parameters with which a call that realises a choice names the state it takes
#: (``state``: a candidate's key), who decided it (``by``), in which words (``said``) and,
#: where the researcher left it to the model, why (``basis``)
SETTLING = ("state", "by", "said", "basis")
#: the ledger kinds of a call the harness did not let run
STOPS = ("gate_refused", "waiting")

_SCHEMA_HASHES: dict[type[BaseModel], str] = {}
#: the longest description a tool may carry
MAX_DESCRIPTION = 300
#: every tool that books resources takes ``preview``
PREVIEW_HELP = ("true: say what this would cost and whether the approved mandate carries "
                "it (its ceiling, its system, the researcher's decisions); nothing is "
                "submitted")


@dataclass(frozen=True)
class FileReader:
    """A kind of file a tool parses: ``matches`` recognises it, ``param`` takes its path.
    A directory listing offers the call for every file some tool reads, so a model that
    sees a run directory also sees the parser for what is in it."""

    param: str
    matches: Callable[[Path], bool]
    what: str  # "a CPMD output": how the listing names the file


def params_schema_hash(model: type[BaseModel]) -> str:
    """A short hash of a tool's params schema, recorded with every call.

    When a params model changes, every event written before it carries the old hash, so
    a reader of an old ledger can tell which calls were made against a tool that has since
    changed what it takes.
    """
    if model not in _SCHEMA_HASHES:
        import hashlib
        import json

        blob = json.dumps(model.model_json_schema(), sort_keys=True).encode()
        _SCHEMA_HASHES[model] = hashlib.sha256(blob).hexdigest()[:12]
    return _SCHEMA_HASHES[model]


@dataclass
class ToolContext:
    """Injected capabilities — never model-visible."""

    config: object = None  # MyrmidonConfig
    workspace: object = None  # Workspace | None
    backend: object = None  # ExecutionBackend | None
    engines: dict = field(default_factory=dict)  # name -> EngineInfo
    inputsets: object = None  # InputSetStore | None
    protocols: object = None  # ProtocolStore | None — the published pipelines
    # True when no human sees the tool calls (the unattended loop, the runner)
    unattended: bool = False
    # how config.env_script went (execution/envscript.EnvScriptStatus.as_dict()) — doctor shows it
    env_script: dict = field(default_factory=dict)
    # the person at the terminal, by name: set only by a command a person runs
    # (`myrmidon approve`), never by a server or a loop. The one thing a gate can ask for
    # that an agent cannot supply: a warn-level finding is theirs to accept
    person: str | None = None
    # True when a model makes the calls (the MCP server, the native loop); a person's call
    # from the shell leaves it False, so a journal entry knows whose it is
    model_driven: bool = False
    # answers a quick engine call in place of running it (engines/process.py); None runs
    # the engine
    process: object = None
    # the paths the session may touch (core/access.SessionPolicy); None builds it from
    # the study, its project and the config, as a scratch study's caller sets its own
    policy: object = None

    def engine_versions(self) -> dict[str, str]:
        return {name: info.version for name, info in self.engines.items() if info.available}


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    params_model: type[BaseModel]
    tags: frozenset[str] = frozenset()
    requires: frozenset[str] = frozenset()  # engine names that must be available
    expensive: bool = False  # it runs an engine or books: the submission gate applies
    needs_workspace: bool = True
    reads: tuple[FileReader, ...] = ()
    # finds something to act on rather than acts: a lookup, a listing, a status report.
    # The report does not count it as work.
    navigation: bool = False
    # Navigation calls remain excluded; other tools may declare bookkeeping separately.
    counts_as_work: bool = True
    session_opener: bool = False
    # An empty declaration displays the event's first four nonempty parameters.
    report_params: tuple[str, ...] = ()
    # what the tool consumes and produces, by artifact kind (core/contracts.py): the call
    # is checked against it after it runs, and the ledger's edges follow it
    contract: Contract | None = None


def books(spec: ToolSpec) -> bool:
    """Whether a call of this tool books resources: its params state ``resources()``."""
    return callable(getattr(spec.params_model, "resources", None))


def walks(params: BaseModel) -> bool:
    """Whether this call of a booking tool books nothing itself: it makes the tool's calls
    one after another through the registry (its params say so with ``walks()``), and each
    of those is held at the gate on its own."""
    said = getattr(params, "walks", None)
    return bool(callable(said) and said())


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, tuple[ToolSpec, ToolFn]] = {}
        # where a call that books resources runs, what it costs and whether the approved
        # mandate carries it, applied beside the tool's own gate to every such tool
        # (execution/gate.py, installed by register_all); it is told the tool's name
        self.submission_gate: Callable[..., tuple[list[Finding], list[str]]] \
            | None = None
        # Capture a view before the action; the returned function attaches the view after
        # recording. Installed by the composition root, with no higher-layer core import.
        self.result_finalizer: Callable[[ToolContext], Callable[[Observation], None]] \
            | None = None

    def register(self, spec: ToolSpec, fn: ToolFn) -> None:
        if spec.name in self._tools:
            raise MyrmidonError(f"tool '{spec.name}' registered twice")
        # a description is read on every turn a client shows the tool: what it is for, not
        # how it works
        if len(spec.description) > MAX_DESCRIPTION:
            raise MyrmidonError(
                f"tool '{spec.name}': its description is {len(spec.description)} characters; "
                f"at most {MAX_DESCRIPTION}")
        # the gate prices a booking from these fields; a tool that books resources without
        # naming them would be priced as free
        if books(spec):
            fields = getattr(spec.params_model, "RESOURCE_FIELDS", None)
            if not fields or set(fields) - set(spec.params_model.model_fields):
                raise MyrmidonError(
                    f"tool '{spec.name}' books resources and must name the fields its "
                    "cost is computed from in RESOURCE_FIELDS"
                )
            if "preview" not in spec.params_model.model_fields:
                raise MyrmidonError(
                    f"tool '{spec.name}' books resources and must take preview"
                )
            # its own checks are collected before anything books (`_collected`)
            if not _checks_first(fn):
                raise MyrmidonError(
                    f"tool '{spec.name}' books resources and must call precheck first"
                )
            # the cost gate prices every booking before it exists
            if not spec.expensive:
                raise MyrmidonError(
                    f"tool '{spec.name}' books resources and must be expensive=True"
                )
        # a contract over parameters the tool does not take would check nothing
        if spec.contract is not None:
            unknown = spec.contract.params_named() - set(spec.params_model.model_fields)
            if unknown:
                raise MyrmidonError(
                    f"tool '{spec.name}': its contract names parameters it does not have: "
                    f"{', '.join(sorted(unknown))}"
                )
            unread = {out.when.split(".", 1)[0] for out in spec.contract.produces
                      if out.when} - set(spec.contract.consumes)
            if unread:
                raise MyrmidonError(
                    f"tool '{spec.name}': its contract conditions an output on parameters "
                    f"it does not consume: {', '.join(sorted(unread))}"
                )
            # a call that realises a choice names the state taken and who decided it
            lacking = set(SETTLING) - set(spec.params_model.model_fields)
            if spec.contract.realises and lacking:
                raise MyrmidonError(
                    f"tool '{spec.name}' realises a choice and must take "
                    f"{', '.join(sorted(lacking))}")
        self._tools[spec.name] = (spec, fn)

    def specs(self) -> list[ToolSpec]:
        return [spec for spec, _ in self._tools.values()]

    def get(self, name: str) -> ToolSpec:
        if name not in self._tools:
            raise UnknownToolError(f"unknown tool '{name}'")
        return self._tools[name][0]

    def function(self, name: str) -> ToolFn:
        """The registered function behind a tool, for reading what it checks."""
        if name not in self._tools:
            raise UnknownToolError(f"unknown tool '{name}'")
        return self._tools[name][1]

    def available(self, engines: dict) -> list[ToolSpec]:
        """Specs whose engine requirements are satisfied on this machine."""
        up = {name for name, info in engines.items() if getattr(info, "available", False)}
        return [spec for spec, _ in self._tools.values() if spec.requires <= up]

    def readers(self, path: Path) -> list[tuple[str, FileReader]]:
        """The tools that parse this file, with how; empty for most files."""
        out = []
        for spec, _ in self._tools.values():
            for reader in spec.reads:
                try:
                    if reader.matches(path):
                        out.append((spec.name, reader))
                except OSError:
                    continue
        return sorted(out, key=lambda pair: pair[0])

    def call(self, name: str, ctx: ToolContext, raw_params: dict) -> Observation:
        event = CALL_EVENT.set(new_event_id())
        mandate = CALL_MANDATE.set("")
        try:
            finish = None
            view_error = None
            if self.result_finalizer is not None:
                try:
                    finish = self.result_finalizer(ctx)
                except Exception as exc:  # a view failure must not prevent the action
                    view_error = f"{type(exc).__name__}: {exc}"
            obs = self._call(name, ctx, raw_params)
            if finish is not None:
                try:
                    shown = obs.model_copy(deep=True)
                    finish(shown)
                    obs = shown
                except Exception as exc:  # preserve the completed action's original result
                    view_error = f"{type(exc).__name__}: {exc}"
            if view_error is not None:
                obs.findings = [*obs.findings, Finding(
                    id="STUDY_VIEW_FAILED",
                    message=f"The study view could not be derived: {view_error}")]
            return obs
        finally:
            CALL_MANDATE.reset(mandate)
            CALL_EVENT.reset(event)

    def _call(self, name: str, ctx: ToolContext, raw_params: dict) -> Observation:
        if name not in self._tools:
            raise UnknownToolError(f"unknown tool '{name}'")
        spec, fn = self._tools[name]

        try:
            params = spec.params_model.model_validate(lenient(spec.params_model, raw_params))
        except ValidationError as exc:
            missing = sorted({".".join(str(p) for p in e["loc"]) for e in exc.errors()
                              if e["type"] == "missing"})
            return Observation(
                ok=False, summary=f"invalid parameters for {name}: {exc}",
                error=ToolError(code="INVALID_PARAMS", message=str(exc),
                                hint="correct the parameters the message names"
                                + (f"; give {', '.join(missing)}" if missing else "")),
                failure="invalid_params")

        if spec.needs_workspace and ctx.workspace is None:
            return Observation(
                ok=False, summary=f"{name} needs an open study",
                error=ToolError(code="NO_STUDY", message=f"{name} needs an open study",
                                hint="study_open with no path opens the active one or names "
                                "this project's studies; study_create makes a new one"),
                failure="no_workspace")

        # the choices of the study this call depends on: an open one makes the call wait
        # with its question; a settled one is recorded on the call and fills what it states
        try:
            params, settled, waits = _settle(name, spec, ctx, params)
        except Refused as exc:
            waits, settled = _refusal(name, exc.findings, []), []
        if waits is not None:
            self._record(ctx, spec, params.model_dump(mode="json", exclude_none=True), waits,
                         [], [], duration_s=0.0,
                         kind="waiting" if waits.failure == WAITING else "gate_refused")
            return waits

        unsized: list[Finding] = []
        sized = getattr(params, "sized", None)
        if callable(sized) and ctx.workspace is not None:
            # what the call leaves unset that the study can fill (a walltime from the run's
            # length, a deliverable's measurement): filled before anything judges it or the
            # ledger records it, so both see the call that is made
            try:
                params = sized(ctx)
            except Exception as exc:  # noqa: BLE001 — the call runs as given, and says so
                unsized.append(Finding(
                    id="CALL_NOT_SIZED",
                    message=f"{name} could not fill what the call left unset "
                    f"({type(exc).__name__}: {exc}); it runs as given"))

        booking = books(spec) and not walks(params)
        if booking:
            # the approved mandate a submission is made under: its event and its job say so
            held = holding_mandate(ctx.workspace)
            CALL_MANDATE.set(held.digest if held is not None else "")

        # what this call consumes, hashed before the tool can touch it: the registry
        # records the data-flow edges so no tool has to remember to
        dumped = params.model_dump(mode="json", exclude_none=True)
        inputs = (consumed_inputs(dumped, ctx.workspace.root, ctx.workspace.origin)
                  if ctx.workspace else [])
        inputs += _included(name, inputs, ctx)

        approved_ids: list[str] = []  # warn-severity ids a person's own call accepted
        findings: list[Finding] = [*unsized]

        # the one gate: a booking against the mandate, with the tool's own checks. A block
        # refuses; a warn refuses unless a person makes the call
        submission = self.submission_gate if booking else None
        judged = submission is not None
        if submission is not None:
            try:
                found = [*_collected(fn, ctx, params), *submission(ctx, params, name)[0]]
            except Exception as exc:  # a gate bug is a refusal the model is told, never a
                # crash of the session it runs in (an OSError from a gate's stat, say)
                obs = Observation(ok=False, failure="raised",
                                  summary=f"{name}'s gate raised {type(exc).__name__}: "
                                  f"{exc}; the call was not made",
                                  error=ToolError(code="GATE_RAISED", message=str(exc)))
                self._record(ctx, spec, dumped, obs, approved_ids, inputs,
                             duration_s=0.0, kind="gate_refused", settled=settled)
                return obs
            decision = decide(found, person=bool(ctx.person))
            approved_ids = decision.approved
            findings = decision.advisory
            if booking and getattr(params, "preview", False):
                previewed = _preview(name, decision, params)
                self._record(ctx, spec, dumped, previewed, approved_ids, inputs,
                             duration_s=0.0, kind="observe", settled=settled)
                return previewed
            if not decision.allowed:
                refused = _refusal(name, [*decision.blocking, *decision.unapproved],
                                   decision.advisory)
                self._record(ctx, spec, dumped, refused, approved_ids, inputs,
                             duration_s=0.0, kind="gate_refused", settled=settled)
                return refused

        start = time.monotonic()
        consumed = CALL_INPUTS.set(inputs)
        raised = CALL_FINDINGS.set([])
        checks = CALL_CHECKS.set("judged" if judged else None)
        try:
            obs = fn(ctx, params)
        except Refused as exc:
            obs = _refusal(name, exc.findings, [])
        except MyrmidonError as exc:
            obs = Observation(ok=False, summary=f"{name} failed: {exc}", failure="raised",
                              error=ToolError(code="FAILED", message=str(exc)))
        except Exception as exc:  # tool bug or dependency failure: stay structured
            import traceback

            tb = "".join(traceback.format_exception(exc)).splitlines()
            obs = Observation(
                ok=False,
                summary=f"{name} raised {type(exc).__name__}: {exc}",
                log_tail="\n".join(tb[-15:]),
                failure="raised",
                error=ToolError(code="RAISED", message=f"{type(exc).__name__}: {exc}"),
            )
        finally:
            noticed = CALL_FINDINGS.get()
            CALL_FINDINGS.reset(raised)
            CALL_INPUTS.reset(consumed)
            CALL_CHECKS.reset(checks)
        duration = time.monotonic() - start

        if not obs.ok and obs.error is None:
            # a failure that states no code is the harness's fault: said, never silent
            obs.error = ToolError(code="FAILURE_UNCODED", message=obs.summary)
            obs.findings = [*obs.findings, Finding(
                id="FAILURE_UNCODED", message=f"{name} failed without stating a code")]
        if obs.failure != "gate_refused":
            obs.findings = [*findings, *noticed, *obs.findings]
            # a warn the tool's own check let through is one the person calling accepted
            approved_ids = [*approved_ids, *(f.id for f in noticed if f.severity == "warn"
                                             and f.id not in approved_ids)]
        if obs.ok and ctx.workspace is not None:
            # a number the approved mandate names as a deliverable, measured otherwise; the
            # call has run, so a fault here is said and the call is still recorded
            try:
                obs.findings = [*obs.findings,
                                *deliverable_findings(ctx.workspace, name, dumped)]
            except Exception as exc:  # noqa: BLE001
                obs.findings = [*obs.findings, Finding(
                    id="DELIVERABLE_CHECK_FAILED",
                    message=f"the mandate's deliverables could not be compared: {exc}")]
        if obs.ok and spec.contract is not None and ctx.workspace is not None:
            # the tool held to its contract: a kind it declared it would write under
            # these inputs and did not record is said, never passed over
            missing, read_findings = check_outputs(spec.contract, ctx, dumped, obs.artifacts)
            obs.findings = [*obs.findings, *read_findings, *(
                Finding(id="CONTRACT_OUTPUT_MISSING",
                        message=f"{name}: {note}")
                for note in missing)]
        self._record(
            ctx, spec, dumped, obs, approved_ids, inputs,
            duration_s=duration, kind="gate_refused" if obs.failure == "gate_refused"
            else obs.kind, settled=settled,
        )
        return obs

    def _record(
        self,
        ctx: ToolContext,
        spec: ToolSpec,
        params: dict,
        obs: Observation,
        approved: list[str],
        inputs: list[ArtifactRef],
        duration_s: float,
        kind: str = "call",
        settled: list[ChoiceSettlement] | None = None,
    ) -> None:
        workspace = ctx.workspace
        if workspace is None:
            return
        if not obs.record and obs.ok:
            return  # e.g. an unchanged job poll: nothing happened worth a ledger line
        obs.choices_settled = list(settled or [])
        if kind in STOPS and stop_reason(spec.name, obs) == _last_stop(workspace):
            obs.findings = [*obs.findings, Finding(
                id="STOPPED_AGAIN",
                message=f"{spec.name} was stopped twice in a row for one reason, with "
                f"nothing recorded between ({stop_reason(spec.name, obs)[1]}): do not make "
                "this call again as it stands; the researcher is told",
                details={"tool": spec.name, "reason": stop_reason(spec.name, obs)[1]})]
        bound = CALL_MANDATE.get()
        # what a measuring call read, as its typed result states it for the event
        measured = obs.result.measured() if obs.result is not None else {}
        if measured and not bound:  # a measurement is of the mandate holding when made
            held = holding_mandate(workspace)
            bound = held.digest if held is not None else ""
        # a look is not a step of the study: its event names what the observation itself
        # read, never the files its parameters happen to name
        event_inputs = (list(obs.inputs) if kind == "observe"
                        else _merge_inputs(inputs, obs.inputs))
        event = ProvenanceEvent(
            event_id=CALL_EVENT.get() or new_event_id(),
            tool=spec.name,
            params=params,
            command=obs.command,
            engine_versions=ctx.engine_versions(),
            myrmidon_version=myrmidon.__version__,
            inputs=event_inputs,
            outputs=obs.artifacts,
            warnings_acknowledged=approved,
            ok=obs.ok,
            error=obs.error,
            findings=obs.findings,
            duration_s=round(duration_s, 3),
            exit_code=getattr(obs, "exit_code", None),
            log_tail=obs.log_tail,
            kind=kind,
            knowledge_refs=knowledge_refs(obs),
            params_schema=params_schema_hash(spec.params_model),
            mandate=bound,
            measured=measured,
            result=obs.result,
            layouts=layout_records(spec.contract, ctx, params, event_inputs, obs.artifacts)
            if spec.contract is not None and obs.ok else [],
            synthetic=workspace.ledger.synthetic(event_inputs, obs.artifacts),
            choices_stated=obs.choices_stated if obs.ok else [],
            choices_settled=obs.choices_settled,
        )
        obs.provenance_id = workspace.ledger.append(event)


#: why the registry did not carry a call out that waits on the researcher's answer
WAITING = "waiting_on_researcher"


def stop_reason(tool: str, stopped) -> tuple[str, str, str]:
    """What identifies a stop, of an observation or of its ledger event: the tool, the code
    it was stopped with (a refusal's error, a wait's finding) and the choice it waits on."""
    first = stopped.findings[0] if stopped.findings else None
    code = stopped.error.code if stopped.error else (first.id if first else "")
    return tool, code, str(first.details.get("choice", "")) if first else ""


def _last_stop(workspace) -> tuple[str, str, str] | None:
    """The reason of the last call the harness stopped in this study, while no call recorded
    since has succeeded; None once one has."""
    last = None
    for ev in workspace.ledger.events():
        if ev.kind in STOPS:
            last = stop_reason(ev.tool, ev)
        elif ev.ok:
            last = None
    return last


def _settle(name: str, spec: ToolSpec, ctx: ToolContext, params: BaseModel
            ) -> tuple[BaseModel, list[ChoiceSettlement], Observation | None]:
    """The call held to each choice its contract says it realises (``Contract.realises``):
    (the call with the parameters of the state taken filled in, the settlements to record
    on it, and, where a choice is open and the call does not settle it, the result that
    waits with its question in place of running).

    The choice met is the one the study states about the file or subject the call names
    (``core/lineage.py::choice_met``). The state taken is the candidate the call names by
    its key, or the one its hand-given parameters are those of. A statement of one
    candidate whose every way was computed asks nothing and is settled by the method.
    Any other is settled by the researcher's words (``by='researcher'``, ``said``), or as an
    earlier call settled the same state. A kind a named protocol settles
    (``ChoiceKind.delegated``) is never the model's: a call that names no state, no state
    parameters and no ``by``, on a choice no earlier call settled, takes the kind's first
    protocol's state, realised the protocol's own way and written onto the call, with no
    one's words (a call may name the protocol itself: ``by='protocol'``, ``protocol``); a
    state the call names that is not the protocol's is refused. Where the protocol gives
    no state the call waits with the question and the protocol's reason, and is refused
    where nobody can be asked or the call named the protocol. For any other kind, by the
    model where they delegated it (``by='model'``, ``said``, ``basis``) or with a basis
    where nobody is reachable. For a kind a protocol settles, whether anyone is reachable
    decides only what happens where a person is needed. The researcher's words are
    recorded, never read. A file
    of the study no statement is about takes its state's own parameters with who decided
    it, and is recorded as not among the states computed. What is left to the tool's own
    check, which names what is wrong: a ``state`` that is no candidate's key, and a
    parameter that names no file."""
    contract = spec.contract
    if contract is None or not contract.realises or ctx.workspace is None:
        return params, [], None
    from myrmidon.core.lineage import choice_met, settled_unstated

    ws = ctx.workspace
    fields = getattr(params, "STATE_FIELDS", ())
    settled: list[ChoiceSettlement] = []
    for kind, param in contract.realises.items():
        value = getattr(params, param, None)
        if not value:
            continue
        explicit = {f: getattr(params, f) for f in fields
                    if getattr(params, f, None) is not None}
        choice, prior, event = choice_met(ws, kind, str(value)) or (None, None, "")
        if choice is None and not ws.resolve(str(value)).is_file():
            continue  # it names no file: the tool's own check says so
        choice_id = choice.id if choice else f"{kind}:{ws.relpath(ws.resolve(str(value)))}"
        if choice is None:  # what an earlier call on these bytes settled, by hand
            prior = settled_unstated(ws, choice_id, str(value))
        states = choice.candidates if choice else ()
        candidate = choice.candidate(params.state) if choice else None
        if choice is not None and params.state is not None and candidate is None:
            continue
        if candidate is not None and explicit and not _realises(candidate, explicit):
            raise Refused([Precondition(
                id="CHOICE_STATE_CONFLICT",
                message=f"{', '.join(explicit)} as given are not those of the state "
                f"'{candidate.key}' as the study states it", suggestion="name the state "
                "alone; or, for a state that is not among those computed, its own "
                "parameters without state",
                needs=["state", *explicit])])
        if candidate is None and explicit:  # a computed state, given by its parameters
            candidate = next((c for c in states if _realises(c, explicit)), None)
        only = states[0] if len(states) == 1 and choice.complete else None
        said, basis = (params.said or "").strip(), params.basis
        kind_of = CHOICE_KINDS.get(kind)
        protocol_kind = kind_of is not None and kind_of.delegated is not None
        delegated = kind_of.delegated if protocol_kind and choice is not None else None
        by = getattr(params, "by", None)
        protocol, reason = None, None
        if delegated is not None and by == "protocol" and prior is not None \
                and prior.by == "researcher":
            raise Refused([Precondition(
                id="CHOICE_STATE_CONFLICT",
                message="the researcher named " + (
                    "a state by its own parameters" if prior.chosen == "custom"
                    else f"'{prior.chosen}'") + f" for {choice.subject}: a protocol does "
                "not override a state the researcher named",
                suggestion="make the call without state, by, said and protocol: the state "
                "the researcher named stands", needs=["by", "protocol"])])
        if delegated is not None and by == "protocol":
            protocol = getattr(params, "protocol", None)
        elif (delegated is not None and by is None and params.state is None and not explicit
              and prior is None and only is None):
            protocol = kind_of.protocols[0] if kind_of.protocols else None
        if delegated is not None and protocol:
            taken = delegated(choice, protocol)
            if isinstance(taken, Precondition) and (ctx.unattended or by == "protocol"):
                raise Refused([taken])
            if isinstance(taken, Precondition):
                # a person is needed: the question is put to them with the protocol's reason
                reason, protocol = taken, None
            elif (candidate is not None and candidate.key != taken.key) or (
                    explicit and explicit != {f: v for f, v in taken.realised_by.items()
                                              if v is not None}):
                raise Refused([Precondition(
                    id="CHOICE_STATE_CONFLICT",
                    message=f"the state given is not '{taken.key}' as the protocol realises "
                    "it: a protocol's state and its way are its own",
                    suggestion="make the call without state and its parameters: the "
                    "protocol's state is taken; or, for a state the researcher named, with "
                    "state, by='researcher' and said",
                    needs=["state", *explicit])])
            else:
                candidate = taken
        if candidate is None and not explicit:
            candidate = only or (choice.candidate(prior.chosen) if prior and choice
                                 else None)
        chosen = candidate.key if candidate else "custom" if explicit or prior else ""
        # a candidate is realised as the call gave it, where it gave one of its ways
        state = (explicit or dict(candidate.realised_by)) if candidate else explicit or (
            dict(prior.params) if prior else {})
        if (prior is not None and candidate is not None and prior.chosen == chosen
                and not explicit and not protocol and _realises(candidate, prior.params)):
            # the way an earlier call settled it (a protocol's own) is the way it is taken
            state = dict(prior.params)
        same = prior is not None and (prior.chosen, prior.params) == (chosen, state)
        who: dict = {}
        if not chosen or (choice is None and not explicit):
            pass
        elif candidate is not None and candidate is only and by is None:
            who = {"by": "method", "basis": "one state is possible for it"}
        elif same and (by is None or (ctx.unattended and not protocol_kind)):
            # the state an earlier call settled stands, whoever makes the call again
            who = {"by": prior.by, "said": prior.said, "basis": prior.basis,
                   "references": prior.references, "protocol": prior.protocol,
                   "settings": prior.settings}
        elif delegated is not None and protocol:
            # the protocol named the state and realises it its own way: nobody's words
            who = {"by": "protocol", "said": "", "protocol": protocol,
                   "settings": {**candidate.realised_by,
                                "started_from": candidate.started_from}}
        elif by == "researcher" and said and protocol_kind:
            # a state the researcher named, in the goal or an answer: whether anyone can be
            # asked now does not decide the state of a kind a protocol settles
            who = {"by": "researcher", "said": said}
        elif ctx.unattended:
            # a kind a protocol settles is never the model's to settle
            who = ({"by": "model", "said": NOBODY}
                   if basis is not None and not protocol_kind else {})
        elif by == "researcher" and said:
            who = {"by": "researcher", "said": said}
        elif by == "model" and said and basis is not None and not protocol_kind:
            who = {"by": "model", "said": said}
        if not who:
            return params, [], _waits(name, kind, choice, choice_id, str(value), params,
                                      unattended=ctx.unattended, reason=reason,
                                      settled_before=prior is not None)
        if basis is not None and who["by"] != "method" and "references" not in who:
            who |= {"basis": basis.says,
                    "references": [r.model_dump() for r in basis.references]}
        settled.append(ChoiceSettlement.by_harness(
            choice_id=choice_id, event=event, chosen=chosen, params=state, **who))
        params = params.model_copy(update={**state, **(
            {"state": candidate.key} if candidate else {}), **(
            {"by": "protocol", "protocol": who["protocol"], "said": who["said"]}
            if who["by"] == "protocol" else {})})
    return params, settled, None


def _realises(candidate, explicit: dict) -> bool:
    """Whether hand-given state parameters are those of a way the statement says gives the
    candidate: the one it is realised by, or any other of its ways."""
    return any(explicit == {f: v for f, v in way.items() if v is not None}
               for way in (candidate.realised_by, *candidate.ways))


def _waits(name: str, kind: str, choice, choice_id: str, value: str, params: BaseModel,
           *, unattended: bool, reason: Precondition | None = None,
           settled_before: bool = False) -> Observation:
    """The result of a call that meets an open choice it does not settle: not an error, the
    question to put to the researcher and the call that would then be accepted, with
    ``reason`` (why a protocol that settles the kind did not) as why it is asked;
    ``settled_before``: an earlier call settled the choice, and stands for a call naming no
    state. Where
    nobody can be asked it is a refusal naming the call that goes on: for a kind a protocol
    settles, the call naming no state (where the statement gives the protocol its states)
    or the researcher's named state; for any other, the state the model takes, with
    why."""
    fields = list(getattr(params, "STATE_FIELDS", ()))
    by_hand = (f"put the question to the researcher and make this call with "
               f"{', '.join(fields)} (the state's own parameters), by and said")
    kind_of = CHOICE_KINDS.get(kind)
    delegable = kind_of is not None and kind_of.delegated is not None
    # a kind a protocol settles, on a statement with states: a call that names no state
    # takes the protocol's, where the protocol gives one
    plain = (f"make this call without state, its parameters ({', '.join(fields)}), by and "
             "said: " + (
        "the state settled before stands" if settled_before else
        "the harness takes the one state computed, or the protocol's, where there is one")
        if delegable and choice is not None and choice.candidates and reason is None else "")
    named = (("" if choice is not None else "make the selection that writes this file "
              "again, so its possible states are computed and stated; or ")
             + "give the state the researcher named (in the goal or an answer)"
             + (" by its key in state" if choice is not None and choice.candidates else
                f" by its own parameters ({', '.join(fields)})")
             + " with by='researcher' and said (their words)")
    if choice is not None and choice.candidates:
        question = choice.question()
        suggestion = ("put this question to the researcher, then make this call with state "
                      "(the key of the state they name), by='researcher' and said (their "
                      "words); " + (
                          "words that only say to go on ('continue', 'ok', an approval) "
                          "choose nothing: ask again" + (f"; or {plain}" if plain else "")
                          if delegable
                          else "where they leave it to you: by='model', said (their words), "
                          "state and basis (why this state)"))
        found = {"id": "CHOICE_OPEN", "needs": ["state", "by", "said"],
                 "details": {"choice": choice_id, "kind": kind, "states": [
                     {"key": c.key, "label": c.label} for c in choice.candidates]}}
    elif choice is not None:
        question, suggestion = choice.question(), by_hand
        found = {"id": "CHOICE_OPEN", "needs": [*fields, "by", "said"],
                 "details": {"choice": choice_id, "kind": kind, "states": []}}
    else:
        question = (f"The possible states of {value} were computed by no step of this "
                    "study. Which state of it is simulated, and who decided that?")
        suggestion = ("make the selection that writes this file again, so its possible "
                      "states are computed and stated; or " + by_hand)
        found = {"id": "CHOICE_NOT_STATED", "needs": [*fields, "by", "said"],
                 "details": {"choice": choice_id, "kind": kind}}
    if reason is not None:
        question = f"{reason.message}.\n{question}"
        found["details"]["reason"] = reason.id
    if unattended and delegable:
        raise Refused([Precondition(
            message=question, suggestion="nobody can be asked in this session: "
            + (f"{plain}; or {named}" if plain else named) + "; else the run stops here",
            **found)])
    if unattended:
        raise Refused([Precondition(
            message=question, suggestion="nobody can be asked in this session: name the "
            "state taken and state why in basis",
            **(found | {"needs": ["state", *fields, "basis"]}))])
    return Observation(
        ok=False, failure=WAITING,
        summary=f"{name} waits on the researcher and has not run: its finding holds the "
        f"question. Next: {suggestion}.",
        findings=[Finding(message=question, suggestion=suggestion, **found)])


def _checks_first(fn: ToolFn) -> bool:
    """Whether the function's first statement (after its docstring) calls `precheck`."""
    import ast
    import inspect
    import textwrap

    try:
        tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
    except (OSError, TypeError, SyntaxError):
        return False
    body = next((n.body for n in ast.walk(tree)
                 if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef)), [])
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
        body = body[1:]
    first = body[0] if body else None
    return (isinstance(first, ast.Expr) and isinstance(first.value, ast.Call)
            and getattr(first.value.func, "id", "") == "precheck")


def _collected(fn: ToolFn, ctx: ToolContext, params: BaseModel) -> list[Finding]:
    """A booking tool's own findings, collected without running it: its first statement is
    `precheck`, which hands them over in this mode."""
    token = CALL_CHECKS.set("collect")
    try:
        fn(ctx, params)
    except (Collected, Refused) as found:  # a refusal raised before precheck is its finding
        return found.findings
    finally:
        CALL_CHECKS.reset(token)
    raise MyrmidonError("a tool that books must call precheck before it acts")


def _refusal(name: str, stopping: list[Finding],
             rest: list[Finding]) -> Observation:
    """A call that did not run: the stopping finding as the error, and every finding."""
    obs = refused([*stopping, *rest], failure="gate_refused",
                  summary=f"{name} refused: " + " ".join(f.message for f in stopping))
    if stopping[0].severity == "warn" and not stopping[0].suggestion:
        obs.error.hint = ("the researcher's to accept: say what it is and what it costs, "
                          "and end the turn")
    return obs


def _preview(name: str, decision, params) -> Observation:
    """What a booking would meet, said without making it: the booking (its walltime and
    ranks as the call is sized), the price and the mandate's verdict, every finding."""
    said = [w.message for w in (*decision.blocking, *decision.unapproved, *decision.advisory)]
    verdict = "would be submitted" if decision.allowed else "would not be submitted"
    stopping = [*decision.blocking, *decision.unapproved]
    booking = params.resources()  # a booking tool's, as the gate priced it
    return Observation(
        ok=decision.allowed, summary=f"preview of {name}: {verdict}; nothing was submitted. "
        + " ".join(said), findings=[*stopping, *decision.advisory],
        error=ToolError(code=stopping[0].id, message=stopping[0].message,
                        hint=stopping[0].suggestion or "") if stopping else None,
        walltime_min=booking.walltime_min, ntasks=booking.ntasks)


def _included(tool: str, inputs: list[ArtifactRef], ctx: ToolContext) -> list[ArtifactRef]:
    """The files the call's inputs include (a topology's ``#include``d .itp files): the
    engine reads them with the file that names them, so they are inputs too, under its
    role."""
    from myrmidon.core.contracts import includes_of
    from myrmidon.core.lineage import kind_read

    if ctx.workspace is None:
        return []
    root = ctx.workspace.root.resolve()
    origin = Path(ctx.workspace.origin).resolve() if ctx.workspace.origin else None
    seen = {ref.path for ref in inputs}
    out = []
    for ref in inputs:
        kind = kind_read(tool, ref.role) or ""
        for path in includes_of(kind, ctx.workspace.resolve(ref.path)):
            real = path.resolve()
            inside = real.is_relative_to(root)
            if not inside and not (origin is not None and real.is_relative_to(origin)):
                continue  # a library file, not the study's nor the researcher's
            rel = ctx.workspace.relpath(path) if inside else str(real)
            if rel in seen:
                continue
            seen.add(rel)
            out.append(ArtifactRef.from_path(path, f"{ref.role}.include",
                                             root=root if inside else None))
    return out


#: how a value with no value is spelled by a model writing JSON as text
NONE_SPELLINGS = ("none", "null")


def takes_none(annotation) -> bool:
    return type(None) in typing.get_args(annotation)


def takes_list(annotation) -> bool:
    """A list, or a union one of whose members is a list (never a list inside a dict)."""
    if typing.get_origin(annotation) is list:
        return True
    union = typing.get_origin(annotation) in (typing.Union, types.UnionType)
    return union and any(typing.get_origin(a) is list for a in typing.get_args(annotation))


def lenient(model: type[BaseModel], raw: dict) -> dict:
    """A call's parameters with the spellings whose meaning is not in doubt read as meant:
    ``"None"`` or ``"null"`` for a field that takes no value, a bare string for a list of
    one, a string holding a JSON list for that list."""
    if not isinstance(raw, dict):
        return raw
    out = dict(raw)
    for name, value in raw.items():
        field = model.model_fields.get(name)
        if field is None or not isinstance(value, str):
            continue
        annotation = field.annotation
        if takes_none(annotation) and (value.strip().lower() in NONE_SPELLINGS or (
                not value.strip() and str not in typing.get_args(annotation))):
            out[name] = None  # spelled as no value, or left empty where words are no value
        elif takes_list(annotation):
            text = value.strip()
            if text.startswith("["):
                try:
                    parsed = json.loads(text)
                except ValueError:
                    parsed = None
                if isinstance(parsed, list):
                    out[name] = parsed
                    continue
            out[name] = [value]
    return out


def contract_of(tool: str) -> Contract | None:
    """The registered tool's contract; None for an unknown tool or one without."""
    try:
        return REGISTRY.get(tool).contract
    except UnknownToolError:
        return None


def knowledge_refs(obs: Observation) -> list[str]:
    """The ids of the findings this observation carries: gate warnings and advisories.
    They name durable knowledge — a gate, a parser field — so a ledger event says which
    of it was in play."""
    ids: list[str] = []
    for finding in obs.findings:
        if finding.id not in ids:
            ids.append(finding.id)
    # an input set's pitfalls: the findings it warns of when it is chosen
    ids += [ref for ref in getattr(obs, "pitfalls", None) or [] if ref not in ids]
    return ids + [ref for ref in obs.refs if ref not in ids]


def _merge_inputs(
    from_params: list[ArtifactRef], from_tool: list[ArtifactRef]
) -> list[ArtifactRef]:
    """The registry's view of what was consumed, with the tool's own the authority.

    A tool that records an input names it better than a parameter walk can — it knows
    the file it opened, and it knows a file it consumed that no parameter named.
    """
    by_path = {ref.path: ref for ref in from_params}
    for ref in from_tool:
        by_path[ref.path] = ref
    return list(by_path.values())


REGISTRY = ToolRegistry()


def tool(
    name: str,
    *,
    description: str,
    tags: frozenset[str] | set[str] = frozenset(),
    requires: frozenset[str] | set[str] = frozenset(),
    expensive: bool = False,
    needs_workspace: bool = True,
    reads: tuple[FileReader, ...] = (),
    navigation: bool = False,
    counts_as_work: bool = True,
    session_opener: bool = False,
    report_params: tuple[str, ...] = (),
    contract: Contract | None = None,
    registry: ToolRegistry = REGISTRY,
):
    """Register a tool. The decorated function's second argument must be
    annotated with its pydantic params model."""

    def decorate(fn: ToolFn) -> ToolFn:
        import inspect

        sig = inspect.signature(fn)
        param_names = list(sig.parameters)
        if len(param_names) != 2:
            raise MyrmidonError(f"tool '{name}' must take (ctx, params)")
        annotation = sig.parameters[param_names[1]].annotation
        if isinstance(annotation, str):  # from __future__ annotations
            annotation = inspect.get_annotations(fn, eval_str=True)[param_names[1]]
        if not (isinstance(annotation, type) and issubclass(annotation, BaseModel)):
            raise MyrmidonError(f"tool '{name}': params must be a pydantic model")
        spec = ToolSpec(
            name=name,
            description=description,
            params_model=annotation,
            tags=frozenset(tags),
            requires=frozenset(requires),
            expensive=expensive,
            needs_workspace=needs_workspace,
            reads=tuple(reads),
            navigation=navigation,
            counts_as_work=counts_as_work,
            session_opener=session_opener,
            report_params=tuple(report_params),
            contract=contract,
        )
        registry.register(spec, fn)
        return fn

    return decorate
