"""Recorded steps and the tool registry: the single choke point where rigor is enforced.

A step is a function ``(ToolContext, request, **kwargs) -> Observation`` its owning package
declares with ``@recorded``: its ledger name, its contract, the files it parses, whether it
needs a study and, for one that books resources, the gate it is held to. Called from Python
or through a tool, the step runner — not the step — handles:

- what the request leaves to the study, filled (``sized``) before anything judges it,
- the one gate: a call that books resources is held to the researcher's approved mandate
  (execution/gate.py), with the step's own preconditions (`precheck`); a booking step that
  declares no gate refuses,
- provenance recording for every call, inputs hashed before it runs, with the ids of the
  findings it surfaced (knowledge that lives in gates, parsers and diagnostics, not in a
  store), and its outputs held to its contract.

A tool (``@tool``) names a step to the model: its description and the params model that
reads a model's call, a subclass of the step's request. The same registry backs both the
MCP server and the native agent loop.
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
from myrmidon.core.validation import Finding, Precondition, decide
from myrmidon.errors import MyrmidonError, UnknownToolError

ToolFn = Callable[["ToolContext", BaseModel], Observation]


# The validated booking as it entered dispatch, for recovery if the process exits
# before the normal observation reaches the ledger.
CALL_SUBMISSION = ContextVar("submission", default=None)


class StandingBooking(MyrmidonError):
    def __init__(self, observation):
        super().__init__(observation.summary)
        self.observation = observation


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


@dataclass(frozen=True)
class RecoveryAssignment:
    """Server authority for one stopped attempt, valid only under its recovery lock."""

    stage: str
    submission: str
    mandate_digest: str
    check: Callable[[], str]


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
    # answers a quick engine call in place of running it (engines/process.py); None runs
    # the engine
    process: object = None
    # the paths the session may touch (core/access.SessionPolicy); None builds it from
    # the study, its project and the config, as a scratch study's caller sets its own
    policy: object = None
    recovery: RecoveryAssignment | None = None
    # A server may narrow dispatch for this context, including calls made by another tool.
    tool_scope: Callable | None = None
    actor: str | None = None
    # the provenance ids of what a workflow's operator sessions did, which its execution
    # digest lists (``orchestration/report.execution_digest``); None outside a workflow
    operator_events: Callable[[], list[str]] | None = None
    # the most characters of a file a result of this session holds as one page; None for
    # a client that states no such page
    page_chars: int | None = None
    # the skills a workflow role is given; None: every one shipped
    skills: tuple[str, ...] | None = None

    # Changing the active study cannot relax the session's restrictions.
    session_blinded: bool = False

    def activate(self, workspace) -> None:
        self.session_blinded = self.blinded
        self.workspace = workspace

    @property
    def blinded(self) -> bool:
        return self.session_blinded or (self.workspace is not None and self.workspace.blinded)

    def engine_versions(self) -> dict[str, str]:
        return {name: info.version for name, info in self.engines.items() if info.available}


@dataclass(frozen=True)
class Step:
    """A recorded step as its owning package declares it: the name the ledger records it
    under, the request model its calls are, and what the runner holds each call to."""

    name: str
    fn: Callable  # (ctx, request, **kwargs) -> Observation: the step's own body
    request_model: type[BaseModel]
    contract: Contract | None = None
    reads: tuple[FileReader, ...] = ()
    needs_workspace: bool = True
    external: bool = False
    expensive: bool = False  # it runs an engine or books: the submission gate applies
    # engine names that must be available; a function of none, for names only the loaded
    # engines know, read when a tool names the step
    requires: frozenset[str] | Callable[[], frozenset[str]] = frozenset()
    # finds something to act on rather than acts: a lookup, a listing, a status report.
    # The report does not count it as work.
    navigation: bool = False
    counts_as_work: bool = True
    # where a call that books resources runs, what it costs and whether the approved
    # mandate carries it (execution/gate.py); told the step's name
    gate: Callable[..., tuple[list[Finding], list[str]]] | None = None
    # A read-only view that authorizes its own dependencies before any file scan.
    isolated_read: Callable[[dict], bool] | None = None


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


def _books(model) -> bool:
    """Whether a call of this request model books resources: it states ``resources()``."""
    return callable(getattr(model, "resources", None))


def books(spec: ToolSpec) -> bool:
    """Whether a call of this tool books resources: its params state ``resources()``."""
    return _books(spec.params_model)


def walks(params: BaseModel) -> bool:
    """Whether this call of a booking tool books nothing itself: it makes the tool's calls
    one after another through the registry (its params say so with ``walks()``), and each
    of those is held at the gate on its own."""
    said = getattr(params, "walks", None)
    return bool(callable(said) and said())


#: every recorded step, by the name the ledger records it under
STEPS: dict[str, Step] = {}

#: the step a tool is calling on behalf of its registry call, and the request it was handed:
#: that step's own entry runs its body without recording again; any other step, or this one
#: with another request (a walk's next stage), records its own event
_ACTIVE_STEP: ContextVar[tuple[str, int] | None] = ContextVar("_ACTIVE_STEP", default=None)


def _held_to(name: str, model: type[BaseModel], contract: Contract | None,
             fn: Callable | None, expensive: bool) -> None:
    """What a step or tool must declare to be judged as it runs: a booking's priced fields,
    its preview, its checks first; a contract over parameters it takes."""
    if _books(model):
        # the gate prices a booking from these fields; a step that books resources without
        # naming them would be priced as free
        fields = getattr(model, "RESOURCE_FIELDS", None)
        if not fields or set(fields) - set(model.model_fields):
            raise MyrmidonError(f"'{name}' books resources and must name the fields its cost "
                                "is computed from in RESOURCE_FIELDS")
        if "preview" not in model.model_fields:
            raise MyrmidonError(f"'{name}' books resources and must take preview")
        # its own checks are collected before anything books (`_collected`)
        if fn is not None and not _checks_first(fn):
            raise MyrmidonError(f"'{name}' books resources and must call precheck first")
        # the cost gate prices every booking before it exists
        if not expensive:
            raise MyrmidonError(f"'{name}' books resources and must be expensive=True")
    # a contract over parameters the step does not take would check nothing
    if contract is not None:
        unknown = contract.params_named() - set(model.model_fields)
        if unknown:
            raise MyrmidonError(f"'{name}': its contract names parameters it does not have: "
                                f"{', '.join(sorted(unknown))}")
        unread = {out.when.split(".", 1)[0] for out in contract.produces
                  if out.when} - set(contract.consumes)
        if unread:
            raise MyrmidonError(f"'{name}': its contract conditions an output on parameters "
                                f"it does not consume: {', '.join(sorted(unread))}")


def _request_model(fn: Callable, name: str) -> type[BaseModel]:
    """The pydantic model a function's second parameter is annotated with."""
    import inspect

    params = list(inspect.signature(fn).parameters.values())
    if len(params) < 2:
        raise MyrmidonError(f"'{name}' must take (ctx, request)")
    annotation = params[1].annotation
    if isinstance(annotation, str):  # from __future__ annotations
        annotation = eval(annotation, fn.__globals__)  # noqa: S307 - the module's own name
    if not (isinstance(annotation, type) and issubclass(annotation, BaseModel)):
        raise MyrmidonError(f"'{name}': its request must be a pydantic model")
    return annotation


def recorded(
    name: str,
    *,
    contract: Contract | None = None,
    reads: tuple[FileReader, ...] = (),
    needs_workspace: bool = True,
    external: bool = False,
    expensive: bool = False,
    gate: Callable[..., tuple[list[Finding], list[str]]] | None = None,
    requires: frozenset[str] | set[str] | Callable[[], frozenset[str]] = frozenset(),
    navigation: bool = False,
    isolated_read: Callable[[dict], bool] | None = None,
    counts_as_work: bool = True,
):
    """Declare a recorded step: ``fn(ctx, request, **kwargs)``, its request a pydantic model.
    Called from Python, it is judged and recorded as a tool's call of it is (``run_step``);
    keyword arguments pass to it and never into the ledger event's parameters."""

    def decorate(fn: Callable) -> Callable:
        import functools

        model = _request_model(fn, name)
        _held_to(name, model, contract, fn, expensive)
        step = Step(name=name, fn=fn, request_model=model, contract=contract,
                    reads=tuple(reads), needs_workspace=needs_workspace, expensive=expensive,
                    requires=requires if callable(requires) else frozenset(requires),
                    navigation=navigation, counts_as_work=counts_as_work, gate=gate,
                    external=external, isolated_read=isolated_read)
        held = STEPS.get(name)
        if held is not None and (held.fn.__module__, held.fn.__qualname__) != (
                fn.__module__, fn.__qualname__):
            raise MyrmidonError(f"step '{name}' declared twice")
        STEPS[name] = step

        @functools.wraps(fn)
        def run(ctx: ToolContext, request: BaseModel, **kwargs) -> Observation:
            if _ACTIVE_STEP.get() == (name, id(request)):  # its tool's call: recorded there
                token = _ACTIVE_STEP.set(None)
                try:
                    return fn(ctx, request, **kwargs)
                finally:
                    _ACTIVE_STEP.reset(token)
            return run_step(step, ctx, request, lambda c, r: fn(c, r, **kwargs))

        run.step = step
        return run

    return decorate


def run_step(step: Step, ctx: ToolContext | None, request: BaseModel,
             body: Callable[[ToolContext, BaseModel], Observation]) -> Observation:
    """One call of a step, judged and recorded: what it leaves unset sized, its inputs hashed,
    a booking held to the step's gate with its own checks, its findings and contract checked
    after it runs, and its event appended to the study's ledger (none without a study)."""
    event = CALL_EVENT.set(new_event_id())
    bound = CALL_MANDATE.set("")
    active = _ACTIVE_STEP.set(None)
    try:
        return _run(step, ctx, request, body)
    finally:
        _ACTIVE_STEP.reset(active)
        CALL_MANDATE.reset(bound)
        CALL_EVENT.reset(event)


def _run(step: Step, ctx: ToolContext | None, params: BaseModel,
         body: Callable[[ToolContext, BaseModel], Observation]) -> Observation:
    name = step.name
    workspace = getattr(ctx, "workspace", None)
    if step.needs_workspace and workspace is None:
        return Observation(
            ok=False, summary=f"{name} needs an open study",
            error=ToolError(code="NO_STUDY", message=f"{name} needs an open study",
                            hint="study_open with no path opens the active one or names "
                            "this project's studies; study_create makes a new one"),
            failure="no_workspace")

    if step.external and ctx is not None and ctx.blinded:
        obs = _refusal(name, [Precondition(
            id="EXTERNAL_LOOKUP_DISABLED",
            message="External lookup is disabled for this blinded study.",
            suggestion="Use the local files supplied by the researcher.")], [])
        _record(ctx, step, params.model_dump(mode="json", exclude_none=True), obs, [], [],
                duration_s=0.0, kind="gate_refused")
        return obs

    unsized: list[Finding] = []
    sized = getattr(params, "sized", None)
    if callable(sized) and workspace is not None:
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

    booking = _books(params) and not walks(params)
    if booking:
        # the approved mandate a submission is made under: its event and its job say so
        held = holding_mandate(workspace)
        CALL_MANDATE.set(held.digest if held is not None else "")

    # what this call consumes, hashed before the step can touch it: the runner records the
    # data-flow edges so no step has to remember to
    dumped = params.model_dump(mode="json", exclude_none=True)
    isolated = step.isolated_read and step.isolated_read(dumped)
    inputs = request_inputs(ctx, params, dumped) if workspace is not None and not isolated else []
    inputs += _included(name, inputs, ctx)

    approved_ids: list[str] = []  # warn-severity ids a person's own call accepted
    findings: list[Finding] = [*unsized]

    # the one gate: a booking against the mandate, with the step's own checks. A block
    # refuses; a warn refuses unless a person makes the call
    if booking and step.gate is None:
        obs = refused([Precondition(
            id="BOOKING_UNGATED",
            message=f"{name} books resources and reached the runner with no submission gate: "
            "nothing judged what it would cost or whether the mandate carries it",
            suggestion="declare the step's gate where it is defined: "
            "@recorded(..., gate=submission_gate)")],
            failure="gate_refused", summary=f"{name} refused: no gate judges its booking")
        _record(ctx, step, dumped, obs, approved_ids, inputs, duration_s=0.0,
                kind="gate_refused")
        return obs
    judged = booking
    if booking:
        try:
            found = [*_collected(body, ctx, params), *step.gate(ctx, params, name)[0]]
        except Exception as exc:  # a gate bug is a refusal the model is told, never a
            # crash of the session it runs in (an OSError from a gate's stat, say)
            obs = Observation(ok=False, failure="raised",
                              summary=f"{name}'s gate raised {type(exc).__name__}: "
                              f"{exc}; the call was not made",
                              error=ToolError(code="GATE_RAISED", message=str(exc)))
            _record(ctx, step, dumped, obs, approved_ids, inputs, duration_s=0.0,
                    kind="gate_refused")
            return obs
        decision = decide(found, person=bool(getattr(ctx, "person", None)))
        approved_ids = decision.approved
        findings = decision.advisory
        if getattr(params, "preview", False):
            previewed = _preview(name, decision, params)
            _record(ctx, step, dumped, previewed, approved_ids, inputs, duration_s=0.0,
                    kind="observe")
            return previewed
        if not decision.allowed:
            stopped = _refusal(name, [*decision.blocking, *decision.unapproved],
                               decision.advisory)
            _record(ctx, step, dumped, stopped, approved_ids, inputs, duration_s=0.0,
                    kind="gate_refused")
            return stopped

    start = time.monotonic()
    consumed = CALL_INPUTS.set(inputs)
    raised = CALL_FINDINGS.set([])
    checks = CALL_CHECKS.set("judged" if judged else None)
    submission = CALL_SUBMISSION.set(
        {"tool": name, "params": dumped, "warnings_acknowledged": approved_ids}
        if booking else None)
    try:
        obs = body(ctx, params)
    except StandingBooking as standing:
        return standing.observation
    except Refused as exc:
        obs = _refusal(name, exc.findings, [])
    except MyrmidonError as exc:
        obs = Observation(ok=False, summary=f"{name} failed: {exc}", failure="raised",
                          error=ToolError(code="FAILED", message=str(exc)))
    except Exception as exc:  # step bug or dependency failure: stay structured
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
        CALL_SUBMISSION.reset(submission)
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
        # a warn the step's own check let through is one the person calling accepted
        approved_ids = [*approved_ids, *(f.id for f in noticed if f.severity == "warn"
                                         and f.id not in approved_ids)]
    if obs.ok and workspace is not None:
        # a number the approved mandate names as a deliverable, measured otherwise; the
        # call has run, so a fault here is said and the call is still recorded
        try:
            obs.findings = [*obs.findings, *deliverable_findings(workspace, name, dumped)]
        except Exception as exc:  # noqa: BLE001
            obs.findings = [*obs.findings, Finding(
                id="DELIVERABLE_CHECK_FAILED",
                message=f"the mandate's deliverables could not be compared: {exc}")]
    if obs.ok and step.contract is not None and workspace is not None:
        # the step held to its contract: a kind it declared it would write under these
        # inputs and did not record is said, never passed over
        missing, read_findings = check_outputs(step.contract, ctx, dumped, obs.artifacts)
        obs.findings = [*obs.findings, *read_findings, *(
            Finding(id="CONTRACT_OUTPUT_MISSING", message=f"{name}: {note}")
            for note in missing)]
    if not isolated:
        _record(ctx, step, dumped, obs, approved_ids, inputs, duration_s=duration,
                kind="gate_refused" if obs.failure == "gate_refused" else obs.kind)
    return obs


def _record(ctx: ToolContext | None, step: Step | str, params: dict, obs: Observation,
            approved: list[str], inputs: list[ArtifactRef], duration_s: float,
            kind: str = "call") -> None:
    workspace = getattr(ctx, "workspace", None)
    if workspace is None:
        return
    if not obs.record and obs.ok:
        return  # e.g. an unchanged job poll: nothing happened worth a ledger line
    name = step.name if isinstance(step, Step) else step
    if kind in STOPS and stop_reason(name, obs) == _last_stop(workspace):
        obs.findings = [*obs.findings, Finding(
            id="STOPPED_AGAIN",
            message=f"{name} was stopped twice in a row for one reason, with "
            f"nothing recorded between ({stop_reason(name, obs)[1]}): do not make "
            "this call again as it stands; the researcher is told",
            details={"tool": name, "reason": stop_reason(name, obs)[1]})]
    bound = CALL_MANDATE.get()
    # what a measuring call read, as its typed result states it for the event
    measured = obs.result.measured() if obs.result is not None else {}
    if measured and not bound:  # a measurement is of the mandate holding when made
        held = holding_mandate(workspace)
        bound = held.digest if held is not None else ""
    # A refused read still records the requested path. Counting that path as an input
    # would mark a withheld file as opened even though the reader received no bytes.
    explicit = kind == "observe" or (obs.error is not None and obs.error.code == "FILE_SEALED")
    event_inputs = list(obs.inputs) if explicit else _merge_inputs(inputs, obs.inputs)
    shown = REGISTRY.params_model(name) or (step.request_model if isinstance(step, Step) else None)
    event = ProvenanceEvent(
        event_id=CALL_EVENT.get() or new_event_id(),
        tool=name,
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
        params_schema=params_schema_hash(shown) if shown else "",
        mandate=bound,
        measured=measured,
        result=obs.result,
        layouts=[row for row in layout_records(step.contract, ctx, params, event_inputs,
                                               obs.artifacts)
                 if row["relation"] != "preserves" or obs.preserved_order]
        if obs.ok and isinstance(step, Step) and step.contract is not None else [],
        synthetic=workspace.ledger.synthetic(event_inputs, obs.artifacts),
    )
    booking_event = bool(getattr(obs, "job_id", None) and (bound or obs.kind == "call"))
    inline = (obs.job_id if booking_event and bound and getattr(obs, "exit_code", None)
              is not None and kind == "call" else "")
    obs.provenance_id = workspace.ledger.append(event, once=booking_event, collected_inline=inline)


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, tuple[ToolSpec, ToolFn, Step]] = {}
        # Capture a view before the action; the returned function attaches the view after
        # recording. Installed by the composition root, with no higher-layer core import.
        self.result_finalizer: Callable[[ToolContext], Callable[[Observation], None]] \
            | None = None

    def register(self, spec: ToolSpec, fn: ToolFn, step: Step | None = None) -> None:
        if spec.name in self._tools:
            raise MyrmidonError(f"tool '{spec.name}' registered twice")
        # a description is read on every turn a client shows the tool: what it is for, not
        # how it works
        if len(spec.description) > MAX_DESCRIPTION:
            raise MyrmidonError(
                f"tool '{spec.name}': its description is {len(spec.description)} characters; "
                f"at most {MAX_DESCRIPTION}")
        if step is None:  # a tool whose body is its own step
            step = Step(name=spec.name, fn=fn, request_model=spec.params_model,
                        contract=spec.contract, reads=spec.reads,
                        needs_workspace=spec.needs_workspace, expensive=spec.expensive,
                        requires=spec.requires, navigation=spec.navigation,
                        counts_as_work=spec.counts_as_work)
        elif not issubclass(spec.params_model, step.request_model):
            raise MyrmidonError(f"tool '{spec.name}': its params must subclass the step's "
                                f"request, {step.request_model.__name__}")
        _held_to(spec.name, spec.params_model, step.contract, step.fn, step.expensive)
        self._tools[spec.name] = (spec, fn, step)

    def specs(self) -> list[ToolSpec]:
        return [spec for spec, _, _ in self._tools.values()]

    def get(self, name: str) -> ToolSpec:
        if name not in self._tools:
            raise UnknownToolError(f"unknown tool '{name}'")
        return self._tools[name][0]

    def params_model(self, name: str) -> type[BaseModel] | None:
        """The params model of the tool that names this step; None for none."""
        held = self._tools.get(name)
        return held[0].params_model if held is not None else None

    def function(self, name: str) -> ToolFn:
        """The registered function behind a tool, for reading what it checks."""
        if name not in self._tools:
            raise UnknownToolError(f"unknown tool '{name}'")
        return self._tools[name][2].fn

    def available(self, engines: dict) -> list[ToolSpec]:
        """Specs whose engine requirements are satisfied on this machine."""
        up = {name for name, info in engines.items() if getattr(info, "available", False)}
        return [spec for spec, _, _ in self._tools.values() if spec.requires <= up]

    def readers(self, path: Path) -> list[tuple[str, FileReader]]:
        """The tools that parse this file, with how; empty for most files."""
        out = []
        for spec, _, _ in self._tools.values():
            for reader in spec.reads:
                try:
                    if reader.matches(path):
                        out.append((spec.name, reader))
                except OSError:
                    continue
        return sorted(out, key=lambda pair: pair[0])

    def refuse(self, name: str, ctx: ToolContext, arguments: dict, finding: Finding, *,
               shown: Precondition | None = None) -> Observation:
        """Record the scope decision before showing a more specific diagnosis, if supplied."""
        obs = _refusal(name, [finding], [])
        event = CALL_EVENT.set(new_event_id())
        try:
            _record(ctx, name, arguments, obs, [], [], duration_s=0.0, kind="gate_refused")
        finally:
            CALL_EVENT.reset(event)
        if shown is not None:
            reply = _refusal(name, [shown], obs.findings[1:])
            return obs.presented(summary=reply.summary, error=reply.error, findings=reply.findings)
        return obs

    def call(self, name: str, ctx: ToolContext, raw_params: dict) -> Observation:
        """A model's call of a tool: its parameters read by the tool's params model, the
        step it names run and recorded once (``run_step``), and the study's view attached."""
        if ctx.tool_scope is not None:
            return ctx.tool_scope(name, raw_params, self._call)
        return self._call(name, ctx, raw_params)

    def _call(self, name: str, ctx: ToolContext, raw_params: dict) -> Observation:
        if name not in self._tools:
            raise UnknownToolError(f"unknown tool '{name}'")
        spec, fn, step = self._tools[name]
        finish = None
        view_error = None
        # Refreshing the study hashes preparation files, including sealed dependencies.
        isolated = step.isolated_read and step.isolated_read(raw_params)
        if self.result_finalizer is not None and not isolated:
            try:
                finish = self.result_finalizer(ctx)
            except Exception as exc:  # a view failure must not prevent the action
                view_error = f"{type(exc).__name__}: {exc}"

        def body(c: ToolContext, p: BaseModel) -> Observation:
            token = _ACTIVE_STEP.set((step.name, id(p)))
            try:
                return fn(c, p)
            finally:
                _ACTIVE_STEP.reset(token)

        try:
            params = spec.params_model.model_validate(lenient(spec.params_model, raw_params))
        except ValidationError as exc:
            missing = sorted({".".join(str(p) for p in e["loc"]) for e in exc.errors()
                              if e["type"] == "missing"})
            # an object given a key it does not take: the keys it takes
            taken = {".".join(str(p) for p in e["loc"][:-1]): keys_at(
                spec.params_model, e["loc"][:-1])
                for e in exc.errors() if e["type"] == "extra_forbidden"}
            hint = ("correct the parameters the message names"
                    + (f"; give {', '.join(missing)}" if missing else "")
                    + "".join(f"; {at or name} takes the keys {', '.join(keys)}"
                              for at, keys in taken.items() if keys))
            error = (ToolError.from_validation(exc, hint) if ctx.tool_scope else
                     ToolError(code="INVALID_PARAMS", message=str(exc), hint=hint))
            obs = Observation(ok=False, summary=f"invalid parameters for {name}: {error.message}",
                              error=error, failure="invalid_params")
        else:
            obs = run_step(step, ctx, params, body)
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


def _collected(fn: Callable, ctx: ToolContext, params: BaseModel) -> list[Finding]:
    """A booking step's own findings, collected without running it: its first statement is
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
    if isinstance(stopping[0], Precondition) and (form := stopping[0].call_form(name, stopping)):
        obs = obs.presented(summary=obs.summary + form)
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


def request_inputs(ctx: ToolContext, params: BaseModel, dumped: dict) -> list[ArtifactRef]:
    """The same inputs for the ledger, approval checks and job receipt. A request
    that resolves its own files names them in place of the parameter walk."""
    if resolve := getattr(params, "input_files_for_call", None):
        try:
            return resolve(ctx)
        except (Refused, OSError):
            # The step's precheck reports invalid or inaccessible declarations.
            return []
    return consumed_inputs(dumped, ctx.workspace.root, ctx.workspace.origin)


def _included(tool: str, inputs: list[ArtifactRef], ctx: ToolContext) -> list[ArtifactRef]:
    """The files the call's inputs include (a topology's ``#include``d .itp files): the
    engine reads them with the file that names them, so they are inputs too, under its
    role."""
    from myrmidon.core.contracts import includes_of
    from myrmidon.core.lineage import kind_read

    if getattr(ctx, "workspace", None) is None:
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


def takes_object(annotation) -> bool:
    """A mapping or typed object, or a union one of whose members is one, and none of whose
    members is a string: a string given there holds the object, never words of its own."""
    members = (typing.get_args(annotation)
               if typing.get_origin(annotation) in (typing.Union, types.UnionType)
               else (annotation,))
    return str not in members and any(
        typing.get_origin(a) is dict or a is dict
        or (isinstance(a, type) and issubclass(a, BaseModel)) for a in members)


def _member(annotation, kind):
    """The member of ``annotation`` (itself, or one of its union's) of this origin or
    model base; None when none is."""
    members = (typing.get_args(annotation)
               if typing.get_origin(annotation) in (typing.Union, types.UnionType)
               else (annotation,))
    for a in members:
        if typing.get_origin(a) is kind or a is kind or (
                kind is BaseModel and isinstance(a, type) and issubclass(a, BaseModel)):
            return a
    return None


def _parsed(text: str, kind: type):
    try:
        value = json.loads(text)
    except ValueError:
        return None
    return value if isinstance(value, kind) else None


def _members(annotation) -> tuple:
    """The members of ``annotation``'s union, or ``annotation`` alone; Annotated unwrapped."""
    if typing.get_origin(annotation) is typing.Annotated:
        annotation = typing.get_args(annotation)[0]
    return (typing.get_args(annotation)
            if typing.get_origin(annotation) in (typing.Union, types.UnionType)
            else (annotation,))


def _literal_strings(annotation) -> set[str]:
    """The strings a ``Literal`` member of ``annotation`` names."""
    return {v for a in _members(annotation) if typing.get_origin(a) is typing.Literal
            for v in typing.get_args(a) if isinstance(v, str)}


def _takes_str(annotation) -> bool:
    """A string, or a union one of whose members is a string or a ``Literal`` of one: a
    bare string given there is the value itself."""
    return str in _members(annotation) or bool(_literal_strings(annotation))


def _as_meant(annotation, value):
    """One value read as meant for ``annotation``, and each value inside it for its own."""
    if isinstance(value, str):
        text = value.strip()
        if takes_none(annotation) and text not in _literal_strings(annotation) and (
                text.lower() in NONE_SPELLINGS or (not text and not _takes_str(annotation))):
            return None  # spelled as no value, or left empty where words are no value
        if takes_list(annotation):
            if text.startswith("[") and (parsed := _parsed(text, list)) is not None:
                value = parsed
            elif not _takes_str(annotation):
                value = [value]  # a bare string where words are no value: a list of one
        elif takes_object(annotation) and text.startswith("{"):
            value = _parsed(text, dict) or value
    if isinstance(value, list) and (listed := _member(annotation, list)) is not None:
        item = (typing.get_args(listed) or (object,))[0]
        return [_as_meant(item, v) for v in value]
    if isinstance(value, dict):
        if (model := _member(annotation, BaseModel)) is not None:
            return lenient(model, value)
        if (mapping := _member(annotation, dict)) is not None and typing.get_args(mapping):
            return {k: _as_meant(typing.get_args(mapping)[1], v) for k, v in value.items()}
    return value


def lenient(model: type[BaseModel], raw: dict) -> dict:
    """A call's parameters with the spellings whose meaning is not in doubt read as meant,
    at any depth: ``"None"`` or ``"null"`` for a field that takes no value, a bare string
    for a list of one, a string holding a JSON list or JSON object for that list or
    object."""
    if not isinstance(raw, dict):
        return raw
    out = dict(raw)
    for name, value in raw.items():
        field = model.model_fields.get(name)
        if field is not None:
            out[name] = _as_meant(field.annotation, value)
    return out


def _models_in(annotation) -> list[type[BaseModel]]:
    """Every model an annotation admits, at any depth of its unions and containers."""
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return [annotation]
    return [m for arg in typing.get_args(annotation) for m in _models_in(arg)]


def keys_at(model: type[BaseModel], loc: tuple) -> list[str]:
    """The keys the object at ``loc`` of a call's parameters takes, as a validation error
    states the path: the fields of the model it leads to, [] where it leads to none or to
    more than one. A list position is passed over; a part that is no field chooses, among
    the models a union admits, the one a field of which takes it as a literal value (the
    tag of a discriminated union)."""
    models = [model]
    for part in loc:
        if isinstance(part, int):
            continue
        fields = [m.model_fields[part] for m in models if part in m.model_fields]
        models = ([m for f in fields for m in _models_in(f.annotation)] if fields else
                  [m for m in models if any(part in typing.get_args(f.annotation)
                                            for f in m.model_fields.values())])
    return list(models[0].model_fields) if len(models) == 1 else []


def contract_of(tool: str) -> Contract | None:
    """The contract of the step a ledger event names; None for an unknown one or one
    without."""
    if tool in STEPS:
        return STEPS[tool].contract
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
    step: Callable | None = None,
    *,
    description: str,
    tags: frozenset[str] | set[str] = frozenset(),
    session_opener: bool = False,
    report_params: tuple[str, ...] = (),
    registry: ToolRegistry = REGISTRY,
):
    """Name a recorded step to the model. ``step``, a ``@recorded`` function, gives the tool
    its name and everything the runner holds its calls to; the decorated function's second
    argument is annotated with its params model, a subclass of the step's request, and it
    calls the step with the call's params. Stacked on a ``@recorded`` function with no
    ``step``, the step is the tool and its request the params model."""

    def decorate(fn: ToolFn) -> ToolFn:
        import inspect

        own: Step | None = getattr(step if step is not None else fn, "step", None)
        if own is None:
            raise MyrmidonError(f"tool {getattr(fn, '__name__', fn)!r}: name a @recorded step; "
                                "the step declares what its calls are held to")
        sig = inspect.signature(fn)
        param_names = list(sig.parameters)
        if len(param_names) < 2:
            raise MyrmidonError(f"tool '{own.name}' must take (ctx, params)")
        annotation = sig.parameters[param_names[1]].annotation
        if isinstance(annotation, str):  # from __future__ annotations
            annotation = inspect.get_annotations(inspect.unwrap(fn), eval_str=True)[
                param_names[1]]
        if not (isinstance(annotation, type) and issubclass(annotation, BaseModel)):
            raise MyrmidonError(f"tool '{own.name}': params must be a pydantic model")
        spec = ToolSpec(
            name=own.name,
            description=description,
            params_model=annotation,
            tags=frozenset(tags),
            requires=own.requires() if callable(own.requires) else own.requires,
            expensive=own.expensive,
            needs_workspace=own.needs_workspace,
            reads=own.reads,
            navigation=own.navigation,
            counts_as_work=own.counts_as_work,
            session_opener=session_opener,
            report_params=tuple(report_params),
            contract=own.contract,
        )
        registry.register(spec, fn, own)
        return fn

    return decorate
