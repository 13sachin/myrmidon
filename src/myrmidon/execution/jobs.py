"""Submitting a job and looking at it again: the one path every tool that books the
scheduler goes through; a protocol stage's run sized, checked and submitted as one job
(``stage_run``); a tracked job waited on, collected once into the ledger and held to the
inputs its submission hashed (``job_status``), or cancelled (``job_cancel``)."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import time
import uuid
from collections.abc import Callable, Sequence
from contextlib import nullcontext
from contextvars import ContextVar
from datetime import UTC, datetime, timedelta
from inspect import signature
from math import isfinite
from pathlib import Path
from typing import Annotated, ClassVar, Literal, NamedTuple

from pydantic import BaseModel, Field, WithJsonSchema, field_validator, model_validator
from pydantic.json_schema import SkipJsonSchema

from myrmidon.config import ComputeDefaults, SlurmDefaults, backend_family
from myrmidon.core.artifacts import ATOM_EVIDENCE, ArtifactRef, sha256_file
from myrmidon.core.contracts import Contract, Produces, new_atoms
from myrmidon.core.evidence import BASIS_FORMS, Basis, StagePreparation, unresolved
from myrmidon.core.lineage import (
    COLLECTS,
    named_stage,
    stage_files,
    stage_preparations,
    written_with,
)
from myrmidon.core.observation import Observation, ToolError, failed
from myrmidon.core.provenance import (
    CALL_EVENT,
    CALL_INPUTS,
    CALL_MANDATE,
    ProvenanceEvent,
    collection_event_id,
)
from myrmidon.core.simulation import read_protocol
from myrmidon.core.stage_run import (
    StageAttemptError,
    StageRun,
    StageRunError,
    TrackedAttempt,
    register_attempt_lookup,
)
from myrmidon.core.tool import (
    CALL_SUBMISSION,
    PREVIEW_HELP,
    Refused,
    StandingBooking,
    ToolContext,
    precheck,
    recorded,
)
from myrmidon.core.validation import Finding, Precondition
from myrmidon.core.workspace import STATE_DIRNAME
from myrmidon.engines import registry
from myrmidon.engines.inputs import resolve_in_ws
from myrmidon.engines.registry import (
    Layout,
    StageJob,
    adapter_with,
    compiled_seed,
    run_kinds,
    seed_problem,
)
from myrmidon.engines.structure.prepare import COMPONENT_FILE_KINDS, ComponentFiles
from myrmidon.errors import ConfigError, JobNotFoundError, MyrmidonError
from myrmidon.execution import gate, receipt
from myrmidon.execution.accounting import charge_core_h, session_booking, spec_booking, spec_core_h
from myrmidon.execution.backend import (
    CancelResult,
    ExecutionBackend,
    JobSpec,
    JobState,
    JobStatus,
    Resources,
    SubmissionRejected,
    place,
)
from myrmidon.execution.gate import booking_limit, request_identity, submission_gate
from myrmidon.execution.jobstore import (
    CANCEL_RESEND_AFTER,
    JOBSTORE_FILENAME,
    CancelIntent,
    CancelRequest,
    JobRecord,
    JobStore,
    open_jobstore,
)
from myrmidon.execution.seed import COMPANION, companion_findings, stage_companions
from myrmidon.knowledge.methods import running_adapter

#: the longest one call of a walk waits, in all: within what a client lets a tool call take
WALK_SECONDS = 540

#: Bind the existing cancellation tool to the exact wake being answered.
WATCH_CANCEL_EVENT: ContextVar[tuple[str, str] | None] = ContextVar(
    "watch_cancel_event", default=None,
)


class StageRunRequest(BaseModel):
    """A protocol stage's run, submitted as one job; or, with ``through`` or a wait, the
    stages walked in order."""

    #: the fields this submission's cost is computed from
    RESOURCE_FIELDS: ClassVar[tuple[str, ...]] = ("cores", "walltime_min", "partition", "gpus")
    #: a run whose resources fit the session envelope runs in the session
    SESSION_OK: ClassVar[bool] = True
    #: and leaves a job record, charged to the approval that holds, if one does
    SESSION_CHARGED: ClassVar[bool] = True

    preview: bool = Field(default=False, description=PREVIEW_HELP)
    stage: str = Field(description="a stage the study's protocol names, prepared first "
                       "unless walked through")
    through: str | None = Field(
        default=None, description="run from `stage` through this stage in the protocol's "
        "order, preparing, submitting, collecting and measuring each stage's deliverables "
        "until a finding, refusal or a run that did not finish stops the walk")
    wait_seconds: int | None = Field(
        default=None, ge=0, le=WALK_SECONDS, description="seconds this call waits in all; "
        f"unset, none for one stage and {WALK_SECONDS} through several")
    walltime_min: int | None = Field(
        default=None, ge=1, description="scheduler time limit; unset, sized from the stage's "
        "length at the pace measured on this machine, within what the partition grants. "
        "Required for what no template prices: a task, a compiled seed")
    gpus: SkipJsonSchema[int | None] = Field(default=None, ge=0, strict=True,
                                             exclude_if=lambda n: not n)
    cores: int | None = Field(
        default=None, ge=1, description="cores to divide among the engine's ranks and threads; "
        "unset, one node of the partition, which is what a whole-node partition bills")
    partition: str | None = Field(default=None, description="scheduler partition for this run "
                                  "(default: the machine config's)")
    account: str | None = Field(default=None, description="scheduler account to bill for this "
                                "run, instead of the machine config's")
    continue_run: bool = Field(
        default=False, description="go on from what this stage's last run left: a run stopped at "
        "its walltime, or one a stage that starts from itself extends")
    extend_ps: float | None = Field(default=None, gt=0, description="with continue_run: how many "
                                    "ps further than the run's end; unset, to the end it states")
    frames: list[int] = Field(default_factory=list, description="a stage of single points over "
                              "frames: the frames this run computes (the first alone, a probe); "
                              "unset, every frame of its scan no run has computed")
    snapshot: str | None = Field(default=None, description="a geometry a snapshot selection "
                                 "wrote, for a coupled stage to start from in place of the "
                                 "restart's")
    inputs: dict[str, str] = Field(
        default_factory=dict, description="files by kind, each read in place of what the ledger "
        "says the stage reads (trajectory, restart, geometry, ...); the rest are resolved. "
        "A seeded stage's supplied files hold only at their approved bytes or recorded edits")
    layout: dict = Field(default_factory=dict, description="filled by the harness: the ranks and "
                         "threads the engine's rules chose, and why")

    @model_validator(mode="after")
    def _one_stage_or_a_walk(self) -> StageRunRequest:
        """A walk through several stages sizes each itself; one stage waited on is still
        that stage's run, as its call states it."""
        own = self.stated()
        if self.through is not None and own:
            raise ValueError(f"{', '.join(own)} is of one stage's run, and a walk sizes each "
                             "stage itself: leave out through")
        return self

    def stated(self) -> list[str]:
        """The parameters of one stage's run the call sets off their defaults."""
        return [name for name in sorted(self.model_fields_set
                                        - {"stage", "through", "wait_seconds"})
                if getattr(self, name) != type(self).model_fields[name].default
                and getattr(self, name) not in ([], {})]

    def walks(self) -> bool:
        """Whether the call walks stages (``through``, or a wait on its one stage) in place
        of submitting one: it books nothing itself, each stage's own call does."""
        return self.through is not None or bool(self.wait_seconds)

    def resources(self) -> Resources:
        """What the run books: its layout's ranks and threads for its walltime."""
        return Resources(
            ntasks=(self.layout.get("ntasks", 1) + self.layout.get("partner_ntasks", 0)),
            cpus_per_task=self.layout.get("cpus_per_task", 1),
            walltime_min=self.walltime_min or 60,
            gpus=self.gpus or 0, gpu=self.layout.get("gpu"),
            partition=self.partition, account=self.account)

    def sized(self, ctx: ToolContext) -> StageRunRequest:
        """The call with what it leaves to the harness filled (``size_run``)."""
        return size_run(ctx, self)


# A continuation rerun may use any booking tool. Carry the original failed
# collection through that tool to the reservation made before backend dispatch.
RECOVERY_ACTION = ContextVar("recovery_action", default=None)


class SubmittedJob(NamedTuple):
    job_id: str
    core_h_estimate: float


def submit_job(ctx: ToolContext, spec: JobSpec, *, kind: str, label: str,
               meta: dict | None = None, after: list[str] | None = None,
               inputs=(), outputs=(), result=None, identity_data=None,
               session: bool = False) -> SubmittedJob:
    """Submit ``spec`` and record it in the study's job store with its kind (the collector
    that reads it when it ends), its core-hour estimate, and what that collector needs.
    ``after`` names tracked jobs that must complete OK first. A run in the ``session`` is
    priced at its cores for its walltime and charged to the approval it is made under, if
    any; without one it is held to no ceiling, as every call in the session is."""
    call = CALL_SUBMISSION.get() or {}
    parent = None
    if ctx.recovery is not None:
        parent = gate.booking_recovery(ctx, call.get("tool", ""), call.get("params", {}))
        if label != parent.label or after:
            raise Refused([Precondition(
                id="RECOVERY_ASSIGNMENT", message=f"booking {label} must replace {parent.label} "
                "without scheduler dependencies",
                suggestion="run only the assigned stage")])
        if ctx.recovery.stage and spec.resources != StageRunRequest.model_validate(
                call["params"]).resources():
            raise Refused([Precondition(
                id="RECOVERY_ASSIGNMENT", message="booking resources differ from the approved "
                "replacement's ranks, threads or walltime",
                suggestion="size and run only the assigned stage")])
        meta = {**(meta or {}), "recovery_parent": ctx.recovery.submission}
    backend = ctx.backend
    if backend.name in ("psij-local", "psij-slurm"):
        spec = spec.model_copy(update={"executor_work_dir": ctx.workspace.state_dir / "psij"})
    hashes = _receipt(ctx, spec)
    outputs = tuple(outputs)
    for artifact in outputs:
        path = str(ctx.workspace.root / artifact.path)
        if path in hashes and hashes[path] != artifact.sha256:
            raise Refused([Precondition(
                id="RECEIPT_INPUT_CHANGED", message=f"{artifact.path} changed before submission",
                suggestion="verify the stage inputs before submitting again")])
    if hashes:
        meta = {**(meta or {}), "input_hashes": hashes, **({"after": after} if after else {})}
    request_key = request_identity()
    shared_receipts = None
    if request_key:
        receipts = sorted((Path(path).name, sha) for path, sha in hashes.items())
        identity = [request_key, identity_data if identity_data is not None else receipts,
                    sorted((a.role, a.sha256) for a in inputs), after]
        if identity_data is None and not spec.coupled and parent is None:
            shared_receipts = _shared_tpr_receipts(ctx.workspace, outputs, hashes)
    else:
        identity = [CALL_MANDATE.get(), kind, label, after,
                    spec.model_dump(mode="json", exclude={
                        "attempt_id", "receipt", "executor_work_dir",
                    }), hashes, meta]

    def legacy_key(backend: str) -> str | tuple[str, ...]:
        if request_key:
            old_request = request_identity(legacy_backend=backend)
            old_key = _booking_key([old_request, *identity[1:]])
            if shared_receipts:
                return (old_key, _booking_key([request_key, shared_receipts, *identity[2:]]),
                        _booking_key([old_request, shared_receipts, *identity[2:]]))
            return old_key
        return _booking_key([identity[0], backend, *identity[1:]])

    key = _booking_key(identity)
    resources = gate.booking_resources(ctx, spec.resources, backend.name)
    if resources is not spec.resources:
        spec = spec.model_copy(update={"resources": resources})
    if parent and not ctx.recovery.stage and (
            spec.resources != parent.spec.resources or kind != parent.meta["kind"]
            or (meta or {}).get("repeatable") != parent.meta["repeatable"]):
        raise Refused([Precondition(
            id="RECOVERY_ASSIGNMENT", message="the replacement would run different inputs or "
            "resources", suggestion="check the original submission and its input files")])
    if validate := getattr(backend, "validate_submission", None):
        validate(spec, after=bool(after))
    store = open_jobstore(ctx.workspace)
    dependencies = [store.get(job_id) for job_id in after or []]
    booking = session_booking(spec) if session else spec_booking(spec, ctx.config.compute)
    est = charge_core_h(booking["core_h_per_hour"], spec.resources.walltime_min, 60)
    reservation = {**({"recovery": RECOVERY_ACTION.get()} if RECOVERY_ACTION.get() else {}),
                   **(meta or {}), **({"after": after} if after else {}),
                   "kind": kind, "core_h_estimate": est,
                   "request_key": request_key, "booking": booking}
    if call:
        artifacts = {a.path: a for a in [*(CALL_INPUTS.get() or []), *inputs]}
        event = ProvenanceEvent(
            **call, event_id=CALL_EVENT.get(), mandate=CALL_MANDATE.get(), command=spec.argv,
            inputs=list(artifacts.values()), outputs=list(outputs), result=result,
            knowledge_refs=[label] if label.startswith("stage:") else [],
            engine_versions=ctx.engine_versions(),
            synthetic=ctx.workspace.ledger.synthetic(artifacts.values(), outputs))
        reservation["submission"] = event.model_dump(mode="json", exclude_none=True)
        reservation["submission"]["event_id"] = event.event_id
    limit = (nullcontext((float("inf"), set(), None)) if session and not CALL_MANDATE.get()
             else booking_limit(ctx, gpus=spec.resources.gpus))
    with limit as (ceiling, digests, allowance_limit):
        job_id, owner = store.reserve(
            backend.name, spec, label, reservation, key, ceiling, digests,
            legacy_key=legacy_key, recovery_parent=parent, allowance_limit=allowance_limit,
        )
    record = store.get(job_id)
    if owner:
        from myrmidon.execution.collect import live_frame_origins, progress_origin

        try:
            deps = []
            for dependency in dependencies:
                if not dependency.handle:
                    raise SubmissionRejected(
                        f"dependency {dependency.job_id} is awaiting submission reconciliation")
                if dependency.backend != record.backend:
                    raise SubmissionRejected(
                        f"dependency {dependency.job_id} belongs to {dependency.backend}")
                deps.append(backend.dep_for(dependency.spec, dependency.handle))
            origin = progress_origin(record)
            declared = registry.live_sources(record)
            frame_sources = declared.get("trajectories", ())
            if origin is not None or frame_sources:
                store.set_meta(job_id, progress_origin=origin,
                               live_frame_origins=live_frame_origins(record, frame_sources))
            record = store.get(job_id)
            if deps:
                handle = backend.submit_with_deps(record.spec, deps, mode="ok")
            else:
                handle = backend.submit(record.spec)
        except SubmissionRejected as exc:
            while not record.handle and not record.state.terminal:
                store.reject(job_id, str(exc), expected_revision=record.revision)
                record = store.get(job_id)
            if record.handle:
                raise _unresolved_booking(record, str(exc)) from exc
            raise
        except Exception as exc:
            raise _unresolved_booking(record, str(exc)) from exc
        if (not isinstance(handle, str) or not handle
                or _attach(store, record, handle).handle != handle):
            raise _unresolved_booking(record)
    else:
        if not record.handle:
            try:
                record = _adopt(store, record, backend)
            except (OSError, subprocess.SubprocessError, MyrmidonError) as exc:
                raise _unresolved_booking(record, str(exc)) from exc
        if not record.handle:
            raise _unresolved_booking(record)
        if event := recover_submission(ctx, record):
            raise StandingBooking(Observation(
                ok=True, record=False, job_id=job_id, state=record.state.value,
                backend=record.backend,
                core_h_estimate=record.meta["core_h_estimate"], provenance_id=event.event_id,
                command=event.command, artifacts=event.outputs, inputs=event.inputs,
                result=event.result, summary=f"existing booking {job_id}: {record.state.value}"))
    return SubmittedJob(job_id, record.meta["core_h_estimate"])


def _shared_tpr_receipts(ws, outputs, hashes):
    """Reconstruct the receipt of a job that launched a shared TPR through a symlink."""
    inputs = CALL_INPUTS.get() or ()
    original = next((a for a in inputs if a.role == "inputs.tpr"), None)
    if original is None:
        return None
    source = ws.resolve(original.path)
    resolved = source.resolve()
    if source == resolved or not any(
        a.role == "tpr" and Path(a.path).name == source.name
        and hashes.get(str(ws.root / a.path)) == original.sha256 for a in outputs
    ):
        return None
    # The shared launch hashed both the call's paths and the resolved output artifact.
    paths = {ws.resolve(a.path): a.sha256 for a in inputs}
    paths[resolved] = original.sha256
    return sorted((path.name, digest) for path, digest in paths.items())


def _booking_key(identity: list) -> str:
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def _unresolved_booking(record: JobRecord, detail: str = ""):
    message = f"acceptance of {record.job_id} is uncertain" + (f": {detail}" if detail else "")
    return StandingBooking(Observation(
        ok=False, record=False, job_id=record.job_id, backend=record.backend,
        state=JobState.UNKNOWN.value, summary=message,
        error=ToolError(code="FAILED", message=message,
                        hint=f"use job_status with the {record.backend} backend selected")))


def recover_submission(ctx, record):
    """Attach the durable accepted request if dispatch outlived its original recorder."""
    data = record.meta.get("submission")
    if not record.handle or not data or record.meta["event_id"] == CALL_EVENT.get():
        return None
    ledger = ctx.workspace.ledger
    if existing := ledger.get(record.meta["event_id"]):
        return existing
    event = ProvenanceEvent.model_validate(data)
    ledger.append(event, once=True)
    return event


def _attach(store, record, handle):
    while not record.handle and not record.state.terminal:
        store.attach(record.job_id, handle, expected_revision=record.revision)
        record = store.get(record.job_id)
    return record


def _refresh_time_left(deadline: float | None) -> float | None:
    if deadline is None:
        return None
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("job refresh deadline expired")
    return remaining


def _adopt(store, record, backend, *, deadline: float | None = None):
    backend = booked_on(backend, record)
    lookup_spec = getattr(backend, "reconcile_spec", None)
    lookup = lookup_spec if lookup_spec is not None else getattr(backend, "reconcile", None)
    if (lookup is None or getattr(lookup, "__func__", None) is ExecutionBackend.reconcile
            or record.state.terminal):
        return store.get(record.job_id)
    with store.reconcile_submission(record) as owner:
        record = store.get(record.job_id)
        if owner and not record.handle and not record.state.terminal:
            args = (record.spec if lookup_spec is not None else record.job_id, record.submitted_at)
            options = {}
            if deadline is not None:
                try:
                    signature(lookup).bind(*args, timeout=0)
                except (TypeError, ValueError) as exc:
                    raise MyrmidonError(
                        f"{record.backend} does not support bounded submission reconciliation. "
                        f"Run job_status job_id={record.job_id} without a wait to reconcile the "
                        "attempt before submitting again."
                    ) from exc
                options["timeout"] = _refresh_time_left(deadline)
            handle = lookup(*args, **options)
            if isinstance(handle, str) and handle:
                return _attach(store, record, handle)
        return record


def _receipt(ctx: ToolContext, spec: JobSpec) -> dict[str, str]:
    """Set the job's node receipt up (execution/receipt.py): the files the node will read —
    those the tool names on the spec, else the inputs the submitting call consumed — by
    absolute path and their hash now. Returns them."""
    root = Path(ctx.workspace.root)
    if spec.receipt_inputs:
        hashes = {str(Path(p)): sha256_file(Path(p)) for p in spec.receipt_inputs}
    else:
        hashes = {}
        for art in CALL_INPUTS.get() or []:
            path = Path(art.path) if Path(art.path).is_absolute() else root / art.path
            if path.is_file():
                hashes[str(path)] = art.sha256
    if hashes:
        where = Path(spec.cwd) / f".receipt-{uuid.uuid4().hex[:8]}"
        where.mkdir(parents=True, exist_ok=True)
        spec.receipt, spec.receipt_inputs = str(where), sorted(hashes)
    return hashes


def existing_jobstore(workspace) -> JobStore | None:
    """The study's job store if it has one, opened to read: a look creates neither the store
    nor the state directory, and migrates or writes nothing."""
    db = workspace.root / STATE_DIRNAME / JOBSTORE_FILENAME
    return JobStore(db, read_only=True) if db.is_file() else None


def watch_records(ws, *, job_id: str | None = None) -> list[dict]:
    """Read the study's saved watch events and associated outcomes."""
    store = existing_jobstore(ws)
    if store is None:
        return []
    try:
        jobs = store.list() if job_id is None else [store.get(job_id)]
    except JobNotFoundError:
        return []
    records = []
    for job in jobs:
        watch = job.meta.get("watch") or {}
        if not (entries := watch.get("events")):
            continue
        requests = store.cancellations(job.job_id)
        collection_id = job.meta.get("collection_event") or collection_event_id(job.job_id)
        collection = ws.ledger.get(collection_id) if job.state.terminal else None
        billed = job.meta.get("core_h_billed")
        estimate = job.meta.get("core_h_estimate")
        charge = {"status": "settled" if billed is not None else
                  "estimated" if estimate is not None else "unavailable",
                  "core_h": billed if billed is not None else estimate,
                  "estimated_core_h": estimate, "billed_core_h": billed}
        for entry in entries:
            event = entry["event"]
            event_id = event["event_id"]
            decision = entry.get("decision")
            delivered = entry["delivered_at"]
            superseded = (job.state.terminal or event["digest"] != job.meta.get("mandate"))
            state = job.watch_state(entry, requests[-1] if requests else None)
            matched = [req for req in requests if req.observation_ref == event_id]
            cancellation = _watch_cancellation(job, matched, requests, decision, superseded,
                                               entry.get("cancel_refusal"))
            incident = dict(event.get("incident") or {})
            incident.setdefault("submission", job.meta.get("event_id"))
            if "paths" not in incident:
                source = event["evidence"].get("progress", {}).get("source")
                incident["paths"] = _watch_paths(ws, job, log=source)
            incident["collection"] = collection.event_id if collection else None
            incident["final_measurement"] = (collection.measured or None) if collection else None
            if collection:
                incident["collected_paths"] = [
                    {"role": artifact.role,
                     "path": _study_path(ws.root, ws.root / artifact.path),
                     "sha256": artifact.sha256}
                    for artifact in collection.outputs
                ]
            records.append({
                **event, "stage": event.get("stage", (job.label or "").removeprefix("stage:")),
                "summary": event.get("summary") or _watch_summary(event),
                "next_calls": event.get("next_calls", [{"job_status": {"job_id": job.job_id}}]),
                "state": state, "job_state": job.state.value, "delivered_at": delivered,
                "decision": decision, "cancellation": cancellation, "charge": charge,
                "incident": incident,
            })
    return _watch_public_value(ws.root, records)


def _watch_cancellation(job, matched, requests, decision, superseded, refusal):
    if not matched:
        if refusal:
            return {**refusal, "requested": False, "confirmed": False, "attempts": []}
        if not decision or decision.get("action") != "cancel":
            return None
        return {"status": "superseded" if superseded else "not_requested",
                "requested": False, "confirmed": False, "attempts": [],
                "message": "The attempt ended or its approval changed." if superseded else
                "No cancellation dispatch is recorded. Check job_status for the current state."}
    request = matched[-1]
    outcome = request.result
    confirmed = (job.state is JobState.CANCELLED and requests[-1] == request
                 and (outcome is None or outcome.disposition != "refused"))
    if outcome is not None and outcome.disposition == "refused":
        status = "refused"
        message = outcome.message
        hint = "Check cancellation permissions or command settings, then retry explicitly."
    elif confirmed:
        status, message, hint = "confirmed", "The scheduler confirmed cancellation.", None
    elif job.state.terminal:
        status, message, hint = "unconfirmed", f"The job ended as {job.state.value}.", None
    elif outcome is not None and outcome.disposition == "accepted":
        status, message = "pending", "Cancellation requested, confirmation pending."
        hint = "Check job_status to confirm the final state."
    else:
        status = "unknown"
        message = outcome.message if outcome else "No cancellation reply was recorded."
        hint = "Check job_status to reconcile the job."
    return {"status": status, "requested": True, "confirmed": confirmed, "message": message,
            "hint": hint, "attempts": [req.model_dump(mode="json") for req in matched]}


def _watch_public_value(root: Path, value):
    """Keep structured evidence JSON-safe and avoid absolute paths in free text."""
    if isinstance(value, dict):
        return {_watch_public_value(root, key): _watch_public_value(root, val)
                for key, val in value.items()}
    if isinstance(value, list):
        return [_watch_public_value(root, item) for item in value]
    if isinstance(value, float) and not isfinite(value):
        return None
    if isinstance(value, str):
        return re.sub(r"""(?<![\w./])/(?![/\s]|$)[^\s"'<>;,()\[\]{}]+""",
                      lambda match: _study_path(root, Path(match[0])) or "[outside study]", value)
    return value


def _study_path(root: Path, path: Path) -> str | None:
    # These are names saved with the attempt. Do not follow links or inspect their current bytes.
    if path.is_relative_to(root) and ".." not in path.relative_to(root).parts:
        return str(path.relative_to(root))
    return None


def _watch_paths(ws, job, *, log=None):
    cwd = job.spec.cwd
    paths = {"run_directory": _study_path(ws.root, cwd)}
    for role, name in (("log", log), ("stdout", job.spec.stdout), ("stderr", job.spec.stderr)):
        paths[role] = _study_path(ws.root, cwd / name) if name else None
    return paths


def _tracked_attempt(ws, *, job_id: str, stage: str, verify: bool) -> TrackedAttempt | None:
    """Resolve one stored submission without polling, reconciling or collecting a job."""
    store = existing_jobstore(ws)
    if store is None:
        return None
    if job_id:
        try:
            record = store.get(job_id)
        except JobNotFoundError:
            return None
    else:
        record = next((r for r in reversed(store.list()) if r.label == f"stage:{stage}"), None)
        if record is None:
            return None
    stage = (record.label or "").removeprefix("stage:") if (record.label or "").startswith(
        "stage:") else ""
    cwd = record.spec.cwd
    submission_id = record.meta.get("event_id", "")
    collection_id = record.meta.get("collection_event", "") or collection_event_id(record.job_id)
    collection = ws.ledger.get(collection_id) if record.state.terminal else None
    collected = (collection_id if collection and (
        f"{COLLECTS}{submission_id}" in collection.knowledge_refs
        or collection_id == submission_id and collection.exit_code is not None) else "")
    attempt = TrackedAttempt(record, stage, submission_id, cwd, collection_event=collected)
    if not verify:
        return attempt
    event = _verified_submission(ws, attempt)
    if record.state is not JobState.RUNNING or not record.handle:
        return attempt
    return _verify_live_receipt(ws, attempt, event)


def _verified_submission(ws, attempt: TrackedAttempt) -> ProvenanceEvent:
    record, stage, cwd = attempt.record, attempt.stage, attempt.cwd
    event = ws.ledger.get(attempt.submission) if attempt.submission else None
    submitted = (submit_stage.step.name if stage else
                 record.meta.get("submission", {}).get("tool"))
    if (record.spec.attempt_id != record.job_id or not event or not event.ok
            or event.kind != "call" or submitted != event.tool
            or (named_stage(event) or "") != stage
            or (stage and event.params.get("stage") != stage)
            or event.command != record.spec.argv):
        raise StageAttemptError("LIVE_SUBMISSION_MISMATCH",
                                "job_id does not identify a recorded submission")
    if (not cwd.is_absolute() or cwd != cwd.resolve() or cwd == ws.root.resolve()
            or not cwd.is_relative_to(ws.root.resolve()) or not cwd.is_dir()):
        raise StageAttemptError("LIVE_ATTEMPT_DIRECTORY", "the attempt directory is outside this "
                                "study, is linked, or is missing. Check the job ID.")
    return event


def _receipt_inputs(ws, attempt: TrackedAttempt, event, policy=None) -> list[ArtifactRef]:
    """Match the node's input hashes to the job and submission without polling it."""
    record = attempt.record
    expected = record.meta.get("input_hashes") or {}
    where = Path(record.spec.receipt) if record.spec.receipt else None
    if (not expected or set(expected) != set(record.spec.receipt_inputs) or where is None
            or where.parent != attempt.cwd or where != where.resolve()):
        raise StageAttemptError("LIVE_RECEIPT_MISMATCH", "the submitted input receipt is missing "
                                "or does not belong to this attempt")
    for name in (receipt.BEFORE, receipt.EXECUTION):
        if policy is not None:
            policy.artifact(str(where / name))
        if (where / name).is_symlink():
            raise StageAttemptError("LIVE_RECEIPT_MISMATCH", "the input receipt contains a link")
    moved, execution = receipt.changed(str(where), expected)
    if moved is None:
        return []
    collected = record.meta.get("receipt_execution") if attempt.collection_event else None
    if collected and execution != collected:
        raise StageRunError("the node's execution record differs from the collected receipt")
    if (moved or not isinstance(execution, dict)
            or (execution and str(execution.get("job", "")) != record.handle)):
        raise StageAttemptError("LIVE_RECEIPT_MISMATCH", "the node receipt conflicts with the "
                                "submitted input hashes or execution handle")
    # The receipt binds every input on the node. Only inputs read for the analysis
    # are verified on disk, by the reader that uses them.
    recorded = {a.path: a for a in [*event.inputs, *event.outputs]}
    inputs = []
    for path, digest in expected.items():
        relative = ws.relpath(Path(path))
        known = recorded.get(relative)
        if known is not None and known.sha256 != digest:
            raise StageAttemptError("LIVE_RECEIPT_MISMATCH", "the node receipt conflicts with "
                                    "the input hashes on the submission event")
        inputs.append(known or ArtifactRef(path=relative, role="submitted_input",
                                           sha256=digest, size_bytes=0))
    return inputs


def _verify_live_receipt(ws, attempt: TrackedAttempt, event) -> TrackedAttempt:
    from dataclasses import replace

    from myrmidon.execution.collect import attempt_started

    inputs = _receipt_inputs(ws, attempt, event)
    if not inputs:
        return attempt
    linked = {a.path: a.sha256 for a in [*event.inputs, *event.outputs]}
    prepared = [ev for ev in stage_preparations(ws, attempt.stage)
                if ev.timestamp <= event.timestamp and any(
                    linked.get(a.path) == a.sha256 for a in ev.outputs)]
    preparation = [ev.event_id for ev in prepared]
    if _staged_compile_record(event, inputs, prepared):
        preparation.append(event.event_id)
    return replace(attempt, started_ns=attempt_started(attempt.record), inputs=tuple(inputs),
                   preparation=tuple(preparation))


def _staged_compile_record(event, inputs: list[ArtifactRef], prepared) -> ArtifactRef | None:
    """The staged sidecar when it agrees with the submitted input's compile provenance."""
    outputs = {a.path: a for a in event.outputs}
    staged = next((a for a in inputs if a.role == "tpr" and a.path in outputs), None)
    if not staged or not (sidecar := outputs.get(staged.path + ".myrmidon.json")):
        return None
    originals = [a.path for a in event.inputs if a.role == "inputs.tpr"
                 and a.sha256 == staged.sha256]
    recorded = [{a.path: a.sha256 for a in prep.outputs} for prep in prepared]
    if any(hashes.get(path) == staged.sha256
           and hashes.get(path + ".myrmidon.json") == sidecar.sha256
           for hashes in recorded for path in originals):
        return sidecar
    return None


def run_preparation(ws, policy, run: StageRun, *, extracted: ArtifactRef | None = None
                    ) -> tuple[ProvenanceEvent, ArtifactRef] | None:
    """The selected submission's unique preparation and verified launch input."""
    from itertools import takewhile

    segment, = run.segments
    job_id = ws.ledger.get(segment.collection).params.get("job_id")
    if not job_id:
        # A collected frame can name the original compiler output directly, without
        # a staged copy. Only its unique producer can attest to the layout.
        if not extracted or extracted not in segment.inputs:
            return None
        launched = run.artifact("run_input", policy=policy)
        if launched != extracted:
            return None
        original = launched.model_copy(update={"role": launched.role.split(".")[-1]})
        producer = ws.ledger.producer(original, before=segment.submission)
        prepared = ws.ledger.get(producer) if producer else None
        if not prepared or not isinstance(prepared.result, StagePreparation):
            return None
        sidecar = next((a for a in prepared.outputs if a.role == "provenance"
                        and a.path == original.path + ".myrmidon.json"), None)
        if not sidecar:
            return None
        run.verified(sidecar, policy=policy)
        return prepared, launched
    policy.artifact(f"{STATE_DIRNAME}/{JOBSTORE_FILENAME}")
    attempt = _tracked_attempt(ws, job_id=job_id, stage=run.stage, verify=False)
    if (not attempt or attempt.submission != segment.submission
            or attempt.collection_event != segment.collection):
        return None
    event = _verified_submission(ws, attempt)
    inputs = _receipt_inputs(ws, attempt, event, policy)
    launched = run.artifact("run_input", policy=policy)
    if launched not in inputs or (extracted and extracted != launched):
        return None
    earlier = takewhile(lambda ev: ev.event_id != segment.submission, ws.ledger.events())
    matches = [(ev, sidecar) for ev in stage_preparations(ws, run.stage, events=earlier)
               if isinstance(ev.result, StagePreparation)
               and (sidecar := _staged_compile_record(event, [launched], [ev]))]
    if len(matches) != 1:
        return None
    prepared, sidecar = matches[0]
    run.verified(sidecar, policy=policy)
    return prepared, launched


register_attempt_lookup(_tracked_attempt)


def booked_on(backend, record: JobRecord):
    """Use the attempt's backend if available in this session."""
    from myrmidon.execution.local import SessionBackend
    from myrmidon.execution.simulated import SimulatedBackend

    if backend is None or backend.name == record.backend:
        return backend
    if record.backend == SimulatedBackend.name:
        return SimulatedBackend()
    if record.backend == SessionBackend.name:
        return SessionBackend()
    return None


_EXIT_FIELDS = ("scheduler_exit_code", "scheduler_exit_source",
                "program_exit_code", "program_exit_source")


def _exit_fields(status: JobStatus, backend: str) -> dict:
    fields = {key: value for key in _EXIT_FIELDS
              if (value := getattr(status, key, None)) is not None}
    if ("scheduler_exit_code" not in fields and "program_exit_code" not in fields
            and status.exit_code is not None):
        fields["scheduler_exit_code"] = status.exit_code
    if "scheduler_exit_code" in fields:
        fields.setdefault("scheduler_exit_source", getattr(status, "source", None) or backend)
    return fields


def refresh(ctx: ToolContext, job_id: str, *, timeout: float | None = None,
            cancel_poll_id: str | None = None
            ) -> tuple[JobRecord, JobState, int | None, bool]:
    """(record, state, exit_code, changed) after one poll; ``changed`` is True when the
    poll moved the stored state, i.e. something actually happened."""
    deadline = None if timeout is None else time.monotonic() + timeout
    store = open_jobstore(ctx.workspace)
    record = store.get(job_id)
    if record.state.terminal:
        recover_submission(ctx, record)
        return record, record.state, record.exit_code, False
    attempted = datetime.now(UTC).isoformat()
    try:
        backend = booked_on(ctx.backend, record)
        if backend is None:
            raise MyrmidonError(f"reconcile {job_id} on its {record.backend} backend")
        if not record.handle:
            record = _adopt(store, record, backend, deadline=deadline)
            if record.state.terminal:
                recover_submission(ctx, record)
                return record, record.state, record.exit_code, False
            if not record.handle:
                raise MyrmidonError(f"ask the researcher to reconcile attempt {job_id} "
                                    f"on its {record.backend} backend before another submission")
        recover_submission(ctx, record)
        remaining = _refresh_time_left(deadline)
        status = backend.poll(record.handle, record.spec, **(
            {"timeout": remaining} if remaining is not None else {}))
    except (OSError, subprocess.SubprocessError, MyrmidonError) as exc:
        error = f"{type(exc).__name__}: {exc}"
    else:
        reason = getattr(status, "unavailable_reason", None)
        error = None
        # A scheduler that answered without knowing the job is an observation; any other
        # unanswered query is a failed refresh.
        if status.state == JobState.UNKNOWN and reason and reason != "missing_allocation":
            error = getattr(status, "detail", None) or reason

    if error is not None:
        record, changed = store.observe(
            job_id, None, None, expected_revision=record.revision,
            last_refresh_attempt_at=attempted, refresh_status="failed", refresh_error=error)
    else:
        observed = getattr(status, "observed_at", None) or datetime.now(UTC).isoformat()
        fields = _exit_fields(status, record.backend)
        code = status.exit_code if status.exit_code is not None else fields.get(
            "scheduler_exit_code")
        clock = {key: getattr(status, key, None) for key in (
            "execution_s", "requested_limit_s", "effective_limit_s", "requested_cpus",
            "allocated_cpus", "source", "native_state", "unavailable_reason",
        )}
        record, changed = store.observe(
            job_id, status.state, code, expected_revision=record.revision, observed_at=observed,
            last_refresh_attempt_at=attempted, refresh_status="observed", refresh_error=None,
            backend_detail=status.detail, exit_signal=status.exit_signal,
            cancel_poll_id=cancel_poll_id,
            progress_clock={**clock, "observed_at": observed}, **fields)
    return record, record.state, record.exit_code, changed


def billed_core_h(store: JobStore, record: JobRecord, backend,
                  compute: ComputeDefaults) -> float | None:
    """Settle an ended attempt at its reservation rate once its backend reports elapsed time."""
    if record.meta.get("core_h_billed") is not None:
        return float(record.meta["core_h_billed"])
    if not record.state.terminal or not record.handle or backend is None:
        return None
    backend = booked_on(backend, record)
    if backend is None:
        return None
    if store.read_only:
        store = JobStore(store.path)
    record = store.get(record.job_id)
    if record.meta.get("core_h_billed") is not None:
        return float(record.meta["core_h_billed"])
    if not record.state.terminal or not record.handle:
        return None

    status = None
    try:
        if accounting := getattr(backend, "accounting", None):
            status = accounting(record.handle, record.spec)
            if status is None or not status.state.terminal:
                return None
            elapsed = status.execution_s
        elif elapsed_s := getattr(backend, "elapsed_s", None):
            elapsed = elapsed_s(record.handle, record.spec)
        else:
            return None
    except (OSError, subprocess.SubprocessError, MyrmidonError):
        return None
    if status is not None:
        allocation = status.model_dump(mode="json", exclude_none=True)
        record, _ = store.observe(
            record.job_id, status.state, status.exit_code, expected_revision=record.revision,
            accounting=allocation, exit_signal=status.exit_signal,
            **_exit_fields(status, record.backend))
    if elapsed is None or not isfinite(elapsed) or elapsed < 0:
        return None

    booking = record.meta.get("booking")
    estimate = record.meta.get("core_h_estimate")
    walltime = record.spec.resources.walltime_min
    if booking is not None:
        billed = charge_core_h(booking["core_h_per_hour"], elapsed, 3600)
    elif (estimate is not None and walltime > 0
          and (compute is None or spec_core_h(record.spec, compute) != estimate)):
        # If today's tariff differs, the legacy estimate is the only recorded price.
        billed = charge_core_h(estimate, elapsed, walltime * 60)
    else:
        billed = spec_core_h(record.spec, compute, minutes=elapsed / 60)
    fields = {"accounting": {"execution_s": elapsed, "source": backend.name}}
    if status is not None:
        fields["accounting"] = allocation
        if booking is not None and (
            (status.requested_cpus is not None
             and status.requested_cpus != booking["requested_cpus"])
            or (status.allocated_cpus is not None
                and status.allocated_cpus != booking["billed_cores"])
        ):
            fields["booking_shape_mismatch"] = {
                "booking": {key: booking[key] for key in ("requested_cpus", "billed_cores")},
                "allocation": {"requested_cpus": status.requested_cpus,
                               "allocated_cpus": status.allocated_cpus},
            }

    while record.meta.get("core_h_billed") is None:
        exits = {}
        if status is not None and status.state == record.state:
            observed_exits = _exit_fields(status, record.backend)
            for actor in ("scheduler", "program"):
                code_key, source_key = f"{actor}_exit_code", f"{actor}_exit_source"
                code = observed_exits.get(code_key)
                if code is not None and record.meta.get(code_key) in (None, code):
                    exits.update({key: observed_exits[key] for key in (code_key, source_key)
                                  if key in observed_exits and record.meta.get(key) is None})
            if status.exit_signal is not None and record.meta.get("exit_signal") is None:
                exits["exit_signal"] = status.exit_signal
        record = store.settle(record, billed, **fields, **exits)
    return float(record.meta["core_h_billed"])


class Spend(NamedTuple):
    """What a study's jobs hold against its ceiling: ``used``, what its ended jobs were
    billed (an ended job's booking while its billing is not known), and ``in_flight``, the
    bookings of the jobs that have not ended."""

    used: float = 0.0
    in_flight: float = 0.0

    @property
    def total(self) -> float:
        return round(self.used + self.in_flight, 3)


def spent_under_mandates(workspace, digests: set[str], backend,
                         compute: ComputeDefaults) -> Spend:
    """What the study's jobs submitted under any of these mandates hold against a ceiling:
    an ended job what it was billed, else its booking (the most the scheduler may bill),
    used; a job in flight its booking."""
    store = existing_jobstore(workspace)
    if store is None or not digests:
        return Spend()
    used = in_flight = 0.0
    for rec in store.list():
        if rec.meta.get("mandate") not in digests:
            continue
        booking = float(rec.meta.get("core_h_estimate") or 0.0)
        if not rec.state.terminal:
            in_flight += booking
            continue
        billed = billed_core_h(store, rec, backend, compute)
        used += booking if billed is None else billed
    return Spend(used=round(used, 3), in_flight=round(in_flight, 3))


def approval_spend(workspace, held, backend, compute, *, others_only=False) -> Spend:
    """Charge all revisions of the approval, across studies for a project allowance."""
    from myrmidon.core.workspace import Workspace

    if not isinstance(held, gate.mandates.Allowance):
        return spent_under_mandates(workspace, gate.mandates.approved_digests(workspace),
                                    backend, compute)
    grants = gate.mandates.allowances(workspace)
    digests = {grant.digest for grant in grants}
    studies = gate.mandates.allowance_studies(workspace, grants)
    if workspace.root not in studies:
        raise ValueError("the study is outside the project's recorded studies")
    if others_only:
        studies.remove(workspace.root)
    charges = [spent_under_mandates(Workspace.open(path), digests, backend, compute)
               for path in studies]
    return Spend(round(sum(c.used for c in charges), 3),
                 round(sum(c.in_flight for c in charges), 3))


def size_run(ctx: ToolContext, params: StageRunRequest) -> StageRunRequest:
    """A stage_run call with what it leaves to the harness filled: the files the ledger says
    the stage reads (so the gate holds each to the mandate), its layout on these cores, and
    its walltime within what the partition grants."""
    if ctx.recovery is not None:
        # a replacement runs the stage afresh from its prepared inputs, never from the
        # stopped attempt's checkpoint
        extra = params.model_fields_set - {"stage", "walltime_min", "continue_run"}
        extra |= {"continue_run"} if params.continue_run else set()
        if extra:
            finding = Precondition(id="RECOVERY_ASSIGNMENT", needs=sorted(extra),
                message=f"the assigned recovery does not allow {', '.join(sorted(extra))}",
                suggestion="name the assigned stage and walltime")
            return params.model_copy(update={"layout": {"findings": [finding]}})
        try:
            gate.recovery_binding(ctx, params.stage, sizing=True)
            if reason := ctx.recovery.check():
                raise Refused([Precondition(id="RECOVERY_ASSIGNMENT", message=reason,
                                            suggestion="renew the recovery assignment")])
        except Refused as exc:
            return params.model_copy(update={"layout": {"findings": exc.findings}})
    spec = read_protocol(ctx.workspace)
    stage = spec.stage(params.stage) if spec is not None else None
    engine = _engine_of(stage)
    if engine is None or params.walks():
        return params
    begins = spec.starts_from(stage)
    # a stage that starts from itself extends a run that left something to extend; until one
    # has, its run is a first run
    continuing = ctx.recovery is None and (
        params.continue_run or "checkpoint" in params.inputs or (
            begins is not None and begins.name == stage.name
            and left_a_restart(ctx, stage.name)))
    prepared = stage_files(ctx.workspace, stage.name)
    inputs = {**prepared, **params.inputs}
    supplied, input_findings = engine.stage_inputs(ctx, spec, stage, inputs, continuing)
    inputs |= {**supplied, **params.inputs}
    snapshot = params.snapshot or params.inputs.get("geometry")
    if snapshot:
        inputs["geometry"] = snapshot
    inputs = {k: v for k, v in inputs.items()
              if k in run_kinds() or k.startswith(COMPANION) or k in params.inputs}
    files = {k: ctx.workspace.resolve(v) for k, v in inputs.items()}
    compute = ctx.config.compute
    layout_reading = engine.layout_facts(files, stage)
    if stage.gpus or params.gpus:
        try:
            partition, node = compute.billing(gpus=stage.gpus)
            if params.gpus not in (None, stage.gpus) or params.partition not in (None, partition):
                raise ConfigError(f"{stage.name} requests {stage.gpus} GPU(s) on {partition}")
            if not engine.gpu_layout or not node.gpu:
                raise ConfigError(f"no GPU layout for {stage.name} on {partition}")
            if ctx.backend.name != "simulated" and backend_family(ctx.backend.name) != "slurm":
                raise ConfigError(f"{ctx.backend.name} cannot allocate GPUs")
            found = engine.gpu_layout(stage, node, layout_reading.value)
            if params.cores not in (None, found.cores):
                raise ConfigError(f"GPU layout uses {found.cores} cores, requested {params.cores}")
        except ConfigError as exc:
            problem = Precondition(id="STAGE_GPU_REQUEST", message=str(exc),
                suggestion="check the GPU profile and omit conflicting resource overrides")
            return params.model_copy(update={"layout": {"findings": [problem]}})
        cores = found.cores
        params = params.model_copy(update={"partition": partition, "gpus": stage.gpus})
    else:
        _, node = compute.billing(params.partition)
        cores = params.cores or node.cores_per_node
        found = engine.resolve_layout(cores, layout_reading.value)
    # a compiled seed's layout is its own to fit: no smaller one is compiled for it
    capacity = [Precondition(id="STAGE_LAYOUT_CAPACITY", needs=["cores"], message=(
        f"stage {stage.name}'s layout takes {found.cores} cores, given {cores}"))
                ] if found.cores > cores and compiled_seed(stage) else []
    minutes, why = params.walltime_min, ""
    if minutes is None and not _unpriced(stage):  # nothing it runs has a pace
        minutes, why = engine.size_walltime(ctx, stage, files, found, found.cores,
                                            params.extend_ps, continuing, params.frames)
        minutes = minutes or ctx.config.compute.unmeasured_walltime_min
        if node.max_walltime_min and minutes > node.max_walltime_min:
            minutes = node.max_walltime_min
            why += f"; capped at the {minutes} min the partition grants: continue the stage"
    # a scan's run names the frames it computes, so a run beside it computes others
    frames, frame_findings = (engine.scan_frames(ctx, stage, params.frames)
                              if engine.scan_frames else (None, []))
    return params.model_copy(update={
        "frames": params.frames if frames is None else frames,
        "inputs": inputs, "cores": cores, "walltime_min": minutes,
        "continue_run": continuing, "snapshot": snapshot,
        "layout": {"named_inputs": sorted(params.inputs),
                   **({"gpu": node.gpu.model_dump(mode="json")} if stage.gpus else {}),
                   "ntasks": found.ntasks, "cpus_per_task": found.cpus_per_task,
                   "partner_ntasks": found.partner_ntasks, "why": found.why,
                   "walltime_why": why,
                   "findings": [f.model_dump(mode="json")
                                for f in [*capacity, *found.findings, *frame_findings,
                                          *input_findings,
                                          *layout_reading.findings("layout inputs")]]}})


def left_a_restart(ctx: ToolContext, stage: str) -> bool:
    """Whether the latest run of ``stage``, however it ended, left a state to go on from."""
    try:
        left = StageRun.left(ctx.workspace, stage)
    except StageRunError:
        return False
    return any(left.file(role) is not None for role in ("checkpoint", "restart"))


def _engine_of(stage):
    """The adapter that runs this stage; None for no stage or one no template tells."""
    return running_adapter(stage) if stage is not None else None


def run_findings(ctx: ToolContext, params: StageRunRequest, rules: Sequence = ()
                 ) -> list[Finding]:
    """What stops a stage's run or is worth saying of it under the researcher's lock
    ``rules`` (omitted, the locks are checked at submission), with what its sizing read,
    including on early refusals."""
    sized = [Finding.read(value) for value in params.layout.get("findings", [])]
    if any(f.id.startswith(("RECOVERY_", "STAGE_GPU_")) and f.severity == "block"
           for f in sized):
        return sized
    found = _run_checks(ctx, params, rules)
    return [*found, *(f for f in sized if f not in found)]


def _run_checks(ctx: ToolContext, params: StageRunRequest, rules: Sequence) -> list[Finding]:
    """What stops the stage's run: no such stage, or what its engine says of its inputs."""
    spec = read_protocol(ctx.workspace)
    stage = spec.stage(params.stage) if spec is not None else None
    order = [s.name for s in spec.stages] if spec else []
    unknown = [n for n in (params.stage, params.through) if n is not None and n not in order]
    if unknown:
        return [Precondition(id="MANDATE_STAGE_UNKNOWN",
                             message=f"the protocol names no stage {unknown[0]!r}"
                             + (f"; its stages: {', '.join(order)}" if order else ""),
                             needs=["stage", "through"])]
    if params.walks():
        if params.through and order.index(params.through) < order.index(params.stage):
            return [Precondition(
                id="STAGE_WALK_ORDER", needs=["stage", "through"],
                message=f"{params.through} comes before {params.stage} in the protocol's "
                f"order ({', '.join(order)})")]
        return []
    if stage.gpus != (params.gpus or 0):
        return [Precondition(id="STAGE_GPU_REQUEST", needs=["stage"],
                             message=f"the run must request the stage's {stage.gpus} GPU(s)")]
    if problem := seed_problem(stage):
        return [Precondition(id="MANDATE_STAGE", message=problem, needs=["stage"])]
    engine = _engine_of(stage)
    if engine is None:
        return [Precondition(id="MANDATE_STAGE_TEMPLATE",
                             message=f"no engine here runs stage {stage.name} ({stage.kind}, "
                             f"{stage.regime})",
                             suggestion="the engine's binary in the machine config "
                             "(myrmidon doctor)")]
    files = {k: ctx.workspace.resolve(v) for k, v in params.inputs.items()}
    if (compiled_seed(stage)
            and (params.continue_run or params.extend_ps or params.snapshot or params.frames)):
        return [Precondition(id="SEED_TRANSFORMATION_UNAVAILABLE",
            suggestion="no continuation, extension, snapshot or frame overrides; a revised "
                       "seed instead",
            message="a compiled seed carries its own initialization")]
    unknown = sorted(k for k in set(files) - run_kinds() if not k.startswith(COMPANION))
    prepared = stage_files(ctx.workspace, stage.name)  # a companion other than these is given
    seeded = companion_findings(ctx.workspace, stage, files, {
        k: v for k, v in params.inputs.items() if k.startswith(COMPANION) and v != prepared.get(k)})
    if _unpriced(stage) and params.walltime_min is None:
        seeded.append(Precondition(id="STAGE_WALLTIME_REQUIRED", needs=["walltime_min"],
                                   message=f"stage {stage.name} runs what no template prices "
                                   "(an engine task, a compiled seed): state its walltime_min"))
    if seeded:
        return seeded
    if unknown:
        return [Precondition(id="STAGE_INPUT_UNKNOWN",
                             message=f"a stage's run reads no {', '.join(unknown)}; it reads "
                             + ", ".join(sorted(run_kinds())), needs=["inputs"])]
    missing = [Precondition(id=f"INPUT_MISSING_{kind.upper()}",
                            message=f"{kind} not found: {params.inputs[kind]}",
                            needs=["inputs"])
               for kind, path in files.items() if not path.is_file()]
    if missing:
        return missing
    scanned = stage.scan is not None and stage.scan.parameter == "frames"
    outside = sorted({int(f) for f in params.frames}
                     - ({int(f) for f in stage.scan.values} if scanned else set()))
    if outside:
        return [Precondition(id="STAGE_FRAMES_NOT_SCANNED",
                             message=f"frames {outside} are none of stage {stage.name}'s scan",
                             suggestion="name frames the stage's scan holds, or revise the "
                             "protocol's scan", needs=["frames"])]
    remaining, frame_findings = (engine.scan_frames(ctx, stage, [])
                                 if scanned and engine.scan_frames and not params.frames
                                 else (None, []))
    if remaining == []:
        return [Precondition(
            id="STAGE_NOTHING_TO_RUN",
            message=f"every frame of stage {stage.name}'s scan has been computed, or is in a "
            "job not yet collected", needs=["frames"],
            suggestion="job_status on a running one; or name frames to compute again"),
            *frame_findings]
    if params.extend_ps and not params.continue_run:
        return [Precondition(
            id="STAGE_EXTEND_WITHOUT_CONTINUE",
            message="extend_ps goes further than a run went, and this call starts one afresh",
            suggestion="continue_run: true, to extend the stage's last run",
            needs=["continue_run"])]
    if params.continue_run and not {"checkpoint", "restart"} & set(files):
        return [Precondition(
            id="STAGE_NOTHING_TO_CONTINUE",
            message=f"stage {stage.name} has left nothing to continue from: no run of it wrote a "
            "checkpoint or a restart, or its job has not been collected",
            suggestion=f"job_status on its job, or stage_run stage={stage.name} from the start")]
    restart = []
    if "checkpoint" in files:
        named = "checkpoint" in params.layout.get("named_inputs", ())
        source = _checkpoint_source(ctx, stage.name, files["checkpoint"], named)
        if source.severity == "block":
            return [source]
        restart.append(source)
    return [*restart, *_source_findings(ctx, params, files), *engine.job_findings(
        ctx, stage, files, params.walltime_min or 60, params.extend_ps, params.continue_run,
        rules=rules)]


def _checkpoint_source(ctx: ToolContext, stage: str, checkpoint: Path, named: bool) -> Finding:
    """Where a continuation's checkpoint comes from. One the harness filled in is held to the
    checkpoint the latest attempt's collection recorded, since an older one would repeat or
    skip that attempt's steps; one the caller named runs, and its origin is recorded."""
    held = _recorded_checkpoint(ctx, stage, checkpoint)
    if not named or held.id == "STAGE_CHECKPOINT_SOURCE":
        return held
    return Finding(id="STAGE_CHECKPOINT_SOURCE",
                   message=f"the checkpoint {ctx.workspace.relpath(checkpoint)} was named for "
                   f"this run and is not the one the latest collection recorded: {held.message}",
                   details={"path": ctx.workspace.relpath(checkpoint), "named": True,
                            "latest_collection": held.id, **held.details})


def _recorded_checkpoint(ctx: ToolContext, stage: str, checkpoint: Path) -> Finding:
    """The latest attempt's recorded checkpoint as a fact, or why ``checkpoint`` is not it."""
    ws = ctx.workspace
    store = existing_jobstore(ws)
    jobs = [job for job in store.list() if job.label == f"stage:{stage}"
            and not job.meta.get("rejected")] if store else []
    latest = jobs[-1] if jobs else None
    tracks = StageRun.all(ws, stage, include_failed=True)
    segment = tracks[-1].segments[-1] if tracks else None
    candidates = [a for a in segment.outputs if a.role == "checkpoint"] if segment else []
    suggestion = "collect the latest attempt and use the checkpoint it recorded"
    if not candidates or latest and (
            segment.submission != latest.meta.get("event_id")
            or not collection_recorded(ws, latest)):
        return Precondition(id="STAGE_CHECKPOINT_UNRECORDED",
                            message=f"stage {stage} has no checkpoint from its latest collection",
                            suggestion=suggestion)
    if len(candidates) != 1:
        return Precondition(id="STAGE_CHECKPOINT_AMBIGUOUS",
                            message=f"stage {stage} recorded multiple checkpoint files",
                            details={"paths": [a.path for a in candidates]},
                            suggestion="resolve which checkpoint belongs to that attempt")
    expected = candidates[0]
    recorded_path = ws.root / expected.path
    if recorded_path.is_symlink() or checkpoint.absolute() != recorded_path.absolute():
        return Precondition(id="STAGE_CHECKPOINT_UNRECORDED",
                            message=f"the latest collection identifies {expected.path}",
                            suggestion=suggestion)
    try:
        tracks[-1].verified(expected)
    except (StageRunError, OSError) as exc:
        return Precondition(id="STAGE_CHECKPOINT_CHANGED", message=str(exc), suggestion=suggestion)
    return Finding(id="STAGE_CHECKPOINT_SOURCE",
                   message=f"the restart candidate {expected.path} comes from {segment.collection}",
                   details={"path": expected.path, "sha256": expected.sha256,
                            "submission": segment.submission, "collection": segment.collection})


def _source_findings(ctx: ToolContext, params, files: dict) -> list[Finding]:
    """Where the parameter files the run reads came from, and what was changed in them since
    they were rendered: said before the job, so a hand's edit is on the record."""
    from myrmidon.core.contracts import parameter_kinds
    from myrmidon.core.sourcing import parameter_source, sourced_finding, unsourced_finding
    from myrmidon.engines.file_origin import edit_findings

    named = [params.inputs[k] for k in files if k in parameter_kinds()]
    sources = [parameter_source(ctx.workspace, path) for path in named]
    found = [f for f in (unsourced_finding(sources), sourced_finding(sources)) if f is not None]
    for path in named:
        found += edit_findings(ctx, path)
    return found


@recorded("stage_run", expensive=True, gate=submission_gate,
          contract=Contract(by_kind="inputs", consumes={"snapshot": "geometry"}))
def submit_stage(ctx: ToolContext, params: StageRunRequest, *, rules: Sequence = (),
                 recovery: dict | None = None
                 ) -> Observation:
    """A protocol stage's run, sized and checked (``size_run``, ``run_findings`` under the
    researcher's lock ``rules``; omitted, the locks are checked at submission), held to the
    submission gate, built by the engine that runs it and submitted as one job, its
    companions placed beside it."""
    precheck(ctx, [*run_findings(ctx, params, rules), *([Precondition(
        id="STAGE_RUN_WALKS", message="a walk of stages (through, or a wait) is the stages' "
        "own steps one after another, not one submission",
        suggestion="orchestration/pipeline.py::run_through walks them; or leave out through "
        "and wait_seconds")] if params.walks() else [])])
    stage = read_protocol(ctx.workspace).stage(params.stage)
    engine = _engine_of(stage)
    files = {k: ctx.workspace.resolve(v) for k, v in params.inputs.items()}
    layout = Layout(params.layout["ntasks"], params.layout["cpus_per_task"],
                    params.layout["partner_ntasks"], params.layout["why"])
    job = engine.build_job(ctx, stage, files, layout, params)
    placed = stage_companions(ctx.workspace, stage, files, Path(job.spec.cwd))
    job.artifacts += placed
    if placed and job.spec.receipt_inputs:  # what the node reads is hashed, companions too
        job.spec.receipt_inputs = [*job.spec.receipt_inputs,
                                   *(str(ctx.workspace.resolve(a.path)) for a in placed)]
    if not job.spec.receipt_inputs:
        # A continuation can launch a newly written run input in place of its original.
        compiled = [a for a in job.artifacts if a.role == "tpr"]
        if compiled:
            job.spec.receipt_inputs = sorted({str(ctx.workspace.resolve(a.path)) for a in [
                *(CALL_INPUTS.get() or []), *compiled]})
    meta = {**job.meta, **({"recovery": recovery} if recovery else {})}
    placement = place(params.resources(), ctx.config.session)
    if placement.in_session:
        return _run_in_session(ctx, stage, job, meta, layout, placement.reason)
    job_id, est = submit_job(ctx, job.spec, kind=job.kind, label=job.label, meta=meta,
                             outputs=job.artifacts)
    walltime_why = params.layout.get("walltime_why")
    return Observation(
        ok=True,
        summary=f"stage {stage.name} submitted as {job_id}: {job.summary} ({layout.why}; booked "
        f"{est} core-h for {params.walltime_min} min"
        + (f": {walltime_why}" if walltime_why else "") + "). Poll with job_status.",
        command=job.spec.argv, artifacts=job.artifacts, findings=job.findings,
        job_id=job_id, state="QUEUED", backend=ctx.backend.name,
        core_h_estimate=est, refs=[f"stage:{stage.name}"])


#: how long past its walltime a run in the session is waited for before it is stopped here
SESSION_GRACE_S = 30


def _run_in_session(ctx: ToolContext, stage, job: StageJob, meta: dict, layout: Layout,
                    reason: str) -> Observation:
    """The stage's job run here and now, on the session's processors and within its
    walltime, and waited for: its job record says ``placement: session`` and holds the
    core-hours it was billed for the time it ran. It is collected as any job is."""
    from dataclasses import replace

    from myrmidon.execution.backend import session_cpus
    from myrmidon.execution.local import SessionBackend
    from myrmidon.execution.simulated import SimulatedBackend

    runner = (ctx.backend if isinstance(ctx.backend, SimulatedBackend) else
              SessionBackend(ctx.config.mpirun_bin, session_cpus(ctx.config.session)))
    here = replace(ctx, backend=runner)
    job_id, est = submit_job(here, job.spec, kind=job.kind, label=job.label,
                             meta={**meta, "placement": "session"}, outputs=job.artifacts,
                             session=True)
    deadline = time.monotonic() + job.spec.resources.walltime_min * 60 + SESSION_GRACE_S
    interval, stopped = 0.05, False
    while True:
        record, state, _, _ = refresh(here, job_id)
        if state.terminal:
            break
        if time.monotonic() > deadline:
            if stopped and isinstance(runner, SessionBackend):
                runner.kill(record.handle, record.spec)  # it went on past its stop
                record, state, _, _ = refresh(here, job_id)
                break
            if stopped:
                break
            runner.cancel(record.handle, record.spec)
            stopped, deadline = True, time.monotonic() + SESSION_GRACE_S
        time.sleep(interval)
        interval = min(1.0, interval * 2)
    store = open_jobstore(ctx.workspace)
    billed = billed_core_h(store, record, runner, ctx.config.compute)
    seconds = store.get(job_id).meta.get("accounting", {}).get("execution_s")
    ran = (f"ended {state.value} after {seconds:g} s, billed {billed:g} core-h"
           if seconds is not None and billed is not None else f"is {state.value}")
    return Observation(
        ok=True,
        summary=f"stage {stage.name} ran in the session as {job_id}: {job.summary} "
        f"({layout.why}; {reason}); it {ran}. Collect it with job_status.",
        command=job.spec.argv, artifacts=job.artifacts, findings=job.findings,
        job_id=job_id, state=state.value, backend=record.backend, placement="session",
        core_h_estimate=est, core_h_actual=billed,
        refs=[f"stage:{stage.name}", ctx.config.session.ref()],
        next_call=[{"job_status": {"job_id": job_id}}])


def _unpriced(stage) -> bool:
    """A stage no template prices: an engine task, or a compiled seed."""
    return stage.kind == "task" or compiled_seed(stage)


class JobRequest(BaseModel):
    job_id: str = Field(description="the id a submission returned")


class JobStatusRequest(JobRequest):
    wait_seconds: int = Field(default=0, ge=0, le=600, description="block up to this long, "
                              "returning sooner on a terminal state or pending watch event")


#: the longest wait between two looks at a live job: its log, and its scheduler when due
_STATUS_POLL_S = 5.0


def scheduler_poll_s(ctx: ToolContext, backend: str) -> float:
    """The shortest interval between two scheduler polls of one job by a waiting driver: a
    batch scheduler's configured interval; a local or simulated run is asked at every look."""
    if backend_family(backend) != "slurm":
        return 0.0
    return getattr(ctx.config, "slurm", SlurmDefaults()).status_poll_s


def look_interval_s(ctx: ToolContext, backend: str) -> float:
    """The longest wait between two looks at a live job of ``backend``."""
    return max(_STATUS_POLL_S, scheduler_poll_s(ctx, backend))


def _clock_age_s(ctx: ToolContext, backend: str) -> float:
    """How old a scheduler poll may be for its execution clock to be carried forward."""
    return 3 * look_interval_s(ctx, backend)


def _scheduler_due(ctx: ToolContext, record: JobRecord) -> bool:
    interval = scheduler_poll_s(ctx, record.backend)
    last = record.meta.get("last_refresh_attempt_at")
    return not interval or not last or (
        datetime.now(UTC) - datetime.fromisoformat(last)).total_seconds() >= interval


def watch_digest(record: JobRecord) -> str:
    if record.spec.attempt_id == record.job_id:
        return record.meta.get("mandate") or ""
    return ""


def _scheduler_sample(record: JobRecord) -> JobStatus:
    """The latest successful poll's booking clock, withheld on refresh failure."""
    if record.meta.get("refresh_status") != "observed":
        return JobStatus(state=JobState.UNKNOWN, unavailable_reason="scheduler_refresh_unavailable")
    return JobStatus(state=record.state, **(record.meta.get("progress_clock") or {}),
                     **{key: record.meta[key] for key in _EXIT_FIELDS if key in record.meta})


def _watch_sample(ctx, record, digest, terms, progress, *, pending_stop):
    from myrmidon.execution.watch import evaluate_watch

    saved = record.meta.get("watch") or {}
    if saved.get("digest") != digest:
        saved = {}
    now = datetime.now(UTC)
    status = _scheduler_sample(record)
    events = saved.get("events", [])
    decision = evaluate_watch(
        terms, job_id=record.job_id, status=status, progress=progress,
        previous=saved.get("history"), now=now, max_age_s=_clock_age_s(ctx, record.backend),
        claimed={key for entry in events
                 for key in entry["event"].get("claims", entry["event"]["terms"])},
        pending_stop=pending_stop)
    if decision.action is not None:
        event = {"event_id": uuid.uuid4().hex, "job_id": record.job_id, "digest": digest,
                 "action": decision.action, "terms": list(decision.terms),
                 "claims": list(decision.claims),
                 **_watch_trigger(ctx, record, status, terms, progress, decision, events, now)}
        event["summary"] = _watch_summary(event)
        events = [*events, {"event": event, "delivered_at": None}]
    return decision, {"digest": digest, "history": decision.history, "events": events}


def _watch_trigger(ctx, record, status, terms, progress, decision, prior, now):
    ws = ctx.workspace
    job_id = record.job_id
    digest = record.meta.get("mandate")
    held = gate.mandates.read_mandate(ws)
    if held is None or held.digest != digest:
        held = next((a for a in gate.mandates.allowances(ws) if a.digest == digest), None)
    allowance = isinstance(held, gate.mandates.Allowance)
    evidence = {**decision.evidence, "provisional": True, "observed_at": now.isoformat(),
                "rules": terms.model_dump(mode="json", exclude_none=True),
                # the researcher states watch terms in the mandate, or the defaults apply
                "rules_source": None if held is None else
                "defaults" if held.recovery.watch is None else
                "allowance" if allowance else "mandate",
                "unavailable": decision.unavailable,
                "prior_decisions": [{"event_id": entry["event"]["event_id"], **entry["decision"]}
                                    for entry in prior if entry.get("decision")]}
    evidence["scheduler"] = {**evidence.get("scheduler", {}), "state": status.state.value,
                             "unavailable_reason": status.unavailable_reason}
    if evidence["scheduler"].get("elapsed_share") is None:
        _, reason = status.elapsed_share(now=now, max_age_s=_clock_age_s(ctx, record.backend))
        if reason:
            evidence["scheduler"]["elapsed_share_unavailable_reason"] = reason
    declared = registry.live_sources(record)
    paths = _watch_paths(ws, record, log=progress.source or declared.get("log"))
    if topology := declared.get("topology"):
        paths["topology"] = _study_path(ws.root, record.spec.cwd / topology)
    if trajectories := declared.get("trajectories"):
        paths["trajectories"] = [_study_path(ws.root, record.spec.cwd / name)
                                 for name in trajectories]
    if "progress" in evidence:
        details = progress.model_dump(
            mode="json", exclude_none=True, include={
                "time_ps", "steps_requested", "steps_remaining", "work_unit", "inner",
                "last_inner", "facts", "last_progress_change_at", "last_source_change_at",
                "availability", "unavailable_reason",
            },
        )
        for fact in details.get("facts", {}).values():
            if source := fact.get("source"):
                fact["source"] = _study_path(ws.root, record.spec.cwd / source)
        changed_at = progress.last_source_change_at or progress.observed_at
        age_s = (now - datetime.fromisoformat(changed_at)).total_seconds()
        evidence["evidence_age_s"] = max(0, age_s)
        evidence["progress"] = {**evidence["progress"], **details, "source": paths["log"]}
    if held is not None:
        spent = approval_spend(ws, held, None, ctx.config.compute)
        evidence["core_h_remaining"] = round(held.ceiling_core_h - spent.total, 3)
    calls = [{"stage_inspect": {"job_id": job_id, "detail": "recent"}}]
    properties = declared.get("properties", ())
    if properties:
        name = "qm_temperature" if "qm_temperature" in properties else properties[0]
        calls.append({"observable_measure": {"job_id": job_id, "property": name}})
    calls.append({"job_status": {"job_id": job_id}})
    return _watch_public_value(ws.root, {
        "stage": (record.label or "").removeprefix("stage:"),
        "evidence": evidence, "next_calls": calls,
        "incident": {"submission": record.meta.get("event_id"), "paths": paths},
    })


def _watch_summary(event):
    evidence = event["evidence"]
    scheduler = evidence.get("scheduler", {})
    reasons = []
    terms = event["terms"]
    if {"wake_no_step_share", "cancel_no_step_share"}.intersection(terms) and (
            quiet := evidence.get("no_new_step")):
        steps = quiet["steps_completed"]
        reasons.append(f"{steps} completed MD steps" + (
            f", none new for {quiet['execution_s']:g} s of execution" if steps else ""))
    if "wake_on_inner_limit" in terms and (inner := evidence.get("inner")):
        reasons.append(f"{inner['label']} iteration {inner['iteration']} of {inner['limit']}")
    if "wake_qm_temperature" in terms and (temperature := evidence.get("temperature")):
        reasons.append(f"T(QM) {temperature['measured_k']:g} K "
                       f"(reference {temperature['reference_k']:g} K)")
    if (share := scheduler.get("elapsed_share")) is not None:
        clock = f"{share:.1%} of the execution limit"
        if (limit := scheduler.get("effective_limit_s")) is not None:
            clock += f" ({share * limit:g} s / {limit:g} s)"
        reasons.append(clock)
    action = "Lead wake" if event["action"] == "wake" else "Cancellation trigger"
    source = {"defaults": " under the default watch terms",
              "mandate": " under the mandate's watch terms"}.get(evidence.get("rules_source"), "")
    return (f"{action} for {event['job_id']}{source}"
            + (f": {', '.join(reasons)}." if reasons else "."))


def _status_tick(ctx, store, job_id, *, timeout, deadline):
    """One look at a live job: its scheduler when a poll is due, its log, its watch."""
    from myrmidon.execution.collect import run_progress

    record = store.get(job_id) if store is not None else None
    if record is None or record.state.terminal or _scheduler_due(ctx, record):
        record, state, _, changed = refresh(ctx, job_id, timeout=timeout)
    else:
        state, changed = record.state, False
    if state.terminal or not record.handle:
        return record, changed, None, "", None
    digest = watch_digest(record) if store is not None else ""
    terms = gate.mandates.approved_watch(ctx.workspace, booking_digest=digest) if digest else None
    running = (terms is not None and state is JobState.RUNNING
               and record.meta.get("refresh_status") == "observed")
    progress, line = run_progress(record, for_watch=running)
    if terms is None:
        return record, changed, progress, line, None
    if not running:  # a queued job has nothing to sample
        view = {"pending": store.pending_watch(job_id), "unavailable": {}, "next_check_s": None}
        return record, changed, progress, line, view

    decision, watch = _watch_sample(ctx, record, digest, terms, progress,
                                    pending_stop=store.cancellation(job_id) is not None)
    approved = True
    if decision.action == "cancel":
        def recheck(sampled):
            nonlocal progress, line, decision, approved
            current = gate.mandates.approved_watch(ctx.workspace, booking_digest=digest)
            approved = current is not None and watch_digest(sampled) == digest
            if not approved:
                return None
            if sampled.meta.get("refresh_status") == "observed":
                progress, line = run_progress(sampled, for_watch=True)
            decision, checked = _watch_sample(ctx, sampled, digest, current, progress,
                                              pending_stop=False)
            if decision.action != "cancel":
                store.save_watch(sampled, checked, waking=decision.action == "wake")
                return None
            return checked if deadline is None or time.monotonic() < deadline else None

        remaining = deadline - time.monotonic() if deadline is not None else _STATUS_POLL_S
        if remaining > 0:
            term = "cancel_no_step_share"
            source = watch["events"][-1]["event"]["evidence"].get("rules_source")
            share = {"defaults": "the default watch term's",
                     "mandate": "the mandate's watch term's"}.get(source, "the watch term's")
            request_cancel(ctx, job_id, request_key=f"watch:{digest}:{term}",
                           actor="watch", reason=f"No step completed at {share} time share.",
                           approved_term=term, watch_recheck=recheck,
                           poll_timeout=min(_STATUS_POLL_S, remaining))
    else:
        store.save_watch(record, watch, waking=decision.action == "wake")
    latest = store.get(job_id)
    view = {
        "pending": store.pending_watch(job_id),
        "unavailable": decision.unavailable,
        "next_check_s": decision.next_check_s,
    } if approved else None
    return latest, changed or latest.state != state, progress, line, view


@recorded("job_status", contract=Contract(produces=(
    Produces("structure", collected=True, mapped_by="atom_mapping"),
    Produces("itp", collected=True, mapped_by="atom_mapping"))))
def job_status_of(ctx: ToolContext, params: JobStatusRequest, *, active: bool = False
                  ) -> Observation:
    """Poll a tracked job and collect its terminal evidence. A positive wait or an
    explicit active tick also checks its approved watch."""
    job_id, wait_seconds = params.job_id, params.wait_seconds
    active = active or bool(wait_seconds)
    deadline = time.monotonic() + wait_seconds if wait_seconds else None
    interval = 0.2
    changed = False
    try:
        store = open_jobstore(ctx.workspace) if active else None
        while True:
            timeout = (_STATUS_POLL_S if deadline is None else
                       max(0.001, min(_STATUS_POLL_S, deadline - time.monotonic())))
            prior = store.get(job_id) if store is not None else None
            if prior is not None and not prior.state.terminal and watch_digest(prior):
                with store.watch_tick(prior) as owner:
                    if owner:
                        record, moved, progress, line, watch = _status_tick(
                            ctx, store, job_id, timeout=timeout, deadline=deadline)
                    else:
                        record = store.get(job_id)
                        moved, progress, line, watch = False, None, "", None
                        pending = store.pending_watch(job_id)
                        if pending and gate.mandates.approved_watch(
                            ctx.workspace, booking_digest=pending["digest"]
                        ) is not None:
                            watch = {"pending": pending, "unavailable": {}, "next_check_s": None}
            else:
                record, moved, progress, line, watch = _status_tick(
                    ctx, store if prior is not None else None, job_id,
                    timeout=timeout if active else None, deadline=deadline)
            changed = changed or moved
            if (deadline is None or record.state.terminal or (watch and watch["pending"])
                    or record.meta.get("refresh_status") == "failed"):
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            threshold = watch["next_check_s"] if watch else None
            delay = interval if threshold is None else min(interval, max(0.1, threshold))
            time.sleep(min(delay, remaining))
            interval = min(look_interval_s(ctx, record.backend), interval * 2)
    except JobNotFoundError as exc:
        return _unknown(exc)
    state, exit_code = record.state, record.exit_code
    if not record.handle and not state.terminal:
        return _unresolved_booking(record, record.meta.get("refresh_error") or "").observation
    if state.terminal:
        obs = collected(ctx, job_id, state, exit_code)
        if state is JobState.CANCELLED:
            obs.cancellation_status = "confirmed"
        return obs

    status = f"is {state.value}"
    if record.meta.get('refresh_status') == 'failed':
        status = f"last known {state.value}; refresh failed: {record.meta['refresh_error']}"
    obs = Observation(
        ok=True, backend=record.backend,
        summary=f"{job_id} {status}" + (f", {line}" if line else ""),
        job_id=job_id,
        state=state.value,
        exit_code=exit_code,
        progress=progress,
        core_h_estimate=record.meta.get("core_h_estimate"),
    )
    now = datetime.now(UTC)
    sample = _scheduler_sample(record)
    share, reason = sample.elapsed_share(now=now, max_age_s=_clock_age_s(ctx, record.backend))
    clock = sample.model_dump(mode="json", exclude={"state"}, exclude_none=True)
    obs.scheduler = {
        **{key: value for key, value in clock.items()
           if not isinstance(value, float) or isfinite(value)},
        "elapsed_share": share, "elapsed_share_unavailable_reason": reason,
    }
    obs.scheduler_observed_at = record.meta.get("observed_at")
    if watch is not None:
        obs.watch = watch
    if declared := registry.live_sources(record):
        properties = list(declared.get("properties", ()))
        if declared.get("trajectories") and declared.get("topology"):
            properties.append("pair_distance")
        obs.available_properties = properties
        obs.next_call = [{"stage_inspect": {"job_id": job_id, "detail": "recent"}}]
        if example := next((name for name in properties if name != "pair_distance"), None):
            obs.next_call.append({"observable_measure": {"job_id": job_id, "property": example}})
        if "pair_distance" in properties:
            obs.pair_distance_requires = ["pairs"]
        changed_at = progress.last_source_change_at if progress else None
        obs.evidence_age_s = (max(0, (now - datetime.fromisoformat(changed_at)).total_seconds())
                              if changed_at else None)
    if (store := existing_jobstore(ctx.workspace)) and (request := store.cancellation(job_id)):
        cancellation = _cancel_observation(record, request)
        obs.cancellation_status = cancellation.cancellation_status
        obs.summary += f". {cancellation.summary}"
        if cancellation.error:
            obs.cancellation_hint = cancellation.error.hint
    # A poll that found nothing new is not an event: on a long campaign unchanged polls
    # would otherwise be most of the ledger, burying the calls that mattered.
    # One that did see a change is still a look, not an action, so it is recorded as an
    # observation: the summary counts it apart from the work.
    obs.record = changed
    obs.kind = "observe"
    return obs


def _unknown(exc: JobNotFoundError) -> Observation:
    """A job id the study's job store does not hold."""
    return failed("JOB_NOT_FOUND", str(exc), "job_id: the id a submission returned")


def collection_recorded(ws, record):
    """Whether the collection marked in SQLite has actually reached the ledger."""
    if not record.meta.get("collected"):
        return False
    event_id = record.meta.get("collection_event")
    submission = record.meta.get("event_id")
    if event_id and event_id != submission:
        return ws.ledger.get(event_id) is not None
    if not submission:
        return True
    event = ws.ledger.get(submission)
    if event and event.exit_code is not None:
        return True
    if event_id:
        return ws.ledger.get(collection_event_id(record.job_id)) is not None
    # Older stores only marked collection. Its ledger link distinguishes a
    # finished collection from a process interrupted after updating that flag.
    return any(f"{COLLECTS}{submission}" in ev.knowledge_refs for ev in ws.ledger.events())


def collected(ctx: ToolContext, job_id: str, state: JobState,
              exit_code: int | None) -> Observation:
    """A job that has ended, collected exactly once into the ledger.

    The first look after the end is the collection — a ``call`` event carrying the
    artifacts (they are in the ledger because *this* call is the one that finds out).
    Missing evidence is recorded as an observation until a terminal collection is possible.
    A later look at a final collection cannot replace it.
    """
    store = open_jobstore(ctx.workspace)
    # settled here, so every later reader of the job holds it at what it was billed
    billed_core_h(store, store.get(job_id), ctx.backend, ctx.config.compute)
    record = store.get(job_id)
    already = collection_recorded(ctx.workspace, record)
    from myrmidon.execution.collect import collect_job

    obs = collect_job(ctx, record, state, exit_code)
    _held_to_receipt(ctx, obs, store, record)
    _end_collection_wait(obs, record)
    for key, value in (
        ("job_id", job_id), ("state", state.value), ("exit_code", exit_code),
        ("backend", record.backend),
        ("core_h_estimate", record.meta.get("core_h_estimate")),
        ("core_h_actual", record.meta.get("core_h_billed")),
    ):
        if getattr(obs, key, None) in (None, ""):
            setattr(obs, key, value)
    # The status, node receipt and freshness already report a matching completion.
    # Keep the full poll on the observation and surface any additional evidence.
    if obs.scheduler and obs.scheduler.get("observed_at") == obs.scheduler_observed_at:
        obs.quiet.add("scheduler_observed_at")
    if (obs.ok and record.state is JobState.COMPLETED and obs.exit_code == 0
            and obs.execution and obs.execution.get("exit_code") == 0 and obs.scheduler):
        repeated = {
            "source": record.backend, "native_state": record.state.value,
            "observed_at": obs.scheduler_observed_at, "unavailable_reason": "not_running",
            "scheduler_exit_code": 0, "scheduler_exit_source": record.backend,
            "program_exit_code": 0, "program_exit_source": "execution_receipt",
            "program_exit_mismatch": False, "exit_signal": 0,
        }
        if all(key in repeated and value == repeated[key] for key, value in obs.scheduler.items()):
            obs.quiet.add("scheduler")
    if not obs.summary.startswith(job_id):
        obs.summary = f"{job_id} {state.value.lower()}: {obs.summary}"
    if obs.ok and state is JobState.COMPLETED and (ended := _stage_end(ctx, record)):
        obs.stage_end = ended
    if already:
        prior = ctx.workspace.ledger.get(record.meta.get("collection_event", ""))
        if prior is not None and not prior.ok and (
                obs.ok or obs.error != prior.error or obs.collection_pending):
            # A change in the files cannot revise a final failed collection.
            reason = prior.error.message if prior.error else state.value
            return Observation(ok=False, kind="observe", record=False, error=prior.error,
                               summary=f"{job_id} collected with a failure: {reason}",
                               artifacts=prior.outputs, findings=prior.findings,
                               log_tail=prior.log_tail, job_id=job_id, state=state.value,
                               backend=record.backend, exit_code=exit_code, execution=obs.execution,
                               scheduler=obs.scheduler, core_h_actual=obs.core_h_actual,
                               scheduler_observed_at=obs.scheduler_observed_at,
                               core_h_estimate=record.meta.get("core_h_estimate"))
        if prior is not None and prior.findings == obs.findings:
            # Keep the complete result and point to the evidence already in the ledger.
            obs.collection_event = prior.event_id
            obs.quiet.add("findings")
            if obs.ok and prior.ok and obs.artifacts and obs.artifacts == prior.outputs:
                # The linked collection holds the matching hashes and sizes.
                obs.output_files = [{"role": a.role, "path": a.path} for a in obs.artifacts
                                    if a.role not in ATOM_EVIDENCE]
                obs.quiet.add("artifacts")
        obs.kind, obs.record = "observe", False
    elif not obs.ok and getattr(obs, "collection_pending", False):
        # Record what is readable without attaching a final collection to the submission.
        # The terminal attempt and its billing remain in the job store.
        obs.kind = "observe"
    else:
        # Every collector of this job uses one stable identity, including a retry
        # after process loss between the SQLite update and the ledger append.
        collection_id = collection_event_id(job_id)
        CALL_EVENT.set(collection_id)
        store.set_meta(job_id, collected=True, collection_event=collection_id)
        obs.kind, obs.record = "call", True
        # the job's outputs were made from what its submission read: the ledger's edge
        # from a run's files back to its inputs is this event naming that call
        if record.meta.get("event_id"):
            obs.refs = [*obs.refs, f"{COLLECTS}{record.meta['event_id']}"]
    return obs


def _stage_end(ctx: ToolContext, record: JobRecord) -> list[dict]:
    """What the log of a stage's completed run states first of a run of its kind and
    ensemble (``engines/facts.py::headline_values``), each value with its label and unit;
    [] for a job that ran no stage of the protocol, or whose log states none."""
    from myrmidon.engines.facts import engine_log, headline_values, is_run_log

    spec = read_protocol(ctx.workspace)
    stage = spec.stage(record.label.removeprefix("stage:")) if spec is not None else None
    log = engine_log(record)
    if stage is None or not is_run_log(log):
        return []
    how = stage.ensemble or ("annealing" if stage.annealing_factor is not None else "")
    read = headline_values(log.read_text(errors="replace"), stage.kind, how, log=log)
    return [{"label": label, "value": value, "unit": unit} for label, value, unit in read.value]


#: how long after a job ends its collection waits for missing evidence (a shared
#: filesystem's lag, a receipt still being written) before it is collected as it stands
COLLECTION_WAIT = timedelta(minutes=30)


def _end_collection_wait(obs: Observation, record: JobRecord) -> None:
    """Collect an ended job as it stands once its evidence has been missing for
    ``COLLECTION_WAIT``: the files are kept, what is missing is recorded, and the stage is
    handed on for a decision instead of waiting for files that may never come."""
    ended = record.finished_at or record.meta.get("observed_at")
    if not getattr(obs, "collection_pending", False) or not ended:
        return
    at = datetime.fromisoformat(ended)
    waited = datetime.now(UTC) - (at if at.tzinfo else at.replace(tzinfo=UTC))
    if waited < COLLECTION_WAIT:
        return
    obs.collection_pending = False
    obs.findings = [*obs.findings, Finding(
        id="COLLECTION_WAIT_ENDED",
        message=f"the evidence below was still missing {int(waited.total_seconds() // 60)} "
        f"minutes after {record.job_id} ended; the job is collected as it stands",
        suggestion="stage_inspect the run's files; a missing file that appears later is read "
        "by a new run of the stage, not by this collection",
        details={"ended_at": ended, "waited_s": int(waited.total_seconds()),
                 "error": obs.error.code if obs.error else None})]


def _held_to_receipt(ctx: ToolContext, obs: Observation, store: JobStore,
                     record: JobRecord) -> None:
    """The job's node receipt against the inputs its submission hashed: a file that changed
    before the engine read it — other than into what a job this one waited on wrote, by its
    collection in the ledger — ran an experiment nobody approved, so the result is refused."""
    expected = record.meta.get("input_hashes") or {}
    moved, execution = receipt.changed(record.spec.receipt, expected)
    if (isinstance(execution, dict) and record.handle
            and str(execution.get("job", "")) == record.handle):
        if execution != record.meta.get("receipt_execution"):
            store.set_meta(record.job_id, receipt_execution=execution)
    else:
        execution = record.meta.get("receipt_execution") or {}
    if execution:
        obs.execution = execution

    evidence = {key: value for key, value in (record.meta.get("progress_clock") or {}).items()
                if value is not None and (not isinstance(value, float) or isfinite(value))}
    evidence.update({key: record.meta[key] for key in (*_EXIT_FIELDS, "exit_signal")
                     if record.meta.get(key) is not None})
    if (evidence.get("scheduler_exit_code") is None and evidence.get("program_exit_code") is None
            and record.exit_code is not None):
        evidence.update(scheduler_exit_code=record.exit_code, scheduler_exit_source=record.backend)
    receipt_exit = execution.get("exit_code")
    if type(receipt_exit) is int:
        if evidence.get("program_exit_code") not in (None, receipt_exit):
            evidence["backend_program_exit"] = {
                "code": evidence["program_exit_code"],
                "source": evidence.get("program_exit_source"),
            }
        evidence.update(program_exit_code=receipt_exit, program_exit_source="execution_receipt")
    scheduler_exit = evidence.get("scheduler_exit_code")
    program_exit = evidence.get("program_exit_code")
    if scheduler_exit is not None and program_exit is not None:
        evidence["program_exit_mismatch"] = scheduler_exit != program_exit
    for key in ("accounting", "booking_shape_mismatch", "terminal_conflicts", "ended_unknown"):
        if key in record.meta:
            evidence[key] = record.meta[key]
    if evidence:
        obs.scheduler = {**(obs.scheduler or {}), **evidence}
    obs.scheduler_observed_at = record.meta.get("observed_at")
    if (record.state is JobState.COMPLETED and type(program_exit) is int and program_exit != 0
            and (obs.ok or obs.collection_pending)):
        reason = f"scheduler exit {scheduler_exit}, program exit {program_exit}"
        obs.ok, obs.collection_pending = False, False
        obs.error = ToolError(code="PROGRAM_EXIT_MISMATCH", message=reason)
        obs.summary = f"{record.job_id} not accepted: {reason}"
    if (record.meta.get("recovery_parent") and record.state is JobState.COMPLETED
            and (obs.ok or obs.collection_pending) and (moved is None or not expected)):
        reason = "The replacement's input hashes on the compute node are unavailable."
        obs.ok, obs.collection_pending = False, True
        obs.error = ToolError(code="RECEIPT_INPUT_UNAVAILABLE", message=reason,
                              hint=f"Retry job_status job_id={record.job_id} with the receipt.")
        obs.summary = f"{record.job_id}: {reason}"
    if moved:
        written = _written_by(ctx, record.meta.get("after") or [])
        moved = {p: sha for p, sha in moved.items()
                 if written.get(str(Path(p).resolve())) != sha}
    if not moved:
        return
    names = ", ".join(ctx.workspace.relpath(Path(p)) for p in sorted(moved))
    refusal = Precondition(
        id="RECEIPT_INPUT_CHANGED",
        message=f"{names} changed between the submission and the job's start on the node: "
        "the run read other bytes than the ones the call was checked and booked against",
        suggestion="build the input again and submit it anew; the run's files are kept but "
        "not accepted")
    obs.ok = False
    if getattr(obs, "collection_pending", False):
        obs.collection_pending = False
    obs.findings = [refusal, *obs.findings]
    obs.error = ToolError(code=refusal.id, message=refusal.message, hint=refusal.suggestion)
    obs.summary = f"{record.job_id} not accepted: {refusal.message}"


def _written_by(ctx: ToolContext, jobs: list[str]) -> dict[str, str]:
    """absolute path -> hash, for what the given jobs wrote as their collections recorded
    it; a job that has ended uncollected is collected first, so the ledger can say."""
    if not jobs:
        return {}
    for job_id in jobs:
        rec, state, _, _ = refresh(ctx, job_id)
        if state.terminal and not collection_recorded(ctx.workspace, rec):
            job_status_of(ctx, JobStatusRequest(job_id=job_id))
    root = Path(ctx.workspace.root)
    out = {}
    for event in ctx.workspace.ledger.events():
        if event.tool == "job_status" and event.ok and event.params.get("job_id") in jobs:
            for art in event.outputs:
                path = Path(art.path) if Path(art.path).is_absolute() else root / art.path
                out[str(path.resolve())] = art.sha256
    return out


@recorded("job_cancel")
def cancel_job(ctx: ToolContext, params: JobRequest) -> Observation:
    """Request cancellation of a tracked job."""
    binding = WATCH_CANCEL_EVENT.get()
    event_id = binding[1] if binding and binding[0] == params.job_id else None
    obs = request_cancel(ctx, params.job_id, request_key="manual",
                         actor=ctx.person or ctx.actor or "operator",
                         reason="Manual cancellation request",
                         retry=True, watch_event_id=event_id)
    if event_id is not None:
        root = ctx.workspace.root
        obs.summary = _watch_public_value(root, obs.summary)
        if obs.error:
            obs.error = ToolError.model_validate(_watch_public_value(root, obs.error.model_dump()))
    return obs


def request_cancel(ctx: ToolContext, job_id: str, *, request_key: str, actor: str, reason: str,
                   observation_ref: str | None = None, approved_term: str | None = None,
                   recheck_approval: Callable[[], bool] | None = None,
                   watch_recheck: Callable[[JobRecord], dict | None] | None = None,
                   watch_event_id: str | None = None,
                   poll_timeout: float | None = None,
                   retry: bool = False) -> Observation:
    """Refresh and request a stop once. A watch recheck supplies the event to save
    with the dispatch claim, after verifying the fresh evidence and approved term.
    A manual retry can supersede a refused or uncertain reply after a fresh live poll.
    """
    store = open_jobstore(ctx.workspace)
    try:
        record = store.get(job_id)
    except JobNotFoundError as exc:
        return _unknown(exc)
    if record.state.terminal:
        recover_submission(ctx, record)
        return _note_watch_cancel(store, job_id, watch_event_id, _cancel_observation(record))

    with store.cancel_dispatch(record) as owner:
        prior = store.cancellation(job_id)
        if not owner or (watch_recheck is not None and prior is not None):
            obs = _cancel_observation(store.get(job_id), prior)
            obs.cancellation_dispatched = False
            return obs
        # A lead can explicitly retry the automatic request for this same event.
        retry_of = None
        if prior and retry and approved_term is None and (
            prior.actor == "watch" or prior.observation_ref != watch_event_id
        ):
            retry_of = prior.request_key
        # A stale write returns the stored row, which can still describe a live job.
        # Only the poll for this dispatch can authorize a stop.
        poll_id = uuid.uuid4().hex
        record, state, _, _ = refresh(ctx, job_id, timeout=poll_timeout, cancel_poll_id=poll_id)
        if state.terminal:
            return _note_watch_cancel(store, job_id, watch_event_id, _cancel_observation(record))
        if (state not in (JobState.QUEUED, JobState.RUNNING) or not record.handle
                or record.meta.get("refresh_status") != "observed"
                or record.meta.get("cancel_poll_id") != poll_id):
            return _note_watch_cancel(store, job_id, watch_event_id,
                                      _cancel_observation(record, fresh=False))
        watch = None
        if watch_recheck is not None:
            watch = watch_recheck(record)
            if watch is None:
                return _cancel_observation(record, fresh=False)
            observation_ref = watch["events"][-1]["event"]["event_id"]
        if watch_recheck is None and approved_term is not None and (
            not observation_ref or recheck_approval is None or not recheck_approval()
        ):
            return failed("JOB_CANCEL_REFUSED",
                          f"{job_id}: the cancellation term lacks current approval.",
                          "Check the approved mandate.", job_id=job_id, state=state.value,
                          cancellation_status="refused")
        if watch_event_id is not None:
            if gate.mandates.approved_watch(
                ctx.workspace, booking_digest=watch_digest(record)
            ) is None:
                obs = failed("JOB_CANCEL_REFUSED",
                             f"{job_id}: this job lacks current approval for its watch terms.",
                             "Check the current job status and approved mandate.",
                             job_id=job_id, state=state.value, cancellation_status="refused")
                return _note_watch_cancel(store, job_id, watch_event_id, obs)
            observation_ref = watch_event_id
            request_key = f"lead-watch:{watch_event_id}"
        elif retry_of:
            request_key = f"{request_key}:{uuid.uuid4().hex}"

        intent = CancelIntent(
            request_key=request_key,
            actor=actor, reason=reason,
            observation_ref=observation_ref or record.meta["observed_at"],
            approved_term=approved_term, requested_at=datetime.now(UTC),
        )
        request, claimed = store.claim_cancel(record, intent, retry_of=retry_of, watch=watch,
                                              watch_event_id=watch_event_id)
        if claimed:
            try:
                backend = booked_on(ctx.backend, record)
                if backend is None:
                    raise MyrmidonError(f"reconcile {job_id} on its {record.backend} backend")
                result = backend.cancel(record.handle, record.spec)
            except (OSError, subprocess.SubprocessError, MyrmidonError) as exc:
                result = CancelResult(disposition="unknown",
                                      message="The cancellation reply was lost.",
                                      native_code=getattr(exc, "errno", None),
                                      native_error=type(exc).__name__)
            if result is None:
                result = CancelResult(disposition="unknown",
                                      message="The backend returned no cancellation reply.")
            store.finish_cancel(job_id, intent.request_key, result)
            if result.disposition == "unknown":
                refresh(ctx, job_id, timeout=poll_timeout)
            request = store.cancellation(job_id)
    latest = store.get(job_id)
    if watch_event_id and not claimed and (
        request is None or request.observation_ref != watch_event_id
    ):
        obs = failed("JOB_CANCEL_REFUSED",
                     f"{job_id}: the watch event or cancellation state changed before dispatch.",
                     "Check job_status for the current attempt and any pending stop.",
                     job_id=job_id, state=latest.state.value, cancellation_status="refused")
        return _note_watch_cancel(store, job_id, watch_event_id, obs)
    obs = _cancel_observation(latest, request)
    obs.cancellation_dispatched = claimed
    return obs


def _note_watch_cancel(store, job_id, event_id, observation):
    if event_id is not None:
        terminal = JobState(observation.state).terminal
        store.note_watch_cancel_refusal(job_id, event_id, {
            "status": "superseded" if terminal else "refused",
            "state": observation.state,
            "message": observation.error.message if observation.error else observation.summary,
            "hint": observation.error.hint if observation.error else
            "Check job_status for the terminal evidence.",
        })
    return observation


def _cancel_observation(record: JobRecord, request: CancelRequest | None = None, *,
                        fresh: bool = True) -> Observation:
    job_id, state = record.job_id, record.state
    data = {"job_id": job_id, "state": state.value, "exit_code": record.exit_code}
    if state.terminal:
        if state is JobState.CANCELLED:
            return Observation(ok=True, summary=f"{job_id}: cancellation confirmed.",
                               cancellation_status="confirmed", **data)
        return Observation(ok=True, summary=f"{job_id} ended as {state.value}.", **data)
    result = request.result if request else None
    if fresh and result and result.disposition == "accepted":
        return Observation(ok=True,
                           summary=f"{job_id}: cancellation requested, confirmation pending. "
                           "job_status shows when the scheduler confirms it; cancel_job sends "
                           "the request again if the job is still live after "
                           f"{CANCEL_RESEND_AFTER.seconds // 60} minutes.",
                           cancellation_status="pending", **data)
    if fresh and result and result.disposition == "refused":
        return failed("JOB_CANCEL_REFUSED", f"{job_id}: {result.message}",
                      "Check cancellation permissions or command settings, then retry explicitly.",
                      cancellation_status="refused", **data)
    message = "The current job state could not be verified."
    if fresh and request:
        message = result.message if result else "The cancellation reply is unknown."
    return failed("JOB_CANCEL_UNKNOWN", f"{job_id}: {message}",
                  "Check job_status to reconcile the job.",
                  cancellation_status="unknown", **data)


# --- a ligand parametrised and a system built, by the engine that does each -----------


class LigandRequest(BaseModel):
    """A small organic molecule parametrised in the state given."""


    #: the fields this call's cost is computed from
    RESOURCE_FIELDS: ClassVar[tuple[str, ...]] = ("walltime_min",)
    #: a charge calculation that fits the session envelope runs there, not as a job
    SESSION_OK: ClassVar[bool] = True

    preview: bool = Field(default=False, description=PREVIEW_HELP)
    structure: str = Field(description="the ligand's coordinates, one molecule: one of "
                           "structure_select's ligand files (.pdb, heavy atoms) for a deposited "
                           "one, or a bonded .sdf or .mol2 that states its bonds, charges and "
                           "hydrogens")
    smiles: str | None = Field(
        default=None, min_length=1,
        description="chemical state, required with a .pdb: the protonation, tautomer and "
        "bond orders as a SMILES of this molecule, laid on the deposited heavy atoms; "
        "atom-map numbers in it are read as the dictionary's heavy-atom positions (index + 1)")
    ph: float | None = Field(default=None, description="chemical state, with smiles: the "
                             "pH at which Dimorphite-DL protonates the SMILES, only when that "
                             "is asked for")
    net_charge: int = Field(description="chemical state: the net charge of the state "
                            "parametrised")
    multiplicity: int = Field(default=1, ge=1, description="chemical state: spin "
                              "multiplicity (2S+1), passed to the charge calculation; 1 is a "
                              "singlet")
    atom_types: Literal["gaff2", "gaff"] = Field(description="force field: the atom-type "
                                                 "family")
    charge_method: Literal["bcc", "gas"] = Field(
        description="force field and charges: 'bcc': AM1-BCC, from an AM1 calculation with "
        "sqm; 'gas': Gasteiger")
    charge_keywords: str | None = Field(default=None, min_length=1,
        description="force field and charges: sqm charge-program keywords as one string, "
        "passed through ACPYPE -k; replaces its default keyword string, so include the "
        "settings the calculation needs")
    name: str | None = Field(
        default=None, max_length=5,
        description="the molecule and residue name in the topology (default: the "
        "structure's residue name)")
    restraint_fc: float = Field(
        default=1000.0, gt=0,
        description="force field: force constant of the heavy atoms' position restraints, "
        "kJ/mol/nm²")
    by: Literal["researcher", "model"] = Field(
        description="who chose the state: 'researcher' only for one they named, with their "
        "words in said")
    said: str = Field(default="", description="with by='researcher': their words, verbatim")
    # published as the plain string a basis is, not as that or null
    basis: Annotated[Basis | None, WithJsonSchema({"type": "string", "minLength": 1})] = Field(
        default=None,
        description=BASIS_FORMS + "; recorded with the result and shown at approval")

    walltime_min: int | None = Field(
        default=None, ge=1,
        description="minutes the charge calculation may run: within the session's envelope "
        "it runs here, above it it is a job; unset: estimated from the atom count and the "
        "pace measured on this machine")

    def resources(self) -> Resources:
        """What the charge calculation books: one core, a serial program, for its minutes."""
        return Resources(ntasks=1, cpus_per_task=1, walltime_min=self.walltime_min or 1)

    def sized(self, ctx: ToolContext) -> LigandRequest:
        """The walltime a call states none of, estimated by the engine that charges it."""
        engine = adapter_with("charge_walltime")
        if self.walltime_min is not None or engine is None:
            return self
        minutes, _ = engine.charge_walltime(ctx, self)
        return self.model_copy(update={"walltime_min": minutes})

    @model_validator(mode="after")
    def _state_given(self) -> LigandRequest:
        if self.ph is not None and self.smiles is None:
            raise ValueError("ph protonates the SMILES given: give smiles with it")
        if self.by == "researcher" and not self.said.strip():
            raise ValueError("give said, the researcher's words, with by='researcher'")
        if self.charge_keywords is not None:
            # ACPYPE puts these inside double quotes in its Antechamber shell command.
            if any(c in self.charge_keywords for c in ('"', '$', '`', '\\')) or any(
                    ord(c) < 32 or ord(c) == 127 for c in self.charge_keywords):
                raise ValueError("charge_keywords cannot contain double quotes, shell "
                                 "substitutions, backslashes or control characters")
            if self.charge_method != "bcc":
                raise ValueError("charge_keywords apply to the sqm calculation (charge_method=bcc)")
        return self


@recorded("ligand_parametrize", expensive=True, gate=submission_gate, requires={"acpype"},
          contract=Contract(consumes={"structure": "structure"},
                            produces=(Produces("structure", layout_of=new_atoms,
                                               mapped_by="atom_mapping"),
                                      Produces("bonded_structure", collected=True,
                                               mapped_by="atom_mapping"),
                                      Produces("itp", mapped_by="atom_mapping"),
                                      Produces("topology"),
                                      Produces("position_restraints"))))
def parametrize_ligand(ctx: ToolContext, params: LigandRequest) -> Observation:
    """A small molecule parametrised by the engine that does, in the session when its charge
    calculation fits the envelope, else as a job held to the submission gate: coordinates,
    molecule, topology and heavy-atom restraints."""
    precheck(ctx, _ligand_checks(ctx, params))
    engine = adapter_with("parametrize_ligand")
    if engine is None:
        return failed("LIGAND_ENGINE_UNAVAILABLE", "no engine here parametrises a small "
                      "molecule")
    made = engine.parametrize_ligand(ctx, params)
    if not isinstance(made, StageJob):
        return made
    job_id, est = submit_job(ctx, made.spec, kind=made.kind, label=made.label,
                             meta=made.meta, outputs=made.artifacts)
    return Observation(ok=True, artifacts=made.artifacts,
                       summary=f"submitted as {job_id}, est. {est} core-h: "
                       f"{made.summary}", job_id=job_id, core_h_estimate=est, placement="job",
                       molecule=made.meta.get("molecule"), command=made.spec.argv)


def _ligand_checks(ctx: ToolContext, params: LigandRequest) -> list:
    """What stops the call before anything runs: a basis citing what the study does not
    hold, and what the engine that parametrises states."""
    engine = adapter_with("ligand_findings")
    return [*unresolved(params.basis, ctx.workspace),
            *(engine.ligand_findings(ctx, params) if engine is not None else [])]


class BuildRequest(BaseModel):
    """A simulation system built in one call: topology, components, box, water, ions."""


    rebox_from: str | None = Field(default=None, description="replace solvent around this "
                                   "run structure, keeping its solute geometry and ion counts")
    structure: str | None = Field(
        default=None, description="the polymer's structure (.pdb: structure_select's), or "
        "with topology an already parametrised system (.gro); null builds the components "
        "alone in the force field")
    topology: str | None = Field(
        default=None, description="the structure's topology when it is already parametrised "
        "(a membrane system built outside); null runs pdb2gmx on the structure")
    ligands: list[ComponentFiles] = Field(default_factory=list,
                                       description="the components placed beside it, in order")
    forcefield: str | None = Field(default=None, description="force field, e.g. "
                                   "'amber99sb-ildn'; required without topology")
    water: str | None = Field(default=None, description="water model, e.g. 'tip3p'; required "
                              "to solvate, null in vacuum")
    ignore_hydrogens: bool = Field(default=False, description="pdb2gmx -ignh")
    termini: dict[str, dict[Literal['start', 'end'], str]] = Field(
        default_factory=dict, description="per input chain, start and end terminus names "
        "from the force field's terminus database, e.g. {'A': {'start': 'NH3+', 'end': 'COO-'}}; "
        "when set, give every terminus the engine asks for; unavailable choices stop preparation")
    disulfides: Literal['as_found', 'none'] | list[tuple[str, str]] = Field(
        default='as_found', description="as_found keeps the engine's automatic selection; "
        "none rejects disulfide links; otherwise pairs of deposited residue labels, "
        "e.g. [['A:CYS6', 'B:CYS12']]. Pairs the engine does not offer are reported")
    merge_chains: Literal['no', 'all'] | list[tuple[str, str]] = Field(
        default='no', description="merge chemical chains into molecule types while retaining "
        "termini: no, all, or pairs of adjacent input chain ids to merge")
    box_type: str | None = Field(default=None, description="cubic | triclinic | dodecahedron "
                                 "| octahedron; null keeps the structure's box")
    distance_nm: float | None = Field(default=None, description="solute-box distance, nm")
    solvate: bool = Field(default=True, description="fill the box with the water model")
    neutralize: bool = Field(default=True, description="add counter-ions to a net charge")
    concentration_mol_l: float | None = Field(default=None, description="salt, mol/l")
    positive_ion: str | None = Field(default=None, description="cation molecule name "
                                     "(default: sodium as the force field's ions.itp names it)")
    negative_ion: str | None = Field(default=None, description="anion molecule name "
                                     "(default: chloride as the force field's ions.itp names it)")
    output_prefix: str = Field(default="system", description="bare name of the .gro/.top")

    @field_validator("water")
    @classmethod
    def _no_water(cls, water: str | None) -> str | None:
        return None if water is None or water.lower() == "none" else water

    @model_validator(mode="after")
    def _complete(self) -> BuildRequest:
        if (self.termini or self.disulfides != 'as_found' or self.merge_chains != 'no') and (
                self.topology is not None or self.rebox_from or self.structure is None):
            raise ValueError("termini, disulfides and merge_chains apply when parametrising "
                             "a structure; leave them unset with an existing topology")
        if self.rebox_from:
            if self.structure and self.structure != self.rebox_from:
                raise ValueError("rebox_from is the structure; give only one source")
            self.structure = self.rebox_from
            if self.ligands or self.forcefield or not self.box_type or not self.solvate:
                raise ValueError("reboxing needs a new box and solvent on the existing topology")
            if self.concentration_mol_l or self.positive_ion or self.negative_ion:
                raise ValueError("reboxing preserves the source ion populations")
        if self.structure is None and not self.ligands:
            raise ValueError("give a structure, ligands, or both")
        if self.topology is None and self.forcefield is None and not self.rebox_from:
            raise ValueError("give forcefield: without a topology the system is parametrised "
                             "in it")
        if self.topology is not None:
            if self.structure is None:
                raise ValueError("a topology describes a structure: give that structure")
            if self.forcefield is not None:
                raise ValueError("the topology names its force field; leave forcefield unset")
        if (self.box_type is None) != (self.distance_nm is None):
            raise ValueError("give box_type and distance_nm together")
        if self.solvate and self.box_type is None and self.topology is None:
            raise ValueError("a box to solvate: give box_type and distance_nm")
        if self.solvate and self.water is None:
            raise ValueError("name the water model to solvate with")
        return self

    def sized(self, ctx: ToolContext) -> BuildRequest:
        """Each component without restraints given those the call that wrote its molecule's
        bytes recorded with them, so the ledger records the file the build reads."""
        if self.rebox_from and self.topology is None:
            try:
                top = StageRun.input_for(ctx.workspace, resolve_in_ws(ctx, self.rebox_from),
                                         "topology")
            except StageRunError:
                return self
            return self.model_copy(update={"topology": top.path})
        ligands = []
        for c in self.ligands:
            itp = ctx.workspace.resolve(c.itp)
            found = (written_with(ctx.workspace, itp, "position_restraints")
                     if c.restraints is None and itp.is_file() else None)
            ligands.append(c.model_copy(update={"restraints": found}) if found else c)
        return self.model_copy(update={"ligands": ligands})


@recorded("system_build", expensive=True,
          contract=Contract(consumes={"structure": "structure", "topology": "topology",
                                    "rebox_from": "structure",
                                    "ligands": COMPONENT_FILE_KINDS},
                          reads={"atom_mapping": "data"},
                          produces=(Produces("structure", layout_of=new_atoms,
                                             mapped_by="atom_mapping"),
                                    Produces("topology"), Produces("index"),
                                    Produces(kind_of=lambda ctx, p: "itp" if p.get("ligands")
                                             else None))))
def build_system(ctx: ToolContext, params: BuildRequest) -> Observation:
    """A simulation system built by the engine that builds one: its topology, components,
    box, water, ions and index; on a failure, every completed step's files."""
    if params.rebox_from and params.topology is None:
        return failed("REBOX_TOPOLOGY_UNRESOLVED",
                      "no unambiguous unchanged topology is recorded for the source run",
                      "give topology: the parameters the source coordinates were run with")
    engine = adapter_with("build_system")
    if engine is None:
        return failed("BUILD_ENGINE_UNAVAILABLE", "no engine here builds a simulation system")
    return engine.build_system(ctx, params)
