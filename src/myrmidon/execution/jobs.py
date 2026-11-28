"""Submitting a job and looking at it again: the one path every tool that books the
scheduler goes through."""

from __future__ import annotations

import subprocess
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import NamedTuple

from myrmidon.config import ComputeDefaults
from myrmidon.core.artifacts import sha256_file
from myrmidon.core.provenance import CALL_INPUTS
from myrmidon.core.tool import ToolContext
from myrmidon.errors import MyrmidonError
from myrmidon.execution.accounting import spec_core_h
from myrmidon.execution.backend import JobSpec, JobState
from myrmidon.execution.jobstore import JOBSTORE_FILENAME, JobRecord, JobStore, open_jobstore


class SubmittedJob(NamedTuple):
    job_id: str
    core_h_estimate: float


def submit_job(ctx: ToolContext, spec: JobSpec, *, kind: str, label: str,
               meta: dict | None = None, after: list[str] | None = None) -> SubmittedJob:
    """Submit ``spec`` and record it in the study's job store with its kind (the collector
    that reads it when it ends), its core-hour estimate, and what that collector needs.
    ``after`` names tracked jobs that must complete OK first."""
    est = spec_core_h(spec, ctx.config.compute)
    store = open_jobstore(ctx.workspace)
    hashes = _receipt(ctx, spec)
    if hashes:
        meta = {**(meta or {}), "input_hashes": hashes, **({"after": after} if after else {})}
    if after:
        deps = [ctx.backend.dep_for(rec.spec, rec.handle) for rec in map(store.get, after)]
        handle = ctx.backend.submit_with_deps(spec, deps, mode="ok")
    else:
        handle = ctx.backend.submit(spec)
    job_id = store.add(ctx.backend.name, handle, spec, label=label,
                       meta={**(meta or {}), "kind": kind, "core_h_estimate": est})
    return SubmittedJob(job_id, est)


def _receipt(ctx: ToolContext, spec: JobSpec) -> dict[str, str]:
    """Set the job's node receipt up (execution/receipt.py): the files the node will read —
    those the tool names on the spec, else the inputs the submitting call consumed — by
    absolute path and their hash now. Returns them."""
    root = Path(ctx.workspace.root)
    if spec.receipt_inputs:
        hashes = {str(Path(p)): sha256_file(Path(p)) for p in spec.receipt_inputs
                  if Path(p).is_file()}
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
    """The study's job store if it has one. Never creates it: a look writes nothing."""
    db = workspace.state_dir / JOBSTORE_FILENAME
    return JobStore(db) if db.exists() else None


def booked_on(backend, record: JobRecord):
    """The backend that holds ``record``'s job: the session's, or for a job simulated in
    another session (which no scheduler holds) a simulated one, whatever this session runs
    on."""
    from myrmidon.execution.simulated import SimulatedBackend

    if record.backend == SimulatedBackend.name and backend.name != SimulatedBackend.name:
        return SimulatedBackend()
    return backend


def refresh(ctx: ToolContext, job_id: str, *, timeout: float | None = None
            ) -> tuple[JobRecord, JobState, int | None, bool]:
    """(record, state, exit_code, changed) after one poll; ``changed`` is True when the
    poll moved the stored state, i.e. something actually happened."""
    store = open_jobstore(ctx.workspace)
    record = store.get(job_id)
    if record.state.terminal:
        return record, record.state, record.exit_code, False
    attempted = datetime.now(UTC).isoformat()
    try:
        backend = booked_on(ctx.backend, record)
        status = backend.poll(record.handle, record.spec, **(
            {'timeout': timeout} if timeout is not None else {}))
    except (OSError, subprocess.SubprocessError, MyrmidonError) as exc:
        store.set_meta(job_id, last_refresh_attempt_at=attempted,
                       refresh_status='failed', refresh_error=f'{type(exc).__name__}: {exc}')
        return store.get(job_id), record.state, record.exit_code, False
    changed = status.state != record.state
    if changed:
        store.update(job_id, status.state, status.exit_code)
    store.set_meta(job_id, observed_at=datetime.now(UTC).isoformat(),
                   last_refresh_attempt_at=attempted, refresh_status='observed', refresh_error=None,
                   backend_detail=status.detail, exit_signal=status.exit_signal)
    return store.get(job_id), status.state, status.exit_code, changed


def billed_core_h(store: JobStore, record: JobRecord, backend,
                  compute: ComputeDefaults) -> float | None:
    """What an ended job was billed: the seconds it ran, as its backend accounts them,
    priced as its booking was (the cores its partition bills, whole nodes where it allocates
    them, at the partition's rate). Recorded on the job once known, so the backend is asked
    once. None while the job is in flight, or its backend (None: not asked) does not know."""
    if record.meta.get("core_h_billed") is not None:
        return float(record.meta["core_h_billed"])
    if not record.state.terminal or backend is None:
        return None
    elapsed = booked_on(backend, record).elapsed_s(record.handle, record.spec)
    if elapsed is None:
        return None
    billed = spec_core_h(record.spec, compute, minutes=elapsed / 60.0)
    store.set_meta(record.job_id, core_h_billed=billed)
    return billed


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
