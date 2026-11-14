"""Persist model-visible evidence before applying a measured transport budget."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import uuid
from pathlib import Path

from myrmidon.core.observation import DeliveryBudget, Observation, delivery_view, model_view


def prepare_delivery(obs: Observation, workspace, budget: DeliveryBudget | None) -> dict:
    """Keep complete visible evidence in the study; never claim an unwritten reference.

    Ledger events omit many observation extras. The immutable artifact therefore stores
    the complete unabridged model view, excluding the observation's private fields.
    Delivery identifiers are distinct from scientific ledger event identifiers.
    """
    full = model_view(obs)
    fits = budget is None or budget.size(full) <= budget.limit
    retain = workspace is not None and bool(obs.findings or obs.error)
    if fits and not retain:
        return full
    try:
        if workspace is None:
            raise OSError('no active study in which to retain the full observation')
        reference = _persist(full, workspace, obs.provenance_id)
    except OSError as exc:
        return {**full, 'delivery_error': {
            'code': 'OBSERVATION_DETAIL_WRITE_FAILED', 'message': str(exc),
            'notice': 'Full result retained inline; no usable detail reference was created.'}}
    if budget is None:
        return {**full, 'detail': {**reference, 'omitted_fields': []}}
    try:
        return delivery_view(obs, budget=budget, detail=reference)
    except ValueError as exc:
        return {**full, 'detail': reference, 'delivery_error': {
            'code': 'DELIVERY_BUDGET_TOO_SMALL', 'message': str(exc),
            'notice': 'Full result retained inline; the supplied transport limit is not met.'}}


def _persist(full: dict, workspace, source_event: str | None) -> dict:
    directory = workspace.root / 'observations'
    if not directory.resolve().is_relative_to(workspace.root.resolve()):
        raise OSError('observation directory resolves outside the active study')
    directory.mkdir(exist_ok=True)
    delivery_id = uuid.uuid4().hex
    destination = directory / f'observation-{delivery_id}.json'
    data = (json.dumps(full, ensure_ascii=False, indent=2) + '\n').encode('utf-8')
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=directory, prefix='.observation-', delete=False) as f:
            temporary = Path(f.name)
            f.write(data)
        # Publish complete bytes without replacing an existing immutable observation.
        os.link(temporary, destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    reference = {'path': workspace.relpath(destination),
                 'sha256': hashlib.sha256(data).hexdigest(), 'delivery_id': delivery_id}
    if source_event is not None:
        reference['source_event'] = source_event
    return reference
