"""Persist model-visible evidence before applying a measured transport budget."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import tempfile
import uuid
from pathlib import Path

from myrmidon.analysis.viz.composite import INLINE_BYTE_CAP
from myrmidon.core.access import READ_HINT, SessionPolicy, authorize, require_unsealed
from myrmidon.core.artifacts import KEEP_HASHES
from myrmidon.core.observation import (
    DeliveryBudget,
    Observation,
    delivery_view,
    model_view,
    refused,
)
from myrmidon.core.tool import Refused, ToolContext, argument_repairs, refusal_summary
from myrmidon.execution.files import FileReadRequest, visible_listing
from myrmidon.execution.scripts import ScriptRequest, script_repairs

#: the largest image file a result carries inline; a larger one is named by its path alone
INLINE_IMAGE_MAX_BYTES = INLINE_BYTE_CAP
#: the most images one result carries inline, whatever the budget
INLINE_IMAGES = 4
#: the artifacts a result carries inline as images: a viewer's sheets, a script's figures
IMAGE_ROLES = ("snapshot", "figure")
#: what the record of the images adds to a result's text, at most, in the budget's unit
_RECORD_ALLOWANCE = 600
#: the notice on a result shortened with no study open to keep it whole
UNKEPT = ("Shortened to fit the result budget; no study is open, so the whole result is "
          "kept nowhere. Ask again more narrowly (a filter, a smaller limit or one item) "
          "for the parts left out.")


def inline_images(obs: Observation, ctx: ToolContext, text_len: int,
                  budget: DeliveryBudget | None) -> tuple[list[str], dict | None]:
    """(the base64 data of each PNG snapshot or figure of ``obs`` sent inline, the record of
    it). An image is sent while it is the file the ledger recorded, within
    ``INLINE_IMAGE_MAX_BYTES``, among the first ``INLINE_IMAGES``, and fits the client's
    budget beside the text (``text_len`` in the budget's unit). The record counts the
    panels a viewer rendered and the images sent, and names each image left out with why
    and, for a viewer's image over the size, the call that draws the scene again as a sheet
    within it; None for a result with no image."""
    workspace = ctx.workspace
    held = [a for a in obs.artifacts if a.role in IMAGE_ROLES
            and a.path.lower().endswith(".png")] if workspace is not None else []
    if not held:
        return [], None
    redraw = ({"viz_command": {"expected_revision": obs.revision}}
              if getattr(obs, "scene_id", None) else None)
    policy = SessionPolicy.of(ctx)
    sent, omitted, used = [], [], text_len + _RECORD_ALLOWANCE
    for artifact in held:
        path = (workspace.root / artifact.path).resolve()
        try:
            require_unsealed(policy, path)
        except Refused:
            omitted.append({"path": artifact.path, "size_bytes": artifact.size_bytes,
                            "why": "file_sealed"})
            continue
        raw = path.read_bytes() if path.is_file() else b""
        data = base64.b64encode(raw).decode("ascii")  # ASCII: as many bytes as characters
        why = ("changed_since_recorded" if hashlib.sha256(raw).hexdigest() != artifact.sha256
               else "over_inline_size" if len(raw) > INLINE_IMAGE_MAX_BYTES
               else "over_inline_count" if len(sent) >= INLINE_IMAGES
               else "over_client_budget" if budget is not None
               and used + len(data) > budget.limit else "")
        if why:
            omitted.append({"path": artifact.path, "size_bytes": len(raw), "why": why,
                            **({"retrieve": redraw} if redraw and why == "over_inline_size"
                               else {})})
            continue
        used += len(data)
        sent.append(data)
    return sent, {"panels_rendered": sum(a.role == "panel" for a in obs.artifacts),
                  "images_sent": len(sent), "images_omitted": omitted}


def explain_refusal(obs: Observation, ctx: ToolContext) -> Observation:
    """Project the original validation evidence only for the recipient. The ledger
    and the immutable detail file retain the observation returned by the tool."""
    def withheld(**updates):
        shown = obs.model_copy(update=updates)
        shown._withhold_detail = True
        return shown

    if obs._listing:
        summary = visible_listing(ctx, *obs._listing)
        return withheld(summary=summary) if summary is not None else obs
    if obs.ok or not obs.error:
        return obs
    if isinstance(obs._request, FileReadRequest) and obs.error.code == "FILE_NOT_FOUND":
        # A reservation also protects a name while the file is absent. Only the
        # read decision can be disclosed, never the underlying existence test.
        policy = SessionPolicy.of(ctx)
        token = KEEP_HASHES.set(False)
        try:
            target = authorize(policy, ctx.workspace.resolve(obs._request.path), "read")
            require_unsealed(policy, target)
        except Refused as denied:
            decision = refused(denied.findings)
            obs = obs.model_copy(update={"error": decision.error,
                                         "findings": [*denied.findings, *obs.findings]})
        finally:
            KEEP_HASHES.reset(token)
    if obs._issues:
        model, issues = obs._issues
        repairs = argument_repairs(model, issues)
        # Pydantic's full text includes input reprs, including the parent of a missing key.
        message = " ".join(f"{r['field']}: {issue['msg']}" for r, issue in
                           zip(repairs, issues, strict=True))
        error = obs.error.model_copy(update={"message": message})
        return withheld(summary=message, error=error, repairs=repairs)
    blocked = {"FILE_SEALED", "ACCESS_OUTSIDE_SESSION", "FILE_OUTSIDE_STUDY"}
    if obs.error.code in blocked or any(f.id in blocked for f in obs.findings):
        message = "This request names a path the session cannot use."

        def hide(item, code, hint):
            if code not in blocked:
                return item
            updates = {"message": message}
            if code == "ACCESS_OUTSIDE_SESSION":
                updates[hint] = READ_HINT
            return item.model_copy(update=updates)

        findings = [hide(f, f.id, "suggestion") for f in obs.findings]
        error = hide(obs.error, obs.error.code, "hint")
        return withheld(summary=error.message, error=error, findings=findings)
    if not isinstance(obs._request, ScriptRequest) or not obs.findings or not ctx.workspace:
        return obs
    visible, repairs, private = script_repairs(ctx, obs._request, obs.findings)
    updates = {"repairs": repairs} if repairs else {}
    if visible != obs.findings:
        # The primary code is the gate's even if its supporting paths are withheld.
        error = obs.error
        primary = next((f for f in visible if f.id == error.code), None)
        if primary:
            error = error.model_copy(update={"message": primary.message})
        else:
            rule = ScriptRequest.model_fields["inputs"].description
            error = error.model_copy(update={"message": rule, "hint": rule})
            updates["repairs"] = [{"field": "inputs", "received": "withheld",
                                   "expected": rule, "repair": "set inputs"}, *repairs]
        stopping = [f for f in visible if f.kind != "info"]
        summary = refusal_summary("script_run", stopping) if stopping else error.message
        updates.update(summary=summary, error=error, findings=visible)
    if private:
        return withheld(**updates)
    return obs.model_copy(update=updates) if updates else obs


def prepare_delivery(obs: Observation, ctx: ToolContext, budget: DeliveryBudget | None) -> dict:
    """Keep complete visible evidence in the study; never claim an unwritten reference.

    Ledger events omit many observation extras. The immutable artifact therefore stores
    the complete unabridged model view, excluding the observation's private fields.
    Delivery identifiers are distinct from scientific ledger event identifiers.
    """
    workspace = ctx.workspace
    original = obs
    obs = explain_refusal(original, ctx)
    full = model_view(obs)
    record = full if original is obs else model_view(original)
    fits = budget is None or budget.size(record) <= budget.limit
    retain = workspace is not None and bool(original.findings or original.error)
    if fits and not retain:
        return full
    try:
        if workspace is None:
            return delivery_view(obs, budget=budget, unkept=UNKEPT)
        reference = _persist(record, workspace, obs.provenance_id)
        if obs._withhold_detail:
            # A path or digest of the unfiltered evidence would undo the withholding.
            return delivery_view(obs, budget=budget, unkept="Private detail withheld.")
    except ValueError as exc:
        return {**full, 'delivery_error': {
            'code': 'DELIVERY_BUDGET_TOO_SMALL', 'message': str(exc),
            'notice': 'Full result sent inline; the supplied transport limit is not met.'}}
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
    # ``<study>/<path>`` names the file without the machine's directories and reads the
    # same after another study of the project is opened (``Workspace.resolve``)
    reference = {'path': f'{workspace.root.name}/observations/{destination.name}',
                 'sha256': hashlib.sha256(data).hexdigest(), 'delivery_id': delivery_id}
    if source_event is not None:
        reference['source_event'] = source_event
    return reference
