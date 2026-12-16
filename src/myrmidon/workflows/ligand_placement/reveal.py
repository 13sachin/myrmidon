"""Authenticated blind records required by the separate reference evaluator."""

import hashlib
import json
from pathlib import Path

from myrmidon.core.access import sealed_files


def reveal(ws, manifest: Path, digest: str, *, key: Path, reference: Path) -> dict:
    """Open the curator inputs for the evaluator after checking an externally held digest.

    The JSON index maps each required role to relative filenames and SHA-256 digests.
    Reports may have several files. The audit, replay, rubric, selections and tolerances
    each have one. Neither the key nor the coordinates belong in the blind index.
    The workflow never publishes an opening to a model session.
    """
    if reference.resolve() not in sealed_files(ws.root):
        raise ValueError("the reference is not registered as a sealed input")

    def verified(path, expected):
        if path.samefile(reference) or path.samefile(key):
            raise ValueError(f"curator input among blind records: {path.name}")
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"freeze digest differs: {path.name}")
        return data

    index = json.loads(verified(manifest, digest))
    records = {}
    for role in ("reports", "audit", "replay", "rubric", "selections", "tolerances"):
        entries = index.get(role)
        if not entries or (role != "reports" and len(entries) != 1):
            raise ValueError(f"incomplete freeze: {role}")
        for name, sha256 in entries.items():
            path = manifest.parent / name
            data = verified(path, sha256)
            if role in ("audit", "replay", "selections", "tolerances"):
                records[role] = json.loads(data)
    outcome = records["replay"]
    reason = outcome.get("unavailable")
    if not (isinstance(reason, str) and reason.strip()) and not all(
            outcome.get(arm, {}).get("first") for arm in ("complete", "redacted")):
        raise ValueError("replay needs both responses or a reason for unavailability")
    return {**records, "digest": digest, "key": json.loads(key.read_bytes()),
            "coordinates": reference.read_bytes()}
