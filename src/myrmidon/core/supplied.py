"""Whether a copy stands for a supplied file's approved bytes: the one identity rule every
reader of a seed's file holds it to."""

from __future__ import annotations

from myrmidon.core.lineage import stage_preparations


def supplied_identity(ws, stage: str, path, pin) -> bool:
    """Whether ``path`` stands for a supplied file's approved ``pin``: its bytes, or those bytes
    with the splices recorded beside it (``core/artifacts.py::derived_from``) where the copy
    and its record are what a preparation of ``stage`` under the approved mandate wrote, so a
    record written by anything else stands for nothing."""
    from myrmidon.core.artifacts import derived_from, sha256_file
    from myrmidon.core.evidence import StagePreparation
    from myrmidon.core.mandate import compute_digest, read_mandate

    source = ws.resolve(pin.path)
    if not derived_from(path, source, pin.sha256):
        return False
    if path.read_bytes() == source.read_bytes():
        return True
    mandate = read_mandate(ws)
    digest = compute_digest(ws, mandate) if mandate is not None else ""
    record = path.with_name(path.name + ".myrmidon.json")
    wrote = {(a.path, a.sha256) for ev in stage_preparations(ws, stage)
             if isinstance(ev.result, StagePreparation) and ev.result.mandate_digest == digest
             for a in ev.outputs}
    return all((ws.relpath(p), sha256_file(p)) in wrote for p in (path, record))
