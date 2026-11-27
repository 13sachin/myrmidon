"""A stage compiled on the researcher's own deck: the seed between the template and the stage.

```text
template (and the method it reads) < seed < the stage's terms, the system's facts < overrides
```

What the template and its method state is the shipped default the seed replaces; what the
stage states and what the system's files hold is what the researcher approved and what the
atoms are, so a seed value that contradicts it is superseded and said; the caller's overrides
win over all. A key the seed states and the template does not is the seed's.
"""

from __future__ import annotations

from myrmidon.core.validation import Finding
from myrmidon.knowledge.catalog import Catalog
from myrmidon.knowledge.inputsets import Resolution

#: the origins a seed replaces: what ships, not what the researcher or the system decided
SHIPPED = ("template", "method", "inputset", "mandate")


def seed_origin(destination: str, sha256: str) -> str:
    return f"seed:{destination}@{sha256[:12]}"


def seeded(resolution: Resolution, deck: dict[str, object], origin: str,
           catalog: Catalog | None) -> list[Finding]:
    """``resolution`` with the seed's ``deck`` (key -> value, as the engine reads its file)
    placed between the template and the stage (module docstring); what it supersedes is said.
    The resolution is changed in place."""
    def ident(key: str) -> str:
        return catalog.identity(key) if catalog is not None else key

    held = {ident(key): key for key in resolution.values}
    superseded = []
    for key, value in deck.items():
        name = ident(key)
        present = held.get(name)
        if present is not None:
            how = resolution.origin.get(present, "").partition(":")[0]
            if how not in SHIPPED:
                if str(value) != str(resolution.values[present]):
                    superseded.append(f"{key} = {value} (kept {resolution.values[present]}, "
                                      f"{resolution.origin.get(present)})")
                continue
            for table in (resolution.values, resolution.origin, resolution.owner,
                          resolution.evidence):
                table.pop(present, None)
        resolution.values[key] = value
        resolution.origin[key] = origin
        resolution.owner[key] = "researcher"
        held[name] = key
    return [Finding(
        id="SEED_VALUE_SUPERSEDED",
        message="the seed's " + "; ".join(superseded) + ": the stage's terms, the system's "
        "facts and the caller's overrides hold over a seed",
        suggestion="state the value in the stage or as an override, or revise the seed")
        ] if superseded else []



def place_companions(ws, stage, stage_dir) -> list:
    """The seed's companion files copied, as approved, into a directory of their own beside
    the stage's files: each an artifact of role ``companion:<destination>`` with its
    provenance; the run directory takes them under their destinations (``stage_companions``)."""
    import tempfile
    from pathlib import Path

    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.engines.file_origin import copy_native, sidecar_path

    files = stage.seed.companions if stage.seed is not None else []
    if not files:
        return []
    where = Path(tempfile.mkdtemp(prefix="companions-", dir=stage_dir))
    out = []
    for file in files:
        target = copy_native(ws.resolve(file.pin.path), where / file.destination,
                             file.pin.sha256)
        out += [ArtifactRef.from_path(target, f"companion:{file.destination}", root=ws.root),
                ArtifactRef.from_path(sidecar_path(target.parent, target.name), "provenance",
                                      root=ws.root)]
    return out
