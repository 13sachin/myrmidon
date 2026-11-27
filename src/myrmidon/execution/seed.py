"""A stage compiled on the researcher's own deck: the seed between the template and the stage.

```text
template (and the method's defaults) < seed < the stage's terms, the system's facts, the
mandate's settled choices, the step the stage's length is counted in < overrides
```

What the template and its method state by default is what the seed replaces. What the stage
states, what the system's files hold and what the mandate settled is what the researcher
approved and what the atoms are; the step is kept with them, since the stage's length in steps
was derived from it. A seed value that contradicts any of these is superseded and said; the
caller's overrides win over all. A key the seed states and the template does not is the
seed's. A seed's companion files are held to their approved bytes up to the run directory.
"""

from __future__ import annotations

from pathlib import Path

from myrmidon.core.artifacts import ArtifactRef, derived_from
from myrmidon.core.mandate import Stage
from myrmidon.core.validation import Finding, Precondition
from myrmidon.core.workspace import Workspace
from myrmidon.knowledge.catalog import Catalog
from myrmidon.knowledge.inputsets import Resolution

#: the origins a seed replaces: the shipped defaults of a template, a method or an input set
SHIPPED = ("template", "method", "inputset", "default")
#: the role prefix of a seed's companion file among a stage's prepared files and run inputs
COMPANION = "companion:"


def seed_origin(destination: str, sha256: str) -> str:
    """The origin a seed's value is recorded with: its deck and the deck's approved bytes."""
    return f"seed:{destination}@{sha256[:12]}"


def seeded(resolution: Resolution, deck: dict[str, object], origin: str,
           catalog: Catalog | None, kept: frozenset[str] = frozenset()) -> list[Finding]:
    """``resolution`` with the seed's ``deck`` (key -> value, as the engine reads its file)
    placed between the template and the stage (module docstring), ``kept`` naming further
    identities the seed never replaces (the step); what it supersedes is said. The
    resolution is changed in place."""
    def ident(key: str) -> str:
        return catalog.identity(key) if catalog is not None else key

    held = {ident(key): key for key in resolution.values}
    superseded = []
    for key, value in deck.items():
        name = ident(key)
        present = held.get(name)
        if present is not None:
            how = resolution.origin.get(present, "").partition(":")[0]
            if how not in SHIPPED or name in kept:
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
        message="the seed's " + "; ".join(superseded) + ": what the stage, the system and "
        "the mandate decide, and the caller's overrides, hold over a seed",
        suggestion="state the value in the stage or as an override, or revise the seed")
        ] if superseded else []


def deck_findings(ws: Workspace, stage: Stage, kind: str, read_values, catalog: Catalog,
                  resolution: Resolution, kept: frozenset[str]) -> list[Finding]:
    """The stage's seed deck of this file kind placed in its resolution (``seeded``); a deck
    whose bytes are not the approved pin stops the render."""
    from myrmidon.core.artifacts import sha256_file

    deck = stage.seed.deck(kind) if stage.seed is not None else None
    if deck is None or deck.pin is None:
        return []
    path = ws.resolve(deck.pin.path)
    if not path.is_file() or sha256_file(path) != deck.pin.sha256:
        return [Precondition(id="SEED_CHANGED", message=f"the seed {deck.destination} is not "
                             "the approved bytes", suggestion="revise the mandate with the deck "
                             "as it is, and approve it")]
    return seeded(resolution, read_values(path), seed_origin(deck.destination, deck.pin.sha256),
                  catalog, kept)


def seed_deck_findings(stage: Stage, rendered: set[str]) -> list[Finding]:
    """A seed deck of a file kind none of the stage's templates renders (a CPMD input on a
    classical stage): the stage would run without it."""
    if stage.seed is None:
        return []
    return [Precondition(
        id="SEED_DECK_UNREAD", message=f"stage {stage.name} ({stage.kind}, {stage.regime}) "
        f"renders no {file.role}: its seed deck {file.destination} would be read by nothing",
        suggestion="seed the deck on a stage whose regime runs its engine")
        for file in stage.seed.files
        if file.role != "companion" and file.role not in rendered]


def place_companions(ws: Workspace, stage: Stage, stage_dir: Path) -> list[ArtifactRef]:
    """The seed's companion files copied, as approved, into a directory of their own beside
    the stage's files: each an artifact of role ``companion:<destination>`` with its
    provenance."""
    import tempfile

    from myrmidon.engines.file_origin import copy_native, sidecar_path

    files = stage.seed.companions if stage.seed is not None else []
    if not files:
        return []
    where = Path(tempfile.mkdtemp(prefix="companions-", dir=stage_dir))
    out = []
    for file in files:
        target = copy_native(ws.resolve(file.pin.path), where / file.destination,
                             file.pin.sha256)
        out += [ArtifactRef.from_path(target, COMPANION + file.destination, root=ws.root),
                ArtifactRef.from_path(sidecar_path(target.parent, target.name), "provenance",
                                      root=ws.root)]
    return out


def companion_findings(ws: Workspace, stage: Stage, inputs: dict[str, Path],
                       given: dict[str, str]) -> list[Finding]:
    """What stops a run of a seeded stage on its companions: one the call names itself, one
    missing or not its approved bytes, one whose destination is a file of the run."""
    files = {COMPANION + f.destination: f for f in (stage.seed.companions if stage.seed else [])}
    found: list[Finding] = [Precondition(
        id="SEED_COMPANION_GIVEN", message=f"{key} comes from the approved seed, not the call",
        suggestion="leave it out of inputs; revise the seed to change it", needs=["inputs"])
        for key in given if key.startswith(COMPANION)]
    for key, file in files.items():
        path = inputs.get(key)
        if path is None or file.pin is None or not derived_from(
                path, ws.resolve(file.pin.path), file.pin.sha256):
            found.append(Precondition(
                id="SEED_COMPANION_CHANGED", message=f"{file.destination} is not the approved "
                "companion's bytes", suggestion=f"stage_prepare stage={stage.name}"))
    run_files = {Path(p).name for k, p in inputs.items() if not k.startswith(COMPANION)}
    found += [Precondition(id="SEED_COMPANION_COLLIDES",
                           message=f"companion {f.destination} has the name of a run file",
                           suggestion="give it a destination of its own in a revised seed")
              for f in files.values() if f.destination in run_files]
    return found


def stage_companions(ws: Workspace, stage: Stage, inputs: dict[str, Path],
                     run_dir: Path) -> list[ArtifactRef]:
    """A run's companions placed in its directory under their destinations, each copied from
    its checked bytes with its provenance (``companion_findings`` held first)."""
    from myrmidon.core.artifacts import sha256_file
    from myrmidon.engines.file_origin import copy_native

    out = []
    for file in stage.seed.companions if stage.seed else []:
        source = inputs[COMPANION + file.destination]
        target = run_dir / file.destination
        if target.resolve() == source.resolve():
            pass
        elif target.exists():
            from myrmidon.core.tool import Refused

            raise Refused([Precondition(
                id="SEED_COMPANION_COLLIDES", message=f"companion {file.destination} has the "
                "name of a file the run writes", suggestion="give it a destination of its "
                "own in a revised seed")])
        else:
            copy_native(source, target, sha256_file(source))
        out.append(ArtifactRef.from_path(target, COMPANION + file.destination, root=ws.root))
    return out
