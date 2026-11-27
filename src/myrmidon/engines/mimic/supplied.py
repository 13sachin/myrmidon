"""A compiled seed of a coupled stage: the researcher's complete CPMD input and the tpr its MM
half runs, transported as approved with the caller's keys set as recorded byte splices."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from myrmidon.core.validation import Finding, Precondition
from myrmidon.engines.mimic.cpmd_input import parse_cpmd
from myrmidon.engines.registry import SpliceResult


def supplied_key(file) -> str:
    """A supplied file's role among a stage's files: its deck kind, or ``companion:<dest>``."""
    return file.role if file.role != "companion" else f"companion:{file.destination}"


def coupled_seed(stage) -> bool:
    """Whether a stage is a compiled seed with a CPMD input: the coupled run it transports."""
    seed = getattr(stage, "seed", None)
    return seed is not None and seed.compiled and seed.deck("cpmd_input") is not None


def supplied_files(ctx, stage) -> tuple[dict[str, Path], list[Finding], dict]:
    """(the approved pinned files by role, what stops their transport, what is unverified of
    them): every file pinned and unchanged, none where the run writes its output, one
    canonical &MIMIC PATHS to align, and no library pseudopotential shadowing a supplied one.
    The science is the researcher's and unverified."""
    from myrmidon.core.artifacts import sha256_file
    from myrmidon.engines.mimic.launch import paths_edit
    from myrmidon.engines.mimic.system import pp_library, qm_pseudopotentials

    files, findings = {}, []
    coverage = {"science": "unverified", "external_dependencies": [],
                "initialization": "supplied instructions; compatibility unverified"}

    def stop(message):
        findings.append(Precondition(id="SEED_BUNDLE_INVALID", message=message,
                                     suggestion="revise and approve the stage's seed"))

    reserved = {"job.sbatch", "cpmd.out", "cpmd.err", *(
        stage.name + suffix for suffix in (".stdout", ".stderr", ".log", ".trr", ".xtc",
                                           ".edr", ".gro", ".cpt"))}
    for file in stage.seed.files:
        destination = Path(file.destination)
        if (destination.parts[0] in reserved or destination.parts[0].startswith(".receipt-")
                or any(part.endswith(".myrmidon.json") for part in destination.parts)):
            stop("supplied destination collides with execution output/provenance: "
                 + file.destination)
        if file.pin is None:
            stop(f"supplied file has no approved pin: {file.destination}")
            continue
        source = ctx.workspace.resolve(file.pin.path)
        if not source.is_file() or sha256_file(source) != file.pin.sha256:
            stop(f"supplied pinned file is missing or changed: {file.destination}")
            continue
        files[supplied_key(file)] = source
    if findings:
        return files, findings, coverage
    content = files["cpmd_input"].read_bytes()
    try:
        paths_edit(content, ctx.workspace.root)
    except ValueError as exc:  # No data lost: the transport error is the blocking finding
        stop(str(exc))
    library = pp_library()
    coverage["pseudopotential_library"] = str(library) if library else None
    destinations = {file.destination for file in stage.seed.files}
    for name in qm_pseudopotentials(parse_cpmd(content.decode(errors="replace"))):
        if name in destinations and library is not None and (library / name).is_file():
            stop(f"library pseudopotential {library / name} shadows declared local input {name}")
        elif name not in destinations:
            coverage["external_dependencies"].append({"name": name,
                "library": str(library) if library else None, "pinned": False})
    return files, findings, coverage


def seed_findings(ctx, stage) -> list[Finding]:
    """What a coupled compiled seed's preparation says: what stops its transport, and what of
    its science is unverified, with that coverage as the finding's details."""
    if not coupled_seed(stage):
        return []
    _, findings, coverage = supplied_files(ctx, stage)
    return [*findings, Finding(id="SEED_SCIENCE_UNVERIFIED", details=coverage, message=(
        "the supplied CPMD input and tpr are transported as approved; their scientific "
        "interpretation and external runtime dependencies are unverified"))]


def splice(content: bytes, overrides: Mapping[str, object]) -> SpliceResult:
    """The caller's keys set in a supplied CPMD input as byte splices, and what the catalog
    knows of each key (``knowledge/catalog.py::Catalog.reads``)."""
    from myrmidon.engines.mimic.cpmd_input import KEY_CHECKS
    from myrmidon.engines.mimic.cpmd_splice import override_splices
    from myrmidon.knowledge.catalog import catalog_findings, load

    if not overrides:
        return SpliceResult()
    catalog = load("cpmd")
    try:
        splices = override_splices(content, dict(overrides), catalog)
    except ValueError as exc:  # No data lost: the cause is the refusal's message
        return SpliceResult(refused=str(exc))
    keys = [{"label": key, "name": key, "status": status, "version": catalog.version}
            for key in overrides if (status := catalog.reads(key, written=True)) != "known"]
    return SpliceResult(tuple(splices), tuple(catalog_findings(
        keys, catalog, KEY_CHECKS, noun="keyword",
        unknown_means="CPMD lists it among the unknown keywords and runs without it")))
