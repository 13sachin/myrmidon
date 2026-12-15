"""A compiled seed of a coupled stage: the researcher's complete CPMD input and the tpr its MM
half runs, transported as approved with the caller's keys set as recorded byte splices."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from myrmidon.core.validation import Finding, Precondition
from myrmidon.engines.mimic.cpmd_input import parse_cpmd
from myrmidon.engines.registry import SpliceResult, compiled_seed


def coupled_seed(stage) -> bool:
    """Whether a stage is a compiled seed with a CPMD input: the coupled run it transports."""
    seed = getattr(stage, "seed", None)
    return seed is not None and compiled_seed(stage) and seed.deck("cpmd_input") is not None


def supplied_files(ctx, stage) -> tuple[dict[str, Path], list[Finding], dict]:
    """(the approved pinned files by role, what stops their transport, what is unverified of
    them): the bundle checks every compiled seed has (``execution/seed.py::bundle_files``),
    the coupled run's own names reserved, one canonical &MIMIC PATHS to align, and no library
    pseudopotential shadowing a supplied one. The science is the researcher's and
    unverified."""
    from myrmidon.engines.mimic.launch import paths_edit
    from myrmidon.engines.mimic.system import pp_library, qm_pseudopotentials
    from myrmidon.execution.seed import bundle_files

    coverage = {"science": "unverified", "external_dependencies": [],
                "initialization": "supplied instructions; compatibility unverified"}
    files, findings = bundle_files(ctx.workspace, stage, reserved=("cpmd.out", "cpmd.err"))
    if findings:
        return files, findings, coverage
    content = files["cpmd_input"].read_bytes()
    try:
        paths_edit(content, ctx.workspace.root)
    except ValueError as exc:  # No data lost: the transport error is the blocking finding
        findings.append(Precondition(id="SEED_BUNDLE_INVALID", message=str(exc),
                                     suggestion="revise and approve the stage's seed"))
    library = pp_library()
    coverage["pseudopotential_library"] = str(library) if library else None
    destinations = {file.destination for file in stage.seed.files}
    for name in qm_pseudopotentials(parse_cpmd(content.decode(errors="replace"))):
        if name in destinations and library is not None and (library / name).is_file():
            findings.append(Precondition(id="SEED_BUNDLE_INVALID", message=(
                f"library pseudopotential {library / name} shadows declared local input "
                f"{name}"), suggestion="revise and approve the stage's seed"))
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


class _CPMDSplicer:
    """CPMD's DeckSplicer: keys set in a supplied CPMD input (``splice``)."""

    kind = "cpmd_input"

    def splice(self, content: bytes, overrides: Mapping[str, object]) -> SpliceResult:
        return splice(content, overrides)


def splice(content: bytes, overrides: Mapping[str, object]) -> SpliceResult:
    """The caller's keys set in a supplied CPMD input as byte splices, and what the catalog
    knows of each key (``knowledge/catalog.py::Catalog.reads``)."""
    from myrmidon.engines.mimic.cpmd_deck import override_splices
    from myrmidon.engines.mimic.cpmd_input import KEY_CHECKS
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


SPLICER = _CPMDSplicer()
