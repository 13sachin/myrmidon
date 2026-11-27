"""The potentials a mandate's QM regions take, resolved through the engine that runs them."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from myrmidon.core.mandate import Mandate
from myrmidon.core.manifest import Manifest, ResolvedSelection
from myrmidon.core.tool import ToolContext
from myrmidon.core.validation import Finding, Theirs
from myrmidon.engines.qm import QMScience, SpeciesPlan
from myrmidon.knowledge.methods import MethodFit, Methods, element_counts
from myrmidon.knowledge.qm_method import qm_choices


@dataclass(frozen=True)
class Region:
    """A stage's QM atoms (core and caps, 1-based) and each side's element counts."""

    core: dict[str, int]
    caps: dict[str, int]
    atoms: tuple[int, ...]


@dataclass(frozen=True)
class RegionSpecies:
    """One plan over every region's elements, and each stage's region (None where a stage's
    atoms or their elements are unresolved)."""

    plan: SpeciesPlan
    regions: dict[str, Region | None] = field(default_factory=dict)

    def fit(self) -> MethodFit:
        """Whether the regions' potentials resolve: refused, unknown, or compatible."""
        elements = sorted({el for region in self.regions.values() if region
                           for el in (*region.core, *region.caps)})
        if self.plan.refusals:
            return MethodFit(verdict="incompatible", elements=elements,
                             reason="; ".join(f.message for f in self.plan.refusals))
        if self.plan.library is None or any(c is None for c in self.regions.values()):
            return MethodFit(verdict="unknown", elements=elements,
                             reason="the library or a region's elements are unknown")
        return MethodFit(verdict="compatible", elements=elements,
                         reason="every element's potential resolves in the library")


def region_counts(ctx: ToolContext, mandate: Mandate, manifest: Manifest | None
                  ) -> dict[str, Region | None]:
    """Each QM stage's atoms and core and cap element counts, from its pinned selections."""
    from myrmidon.analysis.selection import mandate_selection

    out: dict[str, Region | None] = {}
    for stage in mandate.method.stages:
        region = stage.qm_region
        if region is None or stage.regime == "mm":
            continue
        if manifest is None:
            out[stage.name] = None
            continue
        found = [mandate_selection(ctx, mandate, ref, manifest) for ref in region.components]
        caps = [mandate_selection(ctx, mandate, b.cap.selection(), manifest)
                for b in region.boundaries]
        core_sel = [s for s in found if isinstance(s, ResolvedSelection)]
        cap_sel = [s for s in caps if isinstance(s, ResolvedSelection)]
        if len(core_sel) != len(found) or len(cap_sel) != len(caps):
            out[stage.name] = None
            continue
        core_atoms = [a for s in core_sel for a in s.atoms()]
        cap_atoms = [a for s in cap_sel for a in s.atoms()]
        core = element_counts(manifest, core_atoms)
        capped = element_counts(manifest, cap_atoms)
        out[stage.name] = (Region(core, capped, tuple(sorted({*core_atoms, *cap_atoms})))
                           if core is not None and capped is not None else None)
    return out


def region_species(ctx: ToolContext, mandate: Mandate, methods: Methods,
                   manifest: Manifest | None) -> RegionSpecies | None:
    """The plan for every element any QM stage holds; None without a QM part or its engine."""
    from myrmidon.engines.registry import adapter_with

    choices = qm_choices(methods)
    owner = adapter_with("species")
    if choices is None or owner is None or owner.species is None:
        return None
    regions = region_counts(ctx, mandate, manifest)
    core, caps = choices.elements()
    for region in regions.values():
        if region is not None:
            for element, n in sorted(region.core.items()):
                core[element] = core.get(element, 0) + n
            for element, n in sorted(region.caps.items()):
                caps[element] = caps.get(element, 0) + n
    known = bool(regions) and all(r is not None for r in regions.values())
    return RegionSpecies(owner.species.resolve_species(ctx, choices, core, caps,
                                                       regions_known=known), regions)


CUTOFF_SCAN = "hamiltonian.qm.cutoff_ry"


def cutoff_coverage(mandate: Mandate, plan: SpeciesPlan, ran: dict[str, set[str]]
                    ) -> list[Finding]:
    """For each semicore or Goedecker potential the regions take: no stage of the mandate
    scans ``hamiltonian.qm.cutoff_ry`` (uncalibrated); a scan stage with no collected run
    (pending); one whose run used these files' bytes (measured; ``ran``: stage -> the sha256s
    its run input's checked species held) or other bytes (stale), with the files, hashes and
    cutoffs it covers."""
    hard = [r for r in plan.rows if r.hard]
    if not hard:
        return []
    qm = mandate.system.hamiltonian.qm
    species = [{"element": r.element, "file": r.name, "sha256": r.sha256, "hard": r.hard}
               for r in hard]
    names = ", ".join(f"{r.name} ({r.hard})" for r in hard)
    scans = [(s.name, s.scan) for s in mandate.method.stages
             if s.scan and s.scan.parameter == CUTOFF_SCAN]
    if not scans:
        return [Theirs(
            id="QM_CUTOFF_UNCALIBRATED",
            message=f"{names}: no stage scans {CUTOFF_SCAN}; the cutoff "
                    f"{qm.cutoff_ry if qm and qm.cutoff_ry else 'of the method'} Ry is "
                    "uncalibrated for these potentials",
            suggestion=f"add a single-point stage with scan parameter {CUTOFF_SCAN}",
            details={"coverage": "none", "species": species})]
    out: list[Finding] = []
    for name, scan in scans:
        used = ran.get(name)
        coverage = ("pending" if used is None else "measured"
                    if {r.sha256 for r in hard} <= used else "stale")
        said = {"pending": "it has not run, so the cutoff is not yet calibrated",
                "measured": "its collected run used these files",
                "stale": "its collected run used other potential bytes"}[coverage]
        out.append(Finding(
            id=f"QM_CUTOFF_{coverage.upper()}",
            message=f"{names}: stage {name} scans {CUTOFF_SCAN} over "
                    f"{', '.join(map(str, scan.values))} Ry; {said}",
            details={"coverage": coverage, "stage": name, "species": species,
                     "cutoffs": list(scan.values), "ran_with": sorted(used or [])}))
    return out


def scan_runs(ctx: ToolContext, mandate: Mandate) -> dict[str, set[str]]:
    """Each cutoff-scan stage with a collected run: the sha256s of the species its run
    input's launch checked, kept in the input's sidecar."""
    from myrmidon.core.lineage import stage_left
    from myrmidon.engines.file_origin import read_sidecar

    out: dict[str, set[str]] = {}
    for stage in mandate.method.stages:
        if not (stage.scan and stage.scan.parameter == CUTOFF_SCAN):
            continue
        left = stage_left(ctx.workspace, stage.name)
        if not left:
            continue
        rows = [row for a in left if a.role == "cpmd_input"
                for row in (read_sidecar(ctx.workspace.root, a.path).value or {}).get(
                    "pseudopotentials") or []]
        out[stage.name] = {row["metadata"]["sha256"] for row in rows
                           if isinstance(row, dict) and row.get("metadata")}
    return out


def stage_science(ctx: ToolContext, mandate: Mandate, methods: Methods,
                  manifest: Manifest | None, species: RegionSpecies | None
                  ) -> dict[str, QMScience]:
    """Each QM stage's step-cost facts before it is prepared: the functional and cutoff the
    choices give; the electrons, its region's potential valences less its charge; its cell,
    the selected atoms' extent in the system's structure plus twice the stage's padding (as
    prepqm sizes it). What is not known stays None."""
    from myrmidon.analysis.qm_region import atoms_extent_bohr
    from myrmidon.execution.qm_pace import NM_BOHR

    choices = qm_choices(methods)
    if choices is None:
        return {}
    structure = next((f.path for f in mandate.system.files if f.kind == "structure"), None)
    default_padding = (methods.values.get("qm", {}).get("qm_cell_padding_nm") or (None,))[0]
    out: dict[str, QMScience] = {}
    for stage in mandate.method.stages:
        if stage.qm_region is None or stage.regime == "mm":
            continue
        region = species.regions.get(stage.name) if species else None
        valence = species.plan.valence(region.core, region.caps) if species and region else None
        charge = stage.qm_region.charge
        extent = (atoms_extent_bohr(ctx.workspace.resolve(structure), region.atoms)
                  if region and structure else None)
        padding = stage.qm_region.padding_nm or default_padding
        volume = (math.prod(e + 2 * float(padding) * NM_BOHR for e in extent)
                  if extent and padding else None)
        out[stage.name] = QMScience(
            functional=choices.functional, cutoff_ry=choices.cutoff_ry,
            n_electrons=valence - charge if valence is not None and charge is not None
            else None, volume_bohr3=volume, extent_bohr=extent,
            basis=f"cell from the selected atoms' extent in {structure} and {padding} nm "
                  "padding per side" if volume else "")
    return out
