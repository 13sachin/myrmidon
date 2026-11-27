"""The adapter's account of a mandate's QM part: each region's potentials against the run's
library, the cutoff coverage of its hard potentials, and its stages' step-cost regions."""

from __future__ import annotations

import math
from dataclasses import dataclass

from myrmidon.core.mandate import Mandate
from myrmidon.core.manifest import Manifest, ResolvedSelection
from myrmidon.core.tool import ToolContext
from myrmidon.core.validation import Finding, Theirs
from myrmidon.engines.mimic.pseudopotentials import (
    Plan,
    chosen_elements,
    resolve_species,
    xc_accepted,
)
from myrmidon.engines.mimic.qm_cost import NM_BOHR, MimicPricer, Region
from myrmidon.engines.qm import QMEvidence

CUTOFF_SCAN = "hamiltonian.qm.cutoff_ry"


@dataclass(frozen=True)
class _Atoms:
    core: dict[str, int]
    caps: dict[str, int]
    ordinals: tuple[int, ...]


def _qm(mandate: Mandate) -> dict:
    from myrmidon.knowledge.methods import MethodStore, methods_for

    return {k: v for k, (v, _) in methods_for(mandate, MethodStore.default(), None)
            .values.get("qm", {}).items()}


def regions(ctx: ToolContext, mandate: Mandate, manifest: Manifest | None
            ) -> dict[str, _Atoms | None]:
    """Each QM stage's core and cap atoms and element counts, from its pinned selections."""
    from myrmidon.analysis.selection import mandate_selection
    from myrmidon.knowledge.methods import element_counts

    out: dict[str, _Atoms | None] = {}
    for stage in mandate.method.stages:
        if stage.qm_region is None or stage.regime == "mm":
            continue
        refs = [*stage.qm_region.components, *(b.cap.selection()
                                               for b in stage.qm_region.boundaries)]
        found = [mandate_selection(ctx, mandate, ref, manifest) for ref in refs] \
            if manifest is not None else []
        if manifest is None or not all(isinstance(s, ResolvedSelection) for s in found):
            out[stage.name] = None
            continue
        split = len(stage.qm_region.components)
        atoms = [[a for s in side if isinstance(s, ResolvedSelection) for a in s.atoms()]
                 for side in (found[:split], found[split:])]
        core, caps = (element_counts(manifest, side) for side in atoms)
        out[stage.name] = (_Atoms(core, caps, tuple(sorted({*atoms[0], *atoms[1]})))
                           if core is not None and caps is not None else None)
    return out


def _plan(ctx: ToolContext, mandate: Mandate, qm: dict,
          found: dict[str, _Atoms | None]) -> Plan:
    core, caps = chosen_elements(qm)
    for atoms in found.values():
        for side, counts in ((core, atoms.core), (caps, atoms.caps)) if atoms else ():
            for element, n in sorted(counts.items()):
                side[element] = side.get(element, 0) + n
    known = bool(found) and all(a is not None for a in found.values())
    return resolve_species(ctx, qm, core, caps, xc_accepted(mandate), regions_known=known)


def cutoff_coverage(mandate: Mandate, plan: Plan, ran: dict[str, set[str]]) -> list[Finding]:
    """Each semicore or Goedecker potential's cutoff: no stage scans ``hamiltonian.qm.
    cutoff_ry`` (none); a scan with no collected run (pending); one whose run's checked species
    held these files' bytes (measured; ``ran``: stage -> sha256s) or other bytes (stale)."""
    hard = [r for r in plan.rows if r.hard]
    if not hard:
        return []
    species = [{"element": r.element, "file": r.name, "sha256": r.sha256, "hard": r.hard}
               for r in hard]
    names = ", ".join(f"{r.name} ({r.hard})" for r in hard)
    scans = [(s.name, s.scan) for s in mandate.method.stages
             if s.scan and s.scan.parameter == CUTOFF_SCAN]
    if not scans:
        return [Theirs(id="QM_CUTOFF_UNCALIBRATED", details={"coverage": "none",
                                                             "species": species},
                       message=f"{names}: no stage scans {CUTOFF_SCAN}; the cutoff is "
                               "uncalibrated for these potentials",
                       suggestion=f"add a single-point stage scanning {CUTOFF_SCAN}")]
    out: list[Finding] = []
    for name, scan in scans:
        used = ran.get(name)
        coverage = ("pending" if used is None else
                    "measured" if {r.sha256 for r in hard} <= used else "stale")
        out.append(Finding(
            id=f"QM_CUTOFF_{coverage.upper()}",
            message=f"{names}: stage {name} scans {CUTOFF_SCAN} over "
                    f"{', '.join(map(str, scan.values))} Ry; coverage {coverage}",
            details={"coverage": coverage, "stage": name, "species": species,
                     "cutoffs": list(scan.values), "ran_with": sorted(used or [])}))
    return out


def scan_runs(ctx: ToolContext, mandate: Mandate) -> dict[str, set[str]]:
    """Each cutoff-scan stage with a collected run: the sha256s of its run input's species as
    the launch checked them (the input's sidecar)."""
    from myrmidon.core.lineage import stage_left
    from myrmidon.engines.file_origin import read_sidecar

    out: dict[str, set[str]] = {}
    for stage in mandate.method.stages:
        left = (stage_left(ctx.workspace, stage.name)
                if stage.scan and stage.scan.parameter == CUTOFF_SCAN else [])
        if left:
            rows = [row for a in left if a.role == "cpmd_input" for row in
                    (read_sidecar(ctx.workspace.root, a.path).value or {}).get(
                        "pseudopotentials") or []]
            out[stage.name] = {row["metadata"]["sha256"] for row in rows
                               if isinstance(row, dict) and row.get("metadata")}
    return out


def stage_regions(ctx: ToolContext | None, mandate: Mandate, qm: dict, plan: Plan | None,
                  found: dict[str, _Atoms | None]) -> dict[str, Region]:
    """Each QM stage's region before it is prepared: the functional and cutoff chosen; its
    potentials' valences less its charge; its atoms' extent in the system's structure plus
    twice its padding, as prepqm sizes a cell."""
    from myrmidon.analysis.qm_region import atoms_extent_bohr

    structure = next((f.path for f in mandate.system.files if f.kind == "structure"), None)
    out: dict[str, Region] = {}
    for stage in mandate.method.stages:
        if stage.qm_region is None or stage.regime == "mm":
            continue
        atoms = found.get(stage.name)
        valence = plan.valence(atoms.core, atoms.caps) if plan and atoms else None
        charge = stage.qm_region.charge
        extent = (atoms_extent_bohr(ctx.workspace.resolve(structure), atoms.ordinals)
                  if ctx and ctx.workspace and atoms and structure else None)
        padding = stage.qm_region.padding_nm or qm.get("qm_cell_padding_nm")
        volume = (math.prod(e + 2 * float(padding) * NM_BOHR for e in extent)
                  if extent and padding else None)
        out[stage.name] = Region(
            functional=qm.get("functional"),
            cutoff_ry=float(qm["cutoff_ry"]) if qm.get("cutoff_ry") else None,
            n_electrons=valence - charge if valence is not None and charge is not None
            else None, volume_bohr3=volume, extent_bohr=extent,
            basis=f"cell from the selected atoms' extent in {structure} and {padding} nm "
                  "padding per side" if volume else "")
    return out


class MimicQM:
    """The QM method capability of the coupled engine."""

    def evidence(self, ctx: ToolContext, mandate: Mandate,
                 manifest: Manifest | None) -> QMEvidence:
        qm = _qm(mandate)
        if not qm:
            return QMEvidence()
        found = regions(ctx, mandate, manifest)
        plan = _plan(ctx, mandate, qm, found)
        elements = tuple(sorted({el for a in found.values() if a for el in (*a.core, *a.caps)}))
        verdict, reason = (
            ("incompatible", "; ".join(f.message for f in plan.refusals)) if plan.refusals else
            ("unknown", "the library or a region's elements are unknown")
            if plan.library is None or not all(found.values()) else
            ("compatible", "every element's potential resolves in the library"))
        return QMEvidence(tuple(plan.refusals), (*plan.findings, *cutoff_coverage(
            mandate, plan, scan_runs(ctx, mandate))), verdict, elements, reason)

    def pricer(self, ctx: ToolContext | None, mandate: Mandate,
               manifest: Manifest | None) -> MimicPricer:
        from myrmidon.execution.pace import read_paces, study_paces

        qm = _qm(mandate)
        if ctx is None or ctx.workspace is None or not qm:
            return MimicPricer(stage_regions(None, mandate, qm, None, {}), [])
        found = regions(ctx, mandate, manifest)
        paces, _ = study_paces(ctx.workspace)
        return MimicPricer(stage_regions(ctx, mandate, qm, _plan(ctx, mandate, qm, found), found),
                           [*paces, *read_paces(ctx.config.studies_root)])
