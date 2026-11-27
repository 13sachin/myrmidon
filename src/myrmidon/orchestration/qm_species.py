"""The potentials a mandate's QM regions take, resolved through the engine that runs them."""

from __future__ import annotations

from dataclasses import dataclass, field

from myrmidon.core.mandate import Mandate
from myrmidon.core.manifest import Manifest, ResolvedSelection
from myrmidon.core.tool import ToolContext
from myrmidon.engines.qm import SpeciesPlan
from myrmidon.knowledge.methods import MethodFit, Methods, element_counts, qm_choices

Counts = tuple[dict[str, int], dict[str, int]]


@dataclass(frozen=True)
class RegionSpecies:
    """One plan over every region's elements, and each stage's core and cap element counts
    (None where a stage's atoms or their elements are unresolved)."""

    plan: SpeciesPlan
    regions: dict[str, Counts | None] = field(default_factory=dict)

    def fit(self) -> MethodFit:
        """Whether the regions' potentials resolve: refused, unknown, or compatible."""
        elements = sorted({el for counts in self.regions.values() if counts
                           for side in counts for el in side})
        if self.plan.refusals:
            return MethodFit(verdict="incompatible", elements=elements,
                             reason="; ".join(f.message for f in self.plan.refusals))
        if self.plan.library is None or any(c is None for c in self.regions.values()):
            return MethodFit(verdict="unknown", elements=elements,
                             reason="the library or a region's elements are unknown")
        return MethodFit(verdict="compatible", elements=elements,
                         reason="every element's potential resolves in the library")


def region_counts(ctx: ToolContext, mandate: Mandate, manifest: Manifest | None
                  ) -> dict[str, Counts | None]:
    """Each QM stage's core and cap element counts, from its pinned selections."""
    from myrmidon.analysis.selection import mandate_selection

    out: dict[str, Counts | None] = {}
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
        core = element_counts(manifest, [a for s in core_sel for a in s.atoms()])
        capped = element_counts(manifest, [a for s in cap_sel for a in s.atoms()])
        out[stage.name] = (core, capped) if core is not None and capped is not None else None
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
    for counts in regions.values():
        if counts is not None:
            for element, n in counts[0].items():
                core[element] = core.get(element, 0) + n
            for element, n in counts[1].items():
                caps[element] = caps.get(element, 0) + n
    return RegionSpecies(owner.species.resolve_species(ctx, choices, core, caps), regions)
