"""Scientific charge/spin choices before pricing, without inferring cut-region chemistry."""

from myrmidon.core import mandate as mandates
from myrmidon.core.manifest import selection_key
from myrmidon.core.tool import ToolContext


def region_charges(ctx: ToolContext, mandate: mandates.Mandate) -> list[str]:
    """Each coupled stage's QM region charge the stage leaves unstated, as the sum of the
    topology charges of the atoms its components resolved to (each atom once), proposed with
    the manifest as its source; the questions for a region whose sum is unknown or no integer
    (a region that cuts a molecule's charge distribution)."""
    from myrmidon.analysis.selection import mandate_manifest, mandate_selection, union
    from myrmidon.core.manifest import ResolvedSelection

    manifest = mandate_manifest(ctx, mandate)
    source = mandate.system.manifest.path if mandate.system.manifest else next(
        (f.path for f in mandate.system.files if f.kind == "topology"), "")

    def charge(names: list[str]) -> float | None:
        if manifest is None:
            return None
        found = [mandate_selection(ctx, mandate, n, manifest) for n in names]
        if not all(isinstance(f, ResolvedSelection) for f in found):
            return None  # a name that resolves to no atoms: the question is asked
        return union(manifest, found, "+".join(selection_key(n) for n in names)).charge

    # a charge this derivation proposed and the researcher has not confirmed is derived again,
    # from the system as it is now: a revision keeps no charge an older topology gave
    proposed = {path: value for p in mandate.decisions.proposed for path, value in p.locks.items()
                if path.endswith(".qm_region.charge")}
    asked = []
    for stage in mandate.method.stages:
        if stage.seed and stage.seed.compiled:  # its QM region is its own CPMD input's
            continue
        region = stage.qm_region
        path = f"{stage.name}.qm_region.charge"
        if region is None:
            continue
        locked = mandates.charge_lock(mandate.decisions.yours, stage.name)
        if path in proposed:
            # a proposal is read again when the stage still holds it, and gone when the stage
            # states a charge of its own or the researcher decides one
            if proposed[path] == region.charge or locked is not None:
                region.charge = None
            mandate.decisions.proposed = [p for p in mandate.decisions.proposed
                                          if path not in p.locks]
        if region.charge is None and isinstance(locked, int):
            region.charge = locked  # the researcher's
        if region.boundaries:
            if region.charge is None:
                asked.append(f"What is stage {stage.name}'s physical QM charge "
                             "for its explicit covalent boundary?")
            if region.multiplicity is None:
                asked.append(f"What is stage {stage.name}'s physical spin multiplicity "
                             "for its explicit covalent boundary?")
            continue
        if region.charge is not None:
            continue
        total = charge(list(region.components))
        if total is None or abs(total - round(total)) > 1e-3:
            asked.append(f"What is stage {stage.name}'s QM region charge? (its atoms' "
                         "topology charges " + ("sum to no integer" if total is not None
                                                else "are not all read") + ")")
            continue
        region.charge = round(total)
        names = [n if isinstance(n, str) else mandates.selection_words(n)
                 for n in region.components]
        mandate.decisions.proposed.append(mandates.Proposal(
            what=f"stage {stage.name}'s QM region carries charge {region.charge}, the sum of "
            f"the topology charges of {', '.join(names)}",
            locks={f"{stage.name}.qm_region.charge": region.charge}, source=source))
    return asked
