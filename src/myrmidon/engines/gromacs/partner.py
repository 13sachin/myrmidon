"""GROMACS as the classical partner of a coupled calculation."""

from pathlib import Path

from myrmidon.core.tool import ToolContext
from myrmidon.engines.gromacs.collect import collect_partner, partner_prefix
from myrmidon.engines.gromacs.common import gmx_bin
from myrmidon.engines.gromacs.run import tpr_facts
from myrmidon.engines.partner import (
    PartnerCollection,
    PartnerCollectionRequest,
    PartnerCommand,
    PartnerCommandRequest,
    PartnerEngine,
    PartnerFacts,
)
from myrmidon.engines.reading import Reading


class GromacsPartner:
    """The executable arguments and evidence owned by the MM engine."""

    def command(self, ctx: ToolContext, request: PartnerCommandRequest) -> PartnerCommand:
        return PartnerCommand(
            (gmx_bin(ctx), "mdrun", "-s", str(request.run_input), "-deffnm", request.prefix),
            f"{request.prefix}.stdout", f"{request.prefix}.stderr")

    def collect(self, ctx: ToolContext,
                request: PartnerCollectionRequest) -> PartnerCollection:
        return PartnerCollection(collect_partner(ctx, request), partner_prefix(request))

    def facts(self, ctx: ToolContext, run_input: Path) -> Reading[PartnerFacts]:
        read = tpr_facts(ctx, run_input)
        value = read.value.get("integrator")
        return Reading(PartnerFacts(str(value) if value is not None else None), read.unread)


PARTNER: PartnerEngine = GromacsPartner()
