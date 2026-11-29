"""GROMACS as the classical partner of a coupled calculation."""

from pathlib import Path

from myrmidon.core.manifest import Context
from myrmidon.core.tool import ToolContext
from myrmidon.engines.gromacs.collect import collect_partner, partner_prefix
from myrmidon.engines.gromacs.common import gmx_bin
from myrmidon.engines.gromacs.run import run_input_held, tpr_facts
from myrmidon.engines.partner import (
    PartnerCollection,
    PartnerCollectionRequest,
    PartnerCommand,
    PartnerCommandRequest,
    PartnerEngine,
    PartnerFacts,
    TopologyGraph,
)
from myrmidon.engines.reading import Reading


class GromacsPartner:
    """The executable arguments and evidence owned by the MM engine."""

    def topology_graph(self, ctx: ToolContext, topology: Path, structure: Path,
                       context: Context) -> Reading[TopologyGraph | None]:
        from myrmidon.engines.gromacs.topology_graph import topology_graph

        return topology_graph(ctx, topology, structure, context)

    def index_atoms(self, path: Path, group: str) -> Reading[tuple[int, ...]]:
        from myrmidon.engines.gromacs.index import ndx_groups

        result: Reading[tuple[int, ...]] = Reading(())
        try:
            groups = [atoms for name, atoms in ndx_groups(path.read_text()) if name == group]
            if len(groups) != 1 or not groups[0] or len(set(groups[0])) != len(groups[0]):
                raise ValueError("expected one nonempty QM group with unique atom IDs")
            result.value = tuple(groups[0])
        except (OSError, ValueError) as exc:
            result.skip("QM index group", group, str(exc), file=str(path))
        return result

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
        # the output intervals as its compile stated them (run.py::compiled_facts)
        held = run_input_held(run_input).value
        steps = {key: int(held[key]) if str(held.get(key, "")).lstrip("-").isdigit() else None
                 for key in ("nstxout", "nstfout")}
        return Reading(PartnerFacts(str(value) if value is not None else None,
                                    steps["nstxout"], steps["nstfout"]), read.unread)


PARTNER: PartnerEngine = GromacsPartner()


def seed_findings(ctx: ToolContext, _spec, stage, _structure, _rules=()) -> list:
    """A classical compiled seed's tpr compiled for the MiMiC integrator: mdrun would wait for
    a QM partner the stage never starts."""
    from myrmidon.core.validation import Precondition

    seed = getattr(stage, "seed", None)
    if seed is None or not seed.compiled or seed.deck("cpmd_input") is not None:
        return []
    tpr = seed.deck("tpr")
    read = PARTNER.facts(ctx, ctx.workspace.resolve(tpr.pin.path))
    found = list(read.findings(tpr.destination))
    if read.value.integrator == "mimic":
        found.append(Precondition(id="SEED_INTEGRATOR_COUPLED", message=(
            f"{tpr.destination} is compiled for the MiMiC integrator, and stage {stage.name} "
            "carries no CPMD input to couple it to"), suggestion="seed the CPMD input beside "
            "it on a coupled stage, or a tpr compiled for a classical integrator"))
    return found
