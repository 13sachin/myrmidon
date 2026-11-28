"""Bind the public QM-region tool to trusted library resolution and engine partitioning."""

from myrmidon.core.contracts import Contract, Produces
from myrmidon.core.observation import Observation
from myrmidon.core.tool import ToolContext, tool
from myrmidon.engines.registry import qm_partitioner
from myrmidon.execution.qm_region import QMRegionParams, partition_region


@tool(
    "qm_region",
    report_params=('coords', 'components', 'boundaries', 'charge', 'multiplicity',
                   'selections', 'padding_nm', 'template'),
    description="Select the QM region; writes the system's CPMD input, the QM index group and "
    "the selection file, and says the charge, multiplicity and electrons the selection leaves "
    "and the elements guessed for atom types the topology gives no atomic number for.",
    tags={"qmmm"}, requires=(qm_partitioner().requires if qm_partitioner() else frozenset()),
    contract=Contract(consumes={"topology": "topology", "coords": "structure",
                                "template": "cpmd_input", "pp_info": "pp_info"},
                      upstream="template",
                      produces=(Produces("cpmd_input"), Produces("index"),
                                Produces("qm_selection"))),
)
def qm_region(ctx: ToolContext, params: QMRegionParams) -> Observation:
    return partition_region(ctx, params)
