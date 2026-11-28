"""The QM/MM tool: select the QM region, its step in ``execution/qm_region.py``."""

from __future__ import annotations

from pydantic import model_validator

from myrmidon.core.observation import Observation
from myrmidon.core.tool import ToolContext, tool
from myrmidon.engines.qm import PartitionRequest
from myrmidon.execution.qm_region import partition_region


class QMRegionParams(PartitionRequest):
    @model_validator(mode="after")
    def _names_atoms(self) -> QMRegionParams:
        if not (self.selections or self.components):
            raise ValueError("name the region's atoms: selections, components or both")
        if self.boundaries and self.selections:
            raise ValueError("explicit boundaries require semantic core components "
                             "without raw commands")
        return self


@tool(
    partition_region,
    report_params=('coords', 'components', 'boundaries', 'charge', 'multiplicity',
                   'selections', 'padding_nm', 'template'),
    description="Select the QM region; writes the system's CPMD input, the QM index group and "
    "the selection file, and says the charge, multiplicity and electrons the selection leaves "
    "and the elements guessed for atom types the topology gives no atomic number for.",
    tags={"qmmm"},
)
def qm_region(ctx: ToolContext, params: QMRegionParams) -> Observation:
    return partition_region(ctx, params)

