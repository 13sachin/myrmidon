"""Force matching with MiMiCPy against MiMiC reference forces: the engine's
``ForceMatcher``, its datasets assembled in ``dataset.py``."""

from __future__ import annotations

from pathlib import Path

from myrmidon.core.observation import Observation
from myrmidon.core.tool import ToolContext
from myrmidon.engines.fitting import DatasetRequest
from myrmidon.engines.mimic import dataset


class MimicForceMatcher:
    """Datasets and fits of MiMiCPy's force matching, its reruns GROMACS's."""

    requires = frozenset({"mimicpy", "gromacs"})

    def assemble(self, ctx: ToolContext, request: DatasetRequest,
                 directory: Path) -> Observation:
        return dataset.assemble(ctx, request, directory)


MATCHER = MimicForceMatcher()
