"""Force-field calibration against reference forces from coupled calculations."""

from pydantic import TypeAdapter

from myrmidon.core.study_spec import Workflow
from myrmidon.workflows.force_matching.evaluation import finish_study
from myrmidon.workflows.force_matching.spec import (
    ForceMatchingDesign,
    approval,
    design_frozen,
    design_lines,
    protocol_checks,
)

WORKFLOW = Workflow(design=TypeAdapter(ForceMatchingDesign), approval=approval,
                    protocol_checks=protocol_checks, design_lines=design_lines,
                    design_frozen=design_frozen, finish_study=finish_study)
