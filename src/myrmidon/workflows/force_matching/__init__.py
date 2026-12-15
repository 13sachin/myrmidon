"""Force-field calibration against reference forces from coupled calculations."""

from pydantic import TypeAdapter

from myrmidon.core.study_spec import Workflow
from myrmidon.workflows.force_matching.spec import ForceMatchingDesign, approval, protocol_checks

WORKFLOW = Workflow(design=TypeAdapter(ForceMatchingDesign), approval=approval,
                    protocol_checks=protocol_checks)
