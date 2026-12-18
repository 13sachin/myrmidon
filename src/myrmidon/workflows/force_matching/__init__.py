"""Force-field calibration against reference forces from coupled calculations."""

from pathlib import Path

from pydantic import TypeAdapter

from myrmidon.core.fitting import DatasetSummary, FitSummary
from myrmidon.core.observable import Measurement
from myrmidon.core.study_spec import Workflow, WorkflowKnowledge
from myrmidon.workflows.force_matching import evidence
from myrmidon.workflows.force_matching.compile import (
    build,
    compile_spec,
    preview_spec,
    prices,
    problems,
)
from myrmidon.workflows.force_matching.evaluation import derived_files, finish_study
from myrmidon.workflows.force_matching.spec import (
    ForceMatchingDesign,
    ForceMatchingSpec,
    approval,
    design_frozen,
    design_lines,
    design_problems,
    protocol_checks,
    step_inputs,
    undecided,
)

_COMMON = frozenset({
    "study_open", "decision_record", "study_list", "study_attention", "study_status",
    "study_ledger", "protocol_preview", "protocol_write", "mandate_write", "mandate_show",
    "stage_inspect", "observable_measure", "viz_open", "viz_command", "snapshot_select",
    "qm_region", "force_matching_dataset", "force_matching_fit", "force_matching_evaluate",
    "skill_lookup", "catalog_lookup", "knowledge_search", "lookup", "file_read",
    "file_write", "file_check", "script_run", "doctor",
})
_WRITING = _COMMON | {"study_report"}
_PHASE_TOOLS = {
    "setup": _COMMON | {"study_create", "fetch_pdb", "structure_select", "ligand_parametrize",
                        "system_build", "stage_prepare"},
    "running": _COMMON | {"stage_prepare", "stage_run", "job_status", "job_cancel"},
    "analysis": _WRITING,
    "report": _WRITING,
}

WORKFLOW = Workflow(spec=ForceMatchingSpec, undecided=undecided, problems=problems,
                    build=build, compile_spec=compile_spec, preview_spec=preview_spec,
                    prices=prices, design=TypeAdapter(ForceMatchingDesign), approval=approval,
                    derived_files=derived_files, protocol_checks=protocol_checks,
                    step_inputs=step_inputs,
                    design_lines=design_lines, design_frozen=design_frozen,
                    design_problems=design_problems, finish_study=finish_study,
                    standalone_results=(DatasetSummary, FitSummary, Measurement),
                    report_rows=evidence.report_rows, review_evidence=evidence.review_evidence,
                    figure_roles=evidence.figure_roles, figure_role=evidence.figure_role,
                    study_context=evidence.study_context, plots=evidence.plots,
                    guide=evidence.GUIDE, phase_tools=_PHASE_TOOLS,
                    knowledge=WorkflowKnowledge(Path(__file__).parent),
                    tool_modules={f"{__name__}.tools": "myrmidon.tools.qmmm"})
