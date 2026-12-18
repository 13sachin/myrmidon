"""The QM/MM study: one chemical state of a site, or a contrast between arms (the coupled
Hamiltonian against the classical one, or two chemical states of the system), each run
through the published coupled sequence on a system built from a deposit or supplied."""

from pathlib import Path

from myrmidon.core.study_spec import Workflow, WorkflowKnowledge
from myrmidon.workflows.qmmm import comparison
from myrmidon.workflows.qmmm.compile import (
    COUPLED_STAGES,
    LENGTHS,
    build,
    compile_spec,
    default_rows,
    design_frozen,
    length_origins,
    preview_spec,
    problems,
)
from myrmidon.workflows.qmmm.evidence import (
    GUIDE,
    approval,
    figure_roles,
    protocol_checks,
    resolved,
)
from myrmidon.workflows.qmmm.spec import DESIGN, SPEC, design_lines, design_problems, undecided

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

_KNOWLEDGE = WorkflowKnowledge(Path(__file__).parent, aliases=dict.fromkeys((
    "annealing", "anneal", "re-anneal", "nve", "nve-check", "equilibration", "equilibrate",
), "qmmm-simulation"))

WORKFLOW = Workflow(spec=SPEC, undecided=undecided, problems=problems, build=build,
                    compile_spec=compile_spec, preview_spec=preview_spec,
                    design=DESIGN, design_lines=design_lines,
                    design_problems=design_problems, approval=approval,
                    design_frozen=design_frozen, figure_roles=figure_roles,
                    resolved=resolved, protocol_checks=protocol_checks,
                    claim_reference=comparison.REFERENCE, claim_checks=comparison.claim_checks,
                    board_rows={"comparisons": comparison.ComparisonRow},
                    guide=GUIDE, phase_tools=_PHASE_TOOLS,
                    default_rows=default_rows, length_fields=frozenset((*LENGTHS, COUPLED_STAGES)),
                    length_origins=length_origins, claim_evidence=comparison.claim_evidence,
                    knowledge=_KNOWLEDGE)
