"""Cryo-EM ligand placement: two or more supplied placements of one ligand in a receptor,
each given the same work-map refinement and density-off releases, evaluated once on a
reserved half-map."""

from pathlib import Path

from myrmidon.core.study_spec import Workflow, WorkflowKnowledge
from myrmidon.workflows.ligand_placement.archive import archive
from myrmidon.workflows.ligand_placement.audit import audit, observations
from myrmidon.workflows.ligand_placement.compile import build, compile_spec, problems
from myrmidon.workflows.ligand_placement.density import recompute
from myrmidon.workflows.ligand_placement.evidence import GUIDE, figure_roles, plots, report_rows
from myrmidon.workflows.ligand_placement.geometry import motion
from myrmidon.workflows.ligand_placement.packets import packets
from myrmidon.workflows.ligand_placement.reference import compare_reference
from myrmidon.workflows.ligand_placement.replay import replay
from myrmidon.workflows.ligand_placement.reveal import reveal
from myrmidon.workflows.ligand_placement.scoring import evaluate, study_context
from myrmidon.workflows.ligand_placement.spec import (
    DESIGN,
    SPEC,
    CryoEMPoseDesign,
    design_frozen,
    design_lines,
    design_problems,
    undecided,
)

_COMMON = frozenset({
    "study_open", "decision_record", "study_list", "study_attention", "study_status",
    "study_ledger", "protocol_preview", "protocol_write", "mandate_write", "mandate_show",
    "stage_inspect", "observable_measure", "viz_open", "viz_command", "snapshot_select",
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


class PlacementWorkflow(Workflow):
    """Researcher operations outside the scientific run, unavailable to session tools."""

    archive = staticmethod(archive)
    recompute = staticmethod(recompute)
    motion = staticmethod(motion)
    observations = staticmethod(observations)
    audit = staticmethod(audit)
    packets = staticmethod(packets)
    replay = staticmethod(replay)
    reveal = staticmethod(reveal)
    compare_reference = staticmethod(compare_reference)


WORKFLOW = PlacementWorkflow(spec=SPEC, undecided=undecided, problems=problems, build=build,
                    compile_spec=compile_spec, report_rows=report_rows,
                    figure_roles=figure_roles, evaluate=evaluate, design=DESIGN,
                    design_problems=design_problems, design_lines=design_lines,
                    design_frozen=design_frozen, terminal=CryoEMPoseDesign.terminal,
                    study_context=study_context, plots=plots, guide=GUIDE,
                    phase_tools=_PHASE_TOOLS, knowledge=WorkflowKnowledge(Path(__file__).parent))
