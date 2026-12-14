"""Cryo-EM ligand placement: two or more supplied placements of one ligand in a receptor,
each given the same work-map refinement and density-off releases, evaluated once on a
reserved half-map."""

from myrmidon.core.study_spec import Workflow
from myrmidon.workflows.ligand_placement.compile import build, compile_spec, problems
from myrmidon.workflows.ligand_placement.evidence import GUIDE, figure_roles, plots, report_rows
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

WORKFLOW = Workflow(spec=SPEC, undecided=undecided, problems=problems, build=build,
                    compile_spec=compile_spec, report_rows=report_rows,
                    figure_roles=figure_roles, evaluate=evaluate, design=DESIGN,
                    design_problems=design_problems, design_lines=design_lines,
                    design_frozen=design_frozen, terminal=CryoEMPoseDesign.terminal,
                    study_context=study_context, plots=plots, guide=GUIDE)
