"""The QM/MM study: one chemical state of a site, or a contrast between arms (the coupled
Hamiltonian against the classical one, or two chemical states of the system), each run
through the published coupled sequence on a system built from a deposit or supplied."""

from myrmidon.core.study_spec import Workflow
from myrmidon.workflows.qmmm.compile import build, compile_spec, design_frozen, problems
from myrmidon.workflows.qmmm.evidence import GUIDE, figure_roles, resolved
from myrmidon.workflows.qmmm.spec import DESIGN, SPEC, design_lines, undecided

WORKFLOW = Workflow(spec=SPEC, undecided=undecided, problems=problems, build=build,
                    compile_spec=compile_spec, design=DESIGN, design_lines=design_lines,
                    design_frozen=design_frozen, figure_roles=figure_roles,
                    resolved=resolved, guide=GUIDE)
