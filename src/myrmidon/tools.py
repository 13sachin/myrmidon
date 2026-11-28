"""Every registered tool: the one list of the modules that define tools. A tool module
registers its tools on import, so the order of the list is the order of the registry.
Loading the GROMACS tools first loads engines/gromacs/system.py, which declares what a
GROMACS system is made of — its kinds that carry identity and the files a topology
includes — before any call is judged by them."""

# ruff: noqa: F401 - importing a tool module is what registers its tools

from __future__ import annotations


def register_all() -> None:
    """Import every module that defines tools, and give the registry the gate every call
    that books resources passes (idempotent per process)."""
    from myrmidon.core.tool import REGISTRY
    from myrmidon.engines.facts import engine_environment
    from myrmidon.execution.gate import submission_gate
    from myrmidon.orchestration.position import finalize_result

    REGISTRY.submission_gate = submission_gate
    REGISTRY.result_finalizer = lambda ctx: finalize_result(
        ctx, environment_reader=engine_environment)
    # isort: off
    from myrmidon.execution import tools_inputsets
    from myrmidon.orchestration import tools_catalog
    from myrmidon.analysis import tools_dataset
    from myrmidon.analysis import tools_inspect
    from myrmidon.orchestration import tools_diagnostics
    from myrmidon.execution import tools_files
    from myrmidon.engines.gromacs import system
    from myrmidon.engines.structure import tools_system
    from myrmidon.engines.gromacs import tools_complex
    from myrmidon.engines.gromacs import tools_index
    from myrmidon.engines.gromacs import tools_prep
    from myrmidon.execution import tools_jobs
    from myrmidon.analysis import tools_join
    from myrmidon.knowledge import tools_knowledge
    from myrmidon.execution import tools_ligand
    from myrmidon.orchestration import tools_mandate
    from myrmidon.analysis import tools_measure
    from myrmidon.execution import tools_qm_region
    from myrmidon.orchestration import tools_report
    from myrmidon.execution import tools_scripts
    from myrmidon.analysis import tools_snapshot
    from myrmidon.execution import tools_stage
    from myrmidon.orchestration import tools_stage_run
    from myrmidon.engines.structure import tools_structure
    from myrmidon.orchestration import tools_study
    from myrmidon.analysis import tools_viz
    # isort: on
