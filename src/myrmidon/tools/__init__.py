"""Every registered tool, in nine modules by what the researcher does with them: the study,
its mandate, knowledge, the structure and system, GROMACS's own preparation steps, the QM/MM
region and reference data, a stage's input files, run and job, analysis, and the study's
files and scripts. A tool module registers its tools on import, so the order of the list is
the order of the registry. Every engine's adapter is loaded first, so what a GROMACS system
is made of — its kinds that carry identity and the files a topology includes — is declared
before any call is judged by them.

Each module holds its tools' parameters, contracts and dispatch into the packages that do
the work; ``tools/gromacs.py`` is the one that imports an engine's package, GROMACS's.
Which of them the model is shown is a profile's (``profiles.py``, ``profiles.yaml``)."""

# ruff: noqa: F401 - importing a tool module is what registers its tools

from __future__ import annotations


def register_all() -> None:
    """Import every module that defines tools, and give the registry the study's view to
    attach to each call's result (idempotent per process)."""
    from myrmidon.core.tool import REGISTRY
    from myrmidon.engines.facts import engine_environment
    from myrmidon.engines.registry import adapters
    from myrmidon.orchestration.position import finalize_result

    adapters()  # what each engine registers as it loads, before any call is judged by it
    REGISTRY.result_finalizer = lambda ctx: finalize_result(
        ctx, environment_reader=engine_environment)
    # isort: off
    from myrmidon.tools import stage
    from myrmidon.tools import knowledge
    from myrmidon.tools import qmmm
    from myrmidon.tools import analysis
    from myrmidon.tools import study
    from myrmidon.tools import workspace
    from myrmidon.tools import structure
    from myrmidon.tools import gromacs
    from myrmidon.tools import mandate
    # isort: on
