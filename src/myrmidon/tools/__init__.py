"""The framework's tools, in nine modules by what the researcher does with them: the study,
its mandate, knowledge, the structure and system, GROMACS's own preparation steps, the QM/MM
region, a stage's input files, run and job, analysis, and the study's
files and scripts. A tool module registers its tools on import, so the order of the list is
the order of the registry. Workflows can publish tools alongside the framework modules.
Every engine's adapter is loaded first, so what a GROMACS system is made of — its kinds
that carry identity and the files a topology includes — is declared before any call is
judged by them.

Each module holds its tools' parameters, contracts and dispatch into the packages that do
the work; ``tools/gromacs.py`` is the one that imports an engine's package, GROMACS's.
Which of them the model is shown is a profile's (``profiles.py``, ``profiles.yaml``)."""

from __future__ import annotations

import importlib.util
from collections import defaultdict


def register_all() -> None:
    """Import every module that defines tools, and give the registry the study's view to
    attach to each call's result (idempotent per process)."""
    from myrmidon.core.study_spec import workflow_entries, workflows
    from myrmidon.core.tool import REGISTRY
    from myrmidon.engines.facts import engine_environment
    from myrmidon.engines.registry import adapters
    from myrmidon.orchestration import roles
    from myrmidon.orchestration.position import finalize_result
    from myrmidon.tools.profiles import tool_session

    roles.tool_session = tool_session

    adapters()  # what each engine registers as it loads, before any call is judged by it
    REGISTRY.result_finalizer = lambda ctx: finalize_result(
        ctx, environment_reader=engine_environment)

    registered = workflows()
    extensions = defaultdict(list)
    for held in registered:
        for module, after in held.tool_modules.items():
            extensions[after].append(module)

    for name in ("myrmidon.tools.stage", "myrmidon.tools.knowledge", "myrmidon.tools.qmmm",
                 "myrmidon.tools.analysis", "myrmidon.tools.study", "myrmidon.tools.workspace",
                 "myrmidon.tools.structure", "myrmidon.tools.gromacs", "myrmidon.tools.mandate"):
        importlib.import_module(name)
        for module in extensions.pop(name, ()):
            importlib.import_module(module)
    for modules in extensions.values():
        for module in modules:
            importlib.import_module(module)

    for module in dict.fromkeys(entry.module for entry in workflow_entries().values()):
        package = importlib.import_module(module).__spec__.parent
        if package and importlib.util.find_spec(f"{package}.tools") is not None:
            importlib.import_module(f"{package}.tools")

    # Check declarations only once every package has registered its tools.
    for held in registered:
        for names in (held.phase_tools or {}).values():
            for name in names:
                REGISTRY.get(name)
