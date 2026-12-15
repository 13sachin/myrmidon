"""Published knowledge from the framework and registered workflows."""

from pathlib import Path

from myrmidon.core.study_spec import workflows


def workflow_knowledge_files(folder: str, pattern: str) -> list[Path]:
    """The files under this knowledge directory of every registered workflow."""
    roots = {held.knowledge.root for held in workflows() if held.knowledge is not None}
    return sorted(path for root in roots for path in (root / folder).glob(pattern))
