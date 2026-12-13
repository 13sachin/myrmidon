"""Tool profiles: which tools the model is shown (profiles.yaml)."""

from __future__ import annotations

from functools import cache
from pathlib import Path

import yaml

from myrmidon.core.tool import ToolRegistry, ToolSpec
from myrmidon.errors import MyrmidonError

PROFILES_FILE = Path(__file__).parent / "profiles.yaml"
#: shows every tool whose engines are present
ALL = "all"

OPERATOR_STAGE_FIELDS = {
    "stage_prepare": ("stage", "recovery"),
    "stage_run": ("stage", "walltime_min", "continue_run"),
}


@cache
def profiles() -> dict[str, tuple[str, ...]]:
    data = yaml.safe_load(PROFILES_FILE.read_text()) or {}
    return {name: tuple([*data["critic"], *tools] if name == "operator" else tools)
            for name, tools in data.items()}


def shown(profile: str) -> set[str] | None:
    """The tool names a profile shows, or None for every tool. A profile nobody defined is
    an error naming those that are."""
    if profile == ALL:
        return None
    known = profiles()
    if profile not in known:
        raise MyrmidonError(f"tool_profile {profile!r}: no such profile; the profiles are "
                            f"{ALL}, " + ", ".join(sorted(known)))
    return set(known[profile])


def exposed(registry: ToolRegistry, engines: dict, profile: str, *,
            operator_dispatch: bool = False) -> list[ToolSpec]:
    """The tools the model is shown: those the profile shows whose engines are present."""
    names = shown(profile)
    if profile == "operator" and not operator_dispatch:
        names -= OPERATOR_STAGE_FIELDS.keys()
    available = registry.available(engines)
    return available if names is None else [s for s in available if s.name in names]
