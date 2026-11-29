"""What draws a scene: a renderer behind one interface, and which one this machine has.

    ChimeraX found ──► a live session the researcher can watch, driven command by command
    else VMD found ──► headless: each drawing is one script compiled from the revision
    neither ──► None: the caller says no picture can be drawn here
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

from myrmidon.analysis.viz.scene import SceneRevision
from myrmidon.core.tool import ToolContext
from myrmidon.errors import MyrmidonError


class VizRenderError(MyrmidonError):
    """A renderer that could not draw: its message is the renderer's own."""


class VizBackend(Protocol):
    name: str

    def render_scene(self, ctx: ToolContext, scene: SceneRevision, stem: Path, *,
                     width: int, height: int, supersample: int = 1,
                     transparent: bool = False) -> tuple[SceneRevision, list[Path]]:
        """Draw ``scene``: one image a pose (``<stem>.<pose>.png``), or the renderer's own
        view (``<stem>.png``) for a scene with none. The scene comes back with each model's
        id as the renderer holds it. VizRenderError when it draws nothing."""

    def run_raw_commands(self, ctx: ToolContext, scene: SceneRevision, commands: list[str]
                         ) -> tuple[int, str | None]:
        """Run ``commands`` on ``scene`` in order, stopping at the first that fails: (how
        many ran, that command's error or None)."""

    def close(self, ctx: ToolContext) -> None:
        """End whatever the renderer keeps running for the study."""


def _available(ctx: ToolContext, name: str) -> bool:
    return bool(getattr(ctx.engines.get(name), "available", False))


def select_backend(ctx: ToolContext, held: SceneRevision | None = None) -> VizBackend | None:
    """The renderer the study's scenes are drawn with here; None when this machine has none.
    ``held`` is the revision a renderer that keeps a session holds from earlier calls."""
    if _available(ctx, "chimerax"):
        from myrmidon.analysis.viz.chimerax import ChimeraXBackend

        return ChimeraXBackend(held)
    if _available(ctx, "vmd"):
        from myrmidon.analysis.viz.vmd import VmdBackend

        return VmdBackend()
    return None
