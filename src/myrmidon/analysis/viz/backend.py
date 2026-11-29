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

#: the largest serial a PDB atom record holds: ChimeraX names atoms by it
MAX_SERIAL = 99_999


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


def select_backend(ctx: ToolContext, held: SceneRevision | None = None, *,
                   n_atoms: int = 0) -> VizBackend | None:
    """The renderer a scene is drawn with here; None when this machine has none.

    A scene already opened (``held``, its latest revision) stays with the renderer that
    drew it while that one is found. A scene being opened goes to ChimeraX where it is
    found, unless its system of ``n_atoms`` is past the serials ChimeraX reads atoms by:
    that one is VMD's, and VizRenderError where VMD is not found."""
    from myrmidon.analysis.viz.chimerax import ChimeraXBackend
    from myrmidon.analysis.viz.vmd import VmdBackend

    found = [name for name in ("chimerax", "vmd") if _available(ctx, name)]
    if held is not None and held.backend in found:
        name = held.backend
    elif n_atoms > MAX_SERIAL and "chimerax" in found:
        if "vmd" not in found:
            raise VizRenderError(
                f"a system of {n_atoms} atoms is past the {MAX_SERIAL} ChimeraX reads by "
                "serial, and VMD, which draws one of any size, was not discovered")
        name = "vmd"
    else:
        name = found[0] if found else ""
    return {"chimerax": lambda: ChimeraXBackend(held), "vmd": VmdBackend,
            "": lambda: None}[name]()
