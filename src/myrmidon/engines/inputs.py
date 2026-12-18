"""A study's files: where an input a tool is given is, and the finding when one is not
there.

Every engine's gate checks its input files the same way, and a missing one is the same
blocking finding everywhere: ``INPUT_MISSING_<NAME>``, naming the parameter that resolves
it (``needs``).
"""

from __future__ import annotations

import os
from pathlib import Path

from myrmidon.core.access import SessionPolicy, authorize, require_unsealed, visible
from myrmidon.core.tool import ToolContext
from myrmidon.core.validation import Finding, Precondition
from myrmidon.errors import MyrmidonError


def resolve_in_ws(ctx: ToolContext, path: str, param: str = "path", *,
                  allow_sealed: bool = False) -> Path:
    """``path`` as given if absolute, else under the study or its project directory
    (``Workspace.resolve``), held to what the session may read (``core/access.py``);
    raises if it is outside, sealed or absent. Internal readers that open a seal as part
    of the workflow may set ``allow_sealed``."""
    resolved = ctx.workspace.resolve(path)
    policy = SessionPolicy.of(ctx)
    target = authorize(policy, resolved, "read", named=path, param=param)
    if not resolved.exists():
        raise MyrmidonError(f"input file not found: {path}" + _held(ctx, path))
    if not allow_sealed:
        require_unsealed(policy, target)
    return resolved


def _held(ctx: ToolContext, path: str) -> str:
    held = same_name(ctx, path)
    return "; the study holds a file of that name at " + ", ".join(held) if held else ""


def same_name(ctx: ToolContext, path: str, limit: int = 3) -> list[str]:
    """The study's files named like ``path``, as study paths: those its calls wrote first,
    as the ledger records them, then any other under the study."""
    name = Path(path).name
    ws = ctx.workspace
    policy = SessionPolicy.of(ctx)
    found: list[str] = []
    for event in ws.ledger.events():
        for art in event.outputs:
            if Path(art.path).name != name:
                continue
            candidate = ws.resolve(art.path)
            shown = policy.display(candidate)
            if shown and shown not in found and visible(policy, candidate) and candidate.is_file():
                found.append(shown)
    if not found:  # the name exactly, not as a pattern
        found = sorted(str((Path(top) / name).relative_to(ws.root))
                       for top, _, files in os.walk(ws.root)
                       if name in files and visible(policy, Path(top) / name))
    return found[:limit]


def require_input(ctx: ToolContext, param: str, path: str, finding_id: str | None = None,
                  message: str | None = None) -> tuple[Path | None, Finding | None]:
    """The file a parameter names, or the blocking finding that says it is missing; a file
    outside what the session may read is refused (``core/access.py``)."""
    resolved = ctx.workspace.resolve(path)
    policy = SessionPolicy.of(ctx)
    target = authorize(policy, resolved, "read", named=path, param=param)
    if resolved.exists():
        require_unsealed(policy, target)
        return resolved, None
    return None, Precondition(
        id=finding_id or f"INPUT_MISSING_{param.upper()}",
        message=(message or f"{param} file not found: {path}") + _held(ctx, path),
        needs=[param])


def symlink_component(root: Path, relpath: str) -> Path | None:
    """The first path component under ``root`` that is a symlink, else None —
    the check every write must make before it follows a link somewhere shared."""
    current = root
    for part in Path(relpath).parts:
        current = current / part
        if current.is_symlink():
            return current
    return None


def copy_input(policy: SessionPolicy, source: Path, destination: Path) -> None:
    """Copy an input or its directory tree, checking every file before copying its bytes."""
    import shutil

    def copy(src, dst):
        require_unsealed(policy, Path(src).resolve())
        return shutil.copy2(src, dst)

    if source.is_dir():
        shutil.copytree(source, destination, copy_function=copy)
    else:
        copy(source, destination)


def materialize_symlink(policy: SessionPolicy, link: Path) -> Path:
    """Replace a link with a private copy and return its former target."""
    from tempfile import TemporaryDirectory

    real = link.resolve()
    with TemporaryDirectory(dir=link.parent) as tmp:
        staged = Path(tmp) / link.name
        copy_input(policy, real, staged)
        if real.is_dir():
            link.unlink()
        staged.replace(link)
    return real


def stage_output(stage: Path, name: str) -> Path:
    """The path of an output a tool writes into its own stage: the file name the call
    gives, whatever directory it names with it. The tool scopes its outputs to its stage
    and returns the paths it wrote; a directory in the name ("01_prep/boxed.gro") would
    point where no directory exists, which GROMACS reports only as "File input/output
    error"."""
    if not Path(name).name or Path(name).name in (".", ".."):
        raise MyrmidonError(f"output {name!r} names no file")
    out = stage / Path(name).name
    elsewhere = Path(name).parent not in (Path("."), Path(stage.name))
    if elsewhere and out.exists():
        raise MyrmidonError(f"output {name!r} would land on {stage.name}/{out.name}, which "
                            "exists; this tool writes into its own stage: name a new file")
    return out


def system_file(ctx: ToolContext, spec, kind: str, stage: str | None = None) -> str | None:
    """The study's file of a system kind (``core.lineage.system_file``)."""
    from myrmidon.core.lineage import system_file as study_file

    return study_file(ctx.workspace, spec, kind, stage)


def searched(ctx: ToolContext) -> str:
    """Where a relative path the study is given is looked for, as a missing file's message
    names it."""
    return "the study and project directory" if ctx.workspace.origin else "the study"
