"""A study's files: where an input a tool is given is, the finding when one is not there,
and reading and writing them for ``file_read`` and ``file_write``.

Every engine's gate checks its input files the same way, and a missing one is the same
blocking finding everywhere: ``INPUT_MISSING_<NAME>``, naming the parameter that resolves
it (``needs``).
"""

from __future__ import annotations

import os
from pathlib import Path

from myrmidon.core.access import SessionPolicy, authorize, is_record
from myrmidon.core.artifacts import ArtifactRef
from myrmidon.core.observation import Observation, failed
from myrmidon.core.tool import ToolContext
from myrmidon.core.validation import Finding, Precondition
from myrmidon.core.workspace import MANDATE_FILE
from myrmidon.errors import MyrmidonError


def resolve_in_ws(ctx: ToolContext, path: str, param: str = "path") -> Path:
    """``path`` as given if absolute, else under the study or its project directory
    (``Workspace.resolve``), held to what the session may read (``core/access.py``);
    raises if it is outside or not there."""
    resolved = ctx.workspace.resolve(path)
    authorize(SessionPolicy.of(ctx), resolved, "read", named=path, param=param)
    if not resolved.exists():
        raise MyrmidonError(f"input file not found: {path}" + _held(ctx, path))
    return resolved


def _held(ctx: ToolContext, path: str) -> str:
    held = same_name(ctx, path)
    return "; the study holds a file of that name at " + ", ".join(held) if held else ""


def same_name(ctx: ToolContext, path: str, limit: int = 3) -> list[str]:
    """The study's files named like ``path``, as study paths: those its calls wrote first,
    as the ledger records them, then any other under the study."""
    name = Path(path).name
    ws = ctx.workspace
    found: list[str] = []
    for event in ws.ledger.events():
        for art in event.outputs:
            if Path(art.path).name == name and art.path not in found \
                    and ws.resolve(art.path).exists():
                found.append(art.path)
    if not found:  # the name exactly, not as a pattern
        found = sorted(ws.relpath(Path(top) / name) for top, _, files in os.walk(ws.root)
                       if name in files)
    return found[:limit]


def require_input(ctx: ToolContext, param: str, path: str, finding_id: str | None = None,
                  message: str | None = None) -> tuple[Path | None, Finding | None]:
    """The file a parameter names, or the blocking finding that says it is missing; a file
    outside what the session may read is refused (``core/access.py``)."""
    resolved = ctx.workspace.resolve(path)
    authorize(SessionPolicy.of(ctx), resolved, "read", named=path, param=param)
    if resolved.exists():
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


def materialize_symlink(link: Path) -> Path:
    """Replace ``link`` with a real copy of what it points to (a directory tree
    is copied with symlinks=False). Returns the former target."""
    import shutil

    real = link.resolve()
    link.unlink()
    if real.is_dir():
        shutil.copytree(real, link, symlinks=False)
    else:
        shutil.copy2(real, link)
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


def written_kind(path: str) -> str:
    """The role a file written into the study is recorded under: an .mdp, else a file."""
    return "mdp" if path.endswith(".mdp") else "file"


def write_file(ctx: ToolContext, path: str, content: str, *,
               materialize: bool = False) -> Observation:
    """``content`` written to ``path`` in the study, hashed: refused outside the study, onto
    the mandate or a record the harness alone writes, and through a symlink unless
    ``materialize`` first replaces the link with a private copy."""
    root = ctx.workspace.root
    target = (root / path).resolve()
    if not str(target).startswith(str(root) + "/"):
        return failed("FILE_OUTSIDE_STUDY", f"'{path}' escapes the study",
                      "path: one inside the study")
    if target == (root / MANDATE_FILE).resolve():
        return failed("FILE_IS_MANDATE", f"{MANDATE_FILE} is written only by mandate_write, "
                      "whose digest the researcher's approval is bound to", "mandate_write")
    if is_record(root, target):
        return failed("FILE_IS_RECORD", f"'{path}' is one of the study's records or "
                      "views (manifest, ledger, inbox, job store, status page, "
                      "result details), which the harness alone writes",
                      "path: a file in a stage or in workspace/")
    link = symlink_component(root, path)
    if link is not None:
        real = link.resolve()
        if not materialize:
            return failed(
                "FILE_THROUGH_SYMLINK",
                f"'{path}' goes through the symlink {ctx.workspace.relpath(link)} -> "
                f"{real}; writing would change the shared target for everything that links it "
                "(a force-field itp zeroed this way invalidates every fit that links it)",
                "materialize=true replaces the link with a private copy first")
        materialized = materialize_symlink(link)
        target = (root / path).resolve()
    else:
        materialized = None
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content)
    note = (
        f" (replaced symlink {ctx.workspace.relpath(link)} with a private copy of "
        f"{materialized})" if materialized else ""
    )
    return Observation(
        ok=True,
        summary=f"Wrote {ctx.workspace.relpath(target)} ({len(content)} chars){note}",
        artifacts=[ArtifactRef.from_path(target, written_kind(target.name), root=root)],
    )


def read_file(ctx: ToolContext, path: str, max_chars: int, offset: int = 0) -> Observation:
    """A page of the text file ``path`` names (``Workspace.resolve``), or what a directory
    holds with the calls that parse its files, held to what the session may read: an
    observation, never a step of the study."""
    root = ctx.workspace.root
    # what is read goes to the model's server, and the machine's secrets are files too:
    # the session's policy decides what it may read
    target = authorize(SessionPolicy.of(ctx), ctx.workspace.resolve(path), "read",
                       named=path)
    where = _where(ctx, target)
    if target.is_dir():
        # A directory is the question "what is in here"; an agent with no listing guesses
        # file names, or writes a script instead of calling the tool it needs. Listing is
        # a look, like reading.
        entries = sorted(target.iterdir(), key=lambda q: (q.is_dir(), q.name))
        lines = [f"{q.name}/" if q.is_dir() else f"{q.name}  ({q.stat().st_size} bytes)"
                 for q in entries]
        rel = (path.rstrip("/") or ".") + where
        parsers = _parsers_for(entries, root.resolve(), ctx.workspace.ledger)
        return Observation(
            ok=True, kind="observe",
            summary=(f"{rel}/ holds {len(lines)} entr{'y' if len(lines) == 1 else 'ies'}:\n"
                     + "\n".join(lines) if lines else f"{rel}/ is empty")
            + ("".join(f"\n{line}" for line in parsers) if parsers else ""),
        )
    if not target.is_file():
        return failed("FILE_NOT_FOUND", f"file not found: {path} (looked in "
                      f"{searched(ctx)})", "file_read on the directory that should hold it "
                      "lists what is there")
    text = target.read_text(errors="replace")
    end = min(len(text), offset + max_chars)
    page = text[offset:end]
    truncated = offset > 0 or end < len(text)
    return Observation(
        ok=True,
        summary=(f"{target}{where}:\n" if where else "")
        + ("[truncated]\n" if truncated else "") + page,
        read_window={'offset': offset, 'returned_chars': len(page),
                     'total_chars': len(text), 'next_offset': end, 'complete': end == len(text)},
        # a look at a file, like file_check: it consumes nothing and produces nothing,
        # so it is an observation and never a step of the study
        kind="observe",
    )


def _where(ctx: ToolContext, target: Path) -> str:
    """Said beside a path that is not in the study, so the model passes on a path that
    resolves (the absolute one) rather than the one that found it."""
    if target.is_relative_to(ctx.workspace.root.resolve()):
        return ""
    beside = ctx.workspace.sibling_path(target)
    if beside:
        return f" (in the study {Path(beside).parts[0]} of this project, not in this study)"
    return f" (in the project directory {ctx.workspace.origin}, not in the study)"


def searched(ctx: ToolContext) -> str:
    """Where a relative path the study is given is looked for, as a missing file's message
    names it."""
    origin = ctx.workspace.origin
    return (f"the study {ctx.workspace.root} and the project directory {origin}"
            if origin else f"the study {ctx.workspace.root}")


def _parsers_for(entries: list[Path], root: Path, ledger=None,
                 limit: int = 5) -> list[str]:
    """For each listed file some registered tool parses, the call that parses it, as a
    line — unless
    the ledger shows that tool already read these very bytes. A stale offer is a loop: a
    model that has diagnosed a log and lists its directory again is offered the same call
    again."""
    from myrmidon.core.artifacts import sha256_file
    from myrmidon.core.tool import REGISTRY

    read = set()  # (tool, sha256) of every file a tool has consumed in this study
    if ledger is not None:
        read = {(ev.tool, ref.sha256) for ev in ledger.events() for ref in ev.inputs}
    actions = []
    for path in entries:
        if not path.is_file():
            continue
        for tool_name, reader in REGISTRY.readers(path):
            if read and (tool_name, sha256_file(path)) in read:
                continue
            # a file outside the study is offered by its absolute path, which resolves
            # the same for every tool
            rel = (str(path.relative_to(root)) if path.is_relative_to(root)
                   else str(path))
            actions.append(f"{path.name} is {reader.what}: {tool_name} "
                           f"{reader.param}={rel} parses it")
            if len(actions) >= limit:
                return actions
    return actions
