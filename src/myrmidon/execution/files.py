"""A study's files read and written: a page of a text file or what a directory holds (with
the calls that parse its files), and a text file written into the study, hashed, refused
outside it, onto the mandate or a record the harness alone writes, or through a symlink
unless the link is replaced with a private copy first."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field

from myrmidon.core.access import SessionPolicy, authorize, is_record, require_unsealed
from myrmidon.core.artifacts import KEEP_HASHES, ArtifactRef
from myrmidon.core.contracts import Contract, Produces
from myrmidon.core.observation import Observation, failed
from myrmidon.core.tool import Refused, ToolContext, recorded
from myrmidon.core.workspace import MANDATE_FILE
from myrmidon.engines.inputs import materialize_symlink, searched, symlink_component


def written_kind(path: str) -> str:
    """The role a file written into the study is recorded under: an .mdp, else a file."""
    return "mdp" if path.endswith(".mdp") else "file"


class FileWriteRequest(BaseModel):
    path: str = Field(description="study-relative path, e.g. '02_run/em.mdp'")
    content: str = Field(description="full file content")
    materialize: bool = Field(
        default=False,
        description="if the path goes through a symlink, replace that link with a private "
        "real copy before writing (never write through a link into shared files)")


@recorded("file_write", contract=Contract(produces=(Produces(
    kind_of=lambda ctx, params: written_kind(str(params.get("path", "")))),)))
def write_file(ctx: ToolContext, params: FileWriteRequest) -> Observation:
    """``content`` written to ``path`` in the study, hashed: refused outside the study, onto
    the mandate or a record the harness alone writes, and through a symlink unless
    ``materialize`` first replaces the link with a private copy."""
    path, content, materialize = params.path, params.content, params.materialize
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
    if target.exists():
        require_unsealed(SessionPolicy.of(ctx), target)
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
        materialized = materialize_symlink(SessionPolicy.of(ctx), link)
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


#: the characters of a file one page holds for a session whose results are held to a
#: budget (``ToolContext.page_chars``): the default page, which reaches the model whole
#: beside what a result states of the study
PAGE_CHARS = 8000


class FileReadRequest(BaseModel):
    path: str = Field(
        description="the path as the researcher gave it: relative to the study or to "
        "the project directory it was made from, or absolute inside either, or "
        "<study>/<path> in this or another study of the project; a directory "
        "lists what is in it, and an empty path lists the study")
    max_chars: int = Field(default=PAGE_CHARS, ge=1, le=100_000)
    offset: int = Field(default=0, ge=0, description='character offset for the next page of a file')


@recorded("file_read", navigation=True)
def read_file(ctx: ToolContext, params: FileReadRequest) -> Observation:
    """A page of the text file ``path`` names (``Workspace.resolve``), or what a directory
    holds with the calls that parse its files, held to what the session may read: an
    observation, never a step of the study. A session that states the page its results
    hold (``ToolContext.page_chars``) is sent at most that page, and the window and the
    header state what was sent and where the next page starts."""
    path, offset = params.path, params.offset
    max_chars = min(params.max_chars, ctx.page_chars or params.max_chars)
    # what is read goes to the model's server, and the machine's secrets are files too:
    # the session's policy decides what it may read
    policy = SessionPolicy.of(ctx)
    target = authorize(policy, ctx.workspace.resolve(path), "read", named=path)
    where = _where(ctx, target)
    if target.is_dir():
        # A directory is the question "what is in here"; an agent with no listing guesses
        # file names, or writes a script instead of calling the tool it needs. Listing is
        # a look, like reading.
        entries = sorted(target.iterdir(), key=lambda q: (q.is_dir(), q.name))
        lines = [f"{q.name}/" if q.is_dir() else f"{q.name}  ({q.stat().st_size} bytes)"
                 for q in entries]
        rel = (path.rstrip("/") or ".") + where
        listing = dict(zip(entries, lines, strict=True))
        obs = Observation(ok=True, kind="observe", summary=_listing(ctx, rel, listing))
        obs._listing = rel, listing
        return obs
    if not target.is_file():
        return failed("FILE_NOT_FOUND", f"file not found: {path} (looked in "
                      f"{searched(ctx)})", "file_read on the directory that should hold it "
                      "lists what is there")
    require_unsealed(policy, target)
    text = target.read_text(errors="replace")
    end = min(len(text), offset + max_chars)
    page = text[offset:end]
    if end < len(text):
        header = (f"[truncated: chars {offset}..{end} of {len(text)}; call file_read with "
                  f"offset={end} to read further]\n")
    else:
        header = f"[slice: chars {offset}..{end} of {len(text)}]\n" if offset > 0 else ""
    return Observation(
        ok=True,
        # a file of another study is named ``<study>/<path>``, without the machine's
        # directories, and that name resolves from any study of the project
        summary=(f"{ctx.workspace.sibling_path(target) or target}{where}:\n"
                 if where else "") + header + page,
        read_window={'offset': offset, 'returned_chars': len(page),
                     'total_chars': len(text), 'next_offset': end, 'complete': end == len(text)},
        # a look at a file, like file_check: it consumes nothing and produces nothing,
        # so it is an observation and never a step of the study
        kind="observe",
    )


def _listing(ctx, rel: str, entries: dict[Path, str]) -> str:
    parsers = _parsers_for(list(entries), SessionPolicy.of(ctx), ctx.workspace.ledger)
    return ((f"{rel}/ holds {len(entries)} entr{'y' if len(entries) == 1 else 'ies'}:\n"
             + "\n".join(entries.values()) if entries else f"{rel}/ is empty")
            + "".join(f"\n{line}" for line in parsers))


def visible_listing(ctx: ToolContext, rel: str, entries: dict[Path, str]) -> str | None:
    """Apply read permissions before counting entries or matching and limiting readers."""
    policy = SessionPolicy.of(ctx)
    allowed = {}
    token = KEEP_HASHES.set(False)
    try:
        for path, line in entries.items():
            try:
                require_unsealed(policy, authorize(policy, path, "read"))
            except Refused:
                continue
            allowed[path] = line
        return _listing(ctx, rel, allowed) if len(allowed) != len(entries) else None
    finally:
        KEEP_HASHES.reset(token)


def _where(ctx: ToolContext, target: Path) -> str:
    """Said beside a path that is not in the study, so the model passes on a path that
    resolves (the absolute one) rather than the one that found it."""
    if target.is_relative_to(ctx.workspace.root.resolve()):
        return ""
    beside = ctx.workspace.sibling_path(target)
    if beside:
        return f" (in the study {Path(beside).parts[0]} of this project, not in this study)"
    return f" (in the project directory {ctx.workspace.origin}, not in the study)"


def _parsers_for(entries: list[Path], policy: SessionPolicy, ledger=None,
                 limit: int = 5) -> list[str]:
    """For each listed file some registered tool parses, the call that parses it, as a
    line — unless
    the ledger shows that tool already read these very bytes. A stale offer is a loop: a
    model that has diagnosed a log and lists its directory again is offered the same call
    again."""
    from myrmidon.core.artifacts import sha256_cached
    from myrmidon.core.tool import REGISTRY

    read = set()  # (tool, sha256) of every file a tool has consumed in this study
    if ledger is not None:
        read = {(ev.tool, ref.sha256) for ev in ledger.events() for ref in ev.inputs}
    actions = []
    for path in entries:
        if not path.is_file():
            continue
        try:
            require_unsealed(policy, path.resolve())
        except Refused:
            continue
        for tool_name, reader in REGISTRY.readers(path):
            if read and (tool_name, sha256_cached(path)) in read:
                continue
            # a file outside the study is offered by its absolute path, which resolves
            # the same for every tool
            rel = (str(path.relative_to(policy.study)) if path.is_relative_to(policy.study)
                   else str(path))
            actions.append(f"{path.name} is {reader.what}: {tool_name} "
                           f"{reader.param}={rel} parses it")
            if len(actions) >= limit:
                return actions
    return actions
