"""Artifact references: every file a tool produces or consumes, hashed."""

from __future__ import annotations

import hashlib
import json
import os
import time
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while data := fh.read(chunk):
            h.update(data)
    return h.hexdigest()


class ArtifactRef(BaseModel):
    """A hashed pointer to a file in (or under) the workspace."""

    path: str  # workspace-relative when possible, else absolute
    role: str  # e.g. "structure", "topology", "mdp", "tpr", "trajectory", "log"
    sha256: str
    size_bytes: int

    @classmethod
    def from_path(cls, path: Path, role: str, root: Path | None = None) -> ArtifactRef:
        path = path.resolve()
        rel: str
        if root is not None:
            try:
                rel = str(path.relative_to(root.resolve()))
            except ValueError:
                rel = str(path)
        else:
            rel = str(path)
        return cls(
            path=rel,
            role=role,
            sha256=sha256_cached(path),
            size_bytes=path.stat().st_size,
        )


_MAX_PATH_CHARS = 4096
#: (path, file stamp) -> sha256. A study hashes the same trajectory once per
#: process however many nodes consume it.
_HASH_CACHE: dict[tuple[str, tuple[int, ...]], str] = {}
#: what a study hashed, kept in its state directory (core/workspace.py::STATE_DIRNAME)
HASHES_FILE = "hashes.json"
#: whether a hash read now is kept in its study's ``hashes.json``; a look at a study that
#: must leave it as it found it (``orchestration/lab.py``) keeps hashes in memory alone
KEEP_HASHES: ContextVar[bool] = ContextVar("keep_hashes", default=True)
#: a file smaller than this is read again rather than kept: rewriting the record costs more
PERSISTED_BYTES = 1 << 20
#: a file last written this recently is hashed afresh and its hash not kept: a rewrite of the
#: same size within the clock's tick would otherwise leave its old hash standing
SETTLED_NS = 1_000_000_000
#: study root -> (the record's (mtime_ns, size) when read, path -> [mtime_ns, size, sha256])
_PERSISTED: dict[Path, tuple[tuple[int, int] | None, dict[str, list]]] = {}


def _study_of(path: Path) -> Path | None:
    """The study a file lies in: the nearest directory above it with a state directory."""
    from myrmidon.core.workspace import STATE_DIRNAME

    for parent in path.parents:
        if (parent / STATE_DIRNAME).is_dir():
            return parent
    return None


def file_stamp(st: os.stat_result) -> tuple[int, ...]:
    """Identity and revision of a file, including replacements that preserve mtime."""
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def _ledger_hashes(root: Path) -> dict[str, list]:
    """What the study's ledger recorded of each file, where the file on disk is still the one
    it recorded: its size the same and last changed no later than the event."""
    from datetime import datetime

    from myrmidon.core.provenance import LEDGER_FILENAME

    out: dict[str, list] = {}
    try:
        lines = (root / LEDGER_FILENAME).read_text().splitlines()
    except OSError:
        return out
    for line in lines:
        try:
            event = json.loads(line)
            at = int(datetime.fromisoformat(event["timestamp"]).timestamp() * 1e9)
        except (ValueError, KeyError, TypeError):
            continue
        for ref in [*(event.get("inputs") or []), *(event.get("outputs") or [])]:
            if not isinstance(ref, dict) or (ref.get("size_bytes") or 0) < PERSISTED_BYTES:
                continue
            rel = str(ref.get("path", ""))
            try:
                st = (root / rel).stat()
            except OSError:
                continue
            if (st.st_size == ref["size_bytes"] and max(st.st_mtime_ns, st.st_ctime_ns) <= at
                    and ref.get("sha256")):
                out[rel] = [*file_stamp(st), ref["sha256"]]
    return out


def _persisted(root: Path) -> dict[str, list]:
    """The study's ``hashes.json``, read again when another process wrote it since; seeded
    from the ledger where the study has none yet."""
    from myrmidon.core.workspace import STATE_DIRNAME

    record = root / STATE_DIRNAME / HASHES_FILE
    try:
        st = record.stat()
        stamp = (st.st_mtime_ns, st.st_size)
    except OSError:
        stamp = None
    held = _PERSISTED.get(root)
    if held is not None and held[0] == stamp:
        return held[1]
    try:
        entries = json.loads(record.read_text()) if stamp else _ledger_hashes(root)
    except (OSError, ValueError):
        entries = {}
    _PERSISTED[root] = (stamp, entries if isinstance(entries, dict) else {})
    return _PERSISTED[root][1]


def _persist(root: Path, rel: str, entry: list) -> None:
    """Keep one file's hash in the study's ``hashes.json``, written whole and replaced at once;
    a process that may not write there (a confined script) keeps it in memory alone."""
    from myrmidon.core.workspace import STATE_DIRNAME

    entries = _persisted(root)
    entries[rel] = entry
    record = root / STATE_DIRNAME / HASHES_FILE
    tmp = record.with_name(f".{HASHES_FILE}.{os.getpid()}.tmp")
    try:
        tmp.write_text(json.dumps(entries, sort_keys=True))
        os.replace(tmp, record)
        st = record.stat()
        _PERSISTED[root] = ((st.st_mtime_ns, st.st_size), entries)
    except OSError:
        tmp.unlink(missing_ok=True)


def sha256_cached(path: Path) -> str:
    """A file's SHA-256, read once while its file stamp stands: within a
    process, and across processes through its study's ``.myrmidon/hashes.json`` (seeded
    from what the ledger recorded), so an unchanged multi-GB trajectory, restart or grid is
    never read again byte by byte."""
    st = path.stat()
    if time.time_ns() - st.st_mtime_ns < SETTLED_NS:
        return sha256_file(path)
    stamp = file_stamp(st)
    key = (str(path), stamp)
    if key in _HASH_CACHE:
        return _HASH_CACHE[key]
    root = _study_of(Path(os.path.abspath(path))) if st.st_size >= PERSISTED_BYTES else None
    rel = str(Path(os.path.abspath(path)).relative_to(root)) if root is not None else ""
    entry = _persisted(root).get(rel) if root is not None else None
    if entry is not None and entry[:-1] == list(stamp):
        _HASH_CACHE[key] = entry[-1]
        return entry[-1]
    _HASH_CACHE[key] = sha256_file(path)
    if root is not None and KEEP_HASHES.get():
        _persist(root, rel, [*stamp, _HASH_CACHE[key]])
    return _HASH_CACHE[key]


def _ref_under(root: Path, rel: str, role: str) -> ArtifactRef:
    """An ArtifactRef for a workspace file, keeping the workspace-relative path even
    when it is a symlink into a research tree (``resolve()`` would point outside)."""
    real = root / rel
    return ArtifactRef(
        path=rel, role=role, sha256=sha256_cached(real), size_bytes=real.stat().st_size
    )


def consumed_inputs(params: dict, root: Path, origin: Path | str = "") -> list[ArtifactRef]:
    """Every parameter value that names an existing file under the workspace, hashed.

    The registry calls this before a tool runs, so a tool never has to remember to
    record what it consumed: the data-flow edge "this grompp consumed that
    inputset_apply's mdp" becomes a hashed record instead of a path string inside
    ``params`` that a reader has to match against earlier outputs.

    The role is where the value sat in the params: ``topology``, ``frames[3]``,
    ``extra_files.index``. A file in the project directory the study was made from
    (``origin``), or in another study of that project (``<study>/<path>``), is an input of
    the researcher's project and is recorded by its absolute path, as tools resolve it
    (``Workspace.resolve``). Other paths outside the study (a GROMACS library file) and
    harness state are not study inputs and are skipped.
    """
    root = root.resolve()
    project = Path(origin).resolve() if origin else None
    found: dict[str, ArtifactRef] = {}

    def visit(value, role: str) -> None:
        if isinstance(value, str):
            rel = _relative_file(value, root)
            if rel is not None and rel not in found:
                try:
                    found[rel] = _ref_under(root, rel, role)
                except OSError:
                    return
            elif rel is None and project is not None:
                there = (_project_file(value, root, project)
                         or _sibling_file(value, root, str(project)))
                if there is not None and there not in found:
                    try:
                        found[there] = ArtifactRef.from_path(Path(there), role)
                    except OSError:
                        return
        elif isinstance(value, list):
            for i, item in enumerate(value):
                visit(item, f"{role}[{i}]")
        elif isinstance(value, dict):
            for key, item in value.items():
                visit(item, f"{role}.{key}" if role else str(key))

    visit(params, "")
    return list(found.values())


def _project_file(value: str, root: Path, project: Path) -> str | None:
    """The absolute path of the project-directory file this string names, if it names
    one: absolute under the project, or relative and absent from the study."""
    if not value or len(value) > _MAX_PATH_CHARS or "\n" in value or "\x00" in value:
        return None
    try:
        p = Path(value).expanduser()
        if not p.is_absolute():
            if (root / p).exists():
                return None
            p = project / p
        p = Path(os.path.abspath(p))
        if not p.is_file() or not p.resolve().is_relative_to(project):
            return None
    except (OSError, ValueError):
        return None
    return str(p)


def _sibling_file(value: str, root: Path, origin: str) -> str | None:
    """The absolute path of the file this string names in another study of the project,
    given as ``<study>/<path>`` or absolute (``core.workspace.sibling_file``)."""
    from myrmidon.core.workspace import sibling_file

    if not value or len(value) > _MAX_PATH_CHARS or "\n" in value or "\x00" in value:
        return None
    try:
        p = Path(value).expanduser()
        if p.is_absolute():
            p = Path(os.path.abspath(p))
            if not p.is_relative_to(root.parent):
                return None
            p = p.relative_to(root.parent)
        found = sibling_file(root, origin, p)
        if found is None or not found.is_file():
            return None
    except (OSError, ValueError):
        return None
    return str(Path(os.path.abspath(found)))


def _relative_file(value: str, root: Path) -> str | None:
    """The workspace-relative path this string names, if it names a file in the
    workspace. Relative values are workspace-relative, as every tool resolves them."""
    from myrmidon.core.workspace import study_file_kind

    if not value or len(value) > _MAX_PATH_CHARS or "\n" in value or "\x00" in value:
        return None
    try:
        p = Path(value)
        absolute = p if p.is_absolute() else root / p
        # normalise '..' without resolving symlinks: a planted symlink into a research
        # tree is still a file of this workspace
        absolute = Path(os.path.abspath(absolute))
        if not absolute.is_file():
            return None
        if absolute.is_relative_to(root):
            rel = absolute.relative_to(root)
        else:
            # the value may name the workspace through a symlinked prefix (a site's
            # scratch mount, typically): the resolved path still has to land inside it
            resolved = absolute.resolve()
            if not resolved.is_relative_to(root):
                return None
            rel = resolved.relative_to(root)
    except (OSError, ValueError):
        return None
    if study_file_kind(root, root / rel) != "data":
        return None  # a record or a view of the study is the harness's, never a study input
    return str(rel)


def fresh_path(path: Path) -> Path:
    """``path`` if nothing is there, else the first ``stem_2``, ``stem_3``… that is free: an
    analysis output is never overwritten, since the ledger names it as the file a value
    was parsed from and a report re-reads it."""
    if not path.exists():
        return path
    n = 2
    while (candidate := path.with_name(f"{path.stem}_{n}{path.suffix}")).exists():
        n += 1
    return candidate


@dataclass(frozen=True)
class Splice:
    """One recorded byte replacement in a file: at ``offset`` of the original, ``old``
    replaced by ``new``, for the ``keys`` that set it."""

    offset: int
    old: bytes
    new: bytes
    keys: tuple[str, ...] = ()

    def record(self) -> dict:
        return {"offset": self.offset, "old_hex": self.old.hex(), "new_hex": self.new.hex(),
                "keys": list(self.keys)}

    @classmethod
    def read(cls, data: dict) -> Splice:
        return cls(int(data["offset"]), bytes.fromhex(data["old_hex"]),
                   bytes.fromhex(data["new_hex"]), tuple(data.get("keys") or ()))


def apply_splices(content: bytes, splices: list[Splice]) -> bytes:
    """``content`` with each splice made, the spans named in the original's offsets; raises
    ValueError where a span is not the bytes the splice names or two spans overlap."""
    out, end = content, len(content) + 1
    for splice in sorted(splices, key=lambda s: s.offset, reverse=True):
        offset, old = splice.offset, splice.old
        if offset < 0 or offset + len(old) > min(end, len(content)) \
                or content[offset:offset + len(old)] != old:
            raise ValueError(f"splice at byte {offset} does not match its source span")
        out = out[:offset] + splice.new + out[offset + len(old):]
        end = offset
    return out


def derived_from(path: Path, source: Path, source_sha256: str) -> bool:
    """Whether ``path`` is the approved bytes (``source`` holding exactly ``source_sha256``),
    or those bytes with exactly the splices the record beside ``path``
    (``<path>.myrmidon.json``: ``source_sha256``, ``sha256``, ``splices``) names: a supplied
    file with a caller's recorded edits."""
    import json

    if not path.is_file() or not source.is_file():
        return False
    original = source.read_bytes()
    if hashlib.sha256(original).hexdigest() != source_sha256:
        return False
    data = path.read_bytes()
    if data == original:
        return True
    try:
        record = json.loads(path.with_name(path.name + ".myrmidon.json").read_text())
        return (record.get("source_sha256") == source_sha256
                and record.get("sha256") == hashlib.sha256(data).hexdigest()
                and apply_splices(original, [Splice.read(r) for r in record["splices"]])
                == data)
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return False  # No data lost: an unread or unreplayable record derives nothing
