"""Artifact references: every file a tool produces or consumes, hashed."""

from __future__ import annotations

import errno
import hashlib
import json
import os
import tempfile
import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

from pydantic import BaseModel


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    with path.open("rb") as fh:
        return _sha256_stream(fh, chunk)


def _sha256_stream(fh: BinaryIO, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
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
#: Files changed within the same filesystem clock tick can share a stamp.
SETTLED_NS = 1_000_000_000
#: Versioned entries bind a digest to the file opened for hashing.
_HASH_RECORD_VERSION = 1


@contextmanager
def memory_hashes():
    """Hashes read while looking stay in memory: the study is left as it was found."""
    token = KEEP_HASHES.set(False)
    try:
        yield
    finally:
        KEEP_HASHES.reset(token)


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


def _persisted(record: Path) -> dict[str, list]:
    """Read digests from the cache format that records the hashed file's stamp."""
    try:
        data = json.loads(record.read_text())
    except (OSError, ValueError):
        return {}
    if isinstance(data, dict) and data.get("version") == _HASH_RECORD_VERSION:
        entries = data.get("entries")
        if isinstance(entries, dict):
            return entries
    return {}


def _persist(record: Path, rel: str, entry: list) -> None:
    """Keep one file's hash in the study's ``hashes.json``, written whole and replaced at once;
    a process that may not write there (a confined script) keeps it in memory alone."""
    entries = _persisted(record)
    entries[rel] = entry
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=record.parent,
                                         prefix=f".{HASHES_FILE}.", delete=False) as fh:
            tmp = Path(fh.name)
            json.dump({"version": _HASH_RECORD_VERSION, "entries": entries}, fh, sort_keys=True)
        os.replace(tmp, record)
    except OSError:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def sha256_cached(path: Path) -> str:
    """Reuse a SHA-256 while the stamp captured during hashing stands.

    Keep large-file digests in the study's cache across processes. Raise OSError
    if the file changes or is replaced during the check.
    """
    from myrmidon.core.workspace import STATE_DIRNAME

    path = path.absolute()
    record = None
    rel = ""
    with path.open("rb") as fh:
        st = os.fstat(fh.fileno())
        stamp = file_stamp(st)
        key = (str(path), stamp)
        settled = time.time_ns() - max(st.st_mtime_ns, st.st_ctime_ns) >= SETTLED_NS
        digest = _HASH_CACHE.get(key) if settled else None
        if digest is None and settled and st.st_size >= PERSISTED_BYTES:
            root = _study_of(path)
            if root is not None:
                record = root / STATE_DIRNAME / HASHES_FILE
                rel = str(path.relative_to(root))
                entry = _persisted(record).get(rel)
                if (isinstance(entry, list) and entry[:-1] == list(stamp)
                        and isinstance(entry[-1], str)):
                    digest = entry[-1]
        if digest is None:
            digest = _sha256_stream(fh)
            if record is not None and KEEP_HASHES.get():
                if file_stamp(os.fstat(fh.fileno())) != stamp:
                    raise OSError(errno.ESTALE, "File changed while hashing", path)
                _persist(record, rel, [*stamp, digest])
        if file_stamp(path.stat()) != stamp:
            raise OSError(errno.ESTALE, "File changed while verifying its digest", path)
    if settled:
        _HASH_CACHE[key] = digest
    return digest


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
