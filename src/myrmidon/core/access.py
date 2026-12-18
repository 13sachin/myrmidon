"""Which paths a session may touch: one function decides every path a model names.

    path named in a tool call (resolved by the study's own lookup) + operation
      ──► authorize(policy, path, operation)
            links and `..` resolved first, then held to the session's roots:
              read             the study · the project directory · the other studies made
                               from that project (one studies root serves every project on
                               the machine) · the `[sandbox] read` roots the person lists
              write_workspace  the study's `workspace/` · the session's temporary directory ·
                               the `[sandbox] write` roots the person lists
              execute          a script in the study or the project directory
            a hidden path (a part starting with '.') under the project directory, another
            study or a listed root is outside: a home directory as a project holds secrets
        ├─ inside  ──► the resolved path
        └─ outside ──► Refused(ACCESS_OUTSIDE_SESSION): the path as named, the roots
                       allowed, and the config key the person sets to widen them

The file tools, the engines' inputs and the scripts call it and hold no rule of their own.
A refusal never carries a byte of the file it refused.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path
from typing import Literal

from myrmidon.config import login_files
from myrmidon.core.artifacts import ArtifactRef, file_stamp
from myrmidon.core.simulation import read_protocol
from myrmidon.core.study_spec import workflow
from myrmidon.core.tool import Refused
from myrmidon.core.validation import Explanation, Precondition
from myrmidon.core.workspace import (
    ALLOWANCE_FILE,
    LEDGER_FILENAME,
    META_FILENAME,
    PROTOCOL_FILE,
    STUDIES_FILE,
    STUDY_RECORDS,
    STUDY_VIEWS,
    WORKSPACE_DIRNAME,
    Workspace,
    of_project,
)
from myrmidon.errors import WorkspaceError

Operation = Literal["read", "write_workspace", "execute"]


@dataclass(frozen=True)
class SessionPolicy:
    """The roots a session reaches: its study, the project directory the study was made
    from, the project's other studies under the studies root, the directories the person
    listed to read and to write, and the session's temporary directory. ``home`` is the
    study whose project's studies count as its own (the study itself, or the one a scratch
    study was made within)."""

    study: Path
    project: Path | None = None
    studies: Path | None = None
    read: tuple[Path, ...] = ()
    home: Path | None = None
    write: tuple[Path, ...] = ()
    temp: Path | None = None
    logins: tuple[Path, ...] = field(default_factory=login_files)

    @classmethod
    def of(cls, ctx) -> SessionPolicy:
        held = getattr(ctx, "policy", None)
        if held is not None and held.study == ctx.workspace.root.resolve():
            return held  # set by the caller of a scratch study, for that study alone
        ws = ctx.workspace
        sandbox = getattr(ctx.config, "sandbox", None)

        def listed(key: str) -> tuple[Path, ...]:
            return tuple(Path(p).expanduser().resolve() for p in getattr(sandbox, key, None) or [])

        return cls(study=ws.root.resolve(),
                   project=Path(ws.origin).resolve() if ws.origin else None,
                   studies=ws.root.resolve().parent, read=listed("read"),
                   home=ws.root.resolve(), write=listed("write"))

    @property
    def workspace(self) -> Path:
        """The study's ``workspace/``, the one part of it a session writes."""
        return self.study / WORKSPACE_DIRNAME

    def display(self, path: Path) -> str | None:
        """A study or project name, preserving the spelling of links."""
        if not path.is_absolute():
            return str(path)
        for root, prefix in ((self.study, "."), (self.project, "project"),
                             (self.home, "."), (self.studies, "studies")):
            if root and path.is_relative_to(root):
                return str(Path(prefix) / path.relative_to(root))
        return None

    def beside(self, scratch: Path) -> SessionPolicy:
        """The policy of a scratch study made within this session (a protocol's trial): it
        writes its own directory and reads what this session reads."""
        return replace(self, study=scratch.resolve(), home=self.home or self.study)

    def siblings(self) -> tuple[Path, ...]:
        """The other studies of this project in the session's studies directory."""
        if self.project is None or self.studies is None or not self.studies.is_dir():
            return ()
        return tuple(p for p in sorted(self.studies.iterdir()) if p.resolve() != self.study
                     and (p / META_FILENAME).is_file() and of_project(p, str(self.project)))

    def roots(self, operation: Operation) -> list[Path]:
        if operation == "write_workspace":
            return [self.workspace, *([self.temp] if self.temp else []), *self.write]
        own = [self.study, *([self.home] if self.home and self.home != self.study else [])]
        if operation == "execute":
            return [*own, *([self.project] if self.project else [])]
        return [*own, *([self.project] if self.project else []),
                *([self.studies] if self.studies else []), *self.read]


def workflow_study_context(ws: Workspace, spec) -> tuple[dict, list[ArtifactRef]]:
    """The context supplied by the workflow named in the protocol, if it has one."""
    section = spec.workflow if spec is not None else None
    held = workflow(section.kind) if section is not None else None
    if held is None or held.study_context is None:
        return {}, []
    return held.study_context(ws, spec)


def _record_stamp(path: Path) -> tuple[int, ...]:
    try:
        stat = path.stat()
    except (FileNotFoundError, NotADirectoryError):
        return ()
    return file_stamp(stat)


@lru_cache(maxsize=256)
def _sealed_names(root: Path, manifest: tuple[int, ...], protocol: tuple[int, ...],
                  ledger: tuple[int, ...]) -> tuple[set[Path], dict[Path, tuple[int, ...]]]:
    ws = Workspace.open(root)
    stated, _ = workflow_study_context(ws, read_protocol(ws))
    opened = {ws.resolve(p) for p in stated.get("opened_files", ())}
    pending = set(map(Path, ws.meta.get("reserved_files", ())))
    pending.difference_update(p.resolve() for p in opened)
    pending.update(ws.resolve(p) for p in stated.get("sealed_files", ()))
    return pending, {p: _record_stamp(p) for p in opened}


def sealed_files(root: Path) -> set[Path]:
    """Reuse a decision only while the study records and the files it opened stand."""
    manifest = _record_stamp(root / META_FILENAME)
    if not manifest:
        return set()
    key = root, manifest, _record_stamp(root / PROTOCOL_FILE), _record_stamp(root / LEDGER_FILENAME)
    names, opened = _sealed_names(*key)
    if any(_record_stamp(p) != stamp for p, stamp in opened.items()):
        _sealed_names.cache_clear()
        names, _ = _sealed_names(*key)
    return {path.resolve() for path in names}


def require_unsealed(policy: SessionPolicy, target: Path) -> None:
    """Check all names of the file against its owning study and the session's studies."""
    target = target.resolve()
    identity = _record_stamp(target)[:2]
    if any(target == path.resolve() or (identity and _record_stamp(path)[:2] == identity)
           for path in policy.logins):
        raise Refused([Explanation.of(Precondition(
            id="FILE_SEALED", message="the requested file is a login file",
            suggestion="name a study input"), "Login files are inaccessible to the session.",
            received=None, expected="a study input")])
    parents = tuple(target.parents)
    required = {policy.study, policy.home, *parents}
    roots = dict.fromkeys((policy.study, policy.home, *policy.siblings(), *parents))
    for root in roots:
        if root is None:
            continue
        try:
            sealed = sealed_files(root)
        except WorkspaceError:
            if root in required or root.resolve() in required:
                raise
            continue
        if target in sealed or (identity and any(
                _record_stamp(path)[:2] == identity for path in sealed)):
            raise Refused([Explanation.of(Precondition(
                id="FILE_SEALED", message="the requested file is sealed by a study's workflow",
                suggestion="read it after the workflow opens it"),
                "This study has not released the file.", received=None,
                expected="a file outside the workflow's seal")])


def records(study: Path) -> tuple[Path, ...]:
    """What the harness alone writes in a study: its records (manifest, ledger, mandate,
    inbox, state directory) and the views it derives from them."""
    return tuple(study / name for name in (*STUDY_RECORDS, *STUDY_VIEWS))


def is_record(study: Path, path: Path) -> bool:
    """Whether ``path``, resolved, is one of the study's records or inside its state
    directory, or a project's allowance or record of its studies: no file tool writes it."""
    target = path.resolve()
    return target.parts[-2:] in (ALLOWANCE_FILE.parts, STUDIES_FILE.parts) or any(
        target.is_relative_to(record) for record in records(study))


def _inside(policy: SessionPolicy, target: Path, operation: Operation) -> bool:
    if operation == "write_workspace":
        return any(target.is_relative_to(root) for root in policy.roots(operation))
    if target.is_relative_to(policy.study):
        return True
    if policy.home is not None and target.is_relative_to(policy.home):
        return True  # the study a scratch study was made within

    def under(root: Path) -> bool:
        return target.is_relative_to(root) and not any(
            p.startswith(".") for p in target.relative_to(root).parts)

    if operation == "read" and any(under(root) for root in policy.read):
        return True  # the person listed it
    if policy.studies is not None and target.is_relative_to(policy.studies):
        first = target.relative_to(policy.studies).parts[:1]
        study = policy.studies / first[0] if first else None
        if study is not None and (study / META_FILENAME).is_file():
            # another study, whatever lies above the studies root: this project's only
            return (operation == "read" and under(policy.studies)
                    and of_project(study, str(policy.project or "")))
    return policy.project is not None and under(policy.project)


def harness_hint(target: Path) -> str | None:
    """What to use in place of reading the harness's own files, where ``target`` is one: a
    skill or a topic (a shared one, or one a workflow package ships) is read with
    ``skill_lookup`` (by the name its path states); other source is not for reading, and its
    answers are in the catalog and the skills."""
    package = Path(__file__).resolve().parents[1]
    if not target.is_relative_to(package):
        return None
    parts = target.relative_to(package).parts
    if parts[:1] == ("workflows",):
        parts = ("knowledge", *parts[2:])
    if parts[:2] == ("knowledge", "topics") or parts[:3] == ("knowledge", "skills", "_topics"):
        return (f'read it with skill_lookup(topic="{Path(parts[-1]).stem}"): skill and '
                "topic files are served by that tool, not by file_read")
    if parts[:2] == ("knowledge", "skills") and len(parts) > 2:
        return (f'read it with skill_lookup(skill="{parts[2]}"): skill and topic files are '
                "served by that tool, not by file_read")
    return ("the harness's own source is not for reading: skill_lookup gives the guidance "
            "(no argument lists the skills and topics), catalog_lookup the methods, stages "
            "and protocols")


def authorize(policy: SessionPolicy, path: Path | str, operation: Operation,
              named: str | None = None, param: str = "path") -> Path:
    """The path, resolved, when the session may ``operation`` it; else raises a refusal
    naming the path as given (``named``), the roots and the key that widens them."""
    target = Path(path).expanduser().resolve()
    if _inside(policy, target, operation):
        return target
    given = Path(named or path)
    shown = str(given) if not given.is_absolute() else None
    roots = [policy.display(r) for r in policy.roots(operation) if r in (
        policy.study, policy.workspace, policy.project, policy.home)]
    raise Refused([Explanation.of(Precondition(
        id="ACCESS_OUTSIDE_SESSION",
        message=f"{shown or 'the path'} is outside what this session may "
        f"{operation.replace('_', ' ')} ({', '.join(roots)}), or hidden",
        suggestion=harness_hint(given) or "name a file in the study or the project directory; "
        "the researcher lists other directories to read under [sandbox] read in the machine "
        "config",
        needs=[param]), "The session cannot access this path.", received=shown,
        expected=dict(operation=operation, roots=roots))])


def visible(policy: SessionPolicy, path: Path, operation: Operation = "read") -> bool:
    """Apply the read and seal checks before a name participates in a search."""
    try:
        target = authorize(policy, path, "read")
        require_unsealed(policy, target)
        if operation != "read":
            authorize(policy, path, operation)
        return True
    except (OSError, Refused, RuntimeError, WorkspaceError):
        return False


def file_search(policy: SessionPolicy, name: str, target: Path, directories: list[Path],
                operation: Operation = "read") -> dict:
    """Report lexical paths only. Hidden entries never compete for a match."""
    from difflib import get_close_matches

    searched, matches = [], []
    for directory in dict.fromkeys(directories):
        shown = policy.display(directory)
        if shown is None or not visible(policy, directory, operation):
            continue
        searched.append(shown)
        try:
            names = [p.name for p in directory.iterdir()
                     if visible(policy, p, operation) and p.is_file()]
        except OSError:
            continue
        matches.extend(str(Path(shown) / match)
                       for match in get_close_matches(Path(name).name, names))
    resolved = policy.display(target) if visible(policy, target, operation) else None
    return dict(received=policy.display(Path(name)) if resolved is not None else None,
                expected="an existing file", resolved=resolved, searched=searched, matches=matches)


def missing_file(policy, name: str, target: Path, searched: list[Path], message: str, **fields):
    """The two study file readers share the resolver, evidence and repair."""
    from myrmidon.core.observation import failed

    hint = "file_read on the directory that should hold it lists what is there"
    problem = Explanation(
        id="FILE_NOT_FOUND", message=message, suggestion=hint, needs=["path"],
        means="There is no file to read at the resolved path.",
        details=file_search(policy, name, target, searched))
    return failed(problem.id, message, hint, findings=[problem], **fields)
