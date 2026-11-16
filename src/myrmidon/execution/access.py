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
A refusal never carries a byte of the file it refused. The same roots are what the kernel
holds a confined process to (``allowlist``, execution/sandbox.py), so the server's rule and
the kernel's cannot disagree.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

from myrmidon.core.tool import Refused
from myrmidon.core.validation import Precondition
from myrmidon.core.workspace import (
    META_FILENAME,
    STATE_DIRNAME,
    WORKSPACE_DIRNAME,
    of_project,
)
from myrmidon.execution.sandbox import Allowlist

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

    def beside(self, scratch: Path) -> SessionPolicy:
        """The policy of a scratch study made within this session (a protocol's trial): it
        writes its own directory and reads what this session reads."""
        return replace(self, study=scratch.resolve(), home=self.home or self.study)

    def roots(self, operation: Operation) -> list[Path]:
        if operation == "write_workspace":
            return [self.workspace, *([self.temp] if self.temp else []), *self.write]
        own = [self.study, *([self.home] if self.home and self.home != self.study else [])]
        if operation == "execute":
            return [*own, *([self.project] if self.project else [])]
        return [*own, *([self.project] if self.project else []),
                *([self.studies] if self.studies else []), *self.read]


    def allowlist(self) -> Allowlist:
        """The kernel's view of this policy: what a confined process of the session may read
        and write. Read is the study, the project directory, the project's other studies and
        the listed roots; write is ``roots("write_workspace")``. A hidden path under a read
        root is the server's refusal alone: the kernel grants a directory whole."""
        siblings = ([p for p in sorted(self.studies.iterdir())
                     if p.resolve() != self.study and (p / META_FILENAME).is_file()
                     and of_project(p, str(self.project or ""))]
                    if self.studies is not None and self.studies.is_dir() else [])
        own = [self.study, *([self.home] if self.home and self.home != self.study else [])]
        return Allowlist(read=(*own, *([self.project] if self.project else []), *siblings,
                               *self.read),
                         write=tuple(self.roots("write_workspace")))


def records(study: Path) -> tuple[Path, ...]:
    """The study's records, written by the harness alone: its manifest, ledger, mandate and
    state directory (the job store)."""
    from myrmidon.core.mandate import MANDATE_FILE
    from myrmidon.core.provenance import LEDGER_FILENAME

    return (study / META_FILENAME, study / LEDGER_FILENAME, study / MANDATE_FILE,
            study / STATE_DIRNAME)


def is_record(study: Path, path: Path) -> bool:
    """Whether ``path``, resolved, is one of the study's records or inside its state
    directory: no file tool writes it."""
    target = path.resolve()
    return any(target.is_relative_to(record) for record in records(study))


def holds_no_record(study: Path, path: Path) -> bool:
    """Whether a directory a confined process would write holds none of the study's records:
    the study's root, every directory above it and its state directory hold them; a stage or
    ``workspace/`` holds none."""
    return not any(record.is_relative_to(path.resolve()) for record in records(study))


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


def authorize(policy: SessionPolicy, path: Path | str, operation: Operation,
              named: str | None = None, param: str = "path") -> Path:
    """The path, resolved, when the session may ``operation`` it; else raises a refusal
    naming the path as given (``named``), the roots and the key that widens them."""
    target = Path(path).expanduser().resolve()
    if _inside(policy, target, operation):
        return target
    roots = ", ".join(str(r) for r in policy.roots(operation))
    raise Refused([Precondition(
        id="ACCESS_OUTSIDE_SESSION",
        message=f"{named or path} is outside what this session may {operation.replace('_', ' ')}"
        f" ({roots}), or hidden",
        suggestion="name a file in the study or the project directory; the researcher lists "
        "other directories to read under [sandbox] read in the machine config",
        needs=[param])])


def protected(*more: Path) -> tuple[Path, ...]:
    """What no confined process reads: the person's configuration directory (the secrets
    file's home), the harness's own package (its bridge and a client's extension excepted,
    each granted as one file), and ``more`` (a secrets file kept elsewhere)."""
    import myrmidon
    from myrmidon.config import MyrmidonConfig

    config_dir = MyrmidonConfig.candidates()[-1].parent
    return tuple(p.expanduser().resolve() for p in (config_dir, Path(myrmidon.__file__).parent,
                                                     *more))


def exposes(root: Path, kept: tuple[Path, ...] | None = None) -> Path | None:
    """The protected path a grant of ``root`` would open (the root holds it), else None."""
    root = root.expanduser().resolve()
    return next((p for p in (kept if kept is not None else protected())
                 if p.is_relative_to(root)), None)


def python_reads(executable: Path, site: bool = False) -> tuple[Path, ...]:
    """What an interpreter reads: itself, its shared libraries and its standard library;
    with ``site``, the packages installed beside it too, the harness's own excepted."""
    import sysconfig

    stdlib = Path(sysconfig.get_paths()["stdlib"]).resolve()
    out = [executable.resolve(), *(p for p in stdlib.parent.iterdir() if p != stdlib),
           *(p for p in stdlib.iterdir() if p.name != "site-packages")]
    packages = stdlib / "site-packages"
    if site and packages.is_dir():
        out += [p for p in packages.iterdir() if not p.name.lower().startswith(
            ("myrmidon", "__editable__.myrmidon", "_myrmidon"))]
    return tuple(out)


def script_writes(policy: SessionPolicy, paths: list[Path], stage: Path) -> tuple[Path, ...]:
    """The directories a model-written script may write, as named (its working directory,
    the directories of its outputs and results, its temporary directory): each inside the
    directory this call makes (``stage``, a fresh run directory), or a ``write_workspace``
    root (the study's ``workspace/``, the listed roots). A stage's managed inputs and
    outputs, the study's records and anything outside are a refusal naming the path, before
    anything is made."""
    stage = stage.expanduser().resolve()
    out = []
    for path in paths:
        target = path.expanduser().resolve()
        if not (target.is_relative_to(stage) or _inside(policy, target, "write_workspace")):
            raise Refused([Precondition(
                id="ACCESS_OUTSIDE_SESSION",
                message=f"{path} is outside what a script of this call may write: its own "
                f"stage {stage}, or {', '.join(str(r) for r in policy.roots('write_workspace'))}",
                suggestion="leave cwd unset (the call's stage) or name workspace/, and declare "
                "outputs there; the researcher lists other directories under [sandbox] write",
                needs=["cwd", "outputs"])])
        out.append(target)
    return tuple(dict.fromkeys(out))


def engine_reads(engines: dict) -> tuple[Path, ...]:
    """Each discovered engine's install (the prefix its binary is in) and data directory
    (a force field's files), as the session's processes read them."""
    return tuple(dict.fromkeys(
        Path(p) for info in engines.values() if getattr(info, "available", True)
        for p in (Path(info.path).resolve().parent.parent if info.path else None,
                  info.data_dir) if p))


def software_reads(engines: dict | None = None) -> tuple[Path, ...]:
    """The software a confined program runs on, beyond the system: the harness's interpreter
    with its installed packages (the harness's own excepted), the directories of this
    process's PATH and library path, and each engine's install and data directory; a
    directory that would expose a protected path is left out."""
    import sys

    found = [*python_reads(Path(sys.executable), site=True),
             *(Path(d) for key in ("PATH", "LD_LIBRARY_PATH")
               for d in os.environ.get(key, "").split(os.pathsep) if d),
             *engine_reads(engines or {})]
    kept = protected()
    return tuple(p for p in dict.fromkeys(found) if exposes(p, kept) is None)
