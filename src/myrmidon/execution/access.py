"""Which paths a session may touch: one function decides every path a model names.

    path named in a tool call (resolved by the study's own lookup) + operation
      ──► authorize(policy, path, operation)
            links and `..` resolved first, then held to the session's roots:
              read             the study · the project directory · the other studies made
                               from that project (one studies root serves every project on
                               the machine) · the `[sandbox] read` roots the person lists
              write_workspace  the study, its records excepted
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

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

from myrmidon.core.tool import Refused
from myrmidon.core.validation import Precondition
from myrmidon.core.workspace import META_FILENAME, of_project

Operation = Literal["read", "write_workspace", "execute"]

#: the study's own records, written by the harness alone
RECORDS = ("myrmidon.ledger.jsonl", "myrmidon.workspace.json")


@dataclass(frozen=True)
class SessionPolicy:
    """The roots a session reaches: its study, the project directory the study was made
    from, the project's other studies under the studies root, and the directories the person
    listed to read. ``home`` is the study whose project's studies count as its own (the
    study itself, or the one a scratch study was made within)."""

    study: Path
    project: Path | None = None
    studies: Path | None = None
    read: tuple[Path, ...] = ()
    home: Path | None = None

    @classmethod
    def of(cls, ctx) -> SessionPolicy:
        held = getattr(ctx, "policy", None)
        if held is not None and held.study == ctx.workspace.root.resolve():
            return held  # set by the caller of a scratch study, for that study alone
        ws = ctx.workspace
        listed = getattr(getattr(ctx.config, "sandbox", None), "read", None) or []
        return cls(study=ws.root.resolve(),
                   project=Path(ws.origin).resolve() if ws.origin else None,
                   studies=ws.root.resolve().parent,
                   read=tuple(Path(p).expanduser().resolve() for p in listed),
                   home=ws.root.resolve())

    def beside(self, scratch: Path) -> SessionPolicy:
        """The policy of a scratch study made within this session (a protocol's trial): it
        writes its own directory and reads what this session reads."""
        return replace(self, study=scratch.resolve(), home=self.home or self.study)

    def roots(self, operation: Operation) -> list[Path]:
        if operation == "write_workspace":
            return [self.study]
        own = [self.study, *([self.home] if self.home and self.home != self.study else [])]
        if operation == "execute":
            return [*own, *([self.project] if self.project else [])]
        return [*own, *([self.project] if self.project else []),
                *([self.studies] if self.studies else []), *self.read]


def _inside(policy: SessionPolicy, target: Path, operation: Operation) -> bool:
    if target.is_relative_to(policy.study):
        rel = target.relative_to(policy.study).parts
        return operation != "write_workspace" or not (rel and rel[0] in RECORDS)
    if operation == "write_workspace":
        return False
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
