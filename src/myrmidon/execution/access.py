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

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from myrmidon.core.tool import Refused
from myrmidon.core.validation import Precondition
from myrmidon.core.workspace import META_FILENAME

Operation = Literal["read", "write_workspace", "execute"]

#: the study's own records, written by the harness alone
RECORDS = ("myrmidon.ledger.jsonl", "myrmidon.workspace.json")


@dataclass(frozen=True)
class SessionPolicy:
    """The roots a session reaches: its study, the project directory the study was made
    from, the project's other studies, and the directories the person listed to read."""

    study: Path
    project: Path | None = None
    studies: Path | None = None
    read: tuple[Path, ...] = ()

    @classmethod
    def of(cls, ctx) -> SessionPolicy:
        ws = ctx.workspace
        listed = getattr(getattr(ctx.config, "sandbox", None), "read", None) or []
        return cls(study=ws.root.resolve(),
                   project=Path(ws.origin).resolve() if ws.origin else None,
                   studies=ws.root.resolve().parent,
                   read=tuple(Path(p).expanduser().resolve() for p in listed))

    def roots(self, operation: Operation) -> list[Path]:
        if operation == "write_workspace":
            return [self.study]
        if operation == "execute":
            return [self.study, *([self.project] if self.project else [])]
        return [self.study, *([self.project] if self.project else []),
                *([self.studies] if self.studies else []), *self.read]


def _same_project(policy: SessionPolicy, study: Path) -> bool:
    """Whether another study under the studies root was made from this session's project."""
    import json

    try:
        origin = json.loads((study / META_FILENAME).read_text()).get("origin", "")
    except (OSError, ValueError):
        return False
    return bool(origin) and policy.project is not None and Path(origin) == policy.project


def _inside(policy: SessionPolicy, target: Path, operation: Operation) -> bool:
    for root in policy.roots(operation):
        if not target.is_relative_to(root):
            continue
        rel = target.relative_to(root).parts
        if root == policy.study:
            return operation != "write_workspace" or not (rel and rel[0] in RECORDS)
        if any(part.startswith(".") for part in rel):
            continue
        if root == policy.studies and not (rel and _same_project(policy, root / rel[0])):
            continue
        return True
    return False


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
