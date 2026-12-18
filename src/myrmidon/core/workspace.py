"""Workspace: one directory per study, with numbered stages and a ledger."""

from __future__ import annotations

import fcntl
import json
import os
import re
from contextlib import ExitStack, contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from myrmidon.core.provenance import LEDGER_FILENAME, ProvenanceLedger
from myrmidon.errors import WorkspaceError

META_FILENAME = "myrmidon.workspace.json"
#: the one workspace and ledger format this code reads and writes. A study whose manifest
#: names no format or another one is refused, with a way to read it, never migrated: there
#: is one current format.
FORMAT = 2
STATE_DIRNAME = ".myrmidon"  # job store, run scratch, `run` transcripts — not study artifacts
#: the one directory of a study a session writes with its own tools (scripts, notes, scratch
#: files); everything else in a study is written by the harness
WORKSPACE_DIRNAME = "workspace"
ALLOWANCE_FILE = Path(STATE_DIRNAME) / "allowance.jsonl"
#: under a project directory: every study made from the project, one path a line, appended
#: before the study's manifest is written; what the project's allowance is counted over
STUDIES_FILE = Path(STATE_DIRNAME) / "studies"
#: the line an allowance approval writes in STUDIES_FILE once it has listed every study of
#: the project under its studies root: from there on the record is the whole of them
STUDIES_COMPLETE = "# complete"
MANDATE_FILE = "mandate.yaml"
#: what is simulated and how (core/simulation.py)
PROTOCOL_FILE = "protocol.yaml"
INBOX_FILENAME = "inbox.jsonl"
#: what the harness alone writes in a study: its manifest, ledger, protocol, mandate, inbox
#: and state directory, and the journal an older study kept before its decisions went on the
#: ledger
STUDY_RECORDS = (META_FILENAME, LEDGER_FILENAME, PROTOCOL_FILE, MANDATE_FILE, INBOX_FILENAME,
                 "journal.jsonl", STATE_DIRNAME)
#: what the harness derives from the records and rebuilds at any time: the status page and
#: the detail files of results
STUDY_VIEWS = ("STATUS.md", "observations")
#: a stage directory: its number (two digits at least, more from the 100th on) and name
STAGE_RE = re.compile(r"^(\d{2,})_(.+)$")


class Workspace:
    def __init__(self, root: Path):
        self.root = root.resolve()
        self._proposal: ExitStack | None = None
        if not (self.root / META_FILENAME).is_file():
            raise WorkspaceError(f"{self.root} is not a myrmidon workspace")
        found = self.meta.get("format")
        if found != FORMAT:
            made = "without a format" if found is None else f"in format {found}"
            raise WorkspaceError(
                f"{self.root} was made {made}; this myrmidon reads format {FORMAT} only. "
                "Read it with the myrmidon version it was made by, or start a new study."
            )
        self.ledger = ProvenanceLedger(self.root / LEDGER_FILENAME)

    @classmethod
    def create(cls, root: Path, name: str, description: str = "",
               origin: Path | str | None = None) -> Workspace:
        root = root.resolve()
        if (root / META_FILENAME).exists():
            raise WorkspaceError(f"workspace already exists at {root}")
        root.mkdir(parents=True, exist_ok=True)
        (root / STATE_DIRNAME).mkdir(exist_ok=True)
        (root / WORKSPACE_DIRNAME).mkdir(exist_ok=True)
        meta = {
            "format": FORMAT,
            "name": name,
            "description": description,
            "created": datetime.now(UTC).isoformat(timespec="seconds"),
        }
        # Which project made it. One studies_root serves every project on the machine, so
        # without this a second project that asks for a name its task suggests is handed
        # the path of a stranger's study. The manifest carries it rather than the ledger,
        # because the question is asked about a study before anything of it has been read.
        if origin is not None:
            meta["origin"] = str(Path(origin).resolve())
            (Path(origin) / STATE_DIRNAME).mkdir(parents=True, exist_ok=True)
            with (Path(origin) / STUDIES_FILE).open("a") as listed:
                listed.write(f"{root}\n")
        (root / META_FILENAME).write_text(json.dumps(meta, indent=2) + "\n")
        (root / LEDGER_FILENAME).touch()
        return cls(root)

    @classmethod
    def open(cls, root: Path) -> Workspace:
        return cls(root)

    @property
    def meta(self) -> dict:
        return json.loads((self.root / META_FILENAME).read_text())

    @property
    def blinded(self) -> bool:
        """Whether the researcher has disabled outside lookup for this study."""
        return self.meta.get("blinded", False)

    @contextmanager
    def proposal(self):
        """Keep proposal records together. Ledger events and step outputs remain evidence."""
        # Lock the directory itself. A proposal can replace every record in it,
        # and a second workspace handle must wait for rollback as well as writes.
        with ExitStack() as lock, ExitStack() as changes:
            directory = os.open(self.root, os.O_RDONLY | os.O_DIRECTORY)
            lock.callback(os.close, directory)
            fcntl.flock(directory, fcntl.LOCK_EX)
            self._proposal = changes
            try:
                yield changes
            finally:
                self._proposal = None

    def proposal_file(self, path: Path) -> Path:
        """Restore a record on a failed proposal, in reverse order of writes."""
        if self._proposal is not None:
            if path.is_file():
                self._proposal.callback(path.write_bytes, path.read_bytes())
            else:
                self._proposal.callback(path.unlink, missing_ok=True)
        return path

    def restrict_access(self, paths: tuple[str, ...], *, blinded: bool) -> None:
        """Register a spec's inputs in the protected manifest before any build step.
        Keep earlier reservations across a revision or a protocol replacement."""
        if not paths and not blinded:
            return
        meta = self.meta
        if blinded:
            meta["blinded"] = True
        held = set(meta.get("reserved_files", []))
        for name in paths:
            path = self.resolve(name)
            # When neither location exists yet, a later study file must not
            # remove the reservation on the project's copy (or vice versa).
            held.add(str(path.resolve()))
            if not path.exists() and self.origin:
                held.add(str((Path(self.origin) / name).resolve()))
        meta["reserved_files"] = sorted(held)
        tmp = self.state_dir / f"{META_FILENAME}.{os.getpid()}.tmp"
        tmp.write_text(json.dumps(meta, indent=2) + "\n")
        tmp.replace(self.proposal_file(self.root / META_FILENAME))

    @property
    def origin(self) -> str:
        """The directory this study was created from, or "" when the manifest does not
        record one."""
        try:
            return str(self.meta.get("origin", ""))
        except (OSError, ValueError):
            return ""

    def resolve(self, path: str | Path, *, searched: list[Path] | None = None) -> Path:
        """Where a path a tool is given points: an absolute one as given; a relative one
        under the study, or — when nothing is there — under the directory the study was
        made from, which is where the researcher who typed it is; a new study is empty,
        and the researcher's own files are not in it. ``<study>/<path>`` names a file of
        this study or of another study of the same project (``sibling_file``). A bare file
        name neither holds that exactly one file directly in a stage of the study bears is
        that file: a call names what an earlier one wrote without the stage it landed in.
        The project's file of that name wins over a stage's; two stages' files of one name
        are two inputs, and the name resolves to neither."""
        def probe(candidate):
            if searched is not None:
                searched.append(candidate.parent)
            return candidate

        p = Path(path).expanduser()
        if p.is_absolute():
            return probe(p)
        here = self.root / p
        if probe(here).exists():
            return here
        if self.origin:
            there = Path(self.origin) / p
            if probe(there).exists():
                return there
        if len(p.parts) > 1 and p.parts[0] == self.root.name and ".." not in p.parts:
            own = self.root / Path(*p.parts[1:])
            try:  # a link out of the study is not a file of it
                inside = own.resolve().is_relative_to(self.root.resolve())
            except OSError:
                inside = False
            if inside and probe(own).exists():
                return own
        beside = sibling_file(self.root, self.origin, p, searched=searched)
        if beside is not None:
            return beside
        if p.name == str(p):
            found = [self.root / stage / p.name for stage in self.stages()
                     if probe(self.root / stage / p.name).is_file()]
            if len(found) == 1:
                return found[0]
        return here

    @property
    def workspace_dir(self) -> Path:
        """The study's ``workspace/``, made when a study made before it had one is opened."""
        d = self.root / WORKSPACE_DIRNAME
        d.mkdir(exist_ok=True)
        return d

    @property
    def state_dir(self) -> Path:
        d = self.root / STATE_DIRNAME
        d.mkdir(exist_ok=True)
        return d

    def stages(self) -> list[str]:
        found = [(int(m.group(1)), child.name) for child in self.root.iterdir()
                 if child.is_dir() and (m := STAGE_RE.match(child.name))]
        return [name for _, name in sorted(found)]

    def stage(self, name: str, *, create: bool = True) -> Path:
        """Return the stage directory for `name`, numbering it if new and optionally creating it."""
        # dots are kept: stage names such as "sp1.select" read as they were given
        safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("_") or "stage"
        stages = self.stages()
        for existing in stages:
            m = STAGE_RE.match(existing)
            # the bare name, or the numbered directory name handed back (agents do)
            if m and (m.group(2) == safe or existing == safe):
                return self.root / existing
        # one past the highest, so a removed stage never hands its number out twice
        n = max((int(STAGE_RE.match(st).group(1)) for st in stages), default=0) + 1
        path = self.root / f"{n:02d}_{safe}"
        # a call running beside this one may have just made the same stage: it is this one's
        if create:
            path.mkdir(exist_ok=True)
        return path

    def run_dir(self, stage: Path, label: str, *, create: bool = True) -> Path:
        """A fresh, numbered directory under ``stage`` for one submission: ``01_<label>``,
        ``02_<label>``, … in the order they were made, and never handed out twice (mkdir
        fails rather than reuse one). An engine that writes fixed file names — CPMD's
        ``RESTART.1``, ``LATEST``, ``GEOMETRY``, ``ENERGIES`` and its log — would otherwise
        overwrite the previous run's outputs in a shared stage, and the hashes the ledger
        recorded for them would name files that have been overwritten."""
        safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", label).strip("_") or "run"
        children = stage.iterdir() if create or stage.is_dir() else ()
        taken = [int(m.group(1)) for child in children
                 if child.is_dir() and (m := STAGE_RE.match(child.name))]
        path = stage / f"{max(taken, default=0) + 1:02d}_{safe}"
        if create:
            path.mkdir()
        return path

    def sibling_path(self, path: Path) -> str:
        """``<study>/<path>`` when ``path`` is a file of another study of this project; ""
        otherwise."""
        try:
            rel = path.resolve().relative_to(self.root.parent)
        except ValueError:
            return ""
        if len(rel.parts) < 2 or sibling_file(self.root, self.origin, rel) is None:
            return ""
        return str(rel)

    def relpath(self, path: Path) -> str:
        try:
            return str(path.resolve().relative_to(self.root))
        except ValueError:
            return str(path)


def study_file_kind(study: Path, path: Path) -> Literal["data", "record", "view"]:
    """The kind of a file in a study: a record the harness alone writes, a view it derives
    from the records, or data, which a ledger event produced or the researcher supplied.
    ``path`` is taken against the study; one outside it is data."""
    try:
        rel = (study / path).resolve().relative_to(study.resolve())
    except ValueError:
        return "data"
    first = rel.parts[0] if rel.parts else ""
    if first in STUDY_RECORDS:
        return "record"
    return "view" if first in STUDY_VIEWS else "data"


def of_project(study: Path, origin: str) -> bool:
    """Whether the study directory ``study`` was made from the project ``origin``: its
    manifest records that origin. A study recording none belongs to no project."""
    try:
        theirs = json.loads((study / META_FILENAME).read_text()).get("origin", "")
    except (OSError, ValueError):
        return False
    return bool(origin) and bool(theirs) and Path(theirs).resolve() == Path(origin).resolve()


def sibling_file(root: Path, origin: str, path: Path, *,
                 searched: list[Path] | None = None) -> Path | None:
    """The file ``<study>/<rest>`` names in another study of the project ``root``'s study was
    made from: a study beside it under the same studies root whose manifest records the same
    origin. None for a bare name, a study of another project, or a study recording no
    origin, which no project can claim."""
    if not origin or path.is_absolute() or len(path.parts) < 2 or ".." in path.parts:
        return None
    study = root.parent / path.parts[0]
    if study.resolve() == root.resolve() or not of_project(study, origin):
        return None
    found = study / Path(*path.parts[1:])
    try:
        inside = found.resolve().is_relative_to(study.resolve())
    except OSError:
        return None
    if inside and searched is not None:
        searched.append(found.parent)
    return found if inside and found.exists() else None
