"""Descent: whether the files a job runs on come from the approved system, by the ledger.

Every event records what it consumed and what it wrote, hashed; a tool's contract says what
kind of artifact each parameter takes (core/contracts.py). A file descends from the
mandate's system when it is one of the system's files by hash, or when some call that wrote
those bytes read only files that descend, and read the system through at least one of them.
A parameter file is never followed (its parent is the input set it was rendered from); a
file of a kind that carries identity must reach the system; any other kind (a run input, a
checkpoint, a trajectory) is followed to what it was made from, and one no recorded call
wrote reaches nothing. A job's collection stands for its submission: its outputs were made
from what the submission read.
"""

from __future__ import annotations

import json
from collections.abc import Collection
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

from myrmidon.config import BACKEND_CHOICES, backend_family
from myrmidon.core.artifacts import sha256_file

#: how a collection names the submission it collects, in its event's knowledge_refs
COLLECTS = "collects:"
#: how a parameter file's render names the mandate stage it was compiled for
STAGE = "stage:"
#: how a join of a stage's segments names each submission whose files it joined
JOINS = "joins:"
#: a collection whose node read other inputs than were submitted: its files are no one's
RECEIPT_CHANGED = "RECEIPT_INPUT_CHANGED"
#: private preparation evidence has no standing as stage inputs
RECOVERY_CANDIDATE = "recovery-candidate"
RECOVERY_CANDIDATE_PREFIX = ".recovery-candidate-"
RECOVERY_MANIFEST = "revision.json"
#: the call that changes what the researcher approved, as a stop at the gate names it
REVISION = "a revised mandate (mandate_write revise=true)"


@dataclass(frozen=True)
class Node:
    """What the ledger says of one file's bytes: ``ok`` when nothing on the way down is
    outside the system, ``reached`` when some path ends in a system file, and ``chain``,
    from the file down to what breaks it, each (path, kind)."""

    ok: bool = True
    reached: bool = False
    chain: tuple[tuple[str, str], ...] = ()


def named_stage(ev) -> str | None:
    """The protocol stage a call names in its refs (``stage:<name>``); None when it names none."""
    return next((ref[len(STAGE):] for ref in ev.knowledge_refs if ref.startswith(STAGE)), None)


def _param(role: str) -> str:
    """The parameter a recorded input sat under: ``extra_files.index`` -> ``extra_files``."""
    return role.split(".", 1)[0].split("[", 1)[0]


class Lineage:
    """The ledger read once: every call that wrote each file's bytes, and what it read."""

    def __init__(self, ws, kind_of, identity: set[str], parameters: set[str], *, inputs=()):
        self.kind_of = kind_of  # (tool, parameter) -> the kind its contract reads, or None
        self.identity, self.parameters = identity, parameters
        # a failed or timed-out run's files are still its submission's — the checkpoint a
        # continuation reads — unless the node read other inputs than were submitted
        calls = [ev for ev in ws.ledger.events() if ev.kind == "call"]
        if any(RECOVERY_CANDIDATE in ev.knowledge_refs for ev in calls):
            submitted = {(ref.path, ref.sha256) for ev in calls
                         if ev.ok and ev.tool == "stage_run" for ref in ev.inputs}
            submitted.update((ref.path, ref.sha256) for ref in inputs)
            calls = [ev for ev in calls if RECOVERY_CANDIDATE not in ev.knowledge_refs or (
                any(ref.role == "recovery_revision" and (ws.root / ref.path).is_file()
                    for ref in ev.outputs)
                and any((ref.path, ref.sha256) in submitted for ref in ev.outputs))]
        by_id = {ev.event_id: ev for ev in calls if ev.ok}
        events = [ev for ev in calls if ev.ok or (
            any(ref.startswith(COLLECTS) for ref in ev.knowledge_refs)
            and RECEIPT_CHANGED not in ev.knowledge_refs)]
        self.writers: dict[str, list] = {}
        #: workspace path -> the latest input set render written there
        self.rendered_at: dict[str, object] = {}
        self.prepared_at: dict[tuple[str, str], object] = {}
        #: the submissions a collection stands for: their files are another job's
        self.submissions: set[str] = set()
        #: the submissions a successful collection stands for: runs that ran
        self.completed: set[str] = set()
        for ev in events:
            source = self._submission(ev, by_id)
            if source is not ev:
                self.submissions.add(source.event_id)
                if ev.ok:
                    self.completed.add(source.event_id)
            read = {inp.sha256 for inp in source.inputs}
            renders = any(ref.startswith("inputset:") for ref in ev.knowledge_refs)
            from myrmidon.core.evidence import StagePreparation

            for out in ev.outputs:
                if isinstance(getattr(ev, "result", None), StagePreparation):
                    self.prepared_at[out.path, out.sha256] = ev
                if out.sha256 not in read:  # a copy of its own input says nothing new
                    self.writers.setdefault(out.sha256, []).append(source)
                if renders:
                    self.rendered_at[out.path] = ev
        self._memo: dict[str, Node] = {}
        self._visiting: set[str] = set()
        self._cycles = 0

    @staticmethod
    def _submission(ev, by_id):
        """The call a collection collects, for an event that is one; else the event."""
        for ref in ev.knowledge_refs:
            if ref.startswith(COLLECTS) and ref[len(COLLECTS):] in by_id:
                return by_id[ref[len(COLLECTS):]]
        return ev

    def kind(self, ev, role: str) -> str:
        return self.kind_of(ev.tool, role) or ""

    def node(self, path: str, sha: str, system: set[str]) -> Node:
        """The verdict on one file's bytes, memoized: fine when some call that wrote them
        made them from the system; a file met again on its own way down is neutral."""
        if sha in system:
            return Node(reached=True)
        if sha in self._memo:
            return self._memo[sha]
        if sha in self._visiting:
            self._cycles += 1
            return Node()
        cycles = self._cycles
        self._visiting.add(sha)
        verdicts = []
        try:
            for ev in self.writers.get(sha, ()):
                verdict = self._made_by(ev, system)
                verdicts.append(verdict)
                if verdict.ok and verdict.reached:
                    break
        finally:
            self._visiting.remove(sha)
        good = [v for v in verdicts if v.ok]
        if good or not verdicts:
            found = Node(reached=any(v.reached for v in good))
        else:
            found = Node(ok=False, chain=((path, ""), *verdicts[-1].chain))
        # A walk cut short by an active ancestor is context-dependent. Another writer
        # can ground that ancestor, so its descendants must be free to try it again.
        if self._cycles == cycles:
            self._memo[sha] = found
        return found

    def _made_by(self, ev, system: set[str]) -> Node:
        """Whether one call made its outputs from the system: every input it read outside
        its parameter files is fine, and an input of an identity kind reaches it."""
        reached = False
        for inp in ev.inputs:
            kind = self.kind(ev, inp.role)
            if kind in self.parameters:
                continue
            sub = self.fits(inp.path, inp.sha256, kind, system)
            if not sub.ok:
                return Node(ok=False, chain=sub.chain)
            reached = reached or sub.reached
        return Node(ok=True, reached=reached)

    def fits(self, path: str, sha: str, kind: str, system: set[str]) -> Node:
        """``node`` held to its kind: a file of an identity kind must reach the system."""
        found = self.node(path, sha, system)
        if found.ok and kind in self.identity and not found.reached:
            return Node(ok=False, chain=((path, kind),))
        if not found.ok:
            head, *rest = found.chain
            return Node(ok=False, chain=((head[0], kind or head[1]), *rest))
        return found

    def parameter_files(self, tool: str, inputs) -> list[tuple[str, str, str]]:
        """The parameter files a job runs on, each (path, sha256, kind): its own, and those
        the calls that wrote its run inputs read. Earlier stages' are theirs, not its."""
        out: dict[tuple[str, str], str] = {}
        for ref in inputs:
            kind = self.kind_of(tool, ref.role) or ""
            if kind in self.parameters:
                out[(ref.path, ref.sha256)] = kind
                continue
            for ev in self.writers.get(ref.sha256, ())[-1:]:
                if ev.event_id in self.submissions:
                    continue  # a previous job's run input: its parameter files are its own
                for inp in ev.inputs:
                    k = self.kind(ev, inp.role)
                    if k in self.parameters:
                        out[(inp.path, inp.sha256)] = k
        return [(path, sha, kind) for (path, sha), kind in out.items()]

    def stage_of(self, path: str, sha: str) -> str | None:
        """The protocol stage a parameter file was compiled for: by the render that wrote
        these bytes, else — bytes no render wrote, the file edited since — by the latest
        render at this path, whose stage an edit does not leave; None when none names one."""
        prepared = self.prepared_at.get((path, sha))
        if prepared is not None:
            return prepared.result.stage
        writer = [*self.writers.get(sha, ())[-1:]]
        rendered = [ev for ev in writer
                    if any(ref.startswith("inputset:") for ref in ev.knowledge_refs)]
        candidates = rendered or ([self.rendered_at[path]] if path in self.rendered_at
                                  else [])
        for ev in candidates:
            for ref in ev.knowledge_refs:
                if ref.startswith(STAGE):
                    return ref[len(STAGE):]
        return None

    def stages_of(self, ev) -> set[str]:
        """The stages a call ran: the one it was made for, when it names one (two stages that
        render the same bytes are still two), else those of the parameter files it read."""
        named = named_stage(ev)
        if named:
            return {named}
        return {stage for path, sha, _ in self.parameter_files(ev.tool, ev.inputs)
                if (stage := self.stage_of(path, sha))}

    def stages_behind(self, sha: str) -> set[str]:
        """The stages of the call that wrote these bytes: a run's, or a join of its segments'."""
        out: set[str] = set()
        for ev in self.writers.get(sha, ())[-1:]:
            out |= self.stages_of(ev)
        return out

    def names(self, target: str, path: str, sha: str) -> bool:
        """Whether a decision on ``target`` reads a parameter file: ``*``, the stage it was
        compiled for, or the template or input set it was rendered from (a template an older
        study names by the id it had then is the one it is now)."""
        from myrmidon.core.simulation import canonical_template

        if target == "*":
            return True
        rendered = self.rendered_from(path, sha)
        return canonical_template(target) in (
            rendered, canonical_template(rendered.split("@")[0]), self.stage_of(path, sha))

    def rendered_from(self, path: str, sha: str, depth: int = 3) -> str:
        """The input set a parameter file comes from, as ``<id>@v<N>``: by the render that
        wrote these bytes, else the latest render at this path (a file edited since), else
        through the parameter files its writer read (a run input made from a rendered
        template); "" when none says."""
        from myrmidon.core.observation import parse_inputset_ref

        candidates = [*self.writers.get(sha, ())[-1:]]
        if path in self.rendered_at:
            candidates.append(self.rendered_at[path])
        for ev in candidates:
            for ref in ev.knowledge_refs:
                parsed = parse_inputset_ref(ref)
                if parsed is not None:
                    return f"{parsed[0]}@v{parsed[1]}"
        if depth:
            for ev in self.writers.get(sha, ())[-1:]:
                for inp in ev.inputs:
                    if self.kind(ev, inp.role) in self.parameters:
                        found = self.rendered_from(inp.path, inp.sha256, depth - 1)
                        if found:
                            return found
        return ""


def kind_read(tool: str, role: str) -> str | None:
    """The kind a registered tool's contract reads under this recorded role; None for a tool
    or a parameter the contracts do not name. An entry of a mapping of kinds to files is the
    kind it sits under (``inputs.tpr``); a field of a listed component is its field's kind
    (``ligands[0].itp``)."""
    from myrmidon.core.contracts import canonical
    from myrmidon.core.tool import contract_of

    contract = contract_of(tool)
    if contract is None:
        return None
    param = _param(role)
    if contract.by_kind == param and "." in role:
        return canonical(role.split(".", 1)[1].split(".", 1)[0])
    if param in contract.consumes:
        field = role.split(".", 1)[1].split(".", 1)[0] if "." in role else None
        kinds = contract.accepts(param, field)
        return canonical(kinds[0]) if kinds else None
    return canonical(contract.reads[param]) if param in contract.reads else None


def written_with(ws, path, role: str) -> str | None:
    """The study path of the ``role`` output the latest call that wrote these bytes wrote
    with them (a parametrisation's restraints beside its molecule), by hash; None when no
    recorded call wrote these bytes, or it wrote no such output."""
    from myrmidon.core.artifacts import sha256_cached

    for ev in lineage(ws).writers.get(sha256_cached(path), ())[-1:]:
        for out in ev.outputs:
            if out.role == role and (ws.root / out.path).is_file():
                return out.path
    return None


def prepared_forms(ws, paths) -> list[tuple[object, object]]:
    """Each recorded call in the descent of these files whose result states the form of a
    molecule it prepared (``core/evidence.py::PreparedForm``), with that result: the call
    that wrote a file's bytes, else those its inputs came from, nearest first; a booked job
    is its submission, its result the collection's. One entry per call, in the order met;
    empty for files no recorded call prepared (the researcher's own topology)."""
    from myrmidon.core.artifacts import sha256_cached
    from myrmidon.core.evidence import PreparedForm

    lin = lineage(ws)
    collected = {}
    for ev in ws.ledger.events():
        for ref in ev.knowledge_refs if ev.ok else ():
            if ref.startswith(COLLECTS) and isinstance(ev.result, PreparedForm):
                collected[ref[len(COLLECTS):]] = ev.result
    frontier, seen, found = [], set(), {}
    for path in paths:
        try:
            frontier.append(sha256_cached(ws.resolve(path)))
        except OSError:
            continue
    while frontier:
        sha = frontier.pop(0)
        if sha in seen:
            continue
        seen.add(sha)
        for ev in lin.writers.get(sha, ())[-1:]:
            form = ev.result if isinstance(ev.result, PreparedForm) \
                else collected.get(ev.event_id)
            if form is not None:
                found.setdefault(ev.event_id, (ev, form))
                continue
            frontier += [inp.sha256 for inp in ev.inputs]
    return list(found.values())


def lineage(ws, *, inputs=()) -> Lineage:
    """The study's ledger read for descent, with the kinds the engines declared."""
    from myrmidon.core.contracts import IDENTITY, parameter_kinds

    return Lineage(ws, kind_read, set(IDENTITY), parameter_kinds(), inputs=inputs)


TRUE, FALSE = {"yes", "true", "on"}, {"no", "false", "off"}


def _numbers(text) -> list[float] | None:
    try:
        return [float(t) for t in str(text).split()]
    except ValueError:
        return None


def _close(a: float, b: float) -> bool:
    return abs(a - b) <= 1e-9 * max(1.0, abs(b))


def _meets(value: str, option) -> bool:
    if isinstance(option, bool):
        word = str(value).strip().lower()
        return word in (TRUE if option else FALSE)
    have, want = _numbers(value), _numbers(option)
    if have and want:
        if len(want) == len(have):  # position by position: a CPMD value line
            return all(_close(a, b) for a, b in zip(have, want, strict=True))
        if len(want) == 1:  # one value per coupling group, all the same
            return all(_close(a, want[0]) for a in have)
        return False
    return str(value).strip().lower() == str(option).strip().lower()


def same_words(value, constraint) -> bool:
    """Whether a value states a constraint's words in any order: a define's switches."""
    return (isinstance(constraint, str)
            and sorted(str(value).lower().split()) == sorted(constraint.lower().split()))


def satisfies(value, constraint) -> bool:
    """Whether a value as written meets a decision's constraint: a scalar (equal), a list
    (one of) or ``{min, max}`` (within). Numbers compare as numbers, position by position or
    each against one; a boolean matches the engine's yes/no spellings; text compares case
    aside."""
    if isinstance(constraint, dict) and constraint and set(constraint) <= {"min", "max"}:
        numbers = _numbers(value)
        lo, hi = constraint.get("min"), constraint.get("max")
        if isinstance(lo, list) or isinstance(hi, list):
            # a line, position by position; a position bounded by neither end is free
            return bool(numbers) and len(numbers) == len(lo or hi) and all(
                (lo is None or lo[i] is None or n >= float(lo[i]))
                and (hi is None or hi[i] is None or n <= float(hi[i]))
                for i, n in enumerate(numbers))
        return bool(numbers) and all((lo is None or n >= float(lo))
                                     and (hi is None or n <= float(hi)) for n in numbers)
    options = constraint if isinstance(constraint, list) else [constraint]
    return any(satisfies(value, option) if isinstance(option, dict) else _meets(value, option)
               for option in options)


def _said(constraint) -> str:
    if isinstance(constraint, dict):
        return " to ".join(str(constraint.get(k, "…")) for k in ("min", "max"))
    if isinstance(constraint, list):
        return "one of " + ", ".join(str(c) for c in constraint)
    return str(constraint)


def stage_run(ws, stage: str):
    """(what the latest collected run of ``stage`` wrote, what it was submitted on, how
    many collected runs of it there are, a continued one counted once): the files a
    measurement over that stage reads, from the ledger; None when none was collected."""
    found = _collected(ws, stage)
    if not found:
        return None
    runs = sum(1 for sub, _ in found if not sub.params.get("continue_run"))
    return found[-1][1].outputs, found[-1][0].inputs, max(runs, 1)


def stage_runs(ws, stage: str) -> list[tuple]:
    """(what each collected run of ``stage`` wrote, what it was submitted on), oldest first. A
    submission that names its stage is that stage's alone, whatever its files' bytes match. A
    rerun of a stage's run input over a trajectory recomputes it, and is no run of the stage
    unless submitted as one."""
    return [(ev.outputs, sub.inputs) for sub, ev in _collected(ws, stage)]


def _collected(ws, stage: str) -> list[tuple]:
    """(submission, its successful collection) of each run of ``stage``, oldest first."""
    lin = lineage(ws)
    events = [ev for ev in ws.ledger.events() if ev.ok and ev.kind == "call"]
    by_id = {ev.event_id: ev for ev in events}
    found = []
    for ev in events:
        submission = Lineage._submission(ev, by_id)
        if submission is ev or not ev.outputs:
            continue
        if f"{STAGE}{stage}" not in submission.knowledge_refs:
            if any(ref.startswith(STAGE) for ref in submission.knowledge_refs):
                continue
            if any(lin.kind(submission, inp.role) == "trajectory"
                   for inp in submission.inputs):
                continue
            if stage not in {lin.stage_of(path, sha) for path, sha, _ in
                             lin.parameter_files(submission.tool, submission.inputs)}:
                continue
        found.append((submission, ev))
    return found


def collection_chains(events, stage: str) -> list[dict]:
    """Recorded segment collections grouped into runs, including failed final segments.

    Shared by stage-run resolution and read-only position views. Receipt identity changes
    invalidate a collection; a continuation extends the preceding run instead of creating
    a second independent run.
    """
    events = [ev for ev in events if ev.kind == "call"]
    by_id = {ev.event_id: ev for ev in events if ev.ok}
    chains: list[dict] = []
    for ev in events:
        if not ev.outputs or RECEIPT_CHANGED in ev.knowledge_refs:
            continue
        submission = Lineage._submission(ev, by_id)
        if submission is ev or named_stage(submission) != stage:
            continue
        held = next((c for c in chains if submission.event_id in c), None)
        if held is None:
            if not chains or not submission.params.get("continue_run"):
                chains.append({})
            held = chains[-1]
        held[submission.event_id] = (submission, ev)  # its latest collection
    return chains


def stage_segments(ws, stage: str) -> list[tuple]:
    """(the submission, what its run wrote, what it was submitted on) for each segment of
    ``stage``'s latest collected run, oldest first: the submission of it that started afresh
    and each continuation since, up to the latest that succeeded; a segment stopped at its
    walltime is one of them, as what it wrote is the stage's up to where it stopped. Empty
    when no run of the stage succeeded."""
    chains = collection_chains(list(ws.ledger.events()), stage)
    for chain in reversed(chains):
        segments = list(chain.values())
        while segments and not segments[-1][1].ok:
            segments.pop()
        if segments:
            return [(sub, ev.outputs, sub.inputs) for sub, ev in segments]
    return []


def stage_left(ws, stage: str) -> list:
    """What the latest run of ``stage`` left, whether or not it succeeded, what its submission
    recorded first: a run stopped at its walltime is continued from the checkpoint it wrote and
    the run input it ran. None collected: empty."""
    events = list(ws.ledger.events())
    by_id = {ev.event_id: ev for ev in events if ev.kind == "call"}
    for ev in reversed(events):
        if ev.kind != "call" or not ev.outputs:
            continue
        submission = Lineage._submission(ev, by_id)
        if submission is not ev and f"{STAGE}{stage}" in submission.knowledge_refs:
            return [*submission.outputs, *ev.outputs]
    return []


def stage_preparations(ws, stage: str, *, events=None) -> list:
    """Successful preparations from a captured ledger or the workspace's current ledger."""
    return [ev for ev in (ws.ledger.events() if events is None else events)
            if ev.ok and ev.kind == "call" and f"{STAGE}{stage}" in ev.knowledge_refs
            and RECOVERY_CANDIDATE not in ev.knowledge_refs
            and not any(ref.startswith((COLLECTS, JOINS)) for ref in ev.knowledge_refs)
            and not _runs(ev)]


def stage_files(ws, stage: str) -> dict[str, str]:
    """What the calls that prepared ``stage`` wrote, by kind, the latest of each."""
    from myrmidon.core.contracts import canonical

    out: dict[str, str] = {}
    for ev in stage_preparations(ws, stage):
        out |= {canonical(a.role): a.path for a in ev.outputs}
    return out


def recovery_directory(ws, *, stage: str, submission: str, mandate_digest: str) -> Path | None:
    """The assignment's publication path, without creating a stage directory."""
    key = sha256(json.dumps([stage, submission, mandate_digest]).encode()).hexdigest()
    for folder in ws.stages():
        if folder.partition("_")[2] == stage:
            path = ws.root / folder / "revisions" / key
            try:
                if path.resolve() == path:
                    return path
            except (OSError, RuntimeError) as exc:
                raise ValueError(f"{path.relative_to(ws.root)} cannot be resolved") from exc
            raise ValueError(f"{path.relative_to(ws.root)} uses a linked revision path")
    return None


def check_recovery_hashes(root: Path, hashes: dict, *, directory: Path | None = None) -> None:
    """Rehash recovery evidence, refusing path aliases and missing or changed bytes."""
    for name, digest in hashes.items():
        if not isinstance(name, str) or not name or not isinstance(digest, str):
            raise ValueError("a recovery file path or hash is malformed")
        path = root / name
        try:
            if path.resolve() != path or (directory is not None and (
                    Path(name).is_absolute() or not path.is_relative_to(directory))):
                raise ValueError(f"{name} is an unsafe recovery file path")
            if not path.is_file() or sha256_file(path) != digest:
                raise ValueError(f"{name} is missing or changed. Restore the recorded bytes")
            if directory is not None and path.stat().st_nlink != 1:
                raise ValueError(f"{name} has a hard link. Restore the private revision file")
        except (OSError, RuntimeError) as exc:
            raise ValueError(f"{name} cannot be verified. Restore the recorded file") from exc


def recovery_evidence(ws, *, stage: str, submission: str, mandate_digest: str) -> tuple:
    """The stopped submission, its failed collection and its original preparation."""
    from myrmidon.core.evidence import StagePreparation
    from myrmidon.core.mandate import holding

    try:
        held = holding(ws)
    except AttributeError as exc:
        raise ValueError("the mandate is malformed. Restore the approved mandate") from exc
    if held is None or held.digest != mandate_digest:
        raise ValueError("the approved mandate digest changed. Renew the recovery assignment")
    events = list(ws.ledger.events())
    active = [ev for ev in events if ev.kind == "call" and ev.ok and ev.tool == "stage_run"
              and ev.params.get("stage") == stage
              and not any(ref.startswith(COLLECTS) for ref in ev.knowledge_refs)]
    if not active or active[-1].event_id != submission or active[-1].mandate != mandate_digest:
        raise ValueError(f"submission {submission} is stale for stage {stage}. "
                         "Check its latest run")
    prior = active[-1]
    collections = [ev for ev in events if ev.kind == "call"
                   and f"{COLLECTS}{submission}" in ev.knowledge_refs]
    if len(collections) != 1 or collections[0].ok or (
            RECEIPT_CHANGED in collections[0].knowledge_refs
            or any(f.id == RECEIPT_CHANGED for f in collections[0].findings)):
        raise ValueError(f"submission {submission} needs one failed collection "
                         "with verified inputs")
    submitted = {(ref.path, ref.sha256) for ref in prior.inputs}
    source = next((ev for ev in reversed(stage_preparations(ws, stage, events=events))
                   if ev.timestamp <= prior.timestamp and isinstance(ev.result, StagePreparation)
                   and any((ref.path, ref.sha256) in submitted for ref in ev.outputs)), None)
    if source is None:
        raise ValueError(f"submission {submission} has no linked stage preparation. Restore it")
    return prior, collections[0], source


def recovery_revision(ws, *, stage: str, submission: str, mandate_digest: str) -> dict | None:
    """Read and verify the immutable publication for this stopped attempt, if one exists."""
    publication = recovery_publication(ws, stage=stage, submission=submission,
                                       mandate_digest=mandate_digest)
    return publication[0] if publication else None


def recovery_publication(ws, *, stage: str, submission: str, mandate_digest: str) -> tuple | None:
    """The validated revision and the ledger evidence for its preparation."""
    assignment = dict(stage=stage, submission=submission, mandate_digest=mandate_digest)
    directory = recovery_directory(ws, **assignment)
    refs = {RECOVERY_CANDIDATE, f"{STAGE}{stage}", f"recovery-submission:{submission}",
            f"recovery-mandate:{mandate_digest}"}
    anchors = [(ev, ref) for ev in ws.ledger.events() if ev.ok and ev.tool == "stage_prepare"
               and refs.issubset(ev.knowledge_refs)
               for ref in ev.outputs if ref.role == "recovery_revision"]
    if directory is None:
        if anchors:
            raise ValueError(f"the directory for stage {stage} is missing. Restore the revision")
        return None
    manifest = directory / RECOVERY_MANIFEST
    name = str(manifest.relative_to(ws.root))
    try:
        if not directory.exists():
            for event, ref in anchors:
                staging = next((r.removeprefix("recovery-staged:") for r in event.knowledge_refs
                                if r.startswith("recovery-staged:")), "")
                pending = directory.parent / staging / RECOVERY_MANIFEST
                if (not staging.startswith(RECOVERY_CANDIDATE_PREFIX)
                        or Path(staging).name != staging or pending.resolve() != pending
                        or not pending.is_file() or sha256_file(pending) != ref.sha256):
                    raise ValueError("restore the missing published revision")
            return None
        if manifest.resolve() != manifest or manifest.stat().st_nlink != 1:
            raise ValueError("linked manifest")
        data = manifest.read_bytes()
        digest = sha256(data).hexdigest()
        anchor = next((ev for ev, ref in reversed(anchors)
                       if ref.path == name and ref.sha256 == digest), None)
        if anchor is None:
            raise ValueError("manifest differs from its ledger record")
        revision = json.loads(data)
        if not isinstance(revision, dict) or set(revision) != {
                *assignment, "directory", "collection", "source_preparation", "files",
                "hashes", "receipts"}:
            raise ValueError("malformed manifest fields")
        if any(revision[k] != v for k, v in assignment.items()):
            raise ValueError("manifest assignment differs from the requested assignment")
        if revision["directory"] != str(directory.relative_to(ws.root)):
            raise ValueError("manifest directory differs from its publication path")
        hashes = {ref.path: ref.sha256 for ref in anchor.outputs if ref.path != name}
        if revision["hashes"] != hashes or not isinstance(revision["files"], dict) or not (
                revision["files"] and all(isinstance(p, str) and p in hashes
                                          for p in revision["files"].values())):
            raise ValueError("manifest file bindings differ from its ledger record")
        if not isinstance(revision["receipts"], dict) or not revision["receipts"]:
            raise ValueError("missing original submission receipts")
        check_recovery_hashes(ws.root, hashes, directory=directory)
        for path in directory.rglob("*"):
            if path != manifest and (path.is_symlink() or (
                    not path.is_dir() and str(path.relative_to(ws.root)) not in hashes)):
                raise ValueError(f"{path.relative_to(ws.root)} is not bound to the revision")
        check_recovery_hashes(ws.root, revision["receipts"])
        check_recovery_hashes(ws.root, {ref.path: ref.sha256 for ref in anchor.inputs
                                        if ref.path not in hashes})
        _, collection, source = recovery_evidence(ws, **assignment)
        if revision["collection"] != collection.event_id or (
                revision["source_preparation"] != source.event_id):
            raise ValueError("collection or source preparation changed")
        return revision, anchor
    except (OSError, RuntimeError, ValueError) as exc:
        raise ValueError(f"{name}: {exc}") from exc


def _runs(ev) -> bool:
    """Whether a call submitted a job: what it wrote is what the job read, not its output."""
    from myrmidon.core.tool import REGISTRY, books
    from myrmidon.errors import UnknownToolError

    try:
        return books(REGISTRY.get(ev.tool))
    except UnknownToolError:
        return False


def latest_outputs(ws, tool: str, stage: str | None = None,
                   others: Collection[str] = ()) -> dict[str, str]:
    """Role -> path of what the latest successful call of ``tool`` wrote, for ``stage`` when one
    was made for it, else never one made for any of the ``others`` (stages whose own it is);
    empty when it has not run."""
    found = [ev for ev in ws.ledger.events()
             if ev.tool == tool and ev.ok and ev.kind == "call" and ev.outputs
             and RECOVERY_CANDIDATE not in ev.knowledge_refs
             and (ev.params.get("stage") == stage or ev.params.get("stage") not in others)]
    own = [ev for ev in found if stage and ev.params.get("stage") == stage]
    return {a.role: a.path for a in (own or found)[-1].outputs} if found else {}


def system_file(ws, spec, kind: str, stage: str | None = None) -> str | None:
    """The study's file of a system kind, for a stage if named: the protocol's, unless a tool
    an engine declared to reselect it (``contracts.RESELECTS``) wrote that one, when the
    latest such call for the stage replaces it."""
    from myrmidon.core.contracts import RESELECTS

    named = next((f.path for f in spec.system.files
                  if f.kind == kind), None)
    for tool in sorted(RESELECTS):
        selected = latest_outputs(ws, tool, stage).get(kind)
        if selected is None:
            continue
        if named is None:
            return selected
        if any(ev.tool == tool and ev.ok and any(a.path == named for a in ev.outputs)
               for ev in ws.ledger.events()):
            return selected
    return named


def stage_parameters(ws, spec, stage) -> tuple[str | None, str]:
    """(the topology a stage runs on, why when there is none): the topology among the
    system's files its ``parameters_from`` names — a force-matched revision's among them,
    which ``fit_chain`` traces to its dataset — unset, the system's. An older protocol's
    ``parameters_from`` naming one of its force_matching stages still reads, and names no
    topology: such a stage runs no fit here."""
    named = stage.parameters_from
    if not named:
        return system_file(ws, spec, "topology", stage.name), ""
    if spec.stage(named) is not None:
        return None, (f"{named} is a force_matching stage of an older protocol, which runs no "
                      "fit here: name the topology a force_matching_fit revision wrote, as a "
                      "system file of kind topology")
    return named, ""


def fit_chain(ws, topology: str) -> list:
    """The force-matching record a topology stands on, newest first: the revision that wrote
    it at the bytes it holds now, every topology and include it wrote held at theirs (for a
    frozen candidate's bundled topology at the bytes its freezing recorded, the revision
    frozen), each parent revision it was fitted from, by the topology bytes that revision
    recorded writing, and the dataset they were all fitted against (core/fitting.py); []
    for a topology no fit wrote, or a revision fitted from other bytes than its parent's."""
    from myrmidon.core.artifacts import sha256_cached
    from myrmidon.core.fitting import DatasetSummary, FitSummary, FrozenEvaluationSummary

    events = [ev for ev in ws.ledger.events() if ev.ok]
    fits = {ev.result.fit: (ev.result, ev) for ev in events
            if isinstance(ev.result, FitSummary)}
    datasets = {ev.result.name: ev.result for ev in events
                if isinstance(ev.result, DatasetSummary)}
    path = ws.resolve(topology)
    held = sha256_cached(path) if path.is_file() else None

    def wrote(ev, rel: str) -> bool:  # and every topology and include it wrote is as written
        return rel == ws.relpath(path) and any(a.path == rel and a.sha256 == held
                                               for a in ev.outputs) and all(
            (out := ws.resolve(a.path)).is_file() and sha256_cached(out) == a.sha256
            for a in ev.outputs if a.role in ("topology", "itp"))

    here = next(((fit, ev) for fit, ev in fits.values() if wrote(ev, fit.topology)), None)
    if here is None:
        here = fits.get(next((ev.result.selected_fit for ev in events
                              if isinstance(ev.result, FrozenEvaluationSummary)
                              and wrote(ev, ev.result.topology)), ""))
    def handed(child, parent) -> bool:  # the child read the topology its parent wrote
        read = {a.sha256 for a in child.inputs if a.role.split(".")[-1] == "topology"}
        return bool(read & {a.sha256 for a in parent[1].outputs
                            if a.role == "topology" and a.path == parent[0].topology})

    chain = []
    while here is not None:
        chain.append(here[0])
        parent = fits.get(here[0].parent_fit)
        if parent is not None and not handed(here[1], parent):
            return []  # fitted from another topology than its parent revision wrote
        here = parent
    if chain and chain[-1].dataset in datasets:
        chain.append(datasets[chain[-1].dataset])
    return chain


def fitted_parent(ws, chain: list) -> str:
    """The SHA-256 of the parent topology a revision chain (``fit_chain``) was fitted from,
    as the ledger recorded it when its first revision read it: where that topology is the
    dataset's isolated copy of the parent, the topology the dataset was assembled on; ""
    where no record says."""
    from myrmidon.core.fitting import DatasetSummary, FitSummary

    def read(ev) -> str:
        return next((a.sha256 for a in ev.inputs if a.role.split(".")[-1] == "topology"), "")

    first = next((f for f in reversed(chain) if isinstance(f, FitSummary)), None)
    if first is None:
        return ""
    events = [ev for ev in ws.ledger.events() if ev.ok]
    started = next((read(ev) for ev in events if isinstance(ev.result, FitSummary)
                    and ev.result.fit == first.fit), "")
    assembled = next((ev for ev in events if isinstance(ev.result, DatasetSummary)
                      and ev.result.name == first.dataset), None)
    if assembled is not None and any(a.sha256 == started for a in assembled.outputs):
        return read(assembled)
    return started


def stages_run(ws) -> set[str]:
    """The protocol stages some successfully collected job of this study ran."""
    lin = lineage(ws)
    out: set[str] = set()
    for ev in ws.ledger.events():
        if ev.event_id in lin.completed:
            out |= lin.stages_of(ev)
    return out


def _supplied_identity(ws, stage, params: dict) -> list:
    """A compiled seed's submission: every supplied file at its approved bytes or the recorded
    splices a preparation of the stage wrote (``supplied_identity``)."""
    from myrmidon.core.supplied import supplied_identity
    from myrmidon.core.validation import Precondition

    supplied = params.get("inputs", {})
    keys = {stage.seed.key(f): f for f in stage.seed.files}
    if all(file.pin is not None and key in supplied
           and supplied_identity(ws, stage.name, ws.resolve(supplied[key]), file.pin)
           for key, file in keys.items()):
        return []
    return [Precondition(id="SEED_INPUT_IDENTITY",
        suggestion=f"stage_prepare stage={stage.name}",
        message="a compiled seed's submission holds every supplied file at its approved bytes "
                "or the splices its preparation recorded")]


def submission_findings(ws, spec, mandate, tool: str, params: dict, resources: dict,
                        backend: str, expect=None) -> list:
    """What stops a job under ``mandate`` over the protocol ``spec`` (None: the study states
    none): an input that does not come from its pinned system (``MANDATE_SYSTEM``), or a
    value that is not what the researcher locked (``MANDATE_DECISION``), read from the job's
    parameter files on disk now, the call's own parameters and its booking.
    A native backend target covers its resource family. A PSI/J target covers that adapter.
    ``expect(kind, stage)`` says what a parameter file of a kind, written for a stage
    (None: no stage the protocol names), must hold for the
    researcher's locks: ``({key: (constraint, said, must_set)}, what cannot be
    compiled)``, ``must_set`` when leaving the key unset breaks the lock too. Every
    other value is the model's. Empty when it may run."""
    from myrmidon.core.artifacts import consumed_inputs
    from myrmidon.core.mandate import fitted_pins
    from myrmidon.core.validation import Finding, Precondition

    # the approved system: its files, the files of this stage's compiled seed, which is a
    # system of its own, by their pins, and its one frozen force-matching candidate's
    stage = spec.stage(params.get("stage")) if spec is not None else None
    seeded = [f for f in stage.seed.files if f.pin is not None] \
        if stage is not None and stage.seed is not None and stage.seed.compiled else []
    system = ({p.sha256 for p in mandate.system_pins} | {f.pin.sha256 for f in seeded}
              | fitted_pins(ws, mandate))
    names = ", ".join(dict.fromkeys([*(p.path for p in mandate.system_pins),
                                     *(f.pin.path for f in seeded)])) or "none"
    inputs = consumed_inputs(params, ws.root, ws.origin)
    lin = lineage(ws, inputs=inputs)
    findings: list[Finding] = []
    if stage is not None and stage.seed is not None and stage.seed.compiled:
        findings += _supplied_identity(ws, stage, params)
    followed, reached = [], False
    for ref in inputs:
        kind = kind_read(tool, ref.role) or ""
        if not kind or kind in lin.parameters:
            continue  # a script or a file the contract does not name is never followed
        followed.append(ref.path)
        verdict = lin.fits(ref.path, ref.sha256, kind, system)
        reached = reached or verdict.reached
        if not verdict.ok:
            chain = " ← ".join(f"{p} [{k}]" if k else p for p, k in verdict.chain)
            findings.append(Precondition(
                id="MANDATE_SYSTEM",
                message=f"{chain}: not built from the approved system ({names})",
                suggestion="build it from the approved system's files with the harness's "
                "tools; for another system, " + REVISION))
    if followed and not reached and not findings:
        findings.append(Precondition(
            id="MANDATE_SYSTEM",
            message=f"{', '.join(followed)}: no recorded call built it from the approved "
            f"system ({names})", suggestion="build it from the approved system's files with the "
            "harness's tools; for another system, " + REVISION))

    files = lin.parameter_files(tool, inputs)
    if expect is not None:
        findings += _locked(lin, ws, files, expect)
    findings += _unattributed(lin, ws, spec, mandate, tool, backend, files)
    for decision in mandate.locks:
        of_stage = spec is not None and spec.stage(decision.target) is not None
        for key, constraint in decision.keys.items():
            read = list(_decided(lin, ws, decision.target, key, tool, params, resources,
                                 backend, files))
            # a stage's files are several (a coupled stage's two engines' inputs): the key
            # is held on those that carry it, and on the stage when none does
            carried = any(value is not None for _, value, problem in read if not problem)
            if of_stage and read and not carried and constraint not in ("", None, []) \
                    and not any(problem for *_, problem in read):
                findings.append(Precondition(
                    id="MANDATE_DECISION",
                    message=f"no file written for stage {decision.target} sets {key}; the "
                    f"researcher decided {_said(constraint)} (\"{decision.said}\")",
                    suggestion=f"stage_prepare stage={decision.target} with the key set; to "
                    "change the decision, " + REVISION))
                continue
            for where, value, problem in read:
                if problem:
                    findings.append(Precondition(
                        id="MANDATE_DECISION",
                        message=f"{where} {problem}, and the researcher decided {key} "
                        f"there (\"{decision.said}\")",
                        suggestion=f"state {key} as decided; to change the decision, "
                        + REVISION))
                    continue
                if value is None:
                    # an empty decision ("no define") is what an unset key already is; of
                    # all the files, or of a stage's, one that does not hold the key is no
                    # reading of it (a coupled stage's other engine's input)
                    if decision.target == "*" or constraint in ("", None, []) or of_stage:
                        continue
                    message = f"{where} does not set {key}"
                elif satisfies(value, constraint):
                    continue
                else:
                    message = f"{where} has {key} = {value}"
                findings.append(Precondition(
                    id="MANDATE_DECISION",
                    message=f"{message}; the researcher decided {_said(constraint)} "
                    f"(\"{decision.said}\")",
                    suggestion=f"set {key} back; to change the decision, " + REVISION))
    return findings


def _locked(lin: Lineage, ws, files: list[tuple[str, str, str]], expect) -> list:
    """Each parameter file held to the keys the researcher's locks compile to for the stage
    it was written for."""
    from myrmidon.core import contracts
    from myrmidon.core.artifacts import sha256_cached
    from myrmidon.core.validation import Precondition

    findings = []
    for path, sha, kind in files:
        stage = lin.stage_of(path, sha)
        keys, unresolved = expect(kind, stage)
        what = f"{path} (stage {stage})" if stage else path
        for why in unresolved:
            findings.append(Precondition(
                id="MANDATE_DECISION",
                message=f"{what}: the researcher's decision cannot be checked, {why}",
                suggestion="stage_prepare the stage again, so its files are the mandate's; "
                "to change the decision, " + REVISION))
        if not keys:
            continue
        file = ws.resolve(path)
        try:
            if sha256_cached(file) != sha:
                findings.append(Precondition(
                    id="MANDATE_DECISION",
                    message=f"{path} changed since the run input was built from it",
                    suggestion="stage_prepare the stage again"))
                continue
            for key, (constraint, said, must_set) in keys.items():
                value = contracts.lookup(kind, file, key)
                if value is None:
                    if constraint in ("", None, []) or not must_set:
                        continue  # unset is what "none" is, or what a key not used is
                    message = f"{what} does not set {key}"
                elif constraint in ("", None, []):
                    if not str(value).strip():
                        continue
                    message = f"{what} has {key} = {value}"
                    constraint = "unset"
                elif satisfies(value, constraint) or same_words(value, constraint):
                    continue
                else:
                    message = f"{what} has {key} = {value}"
                findings.append(Precondition(
                    id="MANDATE_DECISION",
                    message=f"{message}; the researcher's \"{said}\" compiles to "
                    f"{_said(constraint)} there",
                    suggestion=f"stage_prepare stage={stage or '<name>'}; to change the "
                    "decision, " + REVISION))
        except (OSError, ValueError):
            findings.append(Precondition(id="MANDATE_DECISION",
                                         message=f"{path} cannot be read",
                                         suggestion="stage_prepare the stage again"))
    return findings


def length_locks(lin: Lineage, spec, rules, stage: str, files: list[tuple[str, str, str]],
                 keys: tuple[str, ...], identity=str) -> list[tuple[str, str]]:
    """(what it locks, the researcher's words) of each of ``rules`` on ``stage``'s length, in
    any constraint form: its ``duration_ps`` or ``steps`` where the lock binds it as the file
    check does (``simulation.bound_locks``); and a run-length key among ``keys`` (the
    engine's, compared by the ``identity`` its catalog reads a spelling as) decided on the
    stage, on ``*``, or on a target that names one of ``files``, the parameter files its run
    reads (``Lineage.names``)."""
    from myrmidon.core.simulation import bound_locks

    out = [(f"{stage}.{field}", said) for field, _, said in bound_locks(spec, rules, stage)
           if field in ("duration_ps", "steps")]
    lengths = {identity(key) for key in keys}
    for rule in rules:
        named = rule.target in ("*", stage) or any(lin.names(rule.target, path, sha)
                                                   for path, sha, _ in files)
        out += [(f"{key} on {rule.target}", rule.said) for key in rule.keys
                if named and identity(key) in lengths]
    return out


def _decided(lin: Lineage, ws, target: str, key: str, tool: str, params: dict,
             resources: dict, backend: str, files: list[tuple[str, str, str]]):
    """(where, the value written there, what keeps it from being read) for each place a
    decision on ``target`` reads ``key``: this call's parameters (a tool target), its
    booking (a backend target), the parameter files it runs on (an input set target, the
    stage a file was written for, or ``*`` for all of them)."""
    from myrmidon.core import contracts
    from myrmidon.core.artifacts import sha256_cached

    # Existing mandates may carry a version suffix accepted by older validation.
    booking = target if target == backend else target.partition("@")[0]
    # a key the call or its booking cannot hold is no reading of it (mandate_write says so)
    if key in params and target in (tool, "*"):
        yield tool, str(params[key]), ""
    if key in resources and (target == "*" or booking in (backend, backend_family(backend))):
        yield f"the {backend} booking", str(resources[key]), ""
    if target == tool or booking in (backend, *BACKEND_CHOICES):
        return
    for path, sha, kind in files:
        if not lin.names(target, path, sha):
            continue  # another set's; a file no set is known for is _unattributed's
        file = ws.resolve(path)
        try:
            if sha256_cached(file) != sha:
                yield path, None, ("changed since the run input was built from it: build "
                                   "the run input again from the file as it is")
                continue
            value = contracts.lookup(kind, file, key)
        except (OSError, ValueError):
            yield path, None, "cannot be read"
            continue
        yield path, value, ""


def _unattributed(lin: Lineage, ws, spec, mandate, tool: str, backend: str,
                  files: list[tuple[str, str, str]]) -> list:
    """A parameter file no input set is known for, held to the decisions aimed at sets: a
    key it sets must meet at least one of the constraints decided for that key, since the
    file may be any stage's; two stages' decisions on one key never contradict it. One
    whose bytes changed since the run input was built from it cannot be read as it was, and
    is passed over."""
    from myrmidon.core import contracts
    from myrmidon.core.artifacts import sha256_cached
    from myrmidon.core.validation import Precondition

    aimed = [d for d in mandate.locks if d.target not in ("*", tool, backend)
             and d.target.partition("@")[0] not in (backend, *BACKEND_CHOICES)]
    findings = []
    for path, sha, kind in files:
        stage = spec.stage(lin.stage_of(path, sha)) if spec is not None else None
        if not aimed or lin.rendered_from(path, sha) or (stage and stage.seed
                                                         and stage.seed.compiled):
            continue
        file = ws.resolve(path)
        try:
            if sha256_cached(file) != sha:
                continue
            for key in dict.fromkeys(k for d in aimed for k in d.keys):
                value = contracts.lookup(kind, file, key)
                deciding = [d for d in aimed if key in d.keys]
                if value is None or any(satisfies(value, d.keys[key]) for d in deciding):
                    continue
                said = "; ".join(f"\"{d.said}\" ({_said(d.keys[key])})" for d in deciding)
                findings.append(Precondition(
                    id="MANDATE_DECISION",
                    message=f"{path} has {key} = {value}, which none of the researcher's "
                    f"decisions on it allows: {said}",
                    suggestion=f"set {key} to a value decided; to change the decision, "
                    + REVISION))
        except (OSError, ValueError):
            continue
    return findings


def atom_descent(ws, sha: str, origin: str) -> str:
    """How the atoms of the file whose bytes hash to ``sha`` stand to those of the file
    whose bytes hash to ``origin`` (a manifest's structure), by the layouts the ledger's
    calls recorded (core/contracts.py ``layout_records``): ``same`` through a chain of
    preserving records, ``mapped`` when a mapping on the way must translate them,
    ``unresolved`` when nothing recorded establishes it, however many atoms the two hold. A
    call's declaration is read as it was recorded then, never by what its tool declares
    now."""
    from myrmidon.core.contracts import AtomMapping

    records: dict[str, list[tuple]] = {}
    for ev in ws.ledger.events():
        if ev.ok:
            for rec in ev.layouts:
                records.setdefault(rec["sha256"], []).append((rec, {i.sha256 for i in ev.inputs}))

    def down(at: str, seen: frozenset[str]) -> str:
        if at == origin:
            return "same"
        found = "unresolved"
        for rec, inputs in records.get(at, ()):
            if rec["relation"] == "preserves" and rec["source_sha256"] not in seen:
                below = down(rec["source_sha256"], seen | {at})
                if below != "unresolved":
                    return below
            elif rec["relation"] == "mapped":
                try:
                    mapping = AtomMapping.read(ws.resolve(rec["mapping"]), rec["mapping_sha256"])
                except (OSError, ValueError, KeyError):
                    continue
                source = mapping.source.sha256
                if (source in inputs and source not in seen
                        and any(t.target.sha256 == at for t in mapping.targets)
                        and down(source, seen | {at}) != "unresolved"):
                    found = "mapped"
        return found

    return down(sha, frozenset())
