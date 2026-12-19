"""What a stage's run produced, read from the ledger.

A stage runs as one segment, or as several when a run stopped at its walltime is continued
or a finished one is extended. A :class:`StageRun` is one run of a stage as the ledger holds
it, named by the submission it started with (``<stage>@<event>``; the latest collected run
unless one is named): its segments in order, each with what it was submitted on and what it
wrote, and the file of a role (:data:`ROLES`) that run left, held to the bytes the ledger
recorded. Which files a role names is the engines' to declare. It holds facts and writes
nothing; one file for a role over every segment is analysis/segments.py's.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

from myrmidon.core.artifacts import ArtifactRef, sha256_file
from myrmidon.core.lineage import collection_chains, named_stage, stage_left, stage_run

#: a role of a run -> (where it stands: what the run wrote or what it was submitted on, the
#: roles the ledger records it under in the order they are read, the suffix preferred among
#: several); the engines declare them (:func:`declare_role`), and a role none declares is
#: the ledger's own
ROLES: dict[str, tuple[str, tuple[str, ...], str]] = {}


def declare_role(role: str, where: str, recorded: tuple[str, ...], prefer: str = "") -> None:
    """Say which files of a run are its ``role``: among what it wrote (``outputs``) or was
    submitted on (``inputs``), under the ledger roles ``recorded``, the one ending in
    ``prefer`` first."""
    ROLES[role] = (where, recorded, prefer)


#: the run of a stage a collection no submission names belongs to
UNRECORDED = "unrecorded"


class StageRunError(ValueError):
    """Why a stage's run, or a file of it, cannot be read: its message is the refusal."""


class StageAttemptError(StageRunError):
    """The tracked job cannot establish the requested attempt's identity."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class TrackedAttempt:
    record: object
    stage: str
    submission: str
    cwd: Path
    collection_event: str = ""
    started_ns: int | None = None
    inputs: tuple[ArtifactRef, ...] = ()
    preparation: tuple[str, ...] = ()


# The executor owns the tracked attempts. Analysis uses the read-only lookup without
# acquiring a scheduler or depending on storage and execution internals.
_attempt_lookup = None


def register_attempt_lookup(lookup) -> None:
    global _attempt_lookup
    _attempt_lookup = lookup


def tracked_attempt(ws, *, job_id: str = "", stage: str = "", verify: bool = False
                    ) -> TrackedAttempt | None:
    if _attempt_lookup is None:
        return None
    return _attempt_lookup(ws, job_id=job_id, stage=stage, verify=verify)


@dataclass(frozen=True)
class Segment:
    """One submission of a stage and what its run wrote."""

    submission: str  # the event of the call that submitted it; "" where none names the stage
    outputs: tuple = ()
    inputs: tuple = ()
    collection: str = ""  # the event that records these output bytes
    staged: tuple[ArtifactRef, ...] = ()  # files the submission placed beside the run

    def file(self, role: str) -> ArtifactRef | None:
        """The file of ``role`` this segment holds, as the ledger recorded it; None when it
        holds none. A role :data:`ROLES` does not name is the ledger's own."""
        where, recorded, suffix = ROLES.get(role, ("outputs", (role,), ""))
        held = self.outputs if where == "outputs" else self.inputs
        if role == "run_input":
            # The launch may copy or extend the prepared input. Older submissions
            # can record only the preparation path. Choose by evidence before verification.
            held = self.staged + self.inputs
        for name in recorded:  # a submission's input sits under its parameter: <param>.<kind>
            found = [a for a in held if a.role.split(".")[-1] == name]
            if found:
                return next((a for a in found if suffix and a.path.endswith(suffix)), found[0])
        return None


@dataclass(frozen=True)
class StageRun:
    """A run of a stage: its segments, oldest first, and which run it is."""

    stage: str
    root: Path
    segments: tuple[Segment, ...]
    #: how many collected runs of the stage there are, a continued one counted once
    runs: int = 1

    #: ``<stage>@<root submission>``: which run of the stage this is, whatever came after
    run_id: str = ""
    #: "failed" when the run's last collection did not succeed
    status: Literal["collected", "failed"] = "collected"
    #: the event of the submission the run started with ("" where none names the stage)
    root_submission: str = ""

    @classmethod
    def of(cls, ws, stage: str) -> StageRun:
        """The latest collected run of ``stage``; StageRunError when none was collected."""
        return cls.resolve(ws, stage=stage)

    @classmethod
    def select_segment(cls, ws, stage: str = "", run: str = "", segment: str = "") -> StageRun:
        """One collected segment, pinned to its collection; names must describe one source."""
        named = run.rpartition("@")[0]
        if stage and named and stage != named:
            raise StageRunError(f"run {run} does not belong to stage {stage}")
        if segment and not run:
            candidates = cls.all(ws, stage, include_failed=True)
            found = next((r for r in candidates
                          if any(s.submission == segment for s in r.segments)), None)
            if found is None:
                available = [s.submission for r in candidates for s in r.segments]
                raise StageRunError(f"no segment {segment}; available: {available}")
        else:
            found = cls.resolve(ws, stage=stage, run=run)
        selected = next((s for s in found.segments if s.submission == segment), None) \
            if segment else found.segments[-1]
        if selected is None or not selected.collection:
            raise StageRunError(f"no recorded segment {segment!r} in {found.run_id}; available: "
                                f"{[s.submission for s in found.segments]}")
        event = next(e for e in ws.ledger.events() if e.event_id == selected.collection)
        return replace(found, segments=(selected,), status="collected" if event.ok else "failed")

    @classmethod
    def resolve(cls, ws, stage: str = "", run: str = "") -> StageRun:
        """The run ``run`` names (``<stage>@<event>`` or ``<event>``, the submission it
        started with): that run's segments and nothing after it, however it ended. With
        ``stage`` alone, the stage's latest collected run. StageRunError when nothing
        matches, naming the runs there are."""
        if run:
            named, _, event = run.rpartition("@")
            stage = named or stage
            if event == UNRECORDED and stage:
                return cls.resolve(ws, stage=stage)
            runs = cls.all(ws, stage or None, include_failed=True)
            found = [r for r in runs if r.root_submission == event]
            if not found:
                raise StageRunError(f"no run {run}: the runs are "
                                    + (", ".join(r.run_id for r in runs) or "none"))
            return found[0]
        if not stage:
            raise StageRunError("name a stage or a run")
        recorded = stage_run(ws, stage)
        if recorded is None:
            raise StageRunError(f"no run of stage {stage} has been collected: stage_prepare "
                                f"stage={stage}, stage_run it, collect it")
        outputs, inputs, runs = recorded
        named = cls.all(ws, stage)
        if not named:  # collected, though no submission names the stage
            return cls(stage=stage, root=Path(ws.root), runs=runs,
                       segments=(Segment("", tuple(outputs), tuple(inputs)),),
                       run_id=f"{stage}@{UNRECORDED}")
        return replace(named[-1], runs=runs)

    @classmethod
    def all(cls, ws, stage: str | None = None, include_failed: bool = False
            ) -> list[StageRun]:
        """Every run of ``stage`` (of every stage, unset), oldest first: a fresh submission
        starts a run, its continuations extend it. A run's segments are those up to its last
        that succeeded; with ``include_failed``, every segment it has, the ones that failed
        too, and a run none of whose segments succeeded is listed as well."""
        events = list(ws.ledger.events())
        order = {ev.event_id: n for n, ev in enumerate(events)}
        stages = [stage] if stage else list(dict.fromkeys(
            s for ev in events if ev.kind == "call" and (s := named_stage(ev))))
        found = []
        for name in stages:
            for chain in collection_chains(events, name):
                segments = list(chain.values())
                status = "collected" if segments[-1][1].ok else "failed"
                kept = list(segments)
                while kept and not kept[-1][1].ok:
                    kept.pop()
                if not kept and not include_failed:
                    continue
                root = next(iter(chain))
                found.append(cls(
                    stage=name, root=Path(ws.root),
                    segments=tuple(Segment(sub.event_id, tuple(ev.outputs), tuple(sub.inputs),
                                           ev.event_id, staged=tuple(sub.outputs))
                                   for sub, ev in (segments if include_failed else kept)),
                    run_id=f"{name}@{root}", status=status, root_submission=root))
        return sorted(found, key=lambda r: order.get(r.root_submission, -1))

    @classmethod
    def input_for(cls, ws, output: Path, role: str) -> ArtifactRef:
        """An unchanged input of the run that wrote these output bytes; ambiguity refuses."""
        from myrmidon.core.lineage import lineage

        lin = lineage(ws)
        candidates = {}
        for event in lin.writers.get(sha256_file(output), ()):
            if event.event_id not in lin.submissions:
                continue
            segment = Segment(event.event_id, inputs=tuple(event.inputs))
            sources = [event]
            run_input = segment.file("run_input")
            if run_input is not None and role != "run_input":
                sources += [writer for writer in lin.writers.get(run_input.sha256, ())
                            if writer.event_id not in lin.submissions]
            for source in sources:
                inputs = Segment(source.event_id, inputs=tuple(source.inputs),
                                 staged=tuple(source.outputs) if source is event else ())
                found = inputs.file(role)
                if found is not None:
                    dependencies = tuple(i for i in source.inputs
                                         if i.role.startswith(found.role + "."))
                    identity = (found.sha256, tuple(sorted(
                        (i.path, i.sha256) for i in dependencies)))
                    candidates[identity] = (event, segment, found, dependencies)
        if len(candidates) != 1:
            raise StageRunError(f"{output}: no unambiguous recorded run input for {role}; "
                                "supply that file explicitly")
        event, segment, found, dependencies = next(iter(candidates.values()))
        run = cls(event.params.get("stage", ""), ws.root, (segment,))
        for dependency in dependencies:
            run.verified(dependency)
        return run.verified(found)

    @classmethod
    def left(cls, ws, stage: str) -> StageRun:
        """The latest run of ``stage`` however it ended, as one segment holding what its
        submission and its collection recorded: a run that failed left a log to read.
        StageRunError when no run of it was collected."""
        left = stage_left(ws, stage)
        if not left:
            raise StageRunError(f"no run of stage {stage} has been collected")
        return cls(stage=stage, root=Path(ws.root),
                   segments=(Segment("", tuple(left), staged=tuple(left)),))

    def read_by(self, run_id: str, event: str, order: dict[str, int]) -> bool:
        """Whether a measurement reads the run as it stands: it states this run
        (``run_id``) and its ``event`` is later in the ledger (``order``: each event's
        place) than the collection of the run's last segment. One taken before the run was
        continued or extended read fewer segments than the run holds."""
        return run_id == self.run_id and (
            order.get(event, -1) > order.get(self.segments[-1].collection, -1))

    def file(self, role: str) -> ArtifactRef | None:
        """The file of ``role`` the run's last segment holds, as recorded; None for none."""
        return self.segments[-1].file(role)

    def files(self, role: str) -> list[ArtifactRef]:
        """Each segment's file of ``role``, oldest first; a file several segments wrote to,
        as a run appended to leaves it, once, as the latest of them recorded it."""
        out: dict[str, ArtifactRef] = {}
        for segment in self.segments:
            found = segment.file(role)
            if found is not None:
                out[found.path] = found
        return list(out.values())

    def verified(self, artifact: ArtifactRef, *, policy=None) -> ArtifactRef:
        """``artifact`` while its file holds the bytes the ledger recorded; StageRunError
        when it is gone or changed since."""
        path = policy.artifact(artifact.path) if policy is not None else self.root / artifact.path
        if not path.is_file() or sha256_file(path) != artifact.sha256:
            raise StageRunError(f"{artifact.path}, which the run of stage {self.stage} wrote, "
                                "is gone or changed since")
        return artifact

    def artifact(self, role: str, *, policy=None) -> ArtifactRef:
        """The file of ``role`` the run left, unchanged since; StageRunError when the run
        holds none or its bytes are not the ledger's."""
        found = self.file(role)
        if found is None:
            raise StageRunError(f"the run of stage {self.stage} left no {role}")
        return self.verified(found, policy=policy)
