"""What a stage's run produced, read from the ledger.

A stage runs as one segment, or as several when a run stopped at its walltime is continued
or a finished one is extended. A :class:`StageRun` is the latest collected run of a stage as
the ledger holds it: its segments in order, each with what it was submitted on and what it
wrote, and the file of a role (:data:`ROLES`) that run left, held to the bytes the ledger
recorded. Which files a role names is the engines' to declare. It holds facts and writes
nothing; one file for a role over every segment is analysis/segments.py's.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from myrmidon.core.artifacts import ArtifactRef, sha256_file
from myrmidon.core.lineage import stage_left, stage_run, stage_segments
from myrmidon.core.mandate import read_mandate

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


class StageRunError(ValueError):
    """Why a stage's run, or a file of it, cannot be read: its message is the refusal."""


@dataclass(frozen=True)
class Frames:
    """How many frames a run holds, and the time between two of them."""

    count: int
    spacing_ps: float

    @classmethod
    def over(cls, length_ps: float | None, spacing_ps: float | None) -> Frames | None:
        """The frames a run of ``length_ps`` writes at one every ``spacing_ps``: one at the
        start and one each whole interval. None where either is unknown."""
        if not length_ps or not spacing_ps:
            return None
        return cls(count=int(length_ps / spacing_ps + 1e-9) + 1, spacing_ps=spacing_ps)


@dataclass(frozen=True)
class Segment:
    """One submission of a stage and what its run wrote."""

    submission: str  # the event of the call that submitted it; "" where none names the stage
    outputs: tuple = ()
    inputs: tuple = ()
    params: dict = field(default_factory=dict)

    def file(self, role: str) -> ArtifactRef | None:
        """The file of ``role`` this segment holds, as the ledger recorded it; None when it
        holds none. A role :data:`ROLES` does not name is the ledger's own."""
        where, recorded, suffix = ROLES.get(role, ("outputs", (role,), ""))
        held = self.outputs if where == "outputs" else self.inputs
        for name in recorded:  # a submission's input sits under its parameter: <param>.<kind>
            found = [a for a in held if a.role.split(".")[-1] == name]
            if found:
                return next((a for a in found if suffix and a.path.endswith(suffix)), found[0])
        return None


@dataclass(frozen=True)
class StageRun:
    """The latest run of a stage: its segments, oldest first."""

    stage: str
    root: Path
    segments: tuple[Segment, ...]
    #: how many collected runs of the stage there are, a continued one counted once
    runs: int = 1
    #: the length and the sampling interval the mandate states of the stage, where it does
    length_ps: float | None = None
    sampling_ps: float | None = None

    @classmethod
    def of(cls, ws, stage: str) -> StageRun:
        """The latest collected run of ``stage``; StageRunError when none was collected."""
        run = stage_run(ws, stage)
        if run is None:
            raise StageRunError(f"no run of stage {stage} has been collected: stage_prepare "
                                f"stage={stage}, stage_run it, collect it")
        outputs, inputs, runs = run
        segments = tuple(Segment(sub.event_id, tuple(written), tuple(read), dict(sub.params))
                         for sub, written, read in stage_segments(ws, stage))
        return cls._stated(ws, stage, segments or (Segment("", tuple(outputs), tuple(inputs)),),
                           runs)

    @classmethod
    def left(cls, ws, stage: str) -> StageRun:
        """The latest run of ``stage`` however it ended, as one segment holding what its
        submission and its collection recorded: a run that failed left a log to read.
        StageRunError when no run of it was collected."""
        left = stage_left(ws, stage)
        if not left:
            raise StageRunError(f"no run of stage {stage} has been collected")
        return cls._stated(ws, stage, (Segment("", tuple(left)),), 1)

    @classmethod
    def _stated(cls, ws, stage: str, segments: tuple[Segment, ...], runs: int) -> StageRun:
        mandate = read_mandate(ws)
        stated = mandate.method.stage(stage) if mandate is not None else None
        return cls(stage=stage, root=Path(ws.root), segments=segments, runs=runs,
                   length_ps=stated.duration_ps if stated is not None else None,
                   sampling_ps=stated.sampling_ps if stated is not None else None)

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

    def verified(self, artifact: ArtifactRef) -> ArtifactRef:
        """``artifact`` while its file holds the bytes the ledger recorded; StageRunError
        when it is gone or changed since."""
        path = self.root / artifact.path
        if not path.is_file() or sha256_file(path) != artifact.sha256:
            raise StageRunError(f"{artifact.path}, which the run of stage {self.stage} wrote, "
                                "is gone or changed since")
        return artifact

    def artifact(self, role: str) -> ArtifactRef:
        """The file of ``role`` the run left, unchanged since; StageRunError when the run
        holds none or its bytes are not the ledger's."""
        found = self.file(role)
        if found is None:
            raise StageRunError(f"the run of stage {self.stage} left no {role}")
        return self.verified(found)

    @property
    def frames(self) -> Frames | None:
        """The frames the run holds where the mandate states the stage's length and its
        sampling interval: one at the start and one each interval, over the length and
        every extension a segment was submitted with. None where either is unstated."""
        if not self.length_ps:
            return None
        return Frames.over(self.length_ps + sum(float(s.params.get("extend_ps") or 0)
                                                for s in self.segments), self.sampling_ps)
