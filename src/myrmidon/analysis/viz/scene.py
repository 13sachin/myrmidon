"""What a viewer holds, as a chain of immutable revisions: the models loaded, how they were
superposed, the views, the overlays, and whether every command that shaped it was one the
harness compiled.

    viz_open ──► revision 0 (verified)
    viz_command ──► revision n+1 of the latest
        ├─ expected_revision names another than the latest ──► VIZ_SCENE_REVISION_STALE
        └─ raw commands, all or the prefix that ran before one failed ──► verified=False

A revision is one ``.scene.json`` beside the images drawn from it, never rewritten.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from myrmidon.analysis.viz.camera import CameraPose
from myrmidon.core.artifacts import ArtifactRef
from myrmidon.core.observation import Observation, failed

_NAMED = re.compile(r"^scene_(\d+)\.r(\d+)\.scene\.json$")


class ModelEntry(BaseModel):
    """One coordinate file as the viewer holds it: ``id`` is the viewer's own (a ChimeraX
    model id, a VMD molecule id), read back from it, never counted."""

    id: str
    path: str
    sha256: str
    ensemble: Literal["primary", "compare"] = "primary"
    #: the run and frame the coordinates are, for a frame of a stage's trajectory
    source: str = ""
    frame: int | None = None
    time_ps: float | None = None


class AtomVectorManifest(BaseModel):
    """A vector on each of some atoms (a force residual, a displacement, a dipole): 1-based
    atom ordinals of the system, one vector each in ``unit``, and the files they were
    computed from."""

    quantity: str
    unit: str
    atoms: list[int]
    vectors: list[tuple[float, float, float]]
    inputs: list[ArtifactRef] = Field(default_factory=list)

    @model_validator(mode="after")
    def _one_vector_an_atom(self):
        if len(self.atoms) != len(self.vectors) or any(a < 1 for a in self.atoms):
            raise ValueError(f"{len(self.vectors)} vectors for {len(self.atoms)} atoms, or an "
                             "ordinal below 1")
        return self


class VectorOverlay(BaseModel):
    """Atom vectors drawn as arrows: the file read, and the length an arrow of one unit has."""

    path: str
    sha256: str
    angstrom_per_unit: float = 1.0


class VolumeOverlay(BaseModel):
    """A volumetric grid drawn as transparent surfaces at ``isovalues``."""

    path: str
    sha256: str
    isovalues: list[float] = Field(default_factory=list)


class SceneRevision(BaseModel):
    scene_id: str
    revision: int = 0
    parent_revision: int | None = None
    backend: str
    models: list[ModelEntry] = Field(default_factory=list)
    #: how the models were superposed: by the harness on a selection, by the viewer, not at all
    alignment: Literal["kabsch", "matchmaker", "none"] = "none"
    #: the selections the scene was built on -> their 1-based atom spans
    spans: dict[str, list[tuple[int, int]]] = Field(default_factory=dict)
    #: the table of the system's covalent bonds the viewer was given, "" when it drew its own
    bonds: str = ""
    #: residues with an atom this close to the focus are drawn as sticks around it
    shell_angstrom: float = 4.5
    poses: list[CameraPose] = Field(default_factory=list)
    vectors: VectorOverlay | None = None
    volume: VolumeOverlay | None = None
    preset: str = ""
    #: every raw command that has run on the scene, in order
    commands: list[str] = Field(default_factory=list)
    #: every command that shaped the scene was compiled by the harness from typed fields
    verified: bool = True

    def amended(self, *, commands: list[str] | None = None, **changes) -> SceneRevision:
        """The revision after this one. Raw ``commands`` — a whole batch, or the prefix of
        one that ran before a command failed — leave it and every revision after it
        unverified: what they did to the viewer is theirs to say, not the harness's."""
        return self.model_copy(update={
            **changes, "revision": self.revision + 1, "parent_revision": self.revision,
            "commands": [*self.commands, *(commands or [])],
            "verified": self.verified and not commands})

    def written(self, directory: Path) -> Path:
        """This revision as its own file in ``directory``; one already there is kept
        (FileExistsError)."""
        path = directory / f"{self.scene_id}.r{self.revision}.scene.json"
        with path.open("x") as handle:
            handle.write(self.model_dump_json(indent=1))
        return path

    def conflict(self, expected: int | None) -> Observation | None:
        """The refusal of a change made against another revision than this, the latest:
        None when ``expected`` is unset or names it."""
        if expected is None or expected == self.revision:
            return None
        return failed(
            "VIZ_SCENE_REVISION_STALE", f"scene {self.scene_id} is at revision "
            f"{self.revision}, not {expected}: it changed since that one was looked at",
            f"look at revision {self.revision}, then set expected_revision={self.revision}",
            scene=self.model_dump(mode="json", include={
                "scene_id", "revision", "parent_revision", "backend", "verified", "preset"}))


def new_scene_id(directory: Path) -> str:
    seen = [int(m.group(1)) for p in directory.glob("scene_*.scene.json")
            if (m := _NAMED.match(p.name))]
    return f"scene_{max(seen, default=0) + 1:03d}"


def latest_scene(directory: Path) -> SceneRevision | None:
    """The latest revision of the scene opened last in ``directory``; None when none was."""
    named = [(int(m.group(1)), int(m.group(2)), p) for p in directory.glob("scene_*.scene.json")
             if (m := _NAMED.match(p.name))]
    return SceneRevision.model_validate_json(max(named)[2].read_text()) if named else None
