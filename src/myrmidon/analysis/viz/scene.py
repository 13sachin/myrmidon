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
from myrmidon.core.artifacts import sha256_cached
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
    computed from. A script writes one through its study view (``save_atom_vectors``)."""

    quantity: str
    unit: str
    atoms: list[int]
    vectors: list[tuple[float, float, float]]
    #: the files the vectors were computed from -> the SHA-256 each had then
    sources: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _one_vector_an_atom(self):
        if len(self.atoms) != len(self.vectors) or any(a < 1 for a in self.atoms):
            raise ValueError(f"{len(self.vectors)} vectors for {len(self.atoms)} atoms, or an "
                             "ordinal below 1")
        return self


def read_atom_vectors(root: Path, path: Path, n_atoms: int | None = None) -> AtomVectorManifest:
    """The atom vectors ``path`` holds, while they can be drawn on a system of ``n_atoms``
    as what they say they are: every ordinal within it, and every file they cite under
    ``root`` still the bytes cited. ValueError with the reason otherwise."""
    try:
        held = AtomVectorManifest.model_validate_json(path.read_text())
    except OSError as exc:
        raise ValueError(f"{path.name} cannot be read: {exc.strerror}") from exc
    if n_atoms is not None and held.atoms and max(held.atoms) > n_atoms:
        raise ValueError(f"atom {max(held.atoms)} is outside the scene's {n_atoms} atoms")
    changed = [name for name, sha in held.sources.items()
               if not (root / name).is_file() or sha256_cached(root / name) != sha]
    if changed:
        raise ValueError(f"cited file(s) gone or changed since: {', '.join(changed)}")
    return held


class VectorOverlay(BaseModel):
    """Atom vectors drawn as arrows: the file read, and the length an arrow of one unit
    has. ``id`` is the model a renderer that keeps a session holds them as, "" for none."""

    id: str = ""
    path: str
    sha256: str
    angstrom_per_unit: float = 1.0


DensityStyle = Literal["mesh", "surface"]


class VolumeOverlay(BaseModel):
    """A volumetric grid or density map drawn at ``isovalues`` (a density map's contour
    level: the one asked, else the one the viewer chose), as a mesh or a see-through
    surface, moved by ``density_shift_nm`` and shown only within ``density_zone_angstrom``
    of the focus; ``id`` as an atom vector overlay's."""

    id: str = ""
    path: str
    sha256: str
    isovalues: list[float] = Field(default_factory=list)
    density_style: DensityStyle = "mesh"
    density_shift_nm: tuple[float, float, float] | None = None
    density_zone_angstrom: float | None = None


class SceneRevision(BaseModel):
    scene_id: str
    revision: int = 0
    parent_revision: int | None = None
    backend: str
    n_atoms: int = 0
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
