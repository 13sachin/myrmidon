"""A system's manifest: the identity of every atom an engine reads, published once by the
engine that reads the system's files, and the one thing a reference to a part of the system
is resolved against.

    files (topology, structure, what they include) + interpretation context
      ──► engine adapter ──► Manifest
            atoms        1-based ordinals, laid out by components over molecule templates
            components   one per molecule copy; a repeated population (water, ions) as one
                         range of copies, each copy still addressable
            groups       named unions of component ids
            index_groups named sets of atoms that are no union of components (a researcher's
                         own index group), as 1-based inclusive spans
            capabilities what the engine can switch on, each verified under its context
            files        every input a published fact was derived from, with its SHA-256
      ──► digest: SHA-256 of the canonical payload, the identity a study pins

The kernel knows no engine: a capability is keyed in its engine's namespace and its
content is the engine's to state.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from myrmidon.core.validation import Finding

#: the manifest's schema; a manifest of another is produced again, never read
SCHEMA = 1

Status = Literal["resolved", "unresolved"]


def spans(atoms) -> list[tuple[int, int]]:
    """1-based inclusive (first, last) runs of a set of atom ordinals, in order."""
    out: list[tuple[int, int]] = []
    for a in sorted(set(atoms)):
        if out and a == out[-1][1] + 1:
            out[-1] = (out[-1][0], a)
        else:
            out.append((a, a))
    return out


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class FileRead(_Model):
    """One input a published fact was derived from: ``sha256`` None when it was named and
    not found, so a later read finds it and produces again."""

    role: str
    path: str
    sha256: str | None = None


class Context(_Model):
    """How the engine was told to read the files: the switches its preprocessor sees and
    where it looks for included files. An empty context is a stated default, not a proof
    that no switch is wanted."""

    defines: list[str] = Field(default_factory=list)
    include_paths: list[str] = Field(default_factory=list)


class TemplateAtom(_Model):
    name: str
    resname: str
    resnr: int | str  # as the molecule's own definition numbers its residues
    charge: float | None = None
    element: str | None = None
    atom_type: str | None = None


class ResidueLabel(_Model):
    """One residue of a component: where it starts in the component's template, the number
    the structure file gives it, and the deposit's label for it when correspondence with
    the deposit is established (``A:HIS57``, an insertion code kept: ``A:GLY100A``)."""

    offset: int  # 0-based index of its first atom within the copy
    resname: str
    number: int | None = None
    label: str | None = None


class Component(_Model):
    """One copy of a molecule, or a population of identical consecutive copies (``copies``
    > 1, each addressable as ``<molecule>#<n>``). ``kind`` describes; membership is the
    ordinal range alone."""

    id: str
    molecule: str
    kind: str
    index: int  # 1-based, counted over every copy of the molecule in the system
    copies: int = 1
    start: int  # the first atom's ordinal
    atoms_per_copy: int
    #: per copy, from the topology's partial charges; None when unresolved
    charge: float | None = None
    #: element counts per copy; None when any atom is unknown
    elements: dict[str, int] | None = None
    residues: list[ResidueLabel] = Field(default_factory=list)
    chain: str = Field(default="", exclude_if=lambda v: not v)

    @property
    def end(self) -> int:
        """The last atom's ordinal."""
        return self.start + self.copies * self.atoms_per_copy - 1

    def span_of(self, n: int) -> tuple[int, int]:
        """(first, last) ordinal of copy ``n`` of the molecule, which this entry holds."""
        first = self.start + (n - self.index) * self.atoms_per_copy
        return first, first + self.atoms_per_copy - 1


class Coverage(_Model):
    """The atoms a capability acts on in one molecule: indices within a copy, 1-based, and
    the parameters it applies to each, as the engine wrote them; the components (copies)
    it reaches."""

    molecule: str
    atoms: list[int]
    parameters: list[list[str]] = Field(default_factory=list)
    components: list[str] = Field(default_factory=list)


class Capability(_Model):
    """What the engine does when a context switches it on, read from the engine's own
    preprocessing of exactly that context."""

    context: Context
    status: Status = "resolved"
    coverage: list[Coverage] = Field(default_factory=list)
    value: str = ""  # for a capability that is a value (a force field), not coverage
    finding: str = ""


class Correspondence(_Model):
    """Whether one source of identity agrees with the topology's atoms, ordinal by
    ordinal: ``absent`` when the source is not there to check."""

    status: Literal["verified", "unresolved", "absent"]
    finding: str = ""
    details: dict = Field(default_factory=dict)


class BoxGeometry(_Model):
    """The periodic cell's shape and vector lengths; unknown when it cannot be read."""

    shape: Literal["unknown", "cubic", "rectangular", "triclinic"] = "unknown"
    lengths_nm: list[float] = Field(default_factory=list)


class SolventReplacement(_Model):
    """Fresh solvent beside solute atoms whose correspondence is a recorded mapping."""

    mapping: FileRead
    equilibrated: bool = False


class Manifest(_Model):
    schema_version: int = SCHEMA
    #: extractor -> version, engine -> version
    producer: dict[str, str] = Field(default_factory=dict)
    status: Status = "resolved"
    #: what kept a fact unresolved, in the engine's words where it gave them
    findings: list[str | Finding] = Field(default_factory=list)
    context: Context = Field(default_factory=Context)
    files: list[FileRead] = Field(default_factory=list)
    # Transient preprocessor evidence for the map, outside the manifest payload.
    inactive_includes: list[int] = Field(default_factory=list, exclude=True)
    #: whether the files listed are exactly the ones the engine read under the context
    closure_verified: bool = False
    solvent_replacement: SolventReplacement | None = None
    atom_mappings: list[FileRead] = Field(default_factory=list, exclude_if=lambda v: not v)
    box: BoxGeometry = Field(default_factory=BoxGeometry)
    n_atoms: int = 0
    templates: dict[str, list[TemplateAtom]] = Field(default_factory=dict)
    components: list[Component] = Field(default_factory=list)
    groups: dict[str, list[str]] = Field(default_factory=dict)
    #: name -> 1-based inclusive (first, last) spans of a named set of atoms no union of
    #: components covers exactly
    index_groups: dict[str, list[tuple[int, int]]] = Field(default_factory=dict)
    correspondence: dict[str, Correspondence] = Field(default_factory=dict)
    #: ``<engine>:<name>`` -> what it does
    capabilities: dict[str, Capability] = Field(default_factory=dict)
    digest: str = ""

    @field_validator("findings", mode="before")
    @classmethod
    def read_findings(cls, values):
        return [Finding.read(v) if isinstance(v, dict) else v for v in values]

    def payload_digest(self) -> str:
        """SHA-256 of the canonical payload, its own digest left out."""
        body = self.model_dump(mode="json", exclude={"digest"})
        return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":"))
                              .encode()).hexdigest()

    def sealed(self) -> Manifest:
        return self.model_copy(update={"digest": self.payload_digest()})

    def component(self, cid: str) -> tuple[Component, int] | None:
        """(the entry holding the copy ``cid`` names, its copy number); None when no entry
        does. An id is ``<molecule>#<n>``."""
        molecule, _, n = cid.rpartition("#")
        if not molecule or not n.isdigit():
            return None
        for comp in self.components:
            if comp.molecule == molecule and comp.index <= int(n) < comp.index + comp.copies:
                return comp, int(n)
        return None

    def atom(self, ordinal: int) -> tuple[str, TemplateAtom] | None:
        """(the component id, its template atom) of one ordinal; None outside the system."""
        for comp in self.components:
            if comp.start <= ordinal <= comp.end:
                n, index = divmod(ordinal - comp.start, comp.atoms_per_copy)
                return f"{comp.molecule}#{comp.index + n}", self.templates[comp.molecule][index]
        return None

    def view(self) -> dict:
        """What an observation shows of it: each component with its kind, atoms and charge,
        the groups, each index group's atom count, what each capability covers and under
        which context, and whether each source of identity agrees."""
        def comp(c: Component) -> dict:
            row = {"id": c.id, "kind": c.kind, "atoms": c.copies * c.atoms_per_copy,
                   "charge": c.charge if c.charge is not None else "unresolved"}
            if c.copies > 1:
                row["copies"] = c.copies
            return row

        return {
            "digest": self.digest, "status": self.status, "atoms": self.n_atoms,
            "context": self.context.model_dump(),
            "box": self.box.model_dump(),
            **({"solvent_replacement": self.solvent_replacement.model_dump(exclude={"mapping"})}
               if self.solvent_replacement else {}),
            "components": [comp(c) for c in self.components],
            "groups": self.groups,
            **({"index_groups": {name: sum(b - a + 1 for a, b in runs)
                                 for name, runs in self.index_groups.items()}}
               if self.index_groups else {}),
            "coverage": {key: {"status": cap.status, "defines": cap.context.defines,
                               **({"atoms": {cov.molecule: len(cov.atoms)
                                             for cov in cap.coverage}} if cap.coverage else {}),
                               **({"value": cap.value} if cap.value else {}),
                               **({"finding": cap.finding} if cap.finding else {})}
                         for key, cap in self.capabilities.items()},
            "correspondence": {k: v.status for k, v in self.correspondence.items()},
            "correspondence_details": {k: v.details for k, v in self.correspondence.items()
                                       if v.details},
            **({"findings": [f.model_dump(mode="json") if isinstance(f, Finding) else f
                             for f in self.findings]} if self.findings else {}),
        }


class Within(_Model):
    """Atoms within a distance of a reference, measured once on one frame of a hashed
    coordinate file: periodic under the frame's box (minimum image), else directly;
    ``residues`` takes in every atom of a residue one of whose atoms qualifies."""

    of: str
    distance_nm: float = Field(gt=0)
    coordinates: str
    frame: int | None = None
    periodic: bool = True
    include: Literal["atoms", "residues"] = "atoms"


class SelectionDefinition(_Model):
    """A scientific subset, stated as intent: the atoms of ``of`` (a component, a group or
    another selection), narrowed to ``residues`` as ``numbering`` numbers them (the
    structure's numbers, ``57`` or ``50-60``; or the deposit's labels, ``A:HIS57``,
    ``A:57``, an insertion code kept) and to those ``within`` a distance of another."""

    of: str
    residues: list[str] = Field(default_factory=list)
    numbering: Literal["structure", "deposit"] = "structure"
    within: Within | None = None
    atoms: Literal["all", "heavy", "backbone", "ca", "sidechain"] | None = Field(
        default=None, exclude_if=lambda v: v is None)
    names: list[str] = Field(default_factory=list, exclude_if=lambda v: not v)

    @model_validator(mode="before")
    @classmethod
    def label_numbering(cls, value):
        if isinstance(value, dict) and "numbering" not in value and any(
                ":" in r for r in value.get("residues", [])):
            return {**value, "numbering": "deposit"}
        return value


class NamedAtom(_Model):
    """An atom named within a component and optionally a deposited residue; written out in
    full or as ``"<of> [<residue>] <name>"`` (``"protein A:219 O"``, ``"ligand N1"``)."""

    of: str = Field(min_length=1)
    residue: str = ""
    name: str = Field(min_length=1)

    @model_validator(mode="before")
    @classmethod
    def shorthand(cls, value):
        if not isinstance(value, str):
            return value
        words = value.split()
        if len(words) not in (2, 3):
            raise ValueError(f"{value!r}: a named atom is '<of> [<residue>] <name>'")
        return {"of": words[0], "residue": words[1] if len(words) == 3 else "",
                "name": words[-1]}

    def selection(self) -> SelectionDefinition:
        return SelectionDefinition(of=self.of, residues=[self.residue] if self.residue else [],
                                   names=[self.name])

    def words(self) -> str:
        return " ".join(v for v in (self.of, self.residue, self.name) if v)


def selection_key(reference: str | int | SelectionDefinition) -> str:
    """The name of a reference, or a stable key for an inline definition's pinned atoms."""
    if isinstance(reference, str):
        return reference
    if isinstance(reference, int):
        return f"atom:{reference}"
    body = json.dumps(reference.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
    return "selection:" + hashlib.sha256(body.encode()).hexdigest()


class ResolvedSelection(_Model):
    """The atoms a reference or a definition denotes in one manifest: 1-based inclusive
    ordinal spans, how they were derived, the coordinates and frame a distance was measured
    on, and the sum of their topology charges (None when one is unresolved). Its identity
    is the SHA-256 of its canonical serialisation."""

    manifest: str
    reference: str = ""
    definition: SelectionDefinition | None = None
    spans: list[tuple[int, int]]
    derivation: list[dict] = Field(default_factory=list)
    coordinates: dict | None = None
    charge: float | None = None
    findings: list[Finding] = Field(default_factory=list, exclude_if=lambda v: not v)

    def atoms(self) -> list[int]:
        return [i for a, b in self.spans for i in range(a, b + 1)]

    def canonical(self) -> bytes:
        return json.dumps(self.model_dump(mode="json"), sort_keys=True,
                          separators=(",", ":")).encode()

    @property
    def digest(self) -> str:
        return hashlib.sha256(self.canonical()).hexdigest()


def write_atomically(path: Path, manifest: Manifest) -> None:
    """The manifest at ``path``, whole or not at all."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(manifest.model_dump_json(indent=1))
    os.replace(tmp, path)


def read_manifest(path: Path) -> Manifest | None:
    """The manifest at ``path``; None when it is missing, corrupt, of another schema or its
    digest is not its payload's."""
    try:
        found = Manifest.model_validate_json(path.read_text())
    except (OSError, ValueError):
        return None
    if found.schema_version != SCHEMA or found.digest != found.payload_digest():
        return None
    return found


def mapped_manifest(ws, policy, topology, structure, *, pinned: Path | None = None
                    ) -> Manifest | None:
    """Read the sealed atom map references for this pair of recorded files."""
    path = pinned or manifest_location(ws, policy.artifact(topology.path))
    manifest = read_manifest(policy.artifact(str(path)))
    if not manifest or not manifest.atom_mappings:
        return None
    for art in (topology, structure):
        held = FileRead(role=art.role, path=Path(art.path).name, sha256=art.sha256)
        if held not in manifest.files:
            return None
    return manifest


def manifest_location(ws, top: Path) -> Path:
    """Where a topology's manifest lives: beside it (``<topology>.system.json``) when it is
    a file of the study, else in the study's ``system/``, named apart by its directory, so
    a read-only source is never written to."""
    import hashlib

    name = top.name + ".system.json"
    try:
        top.resolve().relative_to(Path(ws.root).resolve())
        inside = True
    except ValueError:
        # No data lost: Path containment fallback; no file data is parsed or discarded.
        inside = False
    if inside and os.access(top.parent, os.W_OK):
        return top.with_name(name)
    where = hashlib.sha256(str(top.parent.resolve()).encode()).hexdigest()[:8]
    return Path(ws.root) / "system" / f"{top.stem}-{where}{top.suffix}.system.json"
