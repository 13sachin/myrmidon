"""Tool contracts: what a tool reads and writes, by artifact kind, and under what
condition.

A kind is the role the ledger records on an artifact (``ArtifactRef.role``): ``structure``,
``topology``, ``mdp``, ``tpr``, ``trajectory``, ``energy``, ``checkpoint``, ``log``,
``index``, ``data``, and those an engine module declares. A
property is a fact about an artifact that decides what a tool downstream gets: an mdp's
``frames`` (coordinates are written) and ``energies``; a tpr inherits its mdp's; a run
writes a trajectory only from a tpr whose ``frames`` holds. A property is read from a file
on disk (``define_kind``: the kind's parser and properties, declared by the engine module
that knows the format).

``check_outputs`` holds a tool that ran to what it declared, against the artifacts it
recorded; the consumed and produced kinds are also the ledger's edges from a run's files to
its inputs. A tool with no contract is not judged.
"""

from __future__ import annotations

import hashlib
from bisect import bisect_left
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, StrictInt, model_validator

from myrmidon.core.artifacts import ArtifactRef
from myrmidon.core.validation import Finding


class AtomSource(BaseModel):
    """The input or intermediate structure supplying a set of atom ordinals."""

    model_config = ConfigDict(extra="forbid")
    source: ArtifactRef
    source_atoms: int = Field(gt=0)
    source_event: str = Field(default="", exclude_if=lambda v: not v)
    supplied: bool = Field(default=False, exclude_if=lambda v: not v)


class AtomRange(BaseModel):
    """Copies of a template, optionally from another input of the same operation."""

    model_config = ConfigDict(extra="forbid")
    source_start: StrictInt | None = Field(gt=0)
    target_start: StrictInt = Field(gt=0)
    count: StrictInt = Field(gt=0)
    source_stride: StrictInt = Field(default=1, gt=0)
    target_stride: StrictInt = Field(default=1, gt=0)
    offsets: tuple[StrictInt, ...] = Field(default=(0,), min_length=1)
    parent: AtomSource | None = Field(default=None, exclude_if=lambda v: v is None)

    @property
    def end(self) -> int:
        return self.target_start + (self.count - 1) * self.target_stride + self.offsets[-1]

    def contains(self, ordinal: int) -> bool:
        copy, offset = divmod(ordinal - self.target_start, self.target_stride)
        return 0 <= copy < self.count and offset in self.offsets


class MappedAtoms(BaseModel):
    """Explicit source ordinals (None for additions), or witnessed ranges with gaps."""

    model_config = ConfigDict(extra="forbid")
    target: ArtifactRef
    source_ordinals: list[StrictInt | None] = Field(
        default_factory=list, exclude_if=lambda v: not v)
    ranges: list[AtomRange] | None = Field(default=None, exclude_if=lambda v: v is None)
    added: list[StrictInt] = Field(default_factory=list, exclude_if=lambda v: not v)
    candidates: dict[int, list[StrictInt]] = Field(default_factory=dict, exclude_if=lambda v: not v)
    exceptions: list[tuple[StrictInt, StrictInt | None]] = Field(
        default_factory=list, exclude_if=lambda v: not v)

    #: Created target ordinal to the inclusive source span it displaced.
    replacements: dict[int, tuple[StrictInt, StrictInt]] = Field(
        default_factory=dict, exclude_if=lambda v: not v)
    copy_of: ArtifactRef | None = Field(default=None, exclude_if=lambda v: v is None)

    #: Separate parameter rows in a placement. An empty list witnesses none.
    parameters: list[AtomRange] | None = Field(default=None, exclude_if=lambda v: v is None)
    #: Row actually read where a graph match does not establish a unique assignment.
    copied: dict[int, StrictInt] = Field(default_factory=dict, exclude_if=lambda v: not v)

    def block(self, ordinal: int) -> AtomRange | None:
        return next((b for b in self.ranges or () if b.contains(ordinal)), None)

    def permuted_ordinal(self, source: int) -> int | None:
        """Locate one source atom in a permutation without expanding the copies."""
        hits = [row for row, original in self.exceptions if original == source]
        for block in self.ranges or ():
            if block.source_start is None:
                continue
            copy, offset = divmod(source - block.source_start, block.source_stride)
            if 0 <= copy < block.count and offset in block.offsets:
                hits.append(block.target_start + copy * block.target_stride + offset)
        return hits[0] if len(hits) == 1 else None

    def sources(self, ordinal: int) -> list[int] | None:
        """Supported rows, an empty list for creation, or None at a gap."""
        if ordinal in self.added:
            return []
        if ordinal in self.candidates:
            return self.candidates[ordinal]
        for target, row in self.exceptions:
            if target == ordinal:
                return [] if row is None else [row]
        if block := self.block(ordinal):
            if block.source_start is None:
                return []
            copy, offset = divmod(ordinal - block.target_start, block.target_stride)
            return [block.source_start + copy * block.source_stride + offset]
        if 1 <= ordinal <= len(self.source_ordinals):
            row = self.source_ordinals[ordinal - 1]
            return [] if row is None else [row]
        return None

    @classmethod
    def selected(cls, target: ArtifactRef, rows: list[int | None]) -> MappedAtoms:
        """Compress consecutive rows, leaving unwitnessed output rows unmapped."""
        ranges: list[AtomRange] = []
        for i, row in enumerate(rows, 1):
            if row is None:
                continue
            if (ranges and i == ranges[-1].target_start + ranges[-1].count
                    and row == ranges[-1].source_start + ranges[-1].count):
                ranges[-1].count += 1
            else:
                ranges.append(AtomRange(source_start=row, target_start=i, count=1))
        return cls(target=target, ranges=ranges)


class AtomMapping(AtomSource):
    """Content-bound atom correspondence for the structures written by one event."""

    targets: list[MappedAtoms] = Field(default_factory=list)
    inactive_includes: list[int] = Field(default_factory=list, exclude_if=lambda v: not v)
    chains: dict[str, str] = Field(default_factory=dict, exclude_if=lambda v: not v)
    #: Single molecule shared by standalone targets in the same row order.
    molecule: str = Field(default="", exclude_if=lambda v: not v)
    atom_names: list[str] = Field(default_factory=list, exclude_if=lambda v: not v)
    topology: ArtifactRef | None = Field(default=None, exclude_if=lambda v: v is None)
    study: str = Field(default="", exclude_if=lambda v: not v)
    producer: str = Field(default="", exclude_if=lambda v: not v)
    omitted: list[tuple[int, int]] = Field(default_factory=list, exclude_if=lambda v: not v)

    @model_validator(mode="after")
    def valid_ordinals(self):
        held = {}
        for target in self.targets:
            for ordinal, row in target.copied.items():
                supported = target.sources(ordinal)
                if (not 1 <= row <= self.source_atoms
                        or supported is not None and row not in supported):
                    raise ValueError("copied atom outside the supported rows")
        parameters = [MappedAtoms(target=t.target, ranges=t.parameters)
                      for t in self.targets if t.parameters is not None]
        for target in [*self.targets, *parameters]:
            special = [*target.added, *target.candidates, *(t for t, _ in target.exceptions)]
            if (len(set(special)) != len(special)
                    or any(s is not None and not 1 <= s <= self.source_atoms
                           for _, s in target.exceptions)
                    or any(i < 1 for i in special) or (special and target.ranges is None)):
                raise ValueError("invalid added or ambiguous target ordinals")
            for ordinal, (first, last) in target.replacements.items():
                if not 1 <= first <= last <= self.source_atoms or target.sources(ordinal) != []:
                    raise ValueError("a replacement creates an atom and removes a source span")
            for rows in target.candidates.values():
                if len(set(rows)) < 2 or any(not 1 <= i <= self.source_atoms for i in rows):
                    raise ValueError("invalid candidate source ordinals")
            if target.ranges is not None:
                exceptions = sorted(special)
                end = 0
                for block in target.ranges:
                    last = block.offsets[-1]
                    if (tuple(sorted(set(block.offsets))) != block.offsets
                            or block.offsets[0] < 0 or last >= block.target_stride):
                        raise ValueError("invalid template offsets")
                    pos = bisect_left(exceptions, block.target_start)
                    if block.target_start <= end or any(block.contains(i) for i in
                            exceptions[pos:bisect_left(exceptions, block.end + 1)]):
                        raise ValueError("overlapping atom range")
                    if block.source_start is not None:
                        final = block.source_start + (block.count - 1) * block.source_stride + last
                        if final > (block.parent or self).source_atoms:
                            raise ValueError("out-of-bounds atom range")
                    end = block.end
                if target.source_ordinals:
                    raise ValueError("a target uses either ranges or explicit ordinals")
                continue
            if not target.source_ordinals or not any(v is not None for v in target.source_ordinals):
                raise ValueError("a correspondence must retain source atoms")
            if any(v is not None and not 1 <= v <= self.source_atoms
                   for v in target.source_ordinals):
                raise ValueError("a source ordinal is outside the source structure")
            previous = held.setdefault(target.target.sha256, target.source_ordinals)
            if previous != target.source_ordinals:
                raise ValueError("identical target bytes have different correspondences")
        return self

    def write(self, stage: Path, root: Path, *, label: str = "") -> ArtifactRef:
        """Publish the producing event's map beside its outputs."""
        if self.topology:
            label = Path(self.topology.path).stem
        suffix = f".{label}" if label else ""
        path = stage / f"{self.producer}{suffix}.atoms.json"
        data = self.model_dump_json().encode()
        with path.open("xb") as stream:
            stream.write(data)
        # layout_records verifies the bytes on disk against this digest.
        return ArtifactRef(path=str(path.relative_to(root)), role="atom_mapping",
                           sha256=hashlib.sha256(data).hexdigest(), size_bytes=len(data))

    @classmethod
    def read(cls, path: Path, digest: str) -> AtomMapping:
        """A mapping read only while its bytes match the recorded artifact."""
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError("atom mapping changed after it was recorded")
        return cls.model_validate_json(data)

Props = dict[str, bool | None]
RunLength = tuple[float | None, float | None]

#: roles some tools record under a name of their own, read as the kind they are; an engine
#: module declares its own
KIND_ALIASES: dict[str, str] = {}


def declare_alias(alias: str, kind: str) -> None:
    """Read artifacts recorded under ``alias`` as the kind they are."""
    KIND_ALIASES[alias] = kind


def canonical(kind: str) -> str:
    return KIND_ALIASES.get(kind, kind)


@dataclass(frozen=True)
class Property:
    """A fact about an artifact of one kind, decided over the file's parsed parameters."""

    name: str
    holds: Callable[[dict], tuple[bool | None, list[Finding]]]


@dataclass(frozen=True)
class Kind:
    parser: Callable[[Path], dict]  # the file -> its parameters
    properties: tuple[Property, ...]
    normalize: Callable[[dict], dict] = lambda d: d  # one key spelling for file and values
    # (parsed file, a key in the engine's own spelling) -> its value as written, None when
    # the file does not set it. A kind with a lookup is a parameter file: a researcher's
    # decision is checked against it, and descent never follows it to its parents
    lookup: Callable[[dict, str], str | None] | None = None
    # (values) -> (the run's simulated length in ps, its length in steps): what a
    # run-parameter file says about how long its run goes, None where it says nothing
    length: Callable[[dict], tuple[RunLength, list[Finding]]] | None = None


KINDS: dict[str, Kind] = {}
#: kinds that carry a system's identity: a job's inputs of these kinds descend from the
#: approved mandate's system files (core/lineage.py). An engine module declares its own.
IDENTITY: set[str] = set()
#: tools whose outputs, per stage, stand in for the system's files of the kinds they write (a
#: selection that rewrites a system's input for the region it picks). An engine module
#: declares its own.
RESELECTS: set[str] = set()


def define_kind(kind: str, parser: Callable[[Path], dict], *properties: Property,
                normalize: Callable[[dict], dict] | None = None,
                lookup: Callable[[dict, str], str | None] | None = None,
                length: Callable[[dict], tuple[RunLength, list[Finding]]] | None = None
                ) -> None:
    """Register a kind's parser and properties; an engine module calls this once."""
    KINDS[kind] = Kind(parser, properties, normalize or (lambda d: d), lookup, length)


#: kind -> the files a file of that kind includes, which its engine reads with it
INCLUDES: dict[str, Callable[[Path], list[Path]]] = {}


def declare_includes(kind: str, reader: Callable[[Path], list[Path]]) -> None:
    """Say how a file of ``kind`` names the files it includes (a topology's ``#include``s):
    a call that reads it reads them too, and the registry hashes them as its inputs."""
    INCLUDES[canonical(kind)] = reader


def includes_of(kind: str, path: Path) -> list[Path]:
    """The files a file of ``kind`` includes; none for a kind that includes nothing or a
    file that cannot be read."""
    reader = INCLUDES.get(canonical(kind))
    if reader is None:
        return []
    try:
        return reader(path)
    except (OSError, ValueError):
        return []


def declare_identity(*kinds: str, replaced_by: str | None = None) -> None:
    """Mark kinds as carrying a system's identity; an engine module calls this once.
    ``replaced_by`` names a tool whose outputs replace, for the stage it was called for, the
    system's files of the kinds it writes (``core.lineage.system_file``)."""
    IDENTITY.update(canonical(k) for k in kinds)
    if replaced_by:
        RESELECTS.add(replaced_by)


def parameter_kinds() -> set[str]:
    """The kinds a decision is checked against: those with a lookup."""
    return {name for name, k in KINDS.items() if k.lookup is not None}


def lookup(kind: str, path: Path, key: str) -> str | None:
    """The value a parameter file on disk sets for ``key``; None when it sets none. Raises
    OSError or ValueError when the file cannot be read."""
    k = KINDS[canonical(kind)]
    return k.lookup(k.parser(path), key) if k.lookup is not None else None


def run_length(kind: str, values: dict) -> tuple[RunLength, list[Finding]]:
    """Run ps and steps with read findings; unknown for a kind with no length reader."""
    k = KINDS.get(canonical(kind))
    if k is None or k.length is None:
        return (None, None), []
    return k.length(k.normalize(values))


def props_of_values(kind: str, values: dict) -> tuple[Props | None, list[Finding]]:
    """Output properties and their evidence; unknown values remain distinct from false."""
    k = KINDS.get(canonical(kind))
    if k is None:
        return None, []
    values = k.normalize(values)
    props = {}
    findings = []
    for prop in k.properties:
        value, notes = prop.holds(values)
        props[prop.name] = value
        findings.extend(notes)
    return props, findings


#: how an atom-bearing output's atoms stand to the atoms of what it was made from:
#: ``("preserves", param)`` the same atoms in the same order as the file ``param`` names;
#: ``"new"`` atoms of its own, inheriting no ordinals; ``("mapped", param)`` each atom
#: translated through the ordered mapping the file ``param`` names
Layout = str | tuple[str, str]


@dataclass(frozen=True)
class Produces:
    """One artifact a tool writes.

    ``kind`` is fixed, or ``kind_of`` decides it from the parameters (a rendered input
    set's). ``when`` names a property of a consumed artifact (``"tpr.frames"``) without
    which the file is not written. ``collected`` marks an output that appears when the job
    is collected, not in the submitting call's observation. ``layout_of`` says, from the
    parameters, how an atom-bearing output's atoms stand to its input's (:data:`Layout`);
    None, or no declaration, establishes no correspondence at all."""

    kind: str | None = None
    kind_of: Callable[[Any, dict], str | None] | None = None
    when: str | None = None
    collected: bool = False
    layout_of: Callable[[dict], Layout | None] | None = None
    #: Optional correspondence written alongside a new layout.
    mapped_by: str | None = None

    def params_named(self) -> set[str]:
        return {self.when.split(".", 1)[0]} if self.when else set()


def new_atoms(_params: dict) -> Layout:
    """The layout of an output whose atoms are its own: a complete system built, a
    structure fetched."""
    return "new"


def preserves(param: str) -> Callable[[dict], Layout | None]:
    """The layout of an output whose atoms are the ones ``param``'s file holds, in order."""
    return lambda _params: ("preserves", param)


@dataclass(frozen=True)
class Contract:
    """What a tool consumes (parameter -> the kind, or kinds, it accepts) and produces. A
    parameter that lists components, each a mapping of files, maps each field to its kind
    (``{"ligands": {"structure": "structure", "itp": "itp"}}``): the file recorded under
    ``ligands[0].itp`` is read as an ``itp``."""

    consumes: Mapping[str, str | tuple[str, ...] | Mapping[str, str]] = field(
        default_factory=dict)
    produces: tuple[Produces, ...] = ()
    #: the parameter naming the file this tool's outputs take their scientific content from
    upstream: str | None = None
    #: what it reads by itself, from the study, under a role no parameter names (role -> kind)
    reads: Mapping[str, str] = field(default_factory=dict)
    #: a parameter mapping artifact kinds to files: each entry is read as the kind it is under
    by_kind: str | None = None

    def accepts(self, param: str, field: str | None = None) -> tuple[str, ...]:
        """The kinds a parameter accepts; for a list of components, its ``field``'s, or every
        field's when none is named."""
        kinds = self.consumes[param]
        if isinstance(kinds, Mapping):
            kinds = kinds.get(field, ()) if field is not None else tuple(kinds.values())
        return (kinds,) if isinstance(kinds, str) else tuple(dict.fromkeys(kinds))

    def params_named(self) -> set[str]:
        out = set(self.consumes) | ({self.by_kind} if self.by_kind else set())
        for p in self.produces:
            out |= p.params_named()
        return out

    def yields(self, p: Produces, ctx, params: dict, inputs: dict[str, Props | None]
               ) -> tuple[str | None, bool | None]:
        """(kind, whether it is written — None when that cannot be known yet) for one
        output under these inputs."""
        kind = p.kind or (p.kind_of(ctx, params) if p.kind_of else None)
        if kind is None:
            return None, None
        written: bool | None = True
        if p.when:
            param, prop = p.when.split(".", 1)
            props = inputs.get(param)
            written = None if props is None or prop not in props else props[prop]
        return canonical(kind), written


def _property_read_failure(path: str, reason: str) -> Finding:
    return Finding(id="READER_DATA_UNREAD", message=f"{path}: properties unread: {reason}",
                   sources=[path], details={"file": path, "section": "properties", "count": 1,
                                           "first_row": path, "reason": reason})


def props_of_file(kind: str, path: Path) -> tuple[Props | None, list[Finding]]:
    """The properties this file holds; None when the kind has no parser or the file cannot
    be read."""
    k = KINDS.get(canonical(kind))
    if k is None:
        return None, []
    try:
        props, findings = props_of_values(kind, k.parser(path))
        findings = [f.model_copy(update={"sources": [str(path)],
                     "message": f"{path}: {f.message}",
                     "details": {**f.details, "file": str(path)}}) for f in findings]
        return props, findings
    except (OSError, ValueError) as exc:
        return None, [_property_read_failure(str(path), str(exc))]


def _file_props(ws, kind: str, value: str) -> tuple[Props | None, list[Finding]]:
    if ws is None:
        return None, []
    try:
        path = ws.resolve(value)
        return props_of_file(kind, path)
    except (OSError, ValueError) as exc:
        return None, [_property_read_failure(value, str(exc))]


def check_outputs(contract: Contract, ctx, params: dict, artifacts
                  ) -> tuple[list[str], list[Finding]]:
    """The kinds a tool that just ran declared it would write under its actual inputs but
    did not record: each as "no trajectory recorded, though the tpr writes frames"."""
    ws = getattr(ctx, "workspace", None)
    inputs: dict[str, Props | None] = {}
    findings = []
    for param in contract.consumes:
        value = params.get(param)
        if isinstance(value, str) and value:
            inputs[param], notes = _file_props(ws, contract.accepts(param)[0], value)
            findings.extend(notes)
    recorded = {canonical(a.role) for a in artifacts}
    missing = []
    for p in contract.produces:
        if p.collected:
            continue
        kind, written = contract.yields(p, ctx, params, inputs)
        if kind and written and kind not in recorded:
            missing.append(f"no {kind} recorded" + (
                f", though {p.when.replace('.', ' has ')}" if p.when else ""))
    return missing, findings


def layout_records(contract: Contract, ctx, params: dict, inputs, outputs) -> list[dict]:
    """What a call that ran declares of its atom-bearing outputs' atoms, each bound to the
    concrete files: ``{"output", "sha256", "relation"}``, and for a preserving or mapped
    output the input it names (``"source"``/``"mapping"`` and its ``..._sha256``) as the
    call read or produced it. A declaration without its named artifact records nothing:
    no correspondence is established without the file it is to."""
    from myrmidon.core.access import SessionPolicy
    from myrmidon.core.tool import Refused

    read = {ref.role: ref for ref in inputs}
    written = {ref.role: ref for ref in outputs}

    # Check each complete map once, including maps shared by several outputs.
    mapped = {}
    for ref in outputs:
        if ref.role != "atom_mapping":
            continue
        try:
            path = SessionPolicy.of(ctx).artifact(ref.path)
            start = perf_counter()
            mapping = AtomMapping.read(path, ref.sha256)
            ref.check_seconds = perf_counter() - start
        except (OSError, ValueError, Refused):
            # Unavailable evidence leaves the declared layout unchanged.
            continue
        for target in mapping.targets:
            mapped[target.target.path] = ref
    out: list[dict] = []
    for p in contract.produces:
        if p.layout_of is None and not p.mapped_by:
            continue
        kind, _ = contract.yields(p, ctx, params, {})
        layout = p.layout_of(params) if p.layout_of else None
        if kind is None:
            continue
        for art in outputs:
            if canonical(art.role) != kind:
                continue
            ref = mapped.get(art.path)
            declared = ("mapped", p.mapped_by) if ref and ref.role == p.mapped_by else layout
            if declared is None:
                continue
            relation, param = (declared, None) if isinstance(declared, str) else declared
            record = {"output": art.path, "sha256": art.sha256, "relation": relation}
            if param is not None:
                named = ref if ref and ref.role == param else read.get(param)
                if relation == "mapped" and named is None:
                    named = written.get(param)
                if named is None:
                    continue
                field = "source" if relation == "preserves" else "mapping"
                record |= {field: named.path, f"{field}_sha256": named.sha256}
                if relation == "mapped" and named.check_seconds is not None:
                    record["check_seconds"] = named.check_seconds
                if (relation == "preserves" and named.role == "structure"
                        and ctx.workspace.supplied_input(named.path)):
                    record["supplied"] = True
            out.append(record)
    return out
