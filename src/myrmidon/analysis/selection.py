"""The one resolver of references to a system's atoms: every consumer that names a part of
the system (a measurement, a QM region, a restraint) reads the same atoms through it.

    reference against a manifest
      ├─ component id (an entry, or one copy of a population) ──► its ordinals
      ├─ group ──► the union of its members
      ├─ index group (a researcher's own set of atoms) ──► its spans
      ├─ selection name ──► its definition, resolved
      ├─ unique alias (a molecule, a residue name, a kind) ──► that component
      ├─ ambiguous alias ──► finding with the candidate ids
      └─ absent ──► finding with the ids and groups the manifest has
    definition
      ──► ``of`` as above ──► residues, as the structure or the deposit numbers them
      ──► ``within``: on one frame of a hashed coordinate file, periodic or not
      ──► nothing left ──► finding, never an empty selection
      ──► ResolvedSelection: ordinal spans, derivation, coordinates, charge sum

A subset inherits nothing from its whole: its charge is the sum of its own atoms' topology
charges. Nothing is guessed: what the files cannot settle is a finding.

The atoms a comparison says react resolve here too (``resolve_reaction_roles``): each role
one atom, and the hydrogen a donor gives one the topology bonds to it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from myrmidon.core.artifacts import sha256_file
from myrmidon.core.lineage import atom_descent
from myrmidon.core.manifest import (
    Component,
    Manifest,
    ResolvedSelection,
    SelectionDefinition,
    selection_key,
    spans,
)
from myrmidon.core.observable import tuple_references
from myrmidon.core.simulation import ReactionRoleSpec
from myrmidon.core.tool import ToolContext
from myrmidon.core.validation import Finding, Precondition


@dataclass
class SelectionFinding:
    """Why a reference resolves to no atoms: ``code``, what to say, and the ids a caller
    could have meant."""

    code: str
    message: str
    candidates: list[str] = field(default_factory=list)


def _copy_atoms(comp: Component, n: int | None = None) -> list[int]:
    if n is None:
        return list(range(comp.start, comp.end + 1))
    first, last = comp.span_of(n)
    return list(range(first, last + 1))


def _reference(manifest: Manifest, ref: str, selections: dict[str, SelectionDefinition],
               ws, seen: frozenset[str]
               ) -> tuple[list[int], list[dict]] | SelectionFinding:
    """(the atoms, how) a reference denotes, or why it denotes none."""
    if any(c.id == ref for c in manifest.components):
        comp = next(c for c in manifest.components if c.id == ref)
        return _copy_atoms(comp), [{"reference": ref, "component": ref}]
    held = manifest.component(ref)
    if held is not None:
        return _copy_atoms(*held), [{"reference": ref, "component": ref}]
    if ref in manifest.groups:
        members = manifest.groups[ref]
        atoms: list[int] = []
        for member in members:
            found = _reference(manifest, member, {}, ws, seen)
            if isinstance(found, SelectionFinding):
                return found
            atoms += found[0]
        return atoms, [{"reference": ref, "group": members}]
    if ref in manifest.index_groups:
        atoms = [a for first, last in manifest.index_groups[ref]
                 for a in range(first, last + 1)]
        return atoms, [{"reference": ref, "index_group": ref}]
    if ref in selections:
        if ref in seen:
            return SelectionFinding("SELECTION_CYCLE", f"selection {ref} is defined through "
                                    "itself", [ref])
        found = _definition(manifest, selections[ref], selections, ws, seen | {ref})
        if isinstance(found, SelectionFinding):
            return found
        return found.atoms(), [{"reference": ref, "selection": found.derivation,
                                **({"coordinates": found.coordinates}
                                   if found.coordinates else {})}]
    word = ref.lower()
    # a residue name names a component only when it names all of it (a ligand's, a
    # water's), never a residue inside a polymer
    matches = [c for c in manifest.components
               if word in (c.molecule.lower(), c.kind.lower())
               or {a.resname.lower() for a in manifest.templates.get(c.molecule, [])} == {word}]
    if len(matches) == 1:
        return _copy_atoms(matches[0]), [{"reference": ref, "alias_of": matches[0].id}]
    # a group named in another case: one group of that name, whatever its case
    spelled = [g for g in (*manifest.groups, *manifest.index_groups) if g.lower() == word]
    if len(spelled) == 1:
        return _reference(manifest, spelled[0], {}, ws, seen)
    if matches:
        return SelectionFinding("SELECTION_AMBIGUOUS", f"{ref} names {len(matches)} "
                                "components; name one, or a group", [c.id for c in matches])
    return SelectionFinding("SELECTION_UNKNOWN", f"{ref} names no component, group or "
                            "selection of this system",
                            [*(c.id for c in manifest.components), *manifest.groups,
                             *manifest.index_groups, *selections])


_RANGE = re.compile(r"^(-?\d+)(?:-(-?\d+))?$")
_LABEL = re.compile(r"^(?P<chain>[^:]+):(?P<resname>[A-Za-z][A-Za-z0-9]*?)?"
                    r"(?P<number>-?\d+)(?P<icode>[A-Za-z]?)$")


def _residue_rows(manifest: Manifest, atoms: set[int]):
    """(the residue, its atoms) for every residue of a single copy whose atoms are in
    ``atoms``; populations carry no residue numbers."""
    for comp in manifest.components:
        if comp.copies > 1 or not comp.residues:
            continue
        bounds = [r.offset for r in comp.residues] + [comp.atoms_per_copy]
        for res, lo, hi in zip(comp.residues, bounds, bounds[1:], strict=False):
            members = [comp.start + i for i in range(lo, hi)]
            if atoms.intersection(members):
                yield res, [a for a in members if a in atoms]


def _residue_span(manifest: Manifest, atom: int) -> tuple[int, int]:
    """[first, after last) ordinal of the residue an atom is in: a residue of a single
    copy, or the whole copy of a population (a water, an ion)."""
    for comp in manifest.components:
        if not comp.start <= atom <= comp.end:
            continue
        copy = (atom - comp.start) // comp.atoms_per_copy
        start = comp.start + copy * comp.atoms_per_copy
        if comp.copies > 1 or not comp.residues:
            return start, start + comp.atoms_per_copy
        bounds = [r.offset for r in comp.residues] + [comp.atoms_per_copy]
        at = atom - start
        lo = max(b for b in bounds[:-1] if b <= at)
        return start + lo, start + min(b for b in bounds if b > at)
    return atom, atom + 1


def atom_words(manifest: Manifest, ordinal: int) -> str:
    """The manifest's component, residue label and atom name for one ordinal."""
    held = manifest.atom(ordinal)
    if held is None:
        return f"atom {ordinal} (outside the manifest)"
    component, atom = held
    residue = next((r.label or f"{r.resname} {r.number}"
                    for r, _ in _residue_rows(manifest, {ordinal})), str(atom.resnr))
    return f"{component} {residue} {atom.name} (atom {ordinal})"


def _matches(spec: str, res, numbering: str) -> bool:
    if numbering == "structure":
        m = _RANGE.match(spec.strip())
        if m is None or res.number is None:
            return False
        lo, hi = int(m.group(1)), int(m.group(2) or m.group(1))
        return lo <= res.number <= hi
    want, have = _LABEL.match(spec.strip()), _LABEL.match(res.label or "")
    if want is None or have is None:
        return False
    return (want["chain"] == have["chain"] and want["number"] == have["number"]
            and want["icode"].upper() == have["icode"].upper()
            and (not want["resname"] or want["resname"].upper() == have["resname"].upper()))


def _residues(manifest: Manifest, atoms: list[int], specs: list[str], numbering: str
              ) -> tuple[list[int], dict] | SelectionFinding:
    if numbering == "deposit":
        held = manifest.correspondence.get("deposit")
        if held is None or held.status != "verified":
            return SelectionFinding(
                "SELECTION_DEPOSIT_UNRESOLVED", "the deposit's numbering does not correspond "
                "to this system: " + (held.finding if held and held.finding else "no deposit "
                                      "residue map was read"))
    rows = list(_residue_rows(manifest, set(atoms)))
    kept: list[int] = []
    unmatched = []
    for spec in specs:
        hit = [members for res, members in rows if _matches(spec, res, numbering)]
        if not hit:
            unmatched.append(spec)
        kept += [a for members in hit for a in members]
    if unmatched:
        known = [r.label if numbering == "deposit" else str(r.number) for r, _ in rows]
        return SelectionFinding("SELECTION_RESIDUE_ABSENT", f"residue(s) {', '.join(unmatched)} "
                                f"are not in the selection as the {numbering} numbers it",
                                [k for k in known if k][:20])
    return kept, {"residues": specs, "numbering": numbering}


def _within(manifest: Manifest, atoms: list[int], spec, selections, ws,
            seen) -> tuple[list[int], dict, dict] | SelectionFinding:
    import numpy as np
    from MDAnalysis import Universe
    from MDAnalysis.lib.distances import capped_distance

    ref = _reference(manifest, spec.of, selections, ws, seen)
    if isinstance(ref, SelectionFinding):
        return ref
    path = Path(ws.root) / spec.coordinates if ws is not None else Path(spec.coordinates)
    if not path.is_file():
        return SelectionFinding("SELECTION_COORDINATES", f"no coordinates at {spec.coordinates}")
    sha = sha256_file(path)
    origin = next((f.sha256 for f in manifest.files if f.role == "structure"), None)
    if sha != origin and (ws is None or atom_descent(ws, sha, origin or "") != "same"):
        return SelectionFinding("SELECTION_COORDINATES_UNRELATED", f"{spec.coordinates} is "
                                "not the system's structure, and nothing recorded says its "
                                "atoms are that structure's")
    if path.suffix.lower() not in (".gro", ".pdb"):
        return SelectionFinding("SELECTION_COORDINATES", f"{spec.coordinates}: a distance is "
                                "measured on a structure (.gro, .pdb); extract the frame first")
    u = Universe(str(path))
    if len(u.atoms) != manifest.n_atoms:
        return SelectionFinding("SELECTION_COORDINATES", f"{spec.coordinates} holds "
                                f"{len(u.atoms)} atoms, the system {manifest.n_atoms}")
    frames = len(u.trajectory)
    if spec.frame is None and frames > 1:
        return SelectionFinding("SELECTION_COORDINATES", f"{spec.coordinates} holds {frames} "
                                "frames: name the one the distance is measured on")
    frame = spec.frame or 0
    if not 0 <= frame < frames:
        return SelectionFinding("SELECTION_COORDINATES", f"{spec.coordinates} has no frame "
                                f"{frame}")
    u.trajectory[frame]
    box = u.dimensions if spec.periodic else None
    if spec.periodic and (box is None or not np.all(box[:3] > 0)):
        return SelectionFinding("SELECTION_COORDINATES", f"frame {frame} of "
                                f"{spec.coordinates} has no box for periodic distances")
    base = np.array(atoms) - 1
    near = u.atoms.positions[np.array(ref[0]) - 1]
    pairs = capped_distance(near, u.atoms.positions[base], max_cutoff=spec.distance_nm * 10,
                            box=box, return_distances=False)
    hit = sorted({int(base[j]) + 1 for _, j in pairs})
    if spec.include == "residues" and hit:
        inside = set(atoms)
        hit = sorted({a for h in hit for a in range(*_residue_span(manifest, h)) if a in inside})
    coordinates = {"path": spec.coordinates, "sha256": sha, "frame": frame}
    return hit, {"within": spec.model_dump(mode="json")}, coordinates


def _definition(manifest: Manifest, spec: SelectionDefinition, selections, ws, seen
                ) -> ResolvedSelection | SelectionFinding:
    base = _reference(manifest, spec.of, selections, ws, seen)
    if isinstance(base, SelectionFinding):
        return base
    atoms, derivation = base
    if spec.residues:
        narrowed = _residues(manifest, atoms, spec.residues, spec.numbering)
        if isinstance(narrowed, SelectionFinding):
            return narrowed
        atoms, step = narrowed
        derivation = [*derivation, step]
    coordinates = None
    if spec.within is not None:
        near = _within(manifest, atoms, spec.within, selections, ws, seen)
        if isinstance(near, SelectionFinding):
            return near
        atoms, step, coordinates = near
        derivation = [*derivation, step]
    findings = []
    if spec.atoms == "sidechain":
        for residue, members in _residue_rows(manifest, set(atoms)):
            if residue.resname == "GLY":
                atoms = [a for a in atoms if a not in members]
                findings.append(Finding(id="SELECTION_SIDECHAIN_GLYCINE",
                    message="Glycine has no atoms beyond the alpha carbon.",
                    details={"residue": residue.label or str(residue.number)}))
            elif residue.resname == "PRO":
                findings.append(Finding(id="SELECTION_SIDECHAIN_PROLINE",
                    message="Proline's side chain closes a ring to the backbone nitrogen; "
                    "this atom selection does not define a capped boundary.",
                    details={"residue": residue.label or str(residue.number)}))
    if spec.atoms:
        atoms = filtered(manifest, atoms, spec.atoms)
        derivation = [*derivation, {"atoms": spec.atoms}]
    if spec.names:
        available = sorted({manifest.atom(a)[1].name for a in atoms})
        missing = sorted(set(spec.names) - set(available))
        if missing:
            return SelectionFinding("SELECTION_ATOM_UNKNOWN",
                f"{spec.of}: no atoms named {', '.join(missing)} in the selected residues",
                available)
        atoms = [a for a in atoms if manifest.atom(a)[1].name in spec.names]
        derivation = [*derivation, {"names": spec.names}]
    if not atoms:
        if findings:
            return SelectionFinding(findings[0].id, findings[0].message)
        return SelectionFinding("SELECTION_EMPTY", f"the selection of {spec.of} as defined "
                                "holds no atom of this system")
    return _resolved(manifest, atoms, derivation, definition=spec,
                     coordinates=coordinates).model_copy(update={"findings": findings})


def _resolved(manifest: Manifest, atoms: list[int], derivation: list[dict], *,
              reference: str = "", definition: SelectionDefinition | None = None,
              coordinates: dict | None = None) -> ResolvedSelection:
    atoms = sorted(set(atoms))  # an atom two residue specs name is one atom
    charges = [manifest.atom(a)[1].charge for a in atoms]
    charge = None if None in charges else round(sum(charges), 4) + 0.0
    return ResolvedSelection(manifest=manifest.digest, reference=reference,
                             definition=definition, spans=spans(atoms),
                             derivation=derivation, coordinates=coordinates, charge=charge)


def resolve(manifest: Manifest, ref: str | int | SelectionDefinition,
            selections: dict[str, SelectionDefinition] | None = None,
            ws=None) -> ResolvedSelection | SelectionFinding:
    """The atoms a reference (a component or group id, a selection's name, an alias) or a
    definition denotes in ``manifest``, or why it denotes none. ``selections`` are the
    named definitions a reference may name; ``ws`` is the study a definition's coordinate
    file is read from, accepted only as the system's structure or a file whose atoms the
    ledger records as that structure's (core/lineage.atom_descent)."""
    if manifest.status != "resolved":
        return SelectionFinding("SELECTION_MANIFEST_UNRESOLVED", "the system's manifest is "
                                "unresolved: " + "; ".join(f if isinstance(f, str) else f.message
                                                         for f in manifest.findings))
    selections = selections or {}
    if isinstance(ref, int):
        if manifest.atom(ref) is None:
            return SelectionFinding("SELECTION_ATOM_UNKNOWN", f"atom ordinal {ref} is outside "
                                    f"the system's 1..{manifest.n_atoms} atoms")
        return _resolved(manifest, [ref], [{"ordinal": ref}], reference=selection_key(ref))
    if isinstance(ref, SelectionDefinition):
        return _definition(manifest, ref, selections, ws, frozenset())
    named = (ref in selections and ref not in manifest.groups
             and ref not in manifest.index_groups and manifest.component(ref) is None
             and all(c.id != ref for c in manifest.components))
    if named:  # a named selection keeps its definition and its coordinates
        found = _definition(manifest, selections[ref], selections, ws, frozenset({ref}))
        return found if isinstance(found, SelectionFinding) else found.model_copy(
            update={"reference": ref})
    found = _reference(manifest, ref, selections, ws, frozenset())
    if isinstance(found, SelectionFinding):
        return found
    return _resolved(manifest, *found, reference=ref)


# --- atom filters, unions, charges ----------------------------------------------------------

#: a protein's backbone atoms, then a nucleic acid's, by name
BACKBONE = ("N", "CA", "C", "O", "P", "O5'", "C5'", "C3'", "O3'")
#: the atoms a filter keeps, by atom name as the topology gives it; what MDAnalysis selects
#: by the same words (``not name H*``, ``name N CA C O ...``), so a measurement and a
#: restraint over one filter hold the same atoms
FILTERS = {"heavy": "not name H*",
           "backbone": "name " + " ".join(BACKBONE),
           "ca": "name CA",
           "all": ""}


def keeps(name: str, atoms: str) -> bool:
    """Whether an atom of this name passes the filter ``atoms``."""
    if atoms == "heavy":
        return not name.startswith("H")
    if atoms == "backbone":
        return name in BACKBONE
    if atoms == "ca":
        return name == "CA"
    if atoms == "sidechain":
        return (name not in (*BACKBONE, "OXT", "OT1", "OT2", "HN", "HT1", "HT2", "HT3")
                and not re.fullmatch(r"[123]?H(?:A)?[123]?", name))
    return True


def filtered(manifest: Manifest, atoms: list[int], how: str | None) -> list[int]:
    """The atoms the filter ``how`` keeps; all of them when it is None or ``all``."""
    if not how or how == "all":
        return list(atoms)
    return [a for a in atoms if keeps(manifest.atom(a)[1].name, how)]


def union(manifest: Manifest, selections: list[ResolvedSelection], reference: str
          ) -> ResolvedSelection:
    """Several resolved selections as one: each atom once, its charge their atoms' sum."""
    atoms = sorted({a for s in selections for a in s.atoms()})
    return _resolved(manifest, atoms, [{"union": [s.reference for s in selections]}],
                     reference=reference)


def same_layout(a: Manifest, b: Manifest) -> bool:
    """Whether two manifests lay out the same molecules in the same order, each atom with
    the same name: an ordinal of one is the same atom of the other."""
    def seq(m: Manifest):
        return [c.molecule for c in m.components for _ in range(c.copies)]
    return seq(a) == seq(b) and all(
        [t.name for t in a.templates.get(mol, [])] == [t.name for t in b.templates.get(mol, [])]
        for mol in set(seq(a)))


def structure_layout(path: Path, manifest: Manifest) -> str:
    """Why a structure file's atoms are not the manifest's, ordinal by ordinal: another count,
    or the first atom whose name differs; "" when an ordinal of one is the same atom of the
    other."""
    import MDAnalysis as mda

    try:
        names = [str(n) for n in mda.Universe(str(path)).atoms.names]
    except Exception as exc:  # noqa: BLE001 — any reader failure is a file it cannot take
        return f"its atoms cannot be read ({type(exc).__name__}: {exc})"
    if len(names) != manifest.n_atoms:
        return f"it holds {len(names)} atoms, the system {manifest.n_atoms}"
    for ordinal, name in enumerate(names, start=1):
        held = manifest.atom(ordinal)
        if held is not None and held[1].name != name:
            return (f"its atom {ordinal} is {name}, the system's is {held[1].name} of "
                    f"{held[0]}")
    return ""


def index_selection(spans: list[tuple[int, int]], atoms: str | None = None) -> str:
    """MDAnalysis's selection of 1-based inclusive spans, 0-based: ``index a-1:b-1``, held
    to an atom filter."""
    base = " or ".join(f"index {a - 1}" if a == b else f"index {a - 1}:{b - 1}"
                       for a, b in spans)
    word = FILTERS.get(atoms or "all", "")
    if not word:
        return base
    return f"({base}) and {word}" if len(spans) > 1 else f"{base} and {word}"


# --- what a protocol names -------------------------------------------------------------------


def legacy(manifest: Manifest, name: str, sub, ws=None) -> ResolvedSelection | SelectionFinding:
    """A schema 2 subsystem read as a selection of the manifest: its name when the
    manifest has a component or group of that name, else its molecule types, else its
    residue names, narrowed to its residue numbers as the structure numbers them. A chain,
    which the manifest does not carry, is a finding."""
    if sub.chains:
        return SelectionFinding("SELECTION_LEGACY_CHAIN", f"subsystem {name} is named by "
                                f"chain ({', '.join(sub.chains)}), which the system's manifest "
                                "does not carry: name its component")
    named = [n for n in ([name] if (name in manifest.groups or manifest.component(name)
                                    or any(c.id == name for c in manifest.components))
                         else sub.molecules or sub.resnames)]
    if not named:
        return SelectionFinding("SELECTION_UNKNOWN", f"subsystem {name} names no molecule or "
                                "residue", [c.id for c in manifest.components])
    found = [resolve(manifest, n, ws=ws) for n in named]
    missed = [f for f in found if isinstance(f, SelectionFinding)]
    if missed:
        return missed[0]
    whole = union(manifest, found, name) if len(found) > 1 else found[0]
    if not sub.resid:
        return whole.model_copy(update={"reference": name})
    narrowed = _residues(manifest, whole.atoms(), [str(r) for r in sub.resid], "structure")
    if isinstance(narrowed, SelectionFinding):
        return narrowed
    atoms, step = narrowed
    return _resolved(manifest, atoms, [*whole.derivation, step], reference=name)


def references(spec) -> list[str | int | SelectionDefinition]:
    """Every reference to atoms a protocol makes, once, in order: its stages' restraint
    targets and QM components, its observables' sides, and its named selections."""
    out = list(spec.stage_references())
    out += [n for d in spec.observables.values()
            for n in (d.target, d.reference, d.align_to.subsystem if d.align_to else "") if n]
    out += list(spec.system.selections)
    out += [ref for d in spec.observables.values()
            for ref in tuple_references(d).values()]
    return list({selection_key(ref): ref for ref in out}.values())


def protocol_manifest(ctx, spec) -> Manifest | None:
    """The manifest a protocol's references are read against: the one it pins, verified
    against its pin; for a protocol that pins none, the one its system files publish now."""
    from myrmidon.core.simulation import pinned_manifest
    from myrmidon.engines.facts import system_manifest

    if spec.system.manifest is not None:
        return pinned_manifest(ctx.workspace, spec)
    files = {}
    for f in spec.system.files:
        path = ctx.workspace.resolve(f.path)
        if path.is_file():
            files.setdefault(f.kind, path)
    return system_manifest(ctx, files)


def protocol_selection(ctx, spec, reference: str | int | SelectionDefinition,
                       manifest: Manifest | None = None
                       ) -> ResolvedSelection | SelectionFinding:
    """The atoms a reference the protocol makes denotes: the selection it pins, verified
    against its pin; for a schema 2 mandate's stages, its subsystem read through the
    manifest its system files publish now. Never re-evaluated from a definition once
    pinned, except in a ``manifest`` other than the one the protocol pins — another system
    of the study, where the pinned atoms are not its atoms — in which the reference is
    resolved as the protocol defines it."""
    from myrmidon.core.simulation import pinned_selection

    ws = ctx.workspace
    key = selection_key(reference)
    pin = spec.system.manifest
    if manifest is not None and pin is not None and manifest.digest != pin.digest:
        # another system of the study: what the protocol defines, read in that manifest
        return resolve(manifest, reference, spec.system.selections, ws)
    if spec.system.resolved or spec.system.manifest is not None:
        found = pinned_selection(ws, spec, key)
        if found is not None:
            return found
        pin = spec.system.resolved.get(key)
        return SelectionFinding(
            "SELECTION_NOT_PINNED", f"{reference}: " + (
                f"its pinned file {pin.path} is gone or changed" if pin is not None
                else "the protocol pins no atoms for it"), list(spec.system.resolved))
    manifest = manifest or protocol_manifest(ctx, spec)
    if manifest is None:
        return SelectionFinding("SELECTION_NO_MANIFEST", "no engine here publishes a "
                                "manifest of the system's files to read it against")
    sub = spec.system.subsystems.get(key)
    if sub is not None:
        return legacy(manifest, reference, sub, ws)
    return resolve(manifest, reference, spec.system.selections, ws)


def stage_restraints(ctx, spec, restraints: list, manifest: Manifest | None = None):
    """What a stage's restraints come to on the system, as the engine that publishes its
    manifest meets them (``EngineAdapter.restraint_plan``): the atoms each asks — its
    target's, held to its atom filter — and the switches, or generated rows, that hold
    exactly those; or the finding that keeps them from being read."""
    from myrmidon.core.simulation import Restraint
    from myrmidon.engines.registry import adapter_with

    manifest = manifest or protocol_manifest(ctx, spec)
    engine = adapter_with("restraint_plan")
    if manifest is None or engine is None:
        return SelectionFinding("SELECTION_NO_MANIFEST", "no engine here publishes a manifest "
                                "of the system's files to read the restraints against")
    requests = []
    items = [r if isinstance(r, Restraint) else Restraint.model_validate(
        r if isinstance(r, dict) else {"target": r}) for r in restraints]
    for r in items:
        target = protocol_selection(ctx, spec, r.target, manifest)
        if isinstance(target, SelectionFinding):
            return target
        atoms = target.atoms()
        asked = None if r.atoms is None else set(filtered(manifest, atoms, r.atoms))
        if asked is not None and not asked:
            return SelectionFinding("SELECTION_EMPTY", f"{r.target} has no {r.atoms} atoms "
                                    "to restrain")
        label = f"{r.target} ({r.atoms} atoms)" if r.atoms else r.target
        requests.append((label, asked, set(atoms), r.k_kj_mol_nm2))
    return engine.restraint_plan(manifest, requests)


# --- the atoms that react -------------------------------------------------------------------


class ResolvedReactionRoles(BaseModel):
    """The atoms a comparison's reaction roles denote in one built system, as 1-based
    ordinals: the donor and the acceptor, the hydrogen transferred and the donor's other
    hydrogens, the donor plane's atoms and the side of it the acceptor faces (+1 where
    ``(p1 - p0) x (p2 - p0)`` points, -1 opposite)."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["hydride_transfer", "proton_relay", "nucleophilic_attack"]
    donor: int
    acceptor: int
    transferable_hydrogen: int | None = None
    spectator_hydrogens: list[int] = Field(default_factory=list)
    donor_plane: list[int] = Field(default_factory=list)
    reacting_face: Literal[1, -1] | None = None


def _is_element(manifest: Manifest, ordinal: int, symbol: str) -> bool:
    """Whether the manifest states this element for an atom; one it states none for is of
    no known element."""
    element = manifest.atom(ordinal)[1].element
    return element is not None and element.upper() == symbol


def resolve_reaction_roles(ctx: ToolContext, topology: Path, structure: Path,
                           manifest: Manifest, spec: ReactionRoleSpec, *,
                           selections: dict | None = None
                           ) -> ResolvedReactionRoles | Precondition:
    """The atoms ``spec`` names in the system of ``topology`` and ``structure``, each
    endpoint one atom of ``manifest`` (``selections``: the protocol's named ones), or the
    refusal that says why they are not the reaction's.

    A hydride or a proton is given by a donor the topology bonds a hydrogen to: the one
    ``spec.proton`` names, which must be such a hydrogen, else the bonded hydrogen nearest
    the acceptor in ``structure``. A hydride donor that is a carbon bonded to one hydrogen
    and two carbons and nothing else (an aromatic or vinylic C-H, as the C4 of an oxidized
    pyridinium ring is) holds no hydride to give, whatever its residue is called: the
    reduced form is four-coordinate. The bonds are the topology's and the elements the
    manifest's: where either is not read for the donor and the atoms bonded to it, the
    roles are refused, not guessed from atom names. With a donor plane, the side of it the
    acceptor faces is read from ``structure``."""
    from myrmidon.engines.registry import adapter_with

    def unresolved(reason: str, message: str, suggestion: str, **details) -> Precondition:
        return Precondition(
            id="REACTION_ROLE_UNRESOLVED", message=message, suggestion=suggestion,
            needs=["comparisons"], details={"reason": reason, "kind": spec.kind, **details})

    restate = ("protocol_write with comparisons naming one atom of the built system for "
               "each role, as the manifest names its components, residues and atoms")
    stated = {"donor": spec.donor, "acceptor": spec.acceptor,
              **({"proton": spec.proton} if spec.proton is not None else {}),
              **{f"donor_plane[{i}]": atom for i, atom in enumerate(spec.donor_plane)}}
    at: dict[str, int] = {}
    for role, endpoint in stated.items():
        found = resolve(manifest, endpoint if isinstance(endpoint, int)
                        else endpoint.selection(), selections, ctx.workspace)
        atoms = [] if isinstance(found, SelectionFinding) else found.atoms()
        if len(atoms) != 1:
            words = endpoint if isinstance(endpoint, int) else endpoint.words()
            return unresolved(
                "endpoint_unresolved", f"the {role} {words!r} is "
                + (f"no atom of the system: {found.message}"
                   if isinstance(found, SelectionFinding)
                   else f"{len(atoms)} atoms of the system, not one"), restate, role=role)
        at[role] = atoms[0]
    donor, acceptor = at["donor"], at["acceptor"]
    plane = [at[f"donor_plane[{i}]"] for i in range(len(spec.donor_plane))]
    resolved = ResolvedReactionRoles(kind=spec.kind, donor=donor, acceptor=acceptor,
                                     donor_plane=plane)
    hydrogens: list[int] = []
    if spec.kind != "nucleophilic_attack":
        partner = adapter_with("partner")
        graph = (partner.partner.topology_graph(ctx, topology, structure, manifest.context)
                 if partner is not None else None)
        if graph is None or graph.value is None or graph.unread:
            return unresolved(
                "connectivity_unread", f"the covalent bonds of {topology.name} are not read "
                "in full, so the hydrogens bonded to the donor "
                f"{atom_words(manifest, donor)} are unknown", "system_build the system "
                "again so its topology states every bond, then protocol_write")
        bonded = sorted({b if a == donor else a for a, b in graph.value.edges
                         if donor in (a, b)})
        unknown = [n for n in (donor, *bonded) if manifest.atom(n)[1].element is None]
        if unknown:
            return unresolved(
                "connectivity_unread", "the manifest states no element for "
                + ", ".join(atom_words(manifest, n) for n in unknown) + ", so what the "
                f"donor {atom_words(manifest, donor)} is bonded to is unknown",
                "system_build the system again so its topology states each atom's mass, "
                "then protocol_write", donor=donor, unknown_elements=unknown)
        hydrogens = [n for n in bonded if _is_element(manifest, n, "H")]
        heavy = [n for n in bonded if n not in hydrogens]
        said = (f"the donor {atom_words(manifest, donor)} is bonded to {len(hydrogens)} "
                f"hydrogen(s) and {len(heavy)} other atom(s)")
        if "proton" in at and at["proton"] not in hydrogens:
            return unresolved(
                "proton_not_bonded_to_donor", f"{atom_words(manifest, at['proton'])} is no "
                f"hydrogen the topology bonds to the donor: {said}", restate,
                donor=donor, bonded_hydrogens=hydrogens)
        if not hydrogens:
            return unresolved(
                "missing_transferable_hydrogen", f"{said}: it has no hydrogen to transfer",
                "name the donor atom that carries the hydrogen with protocol_write, or "
                "ligand_parametrize the molecule in the state that carries it and "
                "system_build again", donor=donor)
        if (spec.kind == "hydride_transfer" and _is_element(manifest, donor, "C")
                and len(hydrogens) == 1 and len(heavy) == 2
                and all(_is_element(manifest, n, "C") for n in heavy)):
            return unresolved(
                "oxidized_or_unsaturated_carbon_donor", f"{said}, both carbons: a "
                "three-coordinate unsaturated carbon whose one hydrogen is aromatic or "
                "vinylic is not a reduced hydride donor (the reduced form is "
                "four-coordinate, with two hydrogens), and a residue name does not "
                "establish the redox state", "ligand_parametrize the donor molecule in "
                "its reduced state, with both hydrogens on the donor carbon, and "
                "system_build again", donor=donor, bonded_hydrogens=hydrogens, bonded_heavy=heavy)
    if (len(hydrogens) > 1 and "proton" not in at) or plane:
        try:
            geometry = _role_geometry(structure, manifest.n_atoms, acceptor, hydrogens, plane)
        except (OSError, ValueError) as exc:
            return unresolved(
                "coordinates_unread", f"{structure.name} does not give the positions the "
                f"roles are read from: {exc}", "protocol_write with system_files naming "
                "the built system's structure")
        nearest, face = geometry
    else:
        nearest, face = (hydrogens[0] if hydrogens else None), None
    given = at.get("proton", nearest)
    return resolved.model_copy(update={
        "transferable_hydrogen": given,
        "spectator_hydrogens": [h for h in hydrogens if h != given],
        "reacting_face": face})


def _role_geometry(structure: Path, n_atoms: int, acceptor: int, hydrogens: list[int],
                   plane: list[int]) -> tuple[int | None, int | None]:
    """(the hydrogen of ``hydrogens`` nearest ``acceptor``, the side of ``plane`` the
    acceptor is on) in ``structure``, by minimum image; None for no hydrogens, and for no
    plane or an acceptor in it. ValueError where the file does not hold the system's
    atoms."""
    import numpy as np
    from MDAnalysis import Universe
    from MDAnalysis.lib.distances import distance_array

    from myrmidon_study.metrics import plane_displacement

    u = Universe(str(structure))
    if len(u.atoms) != n_atoms:
        raise ValueError(f"it holds {len(u.atoms)} atoms, the system {n_atoms}")
    nearest = None
    if hydrogens:
        apart = distance_array(u.atoms[acceptor - 1].position,
                               u.atoms[np.array(hydrogens) - 1].positions,
                               box=u.dimensions)[0]
        nearest = hydrogens[int(np.argmin(apart))]
    face = None
    if plane:
        side = float(plane_displacement(u, u.atoms[acceptor - 1],
                                        u.atoms[np.array(plane) - 1])[1][0])
        face = 1 if side > 0 else -1 if side < 0 else None
    return nearest, face
