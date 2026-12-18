"""A QM/MM study's built system as its compile reads it: the deposited labels the spec names
bound to the copies the build kept, the QM region it holds with its charge, and each
measurement defined as a protocol observable on it."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from myrmidon.core.manifest import NamedAtom, SelectionDefinition
from myrmidon.core.simulation import QMBoundary
from myrmidon.core.study_spec import PAIR_QUANTITIES, Measure, resname
from myrmidon.core.tool import ToolContext
from myrmidon.workflows.qmmm.spec import QMMMSpec


def _group(manifest, word: str) -> str | None:
    """The manifest group a spec's group word names: itself, or for ``water`` the group
    whose components are all solvent."""
    if word in manifest.groups:
        return word
    kinds = {c.molecule: c.kind for c in manifest.components}
    if word == "water":
        return next((g for g, ids in manifest.groups.items() if ids and all(
            kinds.get(i.rpartition("#")[0]) == "solvent" for i in ids)), None)
    return None


def _kept_copies(spec: QMMMSpec, manifest) -> dict[str, SelectionDefinition | None]:
    """Each kept hetero group, crystal water and ligand, by its deposited label, as the copy
    of the built system that holds it; None where that copy is not the residue the label
    names. The selection writes the kept residues after the polymer, each residue name a
    chain of its own in the order the spec keeps them and a name's copies in deposit order;
    the build places each ligand after them, in the order the spec keeps them, before it
    adds solvent and ions."""
    keep = spec.system.keep
    if keep is None:
        return {}
    labels = keep.hetero + keep.waters
    names = list(dict.fromkeys(resname(label) for label in labels))
    ordered = [label for name in names for label in sorted(
        (lab for lab in labels if resname(lab) == name), key=_resnumber)] + keep.ligands
    copies = [(f"{c.molecule}#{c.index + n}", {a.resname for a in manifest.templates[c.molecule]})
              for c in manifest.components if c.kind not in ("protein", "nucleic")
              for n in range(c.copies)]
    waters = _waters()
    out = {}
    for label, (cid, held) in zip(ordered, copies, strict=False):
        name = resname(label)
        same = held == {name} or (name in waters and held <= waters)
        out[label] = SelectionDefinition(of=cid) if same else None
    return out


def _resnumber(label: str) -> int:
    return int(re.search(r"(-?\d+)[A-Za-z]?$", label).group(1))


def _waters() -> set[str]:
    from myrmidon.knowledge.chemistry import water_names

    return set(water_names())


def _bound_system(ctx: ToolContext, spec: QMMMSpec, files: dict[str, str],
                  states: dict, problems: list[str], manifest=None):
    """One built system read for the spec: its manifest, a way to name a deposited label's
    residue in it, and the QM region it holds with its charge (the states stated, crystal
    waters neutral, the rest from the topology's whole residues, so a residue cut at C-alpha
    to C-beta keeps its side chain's formal charge). None where it cannot be read."""
    from myrmidon.analysis.selection import protocol_manifest, protocol_selection, union
    from myrmidon.core.manifest import ResolvedSelection
    from myrmidon.core.simulation import SimulationSpec

    system_files = [{"path": path, "kind": kind} for kind, path in files.items()]
    bound = SimulationSpec.model_validate({"system": {"files": system_files}, "stages": []})
    if manifest is None:
        manifest = protocol_manifest(ctx, bound)
    if manifest is None:
        problems.append("system: the built system has no manifest to bind labels to")
        return None
    copies = _kept_copies(spec, manifest)
    problems += [f"system.keep: {label} is not the copy of the built system it was kept as"
                 for label, held in copies.items() if held is None]

    def labelled(label: str) -> SelectionDefinition | None:
        """A residue by its deposited label: the copy it was kept as, else the group that
        holds a residue of that label (a supplied system whose residues carry them)."""
        if label in copies:
            return copies[label]
        for group in manifest.groups:
            definition = SelectionDefinition(of=group, residues=[label], numbering="deposit")
            if isinstance(protocol_selection(ctx, bound, definition, manifest),
                          ResolvedSelection):
                return definition
        problems.append(f"{label}: no residue of the built system carries this label")
        return None

    def protein(labels: list[str], atoms: str | None = None) -> SelectionDefinition:
        return SelectionDefinition(of="protein", residues=labels, numbering="deposit",
                                   **({"atoms": atoms} if atoms else {}))

    region = spec.method.region
    kept = {label: labelled(label) for label in region.ligands + region.hetero + region.waters}
    components = ([protein(region.residues, "sidechain")] if region.residues else []) + [
        d for d in kept.values() if d is not None]

    def stated_charge(label: str) -> int | None:
        state = states.get(label) or states.get(resname(label))
        if state is None:
            return None
        return state.net_charge if state.ligand else state.charge

    stated = {label: stated_charge(label) for label in kept
              if stated_charge(label) is not None}
    rest = [d for label, d in kept.items()
            if d is not None and label not in stated and label not in region.waters]
    parts = ([protein(region.residues)] if region.residues else []) + rest
    found = [protocol_selection(ctx, bound, d, manifest) for d in parts]
    total = (None if any(not isinstance(f, ResolvedSelection) for f in found)
             else union(manifest, found, "spec-region").charge if found else 0.0)
    charge = region.charge
    if charge is None and total is not None and abs(total - round(total)) <= 1e-3:
        charge = round(total) + sum(stated.values())
    elif charge is None and region.residues:
        problems.append(f"method.region: its atoms' charges sum to {total}, no integer; "
                        "state each kept group's charge (system.states) or the region's")
        return None
    held = {"components": [c.model_dump(mode="json") for c in components],
            **({"charge": charge} if charge is not None else {}),
            "multiplicity": region.multiplicity,
            "boundaries": [QMBoundary(core=NamedAtom(of="protein", residue=label, name="CB"),
                                      cap=NamedAtom(of="protein", residue=label, name="CA")
                                      ).model_dump(mode="json")
                           for label in region.residues]}
    def holds(atom: dict) -> bool:
        return isinstance(protocol_selection(
            ctx, bound, NamedAtom.model_validate(atom).selection(), manifest), ResolvedSelection)

    return _System(files=files, manifest=manifest, kept=list(copies), labelled=labelled,
                   region=held, holds=holds, renamed=proton_exchanges(states))


@dataclass
class _System:
    """A built system as the compile reads it: its files and manifest, the labels it keeps,
    how a label names its residue, and the QM region it holds."""

    files: dict[str, str]
    manifest: object
    kept: list[str]
    labelled: object
    region: dict
    #: whether the built system holds an atom as the protocol names it
    holds: object = None
    #: per residue label, the deposited atom names whose built names differ (``OD1``: ``OD2``)
    renamed: dict[str, dict[str, str]] = field(default_factory=dict)


def proton_exchanges(states: dict) -> dict[str, dict[str, str]]:
    """Per residue label, the deposited name of each atom whose name the build exchanges to
    place the proton where a state states it, as the built system names it."""
    from myrmidon.knowledge.chemistry import proton_sites

    out = {}
    for label, state in states.items():
        sites = proton_sites(state.form) if state.proton_on else ()
        if sites and state.proton_on != sites[-1]:
            out[label] = {sites[0]: sites[-1], sites[-1]: sites[0]}
    return out


def _atom(atom: str, system: _System) -> dict | None:
    """A spec's atom as the protocol names it: ``A:ASP189:OD1`` within the residue its label
    names; ``BEN:N2`` within the one kept copy of that residue name, else the component or
    group of that name."""
    *where, name = atom.split(":")
    label = ":".join(where)
    if len(where) == 1:
        kept = [lab for lab in system.kept if resname(lab) == label]
        if len(kept) != 1:
            return NamedAtom(of=label, name=name).model_dump(mode="json")
        label = kept[0]
    held = system.labelled(label)
    if held is None:
        return None
    return NamedAtom(of=held.of, residue=label if held.residues else "",
                     name=system.renamed.get(label, {}).get(name, name)).model_dump(mode="json")


def _subsystem(word: str, system: _System, selections: dict, as_name: str) -> str | None:
    """A spec's subsystem word as the protocol names it: a residue's label, held as a named
    selection; a group of the built system; None where it is neither."""
    if ":" in word:
        held = system.labelled(word)
        if held is None:
            return None
        selections[as_name] = held.model_dump(mode="json")
        return as_name
    return _group(system.manifest, word)


def _observable(name: str, measure: Measure, system: _System, selections: dict,
                problems: list[str], arm: str = "") -> dict | None:
    """The protocol observable a spec's measurement defines on one built system (the arm's,
    where each arm is built on its own), over the stage set later."""
    out: dict = {"property": measure.quantity}
    lost = len(problems)
    if measure.quantity in PAIR_QUANTITIES:
        out["pairs"] = {}
        for pair, ends in (measure.arm_pairs.get(arm) or measure.pairs).items():
            atoms = [_atom(atom, system) for atom in ends]
            absent = [atom for atom, held in zip(ends, atoms, strict=True)
                      if held is not None and system.holds and not system.holds(held)]
            problems += [f"measure.{name}.pairs.{pair}: {atom} is no atom of the built system"
                         + (f" of arm {arm}" if arm else "") for atom in absent]
            if None not in atoms and not absent:
                out["pairs"][pair] = atoms
    if measure.quantity == "coordination_number":
        target = _subsystem(measure.of, system, selections, f"{name}_of")
    if measure.quantity == "donor_occupancy":  # one atom, held as a named selection
        atom = _atom(measure.of, system)
        target = None if atom is None else f"{name}_of"
        if atom is not None:
            selections[target] = NamedAtom.model_validate(atom).selection().model_dump(
                mode="json")
    if measure.quantity in ("coordination_number", "donor_occupancy"):
        groups = [_group(system.manifest, g) for g in measure.candidates.groups]
        problems += [f"measure.{name}.candidates.groups: {g!r} is no group of the built system"
                     for g, held in zip(measure.candidates.groups, groups, strict=True)
                     if held is None]
        if target is None and not problems[lost:]:
            problems.append(f"measure.{name}.of: {measure.of!r} names nothing of the built "
                            "system")
        out.update({"target": target, "reference": groups[0],
                    "cutoff_angstrom": measure.distance.cutoff_angstrom})
        if measure.quantity == "donor_occupancy":
            out.update({"identity": measure.identity or "atom",
                        **({"element": measure.candidates.element}
                           if measure.candidates.element else {})})
    if measure.quantity in ("hydrogen_bonds", "rmsd"):
        out["target"] = _subsystem(measure.of, system, selections, f"{name}_of")
        if measure.reference:
            out["reference"] = _subsystem(measure.reference, system, selections,
                                          f"{name}_reference")
        if measure.distance is not None:
            out["cutoff_angstrom"] = measure.distance.cutoff_angstrom
        if measure.angle_cutoff_deg is not None:
            out["angle_cutoff_deg"] = measure.angle_cutoff_deg
        if measure.align_to is not None:
            out["align_to"] = {"subsystem": _subsystem(
                measure.align_to.subsystem, system, selections, f"{name}_align"),
                "atoms": measure.align_to.atoms}
        unnamed = [word for word, held in ((measure.of, out["target"]), (
            measure.reference, out.get("reference")), (
            measure.align_to and measure.align_to.subsystem,
            (out.get("align_to") or {}).get("subsystem"))) if word and held is None]
        problems += [f"measure.{name}: {word!r} is no label or group of the built system"
                     for word in unnamed]
    if measure.quantity in ("dipole_moment", "interaction_energy") and measure.of:
        out["target"] = _subsystem(measure.of, system, selections, f"{name}_of")
    return None if problems[lost:] else out


def _unbound(measure: Measure, stages: set[str], chains: set[str], protocol: str
             ) -> list[str]:
    out = []
    counted = measure.quantity in ("coordination_number", "donor_occupancy")
    if counted and len(measure.candidates.groups) > 1:
        out.append(f"candidates.groups: a {measure.quantity} is of one group; measure each "
                   "group on its own")
    if measure.quantity == "coordination_number":
        if measure.identity == "atom":
            out.append("identity: a coordination number counts molecules; the occupancy of "
                       "each atom is a donor_occupancy")
        if measure.candidates.element is not None:
            out.append("candidates.element: a coordination count takes whole molecules of "
                       "its groups")
        if ":" not in measure.of or measure.of.count(":") > 1:
            out.append(f"of: {measure.of!r} is no residue label (A:MG130)")
    if measure.quantity == "donor_occupancy" and (
            ":" not in measure.of or measure.of.count(":") == 1
            and (measure.of.split(":")[0] in chains or len(measure.of.split(":")[0]) == 1)):
        out.append(f"of: {measure.of!r} is no atom: a residue's (A:MG130:MG) or a ligand's "
                   "by its residue name (BEN:N2)")
    if measure.over not in stages:
        out.append(f"over: no stage of {protocol} is named {measure.over!r}")
    return out
