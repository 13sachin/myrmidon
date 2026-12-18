"""An Observable resolved to the measuring call that defines its number.

An Observable says what is measured in physical terms — the ligand's RMSD after the protein
backbone is superposed, the minimum distance between the ligand and the protein, heavy atoms
only, over the production stage. :func:`resolve` turns it into the extractor and the
parameters that define the number: the selections, the superposition, the reference frame.
A deliverable the researcher approved and an ad-hoc measurement both resolve here, so the
two are measured alike by construction. The atom filter applies to every side alike, so two
sides never differ in whether they count hydrogens.

Each side names a component, a group or a selection of the system's manifest; the atoms it
resolved to (analysis/selection.py) are selected by their ordinals, in MDAnalysis's 0-based
``index`` (the language ``observable_measure`` reads), and held to the atom filter the
restraints use too.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, Field

from myrmidon.analysis.observables import GROUPS, OBSERVABLES, offered, reads_of
from myrmidon.analysis.selection import (
    SelectionFinding,
    atom_words,
    index_selection,
    protocol_selection,
    structure_layout,
)
from myrmidon.analysis.selection import resolve as resolve_reference
from myrmidon.analysis.series import DEFAULT_STATISTICS, statistic_unit
from myrmidon.core.manifest import Manifest, NamedAtom, ResolvedSelection, selection_key
from myrmidon.core.observable import Observable, StateRef, Window, tuple_references
from myrmidon.core.stage_run import StageRun, StageRunError
from myrmidon.engines.registry import ObservableReader, observable_reader

if TYPE_CHECKING:
    from myrmidon.core.simulation import SimulationSpec
    from myrmidon.core.tool import ToolContext
    from myrmidon.core.workspace import Workspace

#: the kinds of component a selection by backbone or by alpha carbon has atoms in
POLYMERS = {"protein", "nucleic"}
#: the one tool every property is measured with
MEASURE_TOOL = "observable_measure"
#: what of a run a quantity is read from, as the researcher reads it
READS_WORDS = {"energy": "energy file", "run_log": "run log", "trajectory": "trajectory"}

Sides = dict[str, ResolvedSelection | SelectionFinding]


class Resolved(BaseModel):
    """The measuring call an Observable resolves to: the tool, what of the run it reads, the
    parameters that define the number; ``problems`` says what keeps it from being measured
    so, ``notes`` what is measurable but worth a second look."""

    name: str = ""
    tool: str
    reads: str = ""
    #: how the engine that ran the stage states the property, where it states it itself
    reader: ObservableReader | None = None
    params: dict[str, Any] = Field(default_factory=dict)
    over: str = ""
    statistics: list[str] = Field(default_factory=list)
    window: Window | None = None
    problems: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    description: str = ""

    def line(self) -> str:
        """The measurement as the researcher approves it: the quantity and its unit, the
        statistics over the window or the stage, and where it is read: the engine's file
        and its own term, or the trajectory and the selections that define the number."""
        prop = self.params.get("property", "")
        definition = OBSERVABLES.get(prop)
        if definition is None:  # a tool's own call
            said = ", ".join(f"{k} {v!r}" for k, v in self.params.items())
            return f"{self.tool}: {said}"
        unit = self.reader.unit if self.reader is not None else definition.unit
        per = (self.reader.drift_per if self.reader is not None else "") or "ns"
        profile = dict(definition.profile)
        asked = (["value"] if definition.kind == "scalar" else self.statistics or (
            definition.statistics() if definition.kind == "profile"
            else list(DEFAULT_STATISTICS)))

        def own(stat: str) -> str:  # a statistic's unit where it is not the quantity's
            u = (profile.get(stat) or unit) if definition.kind == "profile" else (
                statistic_unit(stat, unit, per))
            return "" if u == unit else f" ({u})" if u else " (no unit)"

        stats = ", ".join(f"{s}{own(s)}" for s in asked)
        where = (f" {self.window.words()} of {self.over}" if self.window is not None
                 else f" over {self.over}" if self.over else "")
        head = f"{prop} ({unit})" if unit else prop
        if self.reader is not None:
            source = READS_WORDS.get(self.reads, self.reads)
            return f"{head}: {stats}{where}; read from the {source} as {self.reader.term}"
        said = ", ".join(f"{k} {v!r}" for k, v in self.params.items() if k != "property")
        return (f"{head}: {stats}{where}; measured from the trajectory"
                + (f" ({self.description})" if self.description else "")
                + (f": {said}" if said else ""))


def side_names(observable: Observable) -> list[str]:
    """The subsystems an Observable names that its property takes: its target, its
    reference, what it superposes on."""
    o = observable
    found = OBSERVABLES.get(o.property)
    takes = found.takes if found is not None else frozenset()
    named = (("target", o.target), ("reference", o.reference),
             ("align_to", o.align_to.subsystem if o.align_to else ""))
    return list(dict.fromkeys([*(n for field, n in named if n and field in takes),
                               *tuple_references(o)]))


def sides_of(ctx: ToolContext, spec: SimulationSpec | None, manifest: Manifest | None,
             observable: Observable) -> Sides:
    """The atoms each subsystem an Observable names resolved to: what the protocol states of
    it (the selection it pins, or an older file's subsystem); a name a pinning protocol does
    not pin, what its manifest resolves it to, with the selections the protocol defines. A
    serial with no manifest to read it in is the structure file's own, and no side."""
    out: Sides = {}
    pins = spec is not None and bool(spec.system.resolved
                                     or spec.system.manifest is not None)
    endpoints = tuple_references(observable)
    for name in side_names(observable):
        ref = endpoints.get(name, name)
        if isinstance(ref, int) and manifest is None:
            continue
        if spec is not None and (not pins or name in spec.system.resolved
                                 or manifest is None):
            out[name] = protocol_selection(ctx, spec, ref, manifest)
        elif spec is not None:
            out[name] = resolve_reference(manifest, ref, spec.system.selections,
                                          ctx.workspace)
        elif manifest is None:
            out[name] = SelectionFinding("SELECTION_NO_MANIFEST", "no manifest of the system "
                                         "to read it against: name the topology and structure")
        else:
            out[name] = resolve_reference(manifest, ref, ws=ctx.workspace)
    return out


def kinds_of(manifest: Manifest, selection: ResolvedSelection) -> set[str]:
    """The kinds of every component a selection's atoms fall in."""
    return {c.kind for c in manifest.components for a, b in selection.spans
            if a <= c.end and c.start <= b}


def _named(o):
    return {f: getattr(o, f) for f in ("pairs", "angles", "dihedrals") if getattr(o, f)}


def _definition(o: Observable, spec: SimulationSpec | None, name: str) -> Resolved:
    """Resolve the property and its arguments before binding atoms."""
    label = name or o.property
    out = Resolved(name=name, tool=MEASURE_TOOL, over=o.over, statistics=list(o.statistics),
                   window=o.window)
    found = offered().get(o.property)
    if found is None:
        out.problems.append(f"{label}: no property {o.property!r}; properties: " + "; ".join(
            f"{group}: {', '.join(n for n in names if n in offered())}"
            for group, names in GROUPS.items()))
        return out
    stage = spec.stage(o.over) if spec else None
    out.reader = reader_of(o.property, stage)
    out.reads = out.reader.reads if out.reader is not None else reads_of(o.property)
    if silent := silent_engine(o.property, stage):
        out.problems.append(silent_words(label, o.property, silent, stage, spec))
        return out
    out.problems += [f"{label}: {why}" for why in asked_problems(found, o, stage)]
    if out.problems:
        return out
    state = o.reference_state
    stated = {"target": o.target, "reference": o.reference, "align_to": o.align_to,
              "reference_state": state if state is not None and state.kind != "stage_start"
              else None}
    out.notes += [f"{label}: {o.property} takes no {field}; measured without it"
                  for field, value in stated.items() if value and field not in found.takes]

    out.params = {"property": o.property}
    named = _named(o)
    if set(named) - {found.named_atoms}:
        out.problems.append(f"{label}: {o.property} does not measure named "
                            + " or ".join(named))
    return out


def resolve(observable: Observable, spec: SimulationSpec | None, manifest: Manifest | None,
            sides: Sides, name: str = "", ws: Workspace | None = None,
            ran: bool = True) -> Resolved:
    """The extractor and the parameters that measure ``observable`` over the run of its
    stage, each side the atoms it resolved to (``sides``) in ``manifest``. Only what the
    Observable states is set: a side it leaves unnamed is the call's own selection. In the
    study's workspace ``ws`` a reference state becomes the file it names (:func:`state_file`):
    a structure file always, the end of a stage once the stages have ``ran``; before, as a
    protocol is written, a stage's end is only read."""
    o = observable
    out = _definition(o, spec, name)
    if out.problems or out.reads != "trajectory":
        return out
    label = name or o.property
    found = OBSERVABLES[o.property]
    state = o.reference_state
    named = _named(o)

    def side(ref: str, role: str, atoms: str) -> tuple[str, set[str]] | None:
        held = sides.get(ref)
        if not isinstance(held, ResolvedSelection):
            out.problems.append(f"{label}: its {role} {ref!r} " + (
                held.message if isinstance(held, SelectionFinding)
                else "is resolved to no atoms of the system"))
            return None
        kinds = kinds_of(manifest, held) if manifest is not None else set()
        if atoms in ("backbone", "ca") and manifest is not None and not kinds & POLYMERS:
            out.problems.append(f"{label}: {ref} is no protein or nucleic acid, which has "
                                f"no {atoms} atoms; take its heavy atoms or all of them")
            return None
        return index_selection(held.spans, atoms), kinds

    out.params["metric"] = found.extractor
    if found.combines:
        out.params["combine"] = found.combines
    out.params |= {k: v for k in ("cutoff_angstrom", "angle_cutoff_deg", "element", "identity")
                   if (v := getattr(o, k)) is not None}
    if found.kind == "profile" and o.window is not None and o.window.from_ps is not None:
        out.params["start_ps"] = o.window.from_ps  # the frames the profile is computed from
    if found.named_atoms in named:
        tuples = {}
        for tuple_name, atoms in named[found.named_atoms].items():
            ordinals = []
            for atom in atoms:
                ref = atom.selection() if isinstance(atom, NamedAtom) else atom
                held = sides.get(selection_key(ref))
                if held is None and isinstance(atom, int):
                    ordinals.append(atom)  # a serial of the structure file, no manifest
                elif not isinstance(held, ResolvedSelection):
                    out.problems.append(f"{label}: {tuple_name}: " + (
                        held.message if isinstance(held, SelectionFinding)
                        else "endpoint has no pinned atoms"))
                elif len(held.atoms()) != 1:
                    out.problems.append(f"{label}: {tuple_name}: endpoint names "
                                        f"{len(held.atoms())} atoms; name exactly one")
                else:
                    ordinals.append(held.atoms()[0])
            if len(ordinals) == len(atoms):
                tuples[tuple_name] = tuple(ordinals)
        out.params[found.named_atoms] = tuples
        if manifest is not None:
            out.description = f"{o.property} of " + "; ".join(
                f"{name}: " + ", ".join(atom_words(manifest, a) for a in atoms)
                for name, atoms in tuples.items())
    atoms = o.atoms or "heavy"
    if "target" in found.takes and o.target and (
            target := side(o.target, "target", atoms)):
        out.params["selection"] = target[0]
    if "reference" in found.takes and o.reference and (
            ref := side(o.reference, "reference", atoms)):
        out.params["selection2"] = ref[0]
    if not found.superposes:
        return out
    if o.align_to is not None and (
            fit := side(o.align_to.subsystem, "superposition", o.align_to.atoms)):
        out.params["fit_selection"] = fit[0]
        if o.align_to.subsystem == o.target and not fit[1] & POLYMERS:
            out.notes.append(
                f"{label}: superposed on {o.target} itself, the {o.property} measures the "
                f"change of {o.target}'s shape, not where it sits; its pose in a binding site "
                "is measured after superposing the macromolecule (align_to a protein or "
                "nucleic subsystem)")
    if state is None:
        return out
    if state.kind == "stage_start":
        out.params["reference_frame"] = 0
    elif ws is not None and (ran or state.kind == "structure"):
        path, why = state_file(state, ws, manifest)
        if path:
            out.params["reference_structure"] = path
        else:
            out.problems.append(f"{label}: {why}")
    return out


def reader_of(name: str, stage) -> ObservableReader | None:
    """How the engine that runs ``stage`` states the property ``name`` of its run; with no
    stage, how the first engine that reads it where the registry says does."""
    from myrmidon.knowledge.methods import running_adapter

    if stage is None:
        return observable_reader(name, None, reads_of(name))
    engine = running_adapter(stage)
    return observable_reader(name, engine, "") if engine is not None else None


def silent_words(label: str, name: str, engine: str, stage, spec) -> str:
    """Why a property is not measured over a stage whose engine states none of it: what that
    engine states, and the stages whose engine states the property asked."""
    from myrmidon.engines.registry import adapter

    states = [n for n in offered()
              if adapter(engine).observable_reader and adapter(engine).observable_reader(n)]
    others = [s.name for s in spec.stages if reader_of(name, s) is not None]
    return (f"{label}: {engine} runs {stage.name} and states no {name} of its runs; it states "
            f"{', '.join(states) or 'none of the properties'}"
            + (f"; {name} is stated over {', '.join(others)}" if others else ""))


def asked_problems(definition, o: Observable, stage) -> list[str]:
    """What a deliverable asks that its property cannot give: statistics or a window of one
    number, a time statistic of a profile, a target its engine states no quantity of, a
    window outside the stage."""
    out = []
    if definition.kind == "scalar" and (o.statistics or o.window):
        out.append(f"{o.property} is one number: state neither statistics nor a window")
    lacking = [s for s in o.statistics if s not in definition.statistics()]
    if lacking and definition.kind != "scalar":
        out.append(f"{o.property} is "
                   + ("a profile, not a series over time" if definition.kind == "profile"
                      else "a series over time")
                   + f": it has no {', '.join(lacking)}; it states "
                   + ", ".join(definition.statistics()))
    if definition.kind == "profile" and o.window is not None and o.window.from_ps is None:
        out.append(f"{o.property} is a profile over the frames from a time: its window "
                   "states from_ps")
    reader = reader_of(o.property, stage)
    if (o.target and reader is not None and reader.of_region and stage is not None):
        region = [c for c in (stage.qm_region.components if stage.qm_region else [])
                  if isinstance(c, str)]
        if region != [o.target]:
            out.append(f"the engine running {stage.name} states the {o.property} of its quantum "
                       f"region ({', '.join(region) or 'none'}), not of {o.target!r}: leave "
                       "target unset or name that region")
    length = stage.duration_ps if stage is not None else None
    if o.window is not None and length:
        if o.window.last_ps is not None and o.window.last_ps > length:
            out.append(f"its window, the last {o.window.last_ps:g} ps, is longer than "
                       f"{stage.name}'s {length:g} ps")
        if o.window.from_ps is not None and o.window.from_ps >= length:
            out.append(f"its window begins at {o.window.from_ps:g} ps, after {stage.name}'s "
                       f"{length:g} ps end")
    return out


def silent_engine(name: str, stage) -> str:
    """The engine that runs ``stage`` where it states nothing of the property ``name``, a
    property only an engine states of its own runs; "" where it does, or no engine does."""
    from myrmidon.knowledge.methods import running_adapter

    if stage is None or observable_reader(name, None, reads_of(name)) is None:
        return ""
    engine = running_adapter(stage)
    return engine.name if engine is not None and reader_of(name, stage) is None else ""


def reads_over(name: str, stage) -> str:
    """What of a run of ``stage`` states the property ``name``: what the engine that runs it
    reads it from, else what the registry says."""
    reader = reader_of(name, stage)
    return reader.reads if reader is not None else reads_of(name)


def state_file(state: StateRef, ws: Workspace, manifest: Manifest | None) -> tuple[str, str]:
    """(the structure file a reference state other than a stage's first frame is, why there
    is none): the structure the latest collected run of a stage left, unchanged since; or a
    structure file whose atoms are the manifest's, ordinal by ordinal."""
    if state.kind == "stage_end":
        try:
            art = StageRun.of(ws, state.stage).artifact("structure")
        except StageRunError as exc:
            return "", (f"measured from {state.words()}: {exc}; run it, or measure from "
                        "another state")
        rel, path = art.path, ws.root / art.path
    else:
        rel, path = state.path, ws.resolve(state.path)
        if not path.is_file():
            return "", f"no structure file {state.path} to measure from"
    differs = structure_layout(path, manifest) if manifest is not None else ""
    if differs:
        return "", (f"{rel} is not the system's atoms in the manifest's order "
                    f"({differs}), so no frame can be superposed on it atom by atom")
    return rel, ""


def resolve_deliverable(spec: SimulationSpec, name: str, d: Observable, sides: Sides,
                        manifest: Manifest | None = None, ws: Workspace | None = None,
                        ran: bool = True) -> Resolved:
    """The measuring call of the protocol's observable ``name``: the Observable resolved,
    held to naming every subsystem its property relates; one a tool measures by its own
    parameters, that call."""
    if not d.property:  # a deliverable stated as a tool's own call
        return Resolved(name=name, tool=d.tool, params=dict(d.params), over=d.over,
                        statistics=list(d.statistics))
    out = resolve(d, spec, manifest, sides, name=name, ws=ws, ran=ran)
    return _required(out, name, d)


def deliverable_problems(name: str, d: Observable) -> list[str]:
    """What prevents the stated measurement from binding, before a system is available."""
    return _required(_definition(d, None, name), name, d).problems if d.property else []


def _required(out, name, d):
    found = OBSERVABLES.get(d.property)
    if found is None or found.stated_by != "extractor":
        return out
    if "target" not in found.takes and not getattr(d, found.named_atoms or "pairs"):
        out.problems.append(f"{name}: a {d.property} names its atoms, which a "
                            f"deliverable must state in {found.named_atoms or 'pairs'}")
    elif "target" in found.takes and not d.target:
        out.problems.append(f"{name}: {d.property} is measured on a target subsystem")
    elif "reference" in found.takes and not d.reference and not found.reference_optional:
        out.problems.append(f"{name}: {d.property} relates the target to a reference "
                            "subsystem")
    return out
