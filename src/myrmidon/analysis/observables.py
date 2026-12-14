"""Every observable the harness measures: a physical quantity, named as a methods section
names it, stated one of two ways. An extractor measures it from any engine's files (a
trajectory's RMSD); or each engine that states it declares a reader in its adapter (the
temperature of a run). A property no extractor and no registered engine states is not
offered. The one builder, :func:`build_quantities`, turns what a reader or an extractor found into
the quantity, its name and unit taken from the declaration alone, its statistics from the
one summary of a series (analysis/series.py). A new quantity is one entry here and, per engine that
states it, one reader."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, ConfigDict

from myrmidon.analysis.series import (
    DEFAULT_STATISTICS,
    MAX_BLOCKS,
    STATISTICS,
    series_progress,
    statistic_unit,
    summarize_series,
)
from myrmidon.core.observable import Extracted, Quantity, Window
from myrmidon.core.validation import Finding

if TYPE_CHECKING:
    from myrmidon.engines.registry import ObservableReader

Side = Literal["target", "reference", "align_to", "reference_state"]
#: what of a run a property is measured from
Reads = Literal["trajectory", "energy", "run_log"]
#: a value at each time, one number, or a summary over atoms or distance
Kind = Literal["series", "scalar", "profile"]


class ObservableDef(BaseModel):
    """One property: the physical quantity, the names an extractor also knows it by, how it
    is stated (by a shared extractor or by the engines), the physical fields of an
    Observable it takes, what it is (a series, one number, a profile), its meaning, for an
    extractor's the extractor and its unit, and for a profile the statistics it states,
    each with its unit ("" the quantity's own)."""

    model_config = ConfigDict(frozen=True)

    name: str
    meaning: str
    aliases: tuple[str, ...] = ()
    stated_by: Literal["extractor", "engine"]
    takes: frozenset[Side] = frozenset()
    kind: Kind = "series"
    extractor: str = ""
    unit: str = ""
    profile: tuple[tuple[str, str], ...] = ()
    #: the Observable's field naming its atoms, for a property of named atoms
    named_atoms: Literal["", "pairs", "angles", "dihedrals"] = ""
    #: a property that states one quantity from its pairs at each frame: their difference
    #: (the first less the second) or their minimum
    combines: Literal["", "difference", "minimum"] = ""
    #: a periodic angle in degrees, summarised on the circle (analysis/series.py)
    periodic_deg: bool = False
    #: a property of the target alone where no reference is named
    reference_optional: bool = False

    @property
    def superposes(self) -> bool:
        return "align_to" in self.takes

    def statistics(self) -> list[str]:
        """The statistics a deliverable of this property may ask for."""
        return ([] if self.kind == "scalar" else [s for s, _ in self.profile]
                if self.kind == "profile" else [s for s in STATISTICS if self.periodic_deg
                                                or s != "circular_concentration"])


_ONE = frozenset({"target"})
_TWO = frozenset({"target", "reference"})
_FIT = frozenset({"target", "align_to", "reference_state"})


def _engine(name: str, meaning: str, **more) -> ObservableDef:
    return ObservableDef(name=name, meaning=meaning, stated_by="engine", **more)


def _extractor(name: str, meaning: str, extractor: str, unit: str, **more) -> ObservableDef:
    return ObservableDef(name=name, meaning=meaning, stated_by="extractor",
                         extractor=extractor, unit=unit, **more)


#: every property, grouped as a caller reads them (``GROUPS``)
OBSERVABLES: dict[str, ObservableDef] = {d.name: d for d in (
    _engine("temperature", "kinetic temperature of the ions"),
    _engine("pressure", "pressure of the periodic cell"),
    _engine("density", "mass density of the cell"),
    _engine("volume", "volume of the cell"),
    _engine("potential_energy", "configurational energy"),
    _engine("kinetic_energy", "kinetic energy of the ions"),
    _engine("total_energy", "potential plus kinetic energy"),
    _engine("conserved_energy", "the quantity the integrator conserves, thermostat and "
            "barostat work included"),
    _engine("density_fitting", "energy of the density-guided forces that bias the fitted "
            "atoms toward a reference density"),
    _engine("interaction_energy", "short-range Coulomb and Lennard-Jones energy between "
            "the stage's energy groups, summed over the pairs of two different groups, "
            "with its two parts (coulomb_sr, lj_sr); no long-range electrostatics"),
    _extractor("rmsd", "RMSD of the target after superposing align_to", "rmsd", "Å",
               takes=_FIT),
    _extractor("rmsf", "per-atom fluctuation of the target after superposing align_to",
               "rmsf", "Å", takes=_FIT, kind="profile",
               profile=(("mean", ""), ("sd", ""), ("min", ""), ("max", ""))),
    _extractor("radius_of_gyration", "radius of gyration of the target", "rg", "Å",
               aliases=("rg",), takes=_ONE),
    _engine("dipole_moment", "magnitude of the dipole moment of the target", takes=_ONE),
    _engine("qm_temperature", "kinetic temperature of the quantum region's ions in a coupled "
            "run"),
    _engine("mm_temperature", "kinetic temperature of the classical region's ions in a "
            "coupled run"),
    _extractor("min_distance", "smallest distance between the target and the reference",
               "mindist", "Å", aliases=("mindist",), takes=_TWO),
    _extractor("contacts", "residues of the target in contact with the reference",
               "contacts", "", takes=_TWO, kind="scalar"),
    _extractor("rdf", "radial distribution of the reference about the target", "rdf",
               "", takes=_TWO, kind="profile",
               profile=(("peak_position_a", "Å"), ("peak_height", ""))),
    _extractor("hydrogen_bonds", "hydrogen bonds within the target, or between the target "
               "and the reference, each a donor–hydrogen bond of the topology within the "
               "donor–acceptor distance and D–H···A angle", "hydrogen_bonds", "",
               aliases=("hbonds",), takes=_TWO, reference_optional=True),
    _extractor("coordination_number", "how many molecules of the reference (each water, "
               "ion or residue a copy of its own) have an atom within the cutoff of the "
               "target", "coordination_number", "", aliases=("hydration_number",),
               takes=_TWO),
    _extractor("donor_occupancy", "fraction of frames each candidate donor of the reference "
               "(each atom of the element stated, else each polar atom; or each residue copy) "
               "has an atom within the cutoff of the target", "donor_occupancy", "fraction",
               takes=_TWO),
    # its atoms are the call's own: no subsystem names them
    _extractor("pair_distance", "distance of each named atom pair", "pair_distance", "Å",
               named_atoms="pairs"),
    _extractor("pair_difference", "distance of the first of two named atom pairs less that of "
               "the second, at each frame (a proton's O-H less its H···O distance)",
               "pair_distance", "Å", named_atoms="pairs", combines="difference"),
    _extractor("pair_minimum", "smallest distance of the named atom pairs at each frame",
               "pair_distance", "Å", named_atoms="pairs", combines="minimum"),
    _extractor("bond_angle", "angle of each named atom triple at its middle atom",
               "bond_angle", "deg", aliases=("angle",), named_atoms="angles"),
    _extractor("dihedral", "dihedral angle of each named atom quadruple about its middle "
               "bond", "dihedral", "deg", aliases=("torsion",), named_atoms="dihedrals",
               periodic_deg=True),
)}

#: the groups a caller reads the properties in, by what each takes
GROUPS: dict[str, tuple[str, ...]] = {
    "of the whole system over a stage": ("temperature", "pressure", "density", "volume",
                                         "potential_energy", "kinetic_energy",
                                         "total_energy", "conserved_energy",
                                         "density_fitting"),
    "between the energy groups of a stage": ("interaction_energy",),
    "of a target": ("rmsd", "rmsf", "radius_of_gyration", "dipole_moment"),
    "of the two regions of a coupled stage": ("qm_temperature", "mm_temperature"),
    "between a target and a reference": ("min_distance", "contacts", "rdf",
                                         "hydrogen_bonds", "coordination_number",
                                         "donor_occupancy"),
    "on named atoms": ("pair_distance", "pair_difference", "pair_minimum", "bond_angle",
                       "dihedral"),
}


def _readers(name: str) -> list[tuple[str, ObservableReader]]:
    """(engine, its reader) for each registered engine that states the property ``name``."""
    from myrmidon.engines.registry import adapters

    found = []
    for adapter in adapters():
        reader = adapter.observable_reader(name) if adapter.observable_reader else None
        if reader is not None:
            found.append((adapter.name, reader))
    return found


def offered() -> dict[str, ObservableDef]:
    """The properties a caller may ask for here: each an extractor states, or a registered
    engine declares a reader of."""
    return {n: d for n, d in OBSERVABLES.items()
            if d.stated_by == "extractor" or _readers(n)}


def property_named(name: str) -> str:
    """The property a name means: itself, or the property an alias names ("mindist" is
    min_distance); the name as given when neither."""
    if name in OBSERVABLES:
        return name
    return next((d.name for d in OBSERVABLES.values() if name in d.aliases), name)


def reads_of(name: str) -> Reads:
    """What of a run states a property: a trajectory for an extractor's; else what the
    first registered engine that states it reads."""
    definition = OBSERVABLES[name]
    if definition.stated_by == "extractor":
        return "trajectory"
    found = _readers(name)
    return found[0][1].reads if found else "trajectory"


def build_quantities(definition: ObservableDef, reader: ObservableReader | None,
                     found: Extracted, statistics: list[str], window: Window | None = None,
                     blocks: int = MAX_BLOCKS) -> tuple[list[Quantity], list[Finding]]:
    """The quantities a measurement states, built from the declaration: a series summarised
    (analysis/series.py) in the statistics asked (``DEFAULT_STATISTICS`` when none), over
    ``window``, with its progress over that window in ``blocks`` contiguous blocks; one
    number as ``value``; a profile's
    summary as its extractor gives it.
    Name and unit are the definition's for an extractor, the reader's for an engine's
    quantity, whose own term is ``read_as``. A statistic the series cannot give is a
    finding with its reason; nothing found is no quantity."""
    unit = reader.unit if reader is not None else definition.unit
    term = reader.term if reader is not None else ""
    drift_per = reader.drift_per if reader is not None and reader.drift_per else "ns"
    asked = list(statistics) or list(DEFAULT_STATISTICS)
    out: list[Quantity] = []
    notes: list[Finding] = []
    for label, series in found.series.items():
        name = label or definition.name
        periodic = definition.periodic_deg
        values, absent = summarize_series(series, asked, drift_per, window, periodic)
        if values:
            units = {k: u for k in values if (u := statistic_unit(k, unit, drift_per)) != unit}
            out.append(Quantity(name=name, unit=unit, statistics=values,
                                series=found.series_file, read_as=term, units=units,
                                progress=series_progress(series, window, blocks,
                                                         periodic_deg=periodic)))
        notes += [Finding(id="STATISTIC_NOT_ESTIMATED", message=f"{name}: no {stat}: {why}")
                  for stat, why in absent.items()]
    stated = ({"value": found.value} if found.value is not None else {}) | found.profile
    held = {k: v for k, v in stated.items() if not statistics or k in statistics
            or k == "value"}
    if held:
        units = {k: u for k, u in definition.profile if u and u != unit and k in held}
        out.append(Quantity(name=definition.name, unit=unit, statistics=held,
                            series=found.series_file, read_as=term, units=units))
    lacking = [s for s in statistics if s not in stated] if stated else []
    if lacking:
        notes.append(Finding(
            id="STATISTIC_NOT_HELD", message=f"{definition.name} is "
            + ("one number" if found.value is not None else "a profile")
            + f": it holds {', '.join(stated)}, not {', '.join(lacking)}",
            details={"holds": list(stated), "asked": lacking}))
    out += [Quantity(name=label, unit=unit, statistics={"value": v}, read_as=term)
            for label, v in found.values.items()]
    return out, notes


def observable_contracts(names: list[str] | None = None) -> list[dict]:
    """What each property offered reports, as a caller reads it before writing a
    deliverable: its name, meaning, aliases, what it takes, its kind, the statistics it
    has, and per engine that states it (or any engine, for an extractor's) what is read,
    the engine's own term and the unit."""
    out = []
    for name, d in offered().items():
        if names and name not in names:
            continue
        def units(unit: str, drift_per: str, d: ObservableDef = d) -> dict[str, str]:
            if d.kind == "scalar":
                return {"value": unit}
            if d.kind == "profile":
                return {k: u or unit for k, u in d.profile}
            return {k: statistic_unit(k, unit, drift_per) for k in d.statistics()}

        stated = ([{"engine": "any engine", "reads": "trajectory", "term": d.extractor,
                    "unit": d.unit, "statistics": units(d.unit, "ns")}]
                  if d.stated_by == "extractor" else
                  [{"engine": engine, "reads": r.reads, "term": r.term, "unit": r.unit,
                    "statistics": units(r.unit, r.drift_per or "ns")}
                   for engine, r in _readers(name)])
        out.append({"name": name, "meaning": d.meaning, "aliases": list(d.aliases),
                    "takes": sorted(d.takes), "kind": d.kind, "stated_by": stated})
    return out


def schema_words() -> str:
    """The property and statistics part of a deliverable's or a measurement's schema, made
    from the declarations: each property offered under what it takes, each statistic once
    with its meaning, and where to read what a stage's engine states."""
    here = offered()

    def said(n: str) -> str:
        d = here[n]
        return (f"{n} (one number: no statistics)" if d.kind == "scalar" else
                f"{n} (a profile: {', '.join(d.statistics())})" if d.kind == "profile" else n)

    groups = "; ".join(f"{group}: {', '.join(said(n) for n in names if n in here)}"
                       for group, names in GROUPS.items() if any(n in here for n in names))
    stats = "; ".join(f"{name} ({meaning})" for name, meaning in STATISTICS.items())
    return (f"property, one physical quantity — {groups}. statistics, how its series is "
            f"summarised — {stats}; unset: {', '.join(DEFAULT_STATISTICS)}. Which quantities a "
            "stage can give depends on the engine that runs it: the protocol states it per "
            "deliverable, and catalog_lookup kind=observable lists them")
