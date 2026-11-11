"""Every observable the harness measures: one entry each, with what it takes and what of a
run it reads. Adding an observable is one entry here and its extractor."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict

Side = Literal["target", "reference", "align_to", "reference_state"]
Reads = Literal["trajectory", "energy", "run_log", "forces", "region", "series"]


class ObservableDef(BaseModel):
    """One observable: its name, the names its extractor knows it by, the physical fields of
    an Observable it takes, what of a run it reads, and the extractor that computes it."""

    model_config = ConfigDict(frozen=True)

    name: str
    aliases: tuple[str, ...] = ()
    takes: frozenset[Side] = frozenset()
    reads: Reads
    extractor: str

    @property
    def sides(self) -> int:
        """How many subsystems it relates: 0 for a property of the run as a whole."""
        return ("target" in self.takes) + ("reference" in self.takes)

    @property
    def superposes(self) -> bool:
        return "align_to" in self.takes


_ONE = frozenset({"target"})
_TWO = frozenset({"target", "reference"})
_FIT = frozenset({"target", "align_to", "reference_state"})

OBSERVABLES: dict[str, ObservableDef] = {d.name: d for d in (
    ObservableDef(name="rmsd", takes=_FIT, reads="trajectory", extractor="rmsd"),
    ObservableDef(name="rmsf", takes=_FIT, reads="trajectory", extractor="rmsf"),
    ObservableDef(name="radius_of_gyration", aliases=("rg",), takes=_ONE, reads="trajectory",
                  extractor="rg"),
    ObservableDef(name="min_distance", aliases=("mindist",), takes=_TWO, reads="trajectory",
                  extractor="mindist"),
    ObservableDef(name="contacts", takes=_TWO, reads="trajectory", extractor="contacts"),
    # its atom pairs are the call's own: no subsystem names them
    ObservableDef(name="pair_distance", reads="trajectory", extractor="pair_distance"),
    ObservableDef(name="rdf", takes=_TWO, reads="trajectory", extractor="rdf"),
    ObservableDef(name="thermodynamics", reads="energy", extractor="thermodynamics"),
    ObservableDef(name="energy_drift", reads="energy", extractor="energy_drift"),
    ObservableDef(name="energy_terms", reads="energy", extractor="energy_terms"),
    ObservableDef(name="settling", reads="series", extractor="settling"),
    ObservableDef(name="dipole", reads="run_log", extractor="dipole"),
    ObservableDef(name="step_timing", reads="run_log", extractor="step_timing"),
    ObservableDef(name="qm_forces", reads="forces", extractor="qm_forces"),
    ObservableDef(name="force_rmse", reads="forces", extractor="force_rmse"),
    ObservableDef(name="boundary_bonds", reads="region", extractor="boundary_bonds"),
)}

#: a coupled stage's thermodynamics and drift are what its QM log states
COUPLED: dict[str, Reads] = {"thermodynamics": "run_log", "energy_drift": "run_log"}
#: what a run's log states of a property, as run_diagnose reports it: property -> (the
#: quantity, its unit, statistic -> the reported field that holds it)
LOG_QUANTITIES = {
    "dipole": ("QM dipole magnitude", "D", {"mean": "dipole_debye_mean",
                                            "sd": "dipole_debye_sd",
                                            "final": "dipole_debye_last"}),
    "thermodynamics": ("ionic temperature", "K", {"mean": "mean_temperature_k",
                                                  "sd": "sd_temperature_k",
                                                  "final": "final_temperature_k"}),
    "energy_drift": ("conserved-energy drift", "Ha/ps", {"value": "eclassic_drift_ha_per_ps"}),
}
#: what an energy property reads of a classical run's energy file
ENERGY_TERMS = {"thermodynamics": ["Temperature", "Pressure", "Density", "Potential"],
                "energy_drift": ["Conserved-En."]}


def property_named(name: str) -> str:
    """The property a name means: itself, or the property an alias names ("mindist" is
    min_distance); the name as given when neither."""
    if name in OBSERVABLES:
        return name
    return next((d.name for d in OBSERVABLES.values() if name in d.aliases), name)


def measured_property(params: dict) -> str:
    """The property a measuring call is of, by what it names: its property, a metric, or the
    file only one extractor reads."""
    return property_named(params.get("property") or params.get("metric") or (
        "energy_terms" if params.get("edr") or params.get("terms")
        else "settling" if params.get("data")
        else "force_rmse" if params.get("forces") else ""))


def reads_of(name: str, regime: str = "mm") -> Reads:
    """What of a run measures a property in a stage of ``regime``: a coupled stage's
    thermodynamics and drift are what its QM log states."""
    if regime != "mm" and name in COUPLED:
        return COUPLED[name]
    return OBSERVABLES[name].reads
