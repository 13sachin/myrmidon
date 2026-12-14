"""A study as a script reads it: the package a script run by ``script_run`` imports as
``myrmidon_study``. It imports nothing of the harness and is installed beside it.

The harness writes what the script may use into a context file before the run (the stages
and the files each run left, the subsystems as atom indices, the residues, the study's
decisions, each stage's settings with their sources, the energy terms, the
series only the harness's readers read) and hashes every file it names into the call's
ledger event. This module reads that file and nothing of the harness: a confined script
cannot import the harness, and needs only numpy, and MDAnalysis and matplotlib where it
asks for a universe or a figure.

    import myrmidon_study as study

    s = study.open()
    u = s.universe("production")
    ligand = s.select(u, "ligand")
    s.record(mean_rmsd=1.2)
    s.plot_deliverable("catalytic_distance", "N-O")
"""

from __future__ import annotations

import hashlib
import json
import os
from builtins import open as builtins_open
from pathlib import Path
from typing import NamedTuple

import numpy as np

from myrmidon_study import metrics

#: the environment variable that names the context file
CONTEXT_ENV = "MYRMIDON_STUDY_CONTEXT"
#: the layout of the context file this module reads, which the file states (``schema``); a
#: file that states none was written before files stated one
CONTEXT_SCHEMA = 1
#: what the script leaves for the harness to read back, beside the context
RESULTS = "_myrmidon_results.json"
FIGURES = "_myrmidon_figures.json"
READS = "_myrmidon_reads.json"
MEASUREMENTS = "_myrmidon_measurements.json"
VECTORS = "_myrmidon_vectors.json"


class SeriesData(NamedTuple):
    """One series: the time of each value (ps), the values, and their unit."""

    time_ps: np.ndarray
    values: np.ndarray
    unit: str


class StudyError(LookupError):
    """A name the study does not hold, with the names it does (``names``); ``code`` names
    a refusal that is not a missing name."""

    def __init__(self, message: str, names: list[str] | None = None, code: str = ""):
        super().__init__(message)
        self.names = list(names or [])
        self.code = code


def open(path: str | os.PathLike | None = None) -> StudyView:  # noqa: A001 — study.open()
    """The study the context file at ``path`` (``$MYRMIDON_STUDY_CONTEXT`` unset) states."""
    if path is None and not os.environ.get(CONTEXT_ENV):
        raise StudyError(f"no study context: ${CONTEXT_ENV} is unset; a script reads the study "
                         "when script_run runs it")
    where = Path(path or os.environ[CONTEXT_ENV])
    context = json.loads(where.read_text())
    stated = context.get("schema", 0)
    if stated > CONTEXT_SCHEMA:
        raise StudyError(f"{where.name} states schema {stated}, and this version of "
                         f"myrmidon_study reads a study context up to schema {CONTEXT_SCHEMA}: "
                         "a later version of myrmidon wrote it")
    return StudyView(context, Path.cwd(), where.parent)


def _confined_transformations() -> None:
    """MDAnalysis runs every on-the-fly transformation under a thread-pool limit, and
    threadpoolctl reads ``/proc/self/maps`` to find the pools even when the limit is none
    (``max_threads=None``, which changes nothing). A confined process may not read its
    memory map: there, a limit of none is a context that does nothing, as it does anyway."""
    import contextlib

    try:
        with builtins_open("/proc/self/maps"):
            return
    except OSError:
        pass
    from MDAnalysis.transformations import base

    limited = base.threadpool_limits

    def limits(limits=None, *args, **kwargs):
        if limits is None and not args and not kwargs:
            return contextlib.nullcontext()
        return limited(limits, *args, **kwargs)

    base.threadpool_limits = limits


def _known(kind: str, name: str, names) -> StudyError:
    held = sorted(names)
    return StudyError(f"no {kind} {name!r}; the study holds: {', '.join(held) or 'none'}", held)


def array_sha256(values) -> str:
    """The SHA-256 of an array's values as little-endian doubles: what a standard figure's
    evidence states of each array it plotted, and what the harness takes of the measured
    one."""
    return hashlib.sha256(np.ascontiguousarray(values, dtype="<f8").tobytes()).hexdigest()


def deliverable_array(path: str | os.PathLike, entry: dict, name: str
                      ) -> tuple[np.ndarray, str]:
    """One array of a measured deliverable's data file ``path`` and its unit, by the name
    its ``entry`` of the study's context gives it: the axis (its key), a quantity on that
    axis, or a table column. It is read by the key the entry states, and a labelled
    quantity by its column under the file's label array; never by a key's place in the
    file. A file laid out otherwise is refused (``DELIVERABLE_LAYOUT_MISMATCH``)."""
    axis, on_axis = entry["axis"], entry["quantities"]
    held = {axis["key"]: axis, **entry["columns"], **on_axis}
    if name not in held:
        raise _known("array of the deliverable", name, held)
    where = held[name]
    with np.load(path) as arrays:
        keys = list(arrays.files)
        wrong = ""
        if where["key"] not in keys or axis["key"] not in keys:
            wrong = f"it holds no {where['key']} on {axis['key']}"
        else:
            values = arrays[where["key"]]
            if "column" in where:
                labels = arrays[entry["labels"]] if entry.get("labels") in keys else []
                if (values.ndim != 2 or where["column"] >= min(values.shape[1], len(labels))
                        or str(labels[where["column"]]) != name):
                    wrong = f"column {where['column']} of {where['key']} is not labelled {name}"
                else:
                    values = values[:, where["column"]]
            if not wrong and (values.ndim != 1 or (name in on_axis and len(values)
                                                   != len(arrays[axis["key"]]))):
                wrong = f"{where['key']} of shape {values.shape} does not lie on {axis['key']}"
    if wrong:
        raise StudyError(f"{path} is not laid out as its measurement recorded: {wrong}", keys,
                         code="DELIVERABLE_LAYOUT_MISMATCH")
    return values, where["unit"]


class StudyView:
    """The study a script was handed: its stages, their files and settings, the subsystems
    as atoms, the choices it rests on; and the results and figures the script leaves in its
    working directory ``cwd``. ``handed`` is the directory the context was written to."""

    def __init__(self, context: dict, cwd: Path, handed: Path | None = None):
        self.context = context
        self.cwd = cwd
        self.handed = handed or cwd
        self.root = Path(context["root"])
        self.name = context.get("study", "")
        self.question = context.get("question", "")

    # --- what the script opens is said back to the harness -----------------------------
    def _opened(self, *paths) -> None:
        log = self.cwd / READS
        try:
            held = json.loads(log.read_text())
        except (OSError, ValueError):
            held = []
        held += [str(p) for p in paths if str(p) not in held]
        log.write_text(json.dumps(held, indent=1))

    def _stage(self, name: str) -> dict:
        stages = self.context.get("stages", {})
        if name not in stages:
            raise _known("collected stage", name, stages)
        return stages[name]

    def _path(self, rel: str) -> Path:
        return self.root / rel

    # --- stages and their files ---------------------------------------------------------
    def stages(self) -> list[str]:
        """The stages whose runs the study collected, in the protocol's order."""
        return list(self.context.get("stages", {}))

    def stage(self, name: str) -> dict[str, Path]:
        """Each file the stage's latest run left, by role (its last segment's)."""
        return {role: self._path(paths[-1])
                for role, paths in self._stage(name)["files"].items()}

    def run_id(self, stage: str) -> str:
        """Which run of the stage the study's files are (``<stage>@<event>``)."""
        return self._stage(stage).get("run_id", "")

    def system(self, stage: str) -> dict:
        """What the stage's run simulated and how its system was prepared, read from that
        run's own inputs; each part says how much of it the run's records hold."""
        return dict(self._stage(stage).get("system", {}))

    def universe(self, stage: str, *, run: str | None = None, unwrap: bool = True):
        """The stage's run as an MDAnalysis Universe: the file the stage is analysed with
        (for a coupled stage, the system's classical topology: its QM atoms hold the force
        field's charges, which the coupled run did not use; else the run input) with every
        segment's trajectory in order; bonded molecules made whole across the box when
        ``unwrap``.
        ``run`` names the run expected (the stage's run is the one the study's files are).
        The Universe carries the run and the manifest its atoms are, which ``select`` holds
        it to. A topology without bonds cannot be made whole: ``unwrap=False`` reads it."""
        import MDAnalysis as mda

        _confined_transformations()
        held = self._stage(stage)
        if run is not None and run not in (held.get("run_id"), held.get("run_id", "")
                                           .partition("@")[2]):
            held = {"run_id": self._run(run), **self.context["runs"][self._run(run)]}
            if held.get("stage") != stage:
                raise _known(f"run of stage {stage}", run,
                             [r for r, v in self.context.get("runs", {}).items()
                              if v.get("stage") == stage])
        if held.get("analysis_topology_refused"):
            raise StudyError(f"stage {stage}'s run input is not the topology it is analysed "
                             f"with, and that topology was refused: "
                             f"{held['analysis_topology_refused']}",
                             code="ANALYSIS_TOPOLOGY_MISMATCH")
        files = held["files"]
        topology = (files.get("analysis_topology") or files.get("run_input")
                    or files.get("structure"))
        if not topology or not files.get("trajectory"):
            raise StudyError(f"stage {stage} left no run input and trajectory: it left "
                             + ", ".join(files))
        trajectories = [self._path(p) for p in files["trajectory"]]
        self._opened(self._path(topology[-1]), *trajectories)
        # the format its engine declares, where MDAnalysis takes the suffix for another
        named = {"topology_format": held["topology_format"]} if "topology_format" in held else {}
        u = mda.Universe(str(self._path(topology[-1])), [str(p) for p in trajectories], **named)
        u._myrmidon_run_id = held.get("run_id", "")
        u._myrmidon_manifest = held.get("manifest", "")
        if unwrap:
            try:
                bonded = len(u.bonds) > 0
            except Exception:  # noqa: BLE001 — MDAnalysis raises its own NoDataError
                bonded = False
            if not bonded:
                raise StudyError(f"{topology[-1]} holds no bonds, so its molecules cannot be "
                                 "made whole; universe(..., unwrap=False) reads it as written",
                                 code="UNWRAP_BONDS_ABSENT")
            from MDAnalysis import transformations

            u.trajectory.add_transformations(transformations.unwrap(u.atoms))
        return u

    # --- atoms ----------------------------------------------------------------------------
    def subsystems(self) -> list[str]:
        """The names ``select`` takes: the system's components, groups and selections."""
        return sorted(self.context.get("selections", {}))

    def select(self, u, name: str | None = None, *, residue: str | None = None,
               atoms: str = "heavy"):
        """The atoms of a subsystem the study names (``name``), or of a deposited residue
        (``residue``, as ``A:ASN140``), held to ``atoms``: heavy, backbone, ca or all. The
        indices are the ones the harness resolved; nothing is guessed from a serial."""
        if residue is not None:
            residues = self.context.get("residues", {})
            if residue not in residues:
                raise _known("residue", residue, list(residues)[:20])
            group = u.residues[residues[residue]["residue_index"]].atoms
            filters = {"heavy": "not name H*", "backbone": "backbone", "ca": "name CA",
                       "all": "all"}
            return group.select_atoms(filters[atoms])
        held = self._selections_of(u)
        if name not in held:
            raise _known("subsystem", str(name), held)
        if atoms not in held[name]:
            raise _known(f"atom filter of {name}", atoms, held[name])
        return u.select_atoms(held[name][atoms])

    def _selections_of(self, u) -> dict:
        """The selections resolved in the manifest ``u``'s atoms are; a Universe that says
        no manifest takes the study's."""
        manifest = getattr(u, "_myrmidon_manifest", "")
        mine = self.context.get("selections_manifest", "")
        if not manifest or manifest == mine:
            return self.context.get("selections", {})
        runs = self.context.get("run_selections", {})
        if manifest not in runs:
            raise StudyError(f"the Universe's atoms are manifest {manifest[:12]}, and the "
                             f"study's selections were resolved in {mine[:12] or 'none'}",
                             [mine, *runs], code="UNIVERSE_TOPOLOGY_MISMATCH")
        return runs[manifest]

    def residues(self) -> dict[str, dict]:
        """Each deposited residue label (``A:ASN140``) and where it stands in the system."""
        return dict(self.context.get("residues", {}))

    # --- series ---------------------------------------------------------------------------
    def energy_terms(self, stage: str) -> list[str]:
        """The terms the stage's energy file holds, as its engine lists them."""
        return list(self._stage(stage).get("energy_terms", []))

    def _series_file(self, stage: str) -> dict:
        rel = self._stage(stage).get("series")
        if not rel:
            return {}
        path = self.handed / rel
        self._opened(path)
        with np.load(path) as held:
            return {k: held[k] for k in held.files}

    def energy(self, stage: str, terms: list[str]) -> dict[str, SeriesData]:
        """Each term of the stage's energy files asked, over every segment of the run, as the
        engine wrote them for the harness before the run; its unit where the engine states
        one unit for all the terms, else "" (the engine names each distinct unit once)."""
        menu = self._stage(stage).get("energy_terms", [])
        absent = [t for t in terms if t not in menu]
        if absent:
            raise _known("energy term", ", ".join(absent), menu)
        extracted = self._series_file(stage)
        self._joined(stage, extracted, [f"energy:{t}" for t in terms])
        unread = [t for t in terms if f"energy:{t}:values" not in extracted]
        if unread:
            raise StudyError(f"the engine wrote no series of {', '.join(unread)} for the "
                             f"harness from stage {stage}'s energy file")
        return {t: SeriesData(extracted[f"energy:{t}:time_ps"], extracted[f"energy:{t}:values"],
                              str(extracted[f"energy:{t}:unit"])) for t in terms}

    def qm_series(self, stage: str) -> dict[str, SeriesData]:
        """The per-step series the stage's coupled log states (temperature, the Kohn-Sham
        and conserved energies, the subsystem temperatures and dipole where stated), over
        every segment's log, as the harness read them before the run."""
        extracted = self._series_file(stage)
        names = sorted({k.split(":")[1] for k in extracted if k.startswith("log:")})
        if not names:
            raise StudyError(f"stage {stage} states no per-step log series")
        self._joined(stage, extracted, [f"log:{n}" for n in names])
        return {n: SeriesData(extracted[f"log:{n}:time_ps"], extracted[f"log:{n}:values"],
                              str(extracted.get(f"log:{n}:unit", ""))) for n in names}

    def coverage(self, stage: str) -> dict[str, dict]:
        """Per series of the stage (``energy:<term>``, ``log:<name>``), how much of the run
        its values cover and over how many segments, and why where they are partial; under
        ``segments``, whether the run's segments ran on one system."""
        return dict(self._stage(stage).get("coverage", {}))

    def studies(self) -> dict[str, dict]:
        """The other studies of the project the call named (``studies``): each its root and,
        per stage, its latest run and the files that run left, by role."""
        return dict(self.context.get("studies", {}))

    def runs(self) -> list[str]:
        """Every collected run of the study's stages (``<stage>@<event>``), oldest first; each
        is a ``run`` that ``universe`` opens."""
        return list(self.context.get("runs", {}))

    def _run(self, run: str) -> str:
        """A run's id, given whole or as the event it started with."""
        held = self.context.get("runs", {})
        if run in held:
            return run
        found = [r for r in held if r.partition("@")[2] == run]
        if len(found) != 1:
            raise _known("run", run, held)
        return found[0]

    def measurements(self) -> list[dict]:
        """The measurements the study records: each its event, stage, quantity and how it
        was taken (``context``)."""
        return list(self.context.get("measurements", []))

    def deliverables(self) -> dict[str, dict]:
        """Each property the protocol names as a deliverable, as its data stands: where it
        is measured (``available``), the ``stage``, ``run`` and ``event`` it was measured
        on, its data ``file``, the ``axis`` its values lie on (``time_ps`` a time series,
        ``atom_index`` a profile over atoms), each quantity on that axis and each table
        ``columns`` entry off it, with units, ``frames`` and ``coverage``; else why not
        (``reason_code``)."""
        return dict(self.context.get("deliverables", {}))

    def _deliverable(self, name: str) -> dict:
        held = self.context.get("deliverables", {})
        if name not in held:
            raise _known("deliverable", name, held)
        if not held[name].get("available"):
            raise StudyError(held[name].get("reason", f"{name} is not measured"),
                             code=held[name].get("reason_code", ""))
        return held[name]

    def deliverable_series(self, name: str, quantity: str | None = None) -> SeriesData:
        """The time series a measured deliverable's data file holds of ``quantity`` (the
        deliverable's one quantity, unset): its times, its values and their unit, read by
        the keys and the label the measurement recorded, over the frames it recorded. A
        deliverable of several quantities asked for none is refused with their names; one
        that is no function of time (a profile over atoms, a table) with its axis
        (``DELIVERABLE_AXIS_NOT_TIME``): its file and keys are in ``deliverables()``."""
        entry = self._deliverable(name)
        axis, held = entry["axis"], entry["quantities"]
        if axis != {"key": "time_ps", "unit": "ps"} or not held:
            raise StudyError(f"{name} is no time series: its values lie on {axis['key']}",
                             [axis["key"]], code="DELIVERABLE_AXIS_NOT_TIME")
        if quantity is None and len(held) != 1:
            raise StudyError(f"{name} holds {len(held)} quantities: name one of "
                             f"{', '.join(sorted(held))}", sorted(held),
                             code="DELIVERABLE_QUANTITY_AMBIGUOUS")
        quantity = next(iter(held)) if quantity is None else quantity
        if quantity not in held:
            raise _known(f"quantity of {name}", quantity, held)
        path = self._path(entry["file"])
        self._opened(path)
        time, _ = deliverable_array(path, entry, axis["key"])
        values, unit = deliverable_array(path, entry, quantity)
        if entry.get("frames") not in (None, len(time)):
            raise StudyError(f"{entry['file']} holds {len(time)} frames of {name}, and its "
                             f"measurement recorded {entry['frames']}",
                             code="DELIVERABLE_LAYOUT_MISMATCH")
        return SeriesData(np.asarray(time, dtype=float), np.asarray(values, dtype=float), unit)

    def plot_deliverable(self, name: str, quantity: str | None = None, *,
                         filename: str | None = None, dpi: int = 120) -> Path:
        """The standard trace of a measured deliverable's time series: ``quantity`` against
        time, each axis labelled with its unit, saved with ``save_figure`` under evidence
        that names the measurement, its run, its frames and its data file, and states of
        each axis the quantity, the unit, and the count, range and SHA-256 of the array the
        figure's line holds, so the harness checks what was drawn against what was
        measured."""
        from matplotlib.figure import Figure

        entry = self._deliverable(name)
        series = self.deliverable_series(name, quantity)
        quantity = next(iter(entry["quantities"])) if quantity is None else quantity
        figure = Figure()
        axes = figure.subplots()
        (line,) = axes.plot(series.time_ps, series.values)
        axes.set_xlabel("time (ps)")
        axes.set_ylabel(f"{quantity} ({series.unit})" if series.unit else quantity)
        axes.set_title(name)
        drawn = {"x": ("time_ps", "ps", line.get_xdata()),
                 "y": (quantity, series.unit, line.get_ydata())}
        return self.save_figure(
            figure, filename or f"{name}_{quantity}.png".replace(os.sep, "_"), dpi,
            evidence={"plot": "time_trace", "measurements": [name], "run": entry["run"],
                      "frames": len(series.values), "sources": [self._path(entry["file"])],
                      "axes": {side: {"quantity": of, "unit": unit, "n": len(values),
                                      "range": [float(np.min(values)), float(np.max(values))],
                                      "sha256": array_sha256(values)}
                               for side, (of, unit, values) in drawn.items()}})

    def calibration(self) -> dict:
        """The frozen force-field candidate's evaluation on its sealed final groups: its
        ``event``, the revision frozen, its bundled ``topology``, the force ``unit`` and,
        per plot (``parameter_shifts``, ``final_force_residuals``), its arrays by name, each
        with a ``label`` per row. A study whose candidate is not scored is refused
        (``CALIBRATION_NOT_EVALUATED``)."""
        held = self.context.get("calibration")
        if not held:
            raise StudyError("the study holds no frozen candidate scored on its final groups",
                             code="CALIBRATION_NOT_EVALUATED")
        return held

    def plot_calibration(self, plot: str, *, filename: str | None = None,
                         dpi: int = 120) -> Path:
        """The standard figure of the frozen candidate's evaluation: ``parameter_shifts``,
        each parameter's parent and fitted value; ``final_force_residuals``, the parent's
        and the candidate's force error by final group and QM atom group. Bars side by side
        per label, saved with ``save_figure`` under evidence that names the evaluation,
        cites the candidate's topology and states the SHA-256 of each array drawn, so the
        harness checks what was drawn against what was evaluated."""
        from matplotlib.figure import Figure

        held = self.calibration()
        if plot not in held["arrays"]:
            raise _known("calibration plot", plot, held["arrays"])
        arrays = held["arrays"][plot]
        labels, drawn = arrays["label"], [k for k in arrays if k != "label"]
        unit = held["unit"] if plot == "final_force_residuals" else ""
        figure = Figure(figsize=(max(6.0, 0.4 * len(labels)), 4.0))
        axes = figure.subplots()
        width = 0.8 / len(drawn)
        at = np.arange(len(labels))
        for n, name in enumerate(drawn):
            axes.bar(at + n * width, arrays[name], width, label=name)
        axes.set_xticks(at + 0.4 - width / 2, labels, rotation=60, ha="right")
        axes.set_ylabel(f"force error ({unit})" if unit else "parameter value")
        axes.set_title(f"{plot.replace('_', ' ')}: {held['selected_fit']}")
        axes.legend()
        return self.save_figure(
            figure, filename or f"{plot}.png", dpi,
            evidence={"plot": plot, "calibration": held["event"],
                      "sources": [self._path(held["topology"])],
                      "axes": {name: {"quantity": name, "unit": unit, "n": len(arrays[name]),
                                      "sha256": array_sha256(arrays[name])}
                               for name in drawn}})

    def _joined(self, stage: str, extracted: dict, series: list[str]) -> None:
        """Refuse series the harness kept segment by segment: their times do not join."""
        apart = [s for s in series if f"{s}:values" not in extracted
                 and f"{s}:0:values" in extracted]
        if apart:
            why = self.coverage(stage).get(apart[0], {}).get("reason_code",
                                                             "SEGMENT_TIME_OFFSET_UNKNOWN")
            raise StudyError(f"{', '.join(apart)} of stage {stage} are kept segment by segment "
                             f"(coverage('{stage}') says why); each is in the series file as "
                             "<series>:<segment>:time_ps and :values", apart, code=why)

    # --- what the study rests on ----------------------------------------------------------
    def decisions(self) -> dict:
        """The study's decisions as its ledger records them (``recorded``: each with its
        category, subject, choice, who made it and its basis)."""
        return dict(self.context.get("decisions", {}))

    def stage_settings(self, stage: str) -> dict[str, dict]:
        """Each key the stage's rendered input files set: its value, who owns it (method,
        system, researcher, purpose), where it came from, and whether it was edited."""
        settings = self.context.get("settings", {})
        if stage not in settings:
            raise _known("stage with rendered settings", stage, settings)
        return dict(settings[stage])

    # --- what the script leaves ---------------------------------------------------------
    def record(self, **values) -> dict:
        """Add JSON values to the results the harness reads back as the script's own."""
        path = self.cwd / RESULTS
        try:
            held = json.loads(path.read_text())
        except (OSError, ValueError):
            held = {}

        held.update({k: _plain(v) for k, v in values.items()})
        path.write_text(json.dumps(held, indent=1))
        return held

    def record_measurement(self, name: str, statistics: dict, *, unit: str = "",
                           stage: str = "", run: str = "", reference: str | None = None,
                           transforms=(), sources=()) -> dict:
        """A measurement the script made, for the harness to keep as the script's own word
        (``script_declared``): its statistics by name, its unit, the run of ``stage`` it is
        of (the stage's run unless ``run`` names it), the file it was referred to, the
        transformations applied and the files it was read from, as the study names them.
        The harness keeps it only where that run and those files are the ones it handed the
        script, unchanged."""
        held = self._held(MEASUREMENTS)
        record = {"name": name, "statistics": {k: _plain(v) for k, v in statistics.items()},
                  "unit": unit, "stage": stage,
                  "run": run or (self.run_id(stage) if stage else ""),
                  "reference": self._named(reference) if reference else None,
                  "transforms": [str(t) for t in transforms],
                  "sources": [self._named(s) for s in sources]}
        held.append(record)
        (self.cwd / MEASUREMENTS).write_text(json.dumps(held, indent=1))
        return record

    def _held(self, name: str) -> list:
        try:
            held = json.loads((self.cwd / name).read_text())
        except (OSError, ValueError):
            return []
        return held if isinstance(held, list) else []

    def _named(self, path) -> str:
        """A file as the study names it: its path under the study's root."""
        path = Path(path)
        try:
            return str(path.resolve().relative_to(self.root.resolve()))
        except ValueError:
            return str(path)

    def save_figure(self, figure, name: str = "plot.png", dpi: int = 120, *,
                    evidence: dict | None = None) -> Path:
        """A matplotlib figure saved in the script's directory as ``name`` (or a PNG already
        written, by its path), listed for the harness to keep as a figure of the call.
        ``evidence`` (``measurements`` by name, ``run``, ``frames``, ``sources``) is written
        beside it as ``<name>.myrmidon.json``, kept where its run and sources are the ones
        the script was handed; a figure saved without it is reported as unprovenanced. A
        figure of a measured deliverable drawn by the script's own code also states its
        ``plot`` and, under ``axes``, for ``x`` and ``y`` the ``quantity`` plotted (a name
        of ``deliverables()``: its axis key, a quantity or a column), its ``unit`` and the
        ``range`` of the values drawn, which the harness holds to the measured data."""
        path = self.cwd / name
        if isinstance(figure, (str, os.PathLike)):
            path = Path(figure) if Path(figure).is_absolute() else self.cwd / figure
        else:
            figure.savefig(path, dpi=dpi, bbox_inches="tight")
        if evidence is not None:
            cited = {**evidence, "sources": [self._named(s) for s in
                                             evidence.get("sources", ())]}
            path.with_name(path.name + ".myrmidon.json").write_text(json.dumps(
                {"evidence": cited}, indent=1, default=_plain))
        listed = self.cwd / FIGURES
        try:
            held = json.loads(listed.read_text())
        except (OSError, ValueError):
            held = []
        if str(path) not in held:
            held.append(str(path))
        listed.write_text(json.dumps(held, indent=1))
        return path

    def save_atom_vectors(self, name: str, atoms, vectors, *, quantity: str, unit: str,
                          sources=()) -> Path:
        """A vector on each of ``atoms`` (1-based ordinals of the system) — a force
        residual, a displacement, a dipole — written in the script's directory as
        ``<name>.vectors.json`` with its ``unit`` and the files it was computed from
        (``sources``, each one the script was handed, cited by the hash it was handed
        with), listed for the harness to keep. The viewer draws the file as arrows."""
        atoms = [int(a) for a in atoms]
        vectors = np.asarray(vectors, dtype=float)
        if vectors.shape != (len(atoms), 3) or (atoms and min(atoms) < 1):
            raise StudyError(f"{len(atoms)} 1-based atom ordinals need {len(atoms)} vectors "
                             f"of three components; got an array of shape {vectors.shape}",
                             code="VECTORS_SHAPE")
        handed = self.context.get("handed", {})
        cited = {self._named(s): handed.get(self._named(s)) for s in sources}
        if None in cited.values():
            raise StudyError("a source is not a file this script was handed: "
                             + ", ".join(k for k, v in cited.items() if v is None),
                             sorted(handed), code="SOURCE_NOT_HANDED")
        path = self.cwd / (name if name.endswith(".vectors.json") else f"{name}.vectors.json")
        path.write_text(json.dumps({"quantity": quantity, "unit": unit, "atoms": atoms,
                                    "vectors": vectors.tolist(), "sources": cited}))
        (self.cwd / VECTORS).write_text(json.dumps(
            list(dict.fromkeys([*self._held(VECTORS), str(path)])), indent=1))
        return path


def _plain(v):
    """A value as JSON holds it."""
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, np.ndarray):
        return v.tolist()
    return v


__all__ = ["CONTEXT_ENV", "SeriesData", "StudyError", "StudyView", "array_sha256",
           "deliverable_array", "metrics", "open"]
