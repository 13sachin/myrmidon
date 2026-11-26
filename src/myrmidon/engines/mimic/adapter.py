"""CPMD, the QM half of a coupled MiMiC run, as engine-blind code sees it."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

from myrmidon.engines.file_origin import sidecar_path
from myrmidon.engines.mimic import (
    batch,
    collect,
    cpmd_input,
    diagnostics,
    layout,
    pace,
    partition,
    qm_region,
    simulated,
    system,
    trajectory,
    view,
)
from myrmidon.engines.reading import Reading
from myrmidon.engines.registry import (
    EngineAdapter,
    InputCheck,
    ObservableReader,
    StageRender,
    StageText,
)
from myrmidon.execution.collect import collector

collector("mimic_scan")(batch.collect_scan)


def _system_facts(files: Mapping[str, Path], _data_dir: Path | None,
                  rules: set[str] | None) -> Reading[dict]:
    return system.system_facts(files.get("cpmd_input"), rules)


def _input_findings(ctx, named: str, path: Path, tpr: str | None) -> InputCheck | None:
    """A CPMD input's checks as a coupled run would read it, with the run input it pairs with."""
    from myrmidon.core.artifacts import sha256_file
    from myrmidon.core.lineage import lineage
    from myrmidon.core.mandate import read_mandate

    head = path.read_text(errors="replace")[:4000]
    if path.suffix.lower() != ".inp" and "&CPMD" not in head and "&MIMIC" not in head:
        return None
    mandate = read_mandate(ctx.workspace)
    stage_name = lineage(ctx.workspace).stage_of(ctx.workspace.relpath(path), sha256_file(path))
    stage = mandate.method.stage(stage_name) if mandate and stage_name else None
    inputs, input_findings = {}, []
    if stage is not None:
        inputs, input_findings = collect.stage_inputs(
            ctx, mandate, stage, {"cpmd_input": named}, False)
    findings, checked = collect.coupled_findings(
        ctx, named, tpr or named, inputs.get("restart"), inputs.get("geometry"))
    return InputCheck("cpmd", "MiMiC", [*input_findings, *findings], checked)


def _run_log(record) -> Path | None:
    stdout = Path(record.spec.cwd) / (record.spec.stdout or "")
    return stdout if stdout.is_file() and diagnostics.is_cpmd_output(stdout) else None


def _boundary_atoms(system_input: Path) -> Reading[bool | None]:
    """Whether the selection marked boundary atoms; unknown when its record is unread."""
    path = system_input.with_name(system_input.name + ".myrmidon.json")
    reading: Reading[bool | None] = Reading(False)
    if not path.exists():
        return reading
    text = ""
    try:
        text = path.read_text()
        sidecar = json.loads(text)
        if not isinstance(sidecar, dict):
            raise ValueError("expected a selection object")
        reading.value = bool(sidecar.get("boundary_atoms"))
    except (OSError, ValueError) as exc:
        reading.value = None
        reading.skip("boundary atoms", text.splitlines()[0] if text else str(path), str(exc))
    return reading


def _stage_text(request: StageRender) -> StageText:
    """A stage's run input: its purpose and method on the system the QM selection made once,
    with the stage's charge and spin; the template alone while no selection has run."""
    from myrmidon.knowledge.methods import spin_multiplicity

    stated = cpmd_input.render_cpmd_from_values(request.values, request.header)
    region = request.stage.qm_region
    system_input = request.system.get("cpmd_input")
    if system_input is None or region is None:
        return StageText(stated)
    charge, multiplicity = region.charge, spin_multiplicity(region.multiplicity)
    sections = cpmd_input.apply_method(cpmd_input.parse_cpmd(system_input.read_text()),
                                       cpmd_input.parse_cpmd(stated))
    sections = cpmd_input.set_spin(sections, charge, multiplicity)
    bound = _boundary_atoms(system_input)
    electrons = (system.valence_electrons(sections, charge) if bound.value is False else None)
    total = (system.electron_count(sections, charge) if bound.value is False else None)
    region = partition.region_facts(system_input)
    findings = bound.findings(str(system_input.with_name(
        system_input.name + ".myrmidon.json"))) + region.findings(str(system_input)) \
        + qm_region.region_findings(total, multiplicity)
    text = cpmd_input.render_cpmd(sections)
    held = {" ".join(k.upper().split()) for k in request.values}
    return StageText(text, findings=findings, sidecar={
        "charge": charge, "multiplicity": multiplicity, "electrons": electrons,
        "electrons_all": total, "cut_bonds": region.value.get("cut_bonds"),
        "system_input": system_input.name,
        "system_keys": sorted(k for k in cpmd_input.cpmd_values(text)
                              if " ".join(k.upper().split()) not in held)})


def _log_series(quantity: str):
    """(a coupled run's log) -> the series of ``quantity`` its per-step table states."""
    def read(log: Path) -> Reading:
        return Reading(diagnostics.log_series(log.read_text(errors="replace")).get(quantity))
    return read


def _dipole_series(log: Path) -> Reading:
    """The QM dipole from the file DIPOLE DYNAMICS writes beside the log; none without it."""
    beside = log.parent / "DIPOLE"
    if not beside.is_file():
        return Reading(None)
    return diagnostics.dipole_series(log.read_text(errors="replace"),
                                     beside.read_text(errors="replace"), source=str(beside),
                                     log_source=str(log))


def _log_series_of(log: Path) -> dict:
    """Each per-step series a coupled run's log states with its unit, and the QM region's
    dipole where the DIPOLE file stands beside it."""
    found = diagnostics.log_series(log.read_text(errors="replace"))
    out = {name: (series, diagnostics.LOG_SERIES[name][1]) for name, series in found.items()}
    dipole = _dipole_series(log).value
    if dipole is not None:
        out["dipole_moment"] = (dipole, "D")
    return out


def _from_log(read):
    """(the context, a measuring call) -> what the call's QM log states, read by ``read``."""
    def found(ctx, params):
        from myrmidon.engines.facts import log_statement
        from myrmidon.engines.inputs import resolve_in_ws

        return log_statement(ctx, resolve_in_ws(ctx, params.log_file), read)
    return found


#: each physical quantity a coupled run's QM log states: its per-step table (TEMPP, the
#: ionic temperature; EKS, the Kohn-Sham energy; ECLASSIC, the conserved energy) and the
#: DIPOLE file beside it, for the quantum region
OBSERVABLE_READERS = {
    "temperature": ObservableReader(
        reads="run_log", term="TEMPP (ionic temperature)", unit="K",
        series=_from_log(_log_series("temperature"))),
    "potential_energy": ObservableReader(
        reads="run_log", term="EKS (the Kohn-Sham energy)", unit="Ha", drift_per="ps",
        series=_from_log(_log_series("potential_energy"))),
    "conserved_energy": ObservableReader(
        reads="run_log", term="ECLASSIC", unit="Ha", drift_per="ps",
        series=_from_log(_log_series("conserved_energy")), over_segments=False),
    "dipole_moment": ObservableReader(
        reads="run_log", term="DIPOLE (the quantum region's total dipole)", unit="D",
        series=_from_log(_dipole_series), of_region=True),
}

def _analysis_topology(ctx, run) -> Reading[Path | None]:
    """A coupled stage is analysed with the system's classical topology, as grompp
    preprocessed it compiling the stage's run input: the run input compiled for the coupled
    run holds the QM atoms with no charge and without the angles and dihedrals they make,
    which the QM calculation stands in for. The run input's record names the file
    (``preprocessed``); a record that names none, or a file not on disk, is unread with that
    reason. No engine is run to write one."""
    read = Reading(None)
    run_input = run.file("run_input")
    if run_input is None:
        read.skip("analysis topology", run.stage, "the stage's run records no run input")
        return read
    record = sidecar_path(ctx.workspace.root, run_input.path)
    try:
        named = json.loads(record.read_text()).get("preprocessed")
    except (OSError, ValueError, AttributeError) as exc:
        read.skip("analysis topology", str(record), f"the run input's record is unread: {exc}")
        return read
    if not named:
        read.skip("analysis topology", run_input.path,
                  "the run input's record names no preprocessed topology")
        return read
    path = ctx.workspace.resolve(named)
    if not path.is_file():
        read.skip("analysis topology", named,
                  "the preprocessed topology the run input's record names is not on disk")
        return read
    read.value = path
    return read


ADAPTER = EngineAdapter(
    library_species=system.library_species,
    name="cpmd",
    pace_readers={"mimic": pace.job_pace},
    observable_reader=OBSERVABLE_READERS.get,
    log_series=_log_series_of,
    simulate=simulated.simulate,
    file_kinds=("cpmd_input",),
    system_view=view.system_view,
    input_suffixes={".inp": "cpmd_input"},
    system_facts=_system_facts,
    system_requirements=system.system_requirements,
    renders={"cpmd_inp": ("cpmd_input", ".inp")},
    render=lambda values, _origin, header: cpmd_input.render_cpmd_from_values(values, header),
    read_values=lambda path: cpmd_input.cpmd_values(path.read_text()),
    key_form=cpmd_input.key_form,
    stage_text=_stage_text,
    log_names=("cpmd.out",),
    log_companions=("DIPOLE",),
    companion_values=diagnostics.dipole_values,
    reads_key=lambda key: key.startswith("&"),
    is_log_text=diagnostics.is_cpmd_text,
    is_log=diagnostics.is_cpmd_output,
    run_facts=lambda text: Reading(diagnostics.cpmd_facts(text)),
    fact_labels=diagnostics.RUN_FACTS,
    headline=diagnostics.HEADLINE,
    progress=diagnostics.PROGRESS,
    run_log=_run_log,
    resolve_layout=layout.resolve_layout,
    layout_facts=layout.layout_facts,
    stage_inputs=collect.stage_inputs,
    job_findings=collect.job_findings,
    size_walltime=collect.size_walltime,
    build_job=collect.build_job,
    diagnose=collect.diagnose_log,
    cut_snapshots=trajectory.cut_snapshots,
    analysis_topology=_analysis_topology,
    run_reads=("cpmd_input", "tpr", "restart", "geometry", "structure", "mdp", "trajectory",
               "topology", "qm_selection"),
    partition_qm=partition.partition_qm,
    partition_tool=partition.PARTITION_TOOL,
    partition_requires=frozenset({"mimicpy"}),
    partition_kinds=("cpmd_input", "index", "qm_selection"),
    prepare_partition=partition.prepare_partition,
    select_atoms=partition.atom_selections,
    region_settings=partition.region_settings,
    scan_frames=batch.scan_frames,
    region_questions=partition.open_chemistry,
    prepare_findings=collect.prepare_findings,
    input_findings=_input_findings,
    checks=(*cpmd_input.CHECKS, *qm_region.CHECKS),
)
