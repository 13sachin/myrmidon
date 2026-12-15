"""CPMD, the QM half of a coupled MiMiC run, as engine-blind code sees it."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

from myrmidon.core.contracts import canonical, declare_alias
from myrmidon.engines.mimic import (
    batch,
    cpmd_deck,
    cpmd_input,
    diagnostics,
    force_matching,
    input_validation,
    job,
    layout,
    pace,
    partition,
    partition_record,
    preparation,
    reader,
    simulated,
    supplied,
    system,
    trajectory,
    view,
)
from myrmidon.engines.mimic import (
    collect as collect,
)
from myrmidon.engines.mimic.pace import MimicQM
from myrmidon.engines.mimic.pseudopotentials import XC_MISMATCH
from myrmidon.engines.reading import Reading
from myrmidon.engines.registry import (
    EngineAdapter,
    InputCheck,
    ObservableReader,
    StageRender,
    StageText,
    adapter,
)
from myrmidon.execution.collect import collector, progress

collector("mimic_scan")(batch.collect_scan)
collector(force_matching.JOB_KIND)(force_matching.collect_fit)
progress(force_matching.JOB_KIND, sources=collect.fit_logs)(collect.fit_progress)
# the QM program's input as engine-blind code names it is, here, CPMD's
declare_alias("qm_input", "cpmd_input")


def _system_facts(files: Mapping[str, Path], _data_dir: Path | None,
                  rules: set[str] | None) -> Reading[dict]:
    return system.system_facts(
        next((path for kind, path in files.items() if canonical(kind) == "cpmd_input"), None),
        rules)


def _input_findings(ctx, named: str, path: Path, tpr: str | None, rules=()) -> InputCheck | None:
    """A CPMD input's checks as a coupled run would read it, with the run input it pairs with."""
    from myrmidon.core.artifacts import sha256_file
    from myrmidon.core.lineage import lineage
    from myrmidon.core.simulation import read_protocol

    head = path.read_text(errors="replace")[:4000]
    if path.suffix.lower() != ".inp" and "&CPMD" not in head and "&MIMIC" not in head:
        return None
    spec = read_protocol(ctx.workspace)
    stage_name = lineage(ctx.workspace).stage_of(ctx.workspace.relpath(path), sha256_file(path))
    stage = spec.stage(stage_name) if spec and stage_name else None
    inputs, input_findings = {}, []
    if stage is not None:
        inputs, input_findings = preparation.stage_inputs(
            ctx, spec, stage, {"cpmd_input": named}, False)
    findings, checked = input_validation.coupled_findings(
        ctx, named, tpr or named, inputs.get("restart"), inputs.get("geometry"), rules=rules)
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


def _seed_species(stage, path: Path | None) -> list:
    """The seed deck's own &ATOMS species, which the partition's replace: said, since a
    pseudopotential and its channel are physics."""
    from myrmidon.core.validation import Finding

    seed = getattr(stage, "seed", None)
    deck = seed.deck("cpmd_input") if seed is not None else None
    if deck is None or path is None or not path.is_file():
        return []
    own = cpmd_deck.atoms_species(cpmd_input.parse_cpmd(path.read_text()))
    species = [line.strip() for line in own if line.strip().startswith("*")]
    return [Finding(id="SEED_SPECIES_FROM_PARTITION", message=f"the seed {deck.destination}'s "
                    f"&ATOMS species ({', '.join(species)}) are replaced by the partition's",
                    suggestion="state pseudopotentials in the QM region's pp table")
            ] if species else []


def _stage_text(request: StageRender) -> StageText:
    """A stage's run input: its purpose and method on the system the QM selection made once,
    with the stage's charge and spin; the template alone while no selection has run."""
    from myrmidon.engines.mimic.partition_validation import pp_requirements
    from myrmidon.engines.mimic.pp_library import pseudopotential_species
    from myrmidon.knowledge.methods import spin_multiplicity

    stated = cpmd_input.render_cpmd_from_values(request.values, request.header)
    region = request.stage.qm_region
    system_input = request.system.get("cpmd_input")
    if system_input is None or region is None:
        return StageText(stated)
    charge, multiplicity = region.charge, spin_multiplicity(region.multiplicity)
    user, lsd = cpmd_input.caller_keywords(request.values, request.origin)
    sections = cpmd_input.apply_method(cpmd_input.parse_cpmd(system_input.read_text()),
                                         cpmd_input.parse_cpmd(stated), user=user)
    sections = cpmd_input.set_spin(sections, charge, multiplicity, lsd=lsd)
    bound = _boundary_atoms(system_input)
    region = partition_record.region_facts(system_input)
    pp = pseudopotential_species(sections, system_input.parent,
                                library=region.value.get("pseudopotential_library"), environ={})
    valence, nuclear = pp.value["valence_sum"], pp.value["atomic_number_sum"]
    electrons = valence - charge if valence is not None and charge is not None else None
    total = nuclear - charge if nuclear is not None and charge is not None else None
    findings = bound.findings(str(system_input.with_name(
        system_input.name + ".myrmidon.json"))) + region.findings(str(system_input)) \
        + pp.findings(str(system_input)) + pp_requirements(pp) \
        + partition_record.region_findings(electrons, multiplicity)
    findings += _seed_species(request.stage, request.system.get("seed"))
    text = cpmd_input.render_cpmd(sections)
    held = {" ".join(k.upper().split()) for k in request.values}
    return StageText(text, findings=findings, sidecar={
        "charge": charge, "multiplicity": multiplicity, "electrons": electrons,
        "electrons_all": total, "cut_bonds": region.value.get("cut_bonds"),
        "pseudopotentials": pp.value["species"],
        "pseudopotential_library": region.value.get("pseudopotential_library"),
        **{k: region.value[k] for k in ("boundaries", "core_atoms", "mm_residue_remainders",
            "atom_pseudopotentials", "connectivity_sha256", "potential_table",
                                        "boundary_source_sha256")
           if k in region.value},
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
#: whole system's ionic temperature; EKS, the Kohn-Sham energy; ECLASSIC, the conserved
#: energy; T(QM) and T(MM), the two regions' ionic temperatures) and the DIPOLE file beside
#: it, for the quantum region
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
    "qm_temperature": ObservableReader(
        reads="run_log", term="T(QM) (the quantum region's ionic temperature)", unit="K",
        series=_from_log(_log_series("qm_temperature")), of_region=True),
    "mm_temperature": ObservableReader(
        reads="run_log", term="T(MM) (the classical region's ionic temperature)", unit="K",
        series=_from_log(_log_series("mm_temperature"))),
    "dipole_moment": ObservableReader(
        reads="run_log", term="DIPOLE (the quantum region's total dipole)", unit="D",
        series=_from_log(_dipole_series), of_region=True),
}


def _live_sources(record) -> dict:
    """CPMD owns the clock and log. The partner declares its own coordinate files."""
    if record.meta.get("kind") == force_matching.JOB_KIND:
        return {"engine": "mimicpy", "log": collect.fit_logs(record)[0],
                "properties": (), "trajectories": ()}
    log = record.spec.stdout
    if not log or Path(log).name != log or log == "..":
        return {}
    partner = adapter("gromacs").live_sources
    files = partner(record) if partner and record.spec.coupled else {}
    return {"engine": "cpmd", "log": log, "topology": files.get("topology"),
            "trajectories": files.get("trajectories", ()),
            "properties": tuple(diagnostics.LOG_SERIES), "frame_clock": "ionic"}


def _live_history(record, *, log_text: str, header: str, offset: int) -> dict:
    prefix, continuity = reader.live_clock_prefix(
        record, header=header, tail=log_text, offset=offset)
    text, segment_offset, submitted = diagnostics.live_segment(
        log_text, offset, prefix=prefix)
    settings = reader.live_input_settings(record) if submitted else {}
    step_ps, clock_reason = reader.live_step_clock(
        prefix + text if submitted and prefix else text, timestep_au=settings.get("timestep_au"))
    result = diagnostics.live_log_history(
        text, offset=segment_offset, step_ps=step_ps,
        scf_limit=settings.get("scf_limit"), scf_criterion=settings.get("scf_criterion"))
    if continuity:
        result["continuity"] = continuity
    # A malformed deck value can contain a path outside the study.
    for issue in settings.get("unread", ()):
        result["unread"].append({
            "section": issue["section"], "count": issue["count"], "reason": issue["reason"],
            "first_row": "", "file": None,
        })
    series = result["series"]
    missing = {}
    for prop in diagnostics.LOG_SERIES:
        observation = OBSERVABLE_READERS[prop]
        if prop in series:
            series[prop].update(term=observation.term, unit=observation.unit)
        else:
            missing[prop] = f"No complete {observation.term} sample in the log window."
    available = bool(series or any(
        block and block["iterations"] for block in (result["inner"], result["last_inner"])))
    reason = None
    if "counter_reset" in result["warnings"]:
        reason = "The ionic step counter restarted without a CPMD segment header."
        step_ps = None
    elif not available:
        reason = "The CPMD log window has no complete ionic step or SCF iteration."
    return {**result, "available": available, "reason": reason, "step_ps": step_ps,
            "frame_clock": "ionic", "clock_reason": clock_reason or (reason if step_ps is None
                                                                    else None),
            "missing_series": missing, "sample_start": segment_offset}


def _installed_potentials(ctx) -> dict:
    """The library a generated launch reads (``pp_runtime.launch_lookup``), described."""
    from myrmidon.engines.mimic.pp_library import describe_library
    from myrmidon.engines.mimic.pp_runtime import launch_lookup

    lookup = launch_lookup(ctx, ctx.workspace.root if ctx.workspace else
                           Path(ctx.config.studies_root).expanduser())
    library = lookup.value.library
    listed = describe_library(library if library and library.is_absolute() else None)
    listed["unread"] += [{"file": u.file, "reason": u.reason} for u in lookup.unread]
    return dict(listed)


ADAPTER = EngineAdapter(
    qm_method=MimicQM(),
    name="cpmd",
    pace_readers={"mimic": pace.job_pace},
    observable_reader=OBSERVABLE_READERS.get,
    live_histories={"mimic": _live_history, force_matching.JOB_KIND: collect.fit_history},
    live_sources=_live_sources,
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
    key_form=cpmd_deck.key_form,
    key_section=cpmd_deck.key_section,
    stage_text=_stage_text,
    log_names=("cpmd.out",),
    log_companions=("DIPOLE",),
    companion_values=diagnostics.dipole_values,
    reads_key=lambda key: key.startswith("&"),
    is_log_text=diagnostics.is_cpmd_text,
    is_log=diagnostics.is_cpmd_output,
    run_facts=lambda text: Reading(diagnostics.cpmd_facts(text)),
    log_facts=lambda log: Reading(diagnostics.log_facts(log)),
    fact_labels=diagnostics.RUN_FACTS,
    headline=diagnostics.HEADLINE,
    progress=diagnostics.PROGRESS,
    run_log=_run_log,
    resolve_layout=layout.resolve_layout,
    layout_facts=layout.layout_facts,
    stage_inputs=preparation.stage_inputs,
    job_findings=job.job_findings,
    size_walltime=pace.size_walltime,
    build_job=job.build_job,
    diagnose=collect.diagnose_log,
    cut_snapshots=trajectory.cut_snapshots,
    snapshot_files=("qm_trajectory",),
    snapshot_inputs=("cpmd_input", "tpr"),
    run_input_kinds=("cpmd_input",),
    seed_aliases=("qm_input",),
    length_keys=cpmd_deck.LENGTH_KEYS,
    analysis_topology=reader.analysis_topology,
    join_trajectories=reader.join_trajectories,
    energy_series=reader.energy_series,
    energy_terms=reader.energy_terms,
    frame_times=reader.frame_times,
    run_reads=("cpmd_input", "tpr", "restart", "geometry", "structure", "mdp", "trajectory",
               "topology", "qm_selection"),
    qm=partition,
    force_matcher=force_matching.MATCHER,
    list_pseudopotentials=_installed_potentials,
    scan_frames=batch.scan_frames,
    prepare_findings=preparation.prepare_findings,
    splicer=supplied.SPLICER,
    input_findings=_input_findings,
    checks=(*cpmd_input.CHECKS, *partition_record.CHECKS, XC_MISMATCH),
)
