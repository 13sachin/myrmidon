"""CPMD, the QM half of a coupled MiMiC run, as engine-blind code sees it."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

from myrmidon.core.mandate import Mandate
from myrmidon.core.manifest import Manifest
from myrmidon.core.tool import ToolContext
from myrmidon.engines.mimic import (
    batch,
    cpmd_compose,
    cpmd_deck,
    cpmd_input,
    diagnostics,
    input_validation,
    job,
    layout,
    pace,
    partition,
    partition_record,
    preparation,
    reader,
    region_chemistry,
    run_reader,
    run_validation,
    simulated,
    supplied,
    system,
    trajectory,
    view,
)
from myrmidon.engines.mimic import (
    collect as collect,
)
from myrmidon.engines.mimic.pseudopotentials import XC_MISMATCH, evidence
from myrmidon.engines.mimic.qm_cost import MimicPricer, pricer
from myrmidon.engines.qm import QMEvidence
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
        inputs, input_findings = preparation.stage_inputs(
            ctx, mandate, stage, {"cpmd_input": named}, False)
    findings, checked = input_validation.coupled_findings(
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
    user, lsd = cpmd_compose.caller_keywords(request.values, request.origin)
    sections = cpmd_compose.apply_method(cpmd_input.parse_cpmd(system_input.read_text()),
                                         cpmd_input.parse_cpmd(stated), user=user)
    sections = cpmd_compose.set_spin(sections, charge, multiplicity, lsd=lsd)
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
        + region_chemistry.region_findings(electrons, multiplicity)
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

class MimicQM:
    """The QM method capability: its potentials' evidence and its stages' pricer."""

    def evidence(self, ctx: ToolContext, mandate: Mandate, manifest: Manifest | None
                 ) -> QMEvidence:
        return evidence(ctx, mandate, manifest)

    def pricer(self, ctx: ToolContext | None, mandate: Mandate, manifest: Manifest | None
               ) -> MimicPricer:
        return pricer(ctx, mandate, manifest)


ADAPTER = EngineAdapter(
    qm_method=MimicQM(),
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
    key_form=cpmd_deck.key_form,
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
    stage_inputs=preparation.stage_inputs,
    job_findings=run_validation.job_findings,
    size_walltime=pace.size_walltime,
    build_job=job.build_job,
    diagnose=run_reader.diagnose_log,
    cut_snapshots=trajectory.cut_snapshots,
    snapshot_files=("qm_trajectory",),
    snapshot_inputs=("cpmd_input", "tpr"),
    run_input_kinds=("cpmd_input",),
    analysis_topology=reader.analysis_topology,
    join_trajectories=reader.join_trajectories,
    energy_series=reader.energy_series,
    energy_terms=reader.energy_terms,
    frame_times=reader.frame_times,
    run_reads=("cpmd_input", "tpr", "restart", "geometry", "structure", "mdp", "trajectory",
               "topology", "qm_selection"),
    qm=partition,
    scan_frames=batch.scan_frames,
    prepare_findings=preparation.prepare_findings,
    splicer=supplied.SPLICER,
    input_findings=_input_findings,
    checks=(*cpmd_input.CHECKS, *region_chemistry.CHECKS, XC_MISMATCH),
)
