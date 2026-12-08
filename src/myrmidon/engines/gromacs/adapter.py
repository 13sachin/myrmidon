"""GROMACS as engine-blind code sees it."""

from __future__ import annotations

import re
from collections.abc import Mapping
from functools import partial
from pathlib import Path

from myrmidon.analysis.energy import EnergyTerms, energy_sums, energy_term
from myrmidon.core.validation import Finding
from myrmidon.engines.gromacs import (
    build,
    layout,
    ligand,
    manifest,
    mdp,
    pace,
    parse,
    restraints,
    run,
    simulated,
    system,
)
from myrmidon.engines.gromacs.batch import collect_minimized
from myrmidon.engines.gromacs.collect import collect_run, diagnose_log
from myrmidon.engines.gromacs.collect import run_progress as mdrun_progress
from myrmidon.engines.gromacs.common import (
    bonded_structure,
    energy_series,
    energy_terms,
    join_trajectories,
)
from myrmidon.engines.gromacs.partner import PARTNER
from myrmidon.engines.gromacs.partner import seed_findings as partner_seed_findings
from myrmidon.engines.inputs import resolve_in_ws
from myrmidon.engines.reading import Reading
from myrmidon.engines.registry import EngineAdapter, InputCheck, ObservableReader
from myrmidon.execution.collect import collector, progress
from myrmidon.knowledge.catalog import canonical

collector("gromacs")(collect_run)
progress("gromacs")(mdrun_progress)
collector("minimize_frames")(collect_minimized)
collector(ligand.CHARGES_JOB)(ligand.collect_charges)


def _system_facts(files: Mapping[str, Path], data_dir: Path | None,
                  rules: set[str] | None) -> Reading[dict]:
    return system.system_facts(
        files.get("topology"), files.get("index"), files.get("structure"), data_dir, rules)


def _input_findings(ctx, _named: str, path: Path, _tpr: str | None, _rules=()) -> InputCheck | None:
    """An mdp's checks against the engine's catalog and what its rules know."""
    from myrmidon.knowledge.catalog import for_engine, installed_version

    if path.suffix.lower() != ".mdp":
        return None
    values = mdp.parse_mdp_file(path)
    findings, checked = mdp.validate_mdp(values, for_engine(ctx.engines, "gromacs"),
                                         installed_version(ctx.engines, "gromacs"))
    findings += mdp.density_map_findings(values, path.parent)
    return InputCheck("mdp", "MDP", findings, checked)


def _analysis_topology(ctx, run) -> Reading[Path | None]:
    """A classical stage is analysed with its run input: it holds the system's atoms, bonds
    and charges as they ran."""
    run_input = run.file("run_input")
    return Reading(ctx.workspace.resolve(run_input.path) if run_input is not None else None)


def _run_log(record) -> Path | None:
    from myrmidon.engines.gromacs.collect import spec_deffnm

    log = Path(record.spec.cwd) / f"{spec_deffnm(record)}.log"
    return log if log.is_file() and parse.is_gromacs_log(log) else None


def _energy_reader(term: str, unit: str) -> ObservableReader:
    """A quantity a classical run's energy file states under the label ``term``."""
    return ObservableReader(reads="energy", term=term, unit=unit, drift_per="ns",
                            series=partial(energy_term, term=term))


#: each physical quantity a classical run's energy file states, by the term's own label
#: and the unit GROMACS writes it in (its manual's units: kJ/mol, K, bar, kg/m^3, nm^3)
OBSERVABLE_READERS = {
    "temperature": _energy_reader("Temperature", "K"),
    "pressure": _energy_reader("Pressure", "bar"),
    "density": _energy_reader("Density", "kg/m^3"),
    "volume": _energy_reader("Volume", "nm^3"),
    "potential_energy": _energy_reader("Potential", "kJ/mol"),
    "kinetic_energy": _energy_reader("Kinetic-En.", "kJ/mol"),
    "total_energy": _energy_reader("Total-Energy", "kJ/mol"),
    "conserved_energy": _energy_reader("Conserved-En.", "kJ/mol"),
}


#: the density-guided energy's label in gmx energy's menu: "Dens. fitting" from GROMACS 2022,
#: "Density fitting" before it
DENSITY_FITTING_TERMS = ("Dens.-fitting", "Density-fitting")
#: a short-range energy between two energy groups, as the energy file labels it
#: (``Coul-SR:<group>-<group>``): the component, then the pair
_PAIR_TERM = re.compile(r"(Coul|LJ)-SR:(.+)")


def _density_fitting(ctx, params) -> EnergyTerms:
    """The density-guided energy of the run a measuring call names, under the label the
    release that wrote its energy file gives it."""
    term = DENSITY_FITTING_TERMS[0]
    if not params._series:
        offered = energy_terms(ctx, resolve_in_ws(ctx, params.energy_file)).value
        term = next((t for t in DENSITY_FITTING_TERMS if t in offered), term)
    return energy_term(ctx, params, term)


def interaction_terms(offered: list[str]) -> dict[str, dict[str, str]]:
    """The short-range pair terms between two different energy groups among the labels an
    energy file offers: pair -> {component: term}. A pair of one group with itself
    (``Protein-Protein``, whose two halves about the middle hyphen are equal) is within a
    group, so no interaction between two. grompp adds ``rest``, the atoms in no named group
    (the solvent of a solvated run), so its pairs are kept only when the run named one
    group: ``energygrps = Protein LIG`` measures Protein-LIG, not the hydration of each."""
    pairs: dict[str, dict[str, str]] = {}
    for term in offered:
        found = _PAIR_TERM.fullmatch(term)
        if found is None:
            continue
        component, pair = found.groups()
        half = len(pair) // 2
        if not (len(pair) % 2 and pair[half] == "-" and pair[:half] == pair[half + 1:]):
            pairs.setdefault(pair, {})[component] = term
    named = {pair: p for pair, p in pairs.items()
             if not (pair.startswith("rest-") or pair.endswith("-rest"))}
    return named or pairs


def _interaction_energy(ctx, params) -> EnergyTerms:
    """The short-range Coulomb and Lennard-Jones energies between the energy groups of the
    run a measuring call names, each summed over the pairs of different groups, and their
    sum; with more than one pair, each pair's sum beside them. A run written with no
    energy groups holds no pair term: refused, naming the stage option that writes them."""
    offered = energy_terms(ctx, resolve_in_ws(ctx, params.energy_file))
    pairs = interaction_terms(offered.value)
    notes = offered.findings(params.energy_file)
    if not offered.value:  # its terms unread: nothing is said of its energy groups
        return EnergyTerms(ok=False, summary="the energy file's terms could not be listed",
                           notes=notes)
    if not pairs:
        why = ("the energy file holds no short-range energy between two energy groups: set "
               "energygrps on the stage, or evaluate its trajectory again (mdrun -rerun) "
               "with energygrps set")
        return EnergyTerms(ok=False, code="ENERGY_GROUPS_ABSENT", summary=why,
                           available_terms=offered.value, notes=[
                               Finding(id="ENERGY_GROUPS_ABSENT", message=why), *notes])
    sums = {"coulomb_sr": [p["Coul"] for p in pairs.values() if "Coul" in p],
            "lj_sr": [p["LJ"] for p in pairs.values() if "LJ" in p],
            "": [term for p in pairs.values() for term in p.values()]}
    if len(pairs) > 1:
        sums |= {f"interaction_energy {pair}": list(p.values()) for pair, p in pairs.items()}
    found = energy_sums(ctx, params, sums)
    found.notes = [*notes, *found.notes]
    return found


#: what a classical run's energy file states only when the stage asks for it: the
#: density-guided energy of a density-guided stage, the energies between its energy groups
OPTIONAL_READERS = {
    "density_fitting": ObservableReader(
        reads="energy", term=DENSITY_FITTING_TERMS[0], unit="kJ/mol", drift_per="ns",
        series=_density_fitting),
    "interaction_energy": ObservableReader(
        reads="energy", term="Coul-SR:*+LJ-SR:*", unit="kJ/mol", drift_per="ns",
        series=_interaction_energy),
}

ADAPTER = EngineAdapter(
    name="gromacs",
    partner=PARTNER,
    prepare_findings=partner_seed_findings,
    compiled_atom_identity=run.compiled_atom_identity,
    stored_time_suffixes=(".trr", ".xtc"),
    run_input_kinds=("tpr", "mdp"),
    length_keys=("nsteps",),
    pace_readers={"gromacs": pace.job_pace},
    observable_reader=(OBSERVABLE_READERS | OPTIONAL_READERS).get,
    simulate=simulated.simulate,
    file_kinds=("topology", "index", "structure"),
    stage_index=system.stage_index,
    list_forcefields=system.list_forcefields,
    input_suffixes={".gro": "structure", ".pdb": "structure", ".top": "topology",
                    ".itp": "itp", ".ndx": "index", ".mdp": "mdp", ".tpr": "tpr",
                    ".cpt": "checkpoint", ".xtc": "trajectory", ".trr": "trajectory",
                    ".edr": "energy"},
    system_facts=_system_facts,
    system_manifest=manifest.system_manifest,
    restraint_plan=restraints.restraint_plan,
    write_restraints=restraints.write_restraints,
    renders={"mdp": ("mdp", ".mdp")},
    render=lambda values, origin, header: mdp.render_mdp(values, origin, header),
    read_values=mdp.parse_mdp_file,
    key_form=canonical,
    reads_key=lambda key: not key.startswith("&"),
    compile_run_input=run.compile_stage_run_input,
    is_log_text=parse.is_gromacs_text,
    is_log=parse.is_gromacs_log,
    run_facts=parse.run_facts,
    fact_labels=parse.GROMACS_FACTS,
    headline=parse.HEADLINE,
    progress=parse.PROGRESS,
    run_log=_run_log,
    resolve_layout=layout.resolve_layout,
    layout_facts=layout.layout_facts,
    stage_inputs=run.stage_inputs,
    job_findings=run.job_findings,
    size_walltime=pace.size_walltime,
    build_job=run.build_job,
    diagnose=diagnose_log,
    join_trajectories=join_trajectories,
    energy_series=energy_series,
    energy_terms=energy_terms,
    bonded_structure=bonded_structure,
    analysis_topology=_analysis_topology,
    topology_formats={".top": "ITP"},  # MDAnalysis takes a .top for AMBER's
    forcefield=system.forcefield,
    input_findings=_input_findings,
    checks=(*mdp.CHECKS, *manifest.CHECKS),
    parametrize_ligand=ligand.parametrize_ligand,
    charge_walltime=ligand.charge_walltime,
    ligand_findings=ligand.ligand_findings,
    build_system=build.build_system,
    run_reads=("mdp", "tpr", "checkpoint", "structure", "topology", "index", "trajectory"),
)
