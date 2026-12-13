"""Read and record partition chemistry and selection evidence without deciding chemistry: a
prepared region's electrons, spin parity and element evidence from its species."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import TypedDict

from myrmidon.core.artifacts import ArtifactRef
from myrmidon.core.contracts import declare_identity
from myrmidon.core.manifest import SelectionDefinition
from myrmidon.core.simulation import Stage, charge_lock
from myrmidon.core.tool import ToolContext
from myrmidon.core.validation import Check, Finding
from myrmidon.core.workspace import Workspace
from myrmidon.engines.facts import system_manifest
from myrmidon.engines.gromacs.index import ndx_groups
from myrmidon.engines.mimic.boundary import BoundaryState, assignment_refusals, boundary_assignment
from myrmidon.engines.mimic.cpmd_deck import value_line
from myrmidon.engines.mimic.cpmd_input import parse_cpmd, qm_geometry, render_cpmd, set_spin
from myrmidon.engines.mimic.pp_library import Species, SpeciesCounts, pseudopotential_species
from myrmidon.engines.mimic.pp_runtime import prepared_potentials
from myrmidon.engines.mimic.qm_region import (
    SELECTION_FILE,
    guessed_elements,
    raw_selections,
    rounded_charge,
)
from myrmidon.engines.mimic.system import electron_count, heavy_species_all_s, spin_state
from myrmidon.engines.mimic.view import MimicView
from myrmidon.engines.process import Completed
from myrmidon.engines.qm import WHOLE_STRUCTURE, PartitionRequest, RegionQuestions
from myrmidon.engines.reading import Reading

PARTITION_TOOL = "qm_region"
declare_identity("qm_selection", replaced_by=PARTITION_TOOL)


class PPFacts(TypedDict):
    pseudopotentials: list[Species]
    pseudopotential_library: str | None
    electrons: int | None


def pp_facts(counts: SpeciesCounts, charge: int | None) -> PPFacts:
    """The observed potential identities and electron count a partition records."""
    libraries = {metadata["library"] for row in counts["species"]
                 if (metadata := row["metadata"]) is not None}
    library = next(iter(libraries)) if len(libraries) == 1 else None
    total = counts["valence_sum"]
    return {"pseudopotentials": counts["species"],
            "pseudopotential_library": library,
            "electrons": total - charge if total is not None and charge is not None else None}


@dataclass
class PartitionRecord:
    sections: dict[str, list[str]]
    chemistry: dict
    findings: list[Finding]
    potentials: Reading[SpeciesCounts]
    declared_charge: int | None
    rounded_from: float | None
    guessed: dict[str, str]
    resolved_commands: list[dict]
    artifacts: list[ArtifactRef]
    #: the periodic image the region was prepared in (partition.py::region_image), with the
    #: QM extent and cell prepqm wrote from it
    periodic: dict = field(default_factory=dict)


def _read_chemistry(path: Path) -> Reading[dict]:
    """A recorded selection's chemistry, including evidence if it cannot be read."""
    reading: Reading[dict] = Reading({})
    text = ""
    try:
        text = path.read_text()
        value = json.loads(text)
        if not isinstance(value, dict):
            raise ValueError("expected a chemistry object")
        reading.value = value
    except (OSError, ValueError) as exc:
        reading.skip("region chemistry", text.splitlines()[0] if text else str(path), str(exc))
    return reading


def open_chemistry(ws: Workspace, stages: list[Stage], rules: list,
                   selected_for: str | None = None) -> RegionQuestions:
    """What the latest QM selection (for a stage, if named) left open of the region's chemistry
    and no stage or researcher's lock (``rules``) settles: a charge whose atoms sum to no
    integer is the researcher's unless they locked it, a multiplicity the electrons do not
    decide unless a stage states it."""
    from myrmidon.core.lineage import latest_outputs

    regions = [s.qm_region for s in stages if s.qm_region is not None]
    side = latest_outputs(ws, PARTITION_TOOL, selected_for).get("provenance")
    if not regions or side is None:
        return RegionQuestions()
    reading = _read_chemistry(ws.resolve(side))
    # an unreadable record settles nothing: what no stage states stays open
    unread = bool(reading.unread)
    left = reading.value
    questions = []
    # a lock settles the charge of the stage it names, and no other stage's
    named = [selected_for] if selected_for else [s.name for s in stages]
    decided = any(charge_lock(rules, n) is not None for n in named)
    unreadable = "the selection's record cannot be read"
    if not decided and (any(r.charge is None for r in regions) if unread
                        else left.get("charge") is None):
        why = unreadable if unread else ("the selected atoms' topology charges sum to no "
                                         "integer: say what the selection cuts")
        questions.append(f"What is the QM region's net charge? ({why})")
    if (unread or left.get("multiplicity") is None) and any(
            r.multiplicity is None for r in regions):
        why = unreadable if unread else left.get("spin_why")
        questions.append(f"What is the QM region's spin multiplicity? ({why})")
    return RegionQuestions(questions, findings=reading.findings(side))


def region_facts(cpmd_input: Path) -> Reading[dict]:
    """The facts of the quantum region a partition recorded in the sidecar beside its CPMD
    input: its cut bonds (the boundary selections it made), charge, multiplicity and
    electrons; empty where no partition record is beside it. A fact a record does not
    state is unread, never zero."""
    reading = Reading({})
    record = cpmd_input.with_name(cpmd_input.name + ".myrmidon.json")
    if not record.is_file():
        return reading
    try:
        data = json.loads(record.read_text())
        if not isinstance(data, dict):
            raise ValueError("a partition record is an object")
    except (OSError, ValueError) as exc:
        reading.skip("region record", str(record), str(exc))
        return reading
    reading.value = {k: data[k] for k in ("cut_bonds", "charge", "multiplicity", "electrons",
                                        "pseudopotentials", "pseudopotential_library", "boundaries",
                                        "core_atoms", "mm_residue_remainders",
                                        "atom_pseudopotentials",
                                        "connectivity_sha256", "potential_table",
                                        "boundary_source_sha256")
                     if k in data}
    if "cut_bonds" not in data:
        reading.skip("cut_bonds", str(record), "the partition record states no cut bonds")
    return reading


def record_partition(ctx: ToolContext, params: PartitionRequest, proc: Completed,
                     stage: Path, view: MimicView, topology: Path, coords: Path,
                     boundary: BoundaryState | None = None, periodic: dict | None = None,
                     whole: Path | None = None) -> PartitionRecord:
    """Read prepqm's artifacts and retain chemistry, exact selections and source evidence;
    ``periodic`` states the image the region was prepared in and ``whole`` the frame made
    whole that prepqm read in place of ``coords``."""
    inp, ndx = stage / "cpmd.inp", stage / "index.ndx"
    gmx = ctx.engines.get("gromacs")
    data_dir = gmx.data_dir if gmx else None
    sections = parse_cpmd(inp.read_text())
    if boundary is not None:
        sections = set_spin(sections, params.charge, params.multiplicity)
        inp.write_text(render_cpmd(sections))
    root = ctx.workspace.root
    selection = stage / SELECTION_FILE
    selection.write_text("\n".join(params.selections) + "\n")
    declared = value_line(sections, "SYSTEM", "CHARGE")
    declared_charge = (
        int(float(declared)) if declared and re.match(r"^-?\d+(\.0*)?$", declared) else None
    )
    rounded_from = rounded_charge(proc.stderr + proc.stdout)
    guessed = guessed_elements(proc.stderr + proc.stdout)
    chemistry, findings = region_chemistry(
        sections, None if rounded_from is not None and boundary is None else declared_charge,
        params.selections, guessed)
    manifest = system_manifest(ctx, {"topology": topology, "structure": coords},
                               cached_only=True)
    resolved_commands, command_findings = raw_selections(manifest, view, params.selections,
                                                         data_dir, params.atomtypes_map)
    findings.extend(command_findings)
    if guessed:
        selected = dict(ndx_groups(ndx.read_text())).get(params.qm_group)
        if selected is None:
            findings.append(Finding(id="QM_ELEMENT_GUESS_UNVERIFIED",
                                    message="The written index has no named QM group.",
                                    details={"group": params.qm_group}))
        else:
            findings.extend(element_guess_findings(manifest, selected, guessed))
    findings.extend(f for resolved in params.resolution.evidence.values()
                    for f in resolved.findings)
    pp = prepared_potentials(ctx, sections, stage)
    chemistry.update(pp_facts(pp.value, chemistry["charge"]))
    if boundary is not None:
        chemistry.update({"charge": params.charge, "multiplicity": params.multiplicity,
                          "spin_why": "explicit physical charge and multiplicity"})
        assignment = boundary_assignment(params, boundary, sections, pp.value,
            dict(ndx_groups(ndx.read_text())).get(params.qm_group, []))
        chemistry.update(assignment.value)
        findings.extend(assignment_refusals(assignment))
        findings.extend(assignment.findings(ctx.workspace.relpath(inp)))
    findings.extend(pp.findings(ctx.workspace.relpath(inp)))
    sidecar = inp.with_name(inp.name + ".myrmidon.json")
    # what the components named resolved to, apart from the commands the call added itself
    named = {"components": [c.model_dump(mode="json") if isinstance(c, SelectionDefinition)
                             else c for c in params.components],
             "resolved": {name: {"sha256": proof.sha256, "manifest": proof.manifest,
                                  "findings": [f.model_dump(mode="json") for f in proof.findings]}
                          for name, proof in params.resolution.evidence.items()}}
    if params.boundaries:
        named["boundary_selections"] = [p.model_dump(mode="json") for p in params.boundaries]
    if not params.components and not params.boundaries:
        named = {}
    geometry = qm_geometry(sections).value or {}
    periodic = {**(periodic or {}), "qm_extent_bohr": geometry.get("extent_bohr"),
                "qm_cell_bohr": geometry.get("cell_bohr")}
    sidecar.write_text(json.dumps({"written_by": PARTITION_TOOL, **chemistry, **named,
                                  "resolved_commands": resolved_commands,
                                  "periodic": periodic},
                                  indent=1))
    artifacts = [ArtifactRef.from_path(inp, "cpmd_input", root=root),
                 ArtifactRef.from_path(ndx, "index", root=root),
                 ArtifactRef.from_path(selection, "qm_selection", root=root),
                 ArtifactRef.from_path(sidecar, "provenance", root=root),
                 *(ArtifactRef.from_path(path, "system_view", root=root)
                   for path in view.written),
                 *([ArtifactRef.from_path(whole, WHOLE_STRUCTURE, root=root)] if whole else [])]
    return PartitionRecord(sections, chemistry, findings, pp, declared_charge, rounded_from,
                           guessed, resolved_commands, artifacts, periodic)


# Quantum-region electron, spin and element evidence from prepared species.
def region_chemistry(sections: dict[str, list[str]], charge: int | None,
                     selections: list[str], guessed: dict[str, str]
                     ) -> tuple[dict, list[Finding]]:
    """What the selection decides of the region's chemistry, for its sidecar, and what CPMD
    would run silently on it. ``charge`` is the integer the selected atoms' topology charges
    sum to, None when they sum to no integer. A region with boundary atoms has an electron
    count their pseudopotentials' valence decides, so neither count nor spin is derived here."""
    cut = sum(cmd.strip().lower().startswith("add-bound") for cmd in selections)
    bound = cut > 0
    multiplicity, why, electrons, total = None, "", None, None
    if bound:
        why = "the region has boundary atoms, whose pseudopotentials' valence decides its electrons"
    elif charge is None:
        why = "the selected atoms' topology charges sum to no integer, so the charge is open"
    else:
        multiplicity, why = spin_state(sections, charge)
        valence = pseudopotential_species(sections).value["valence_sum"]
        electrons = valence - charge if valence is not None else None
        total = electron_count(sections, charge)
    chemistry = {"charge": charge, "multiplicity": multiplicity, "spin_why": why,
                 "boundary_atoms": bound, "cut_bonds": cut,
                 "electrons": electrons, "electrons_all": total, "guessed_elements": guessed}
    return chemistry, region_findings(total, multiplicity, heavy_species_all_s(sections))


# real prepqm on a topology with no -pp writes every species LMAX=S
PP_LMAX_ALL_S = Check(id="PP_LMAX_ALL_S_ON_HEAVY_ATOMS",
                      sources=("tests/fixtures/mimicpy/prepqm_acetone.inp",),
                      sha256="e5855dfe71e058a84a07e23b2bbac4415c14930a1e634392aedcb6d74dad15af")
MULTIPLICITY_PARITY = Check(id="QM_MULTIPLICITY_PARITY", sources=(
    "https://gitlab.com/mimic-project/cpmd/-/tree/72922c3/doc/manual/manual.tex"
    "#system-multiplicity",))
ELEMENT_GUESS = Check(id="QM_ELEMENT_GUESS_DIFFERS", sources=(
    "tests/fixtures/mimicpy/prepqm_acetone.err", "src/myrmidon/knowledge/elements.json"))
SELECTION_NUMBERING = Check(id="QM_SELECTION_NUMBERING", sources=(
    "mimicpy/topology/mpt.py::Mpt.select",))
CHECKS = (PP_LMAX_ALL_S, MULTIPLICITY_PARITY, ELEMENT_GUESS, SELECTION_NUMBERING)


def region_findings(electrons: int | None, multiplicity: int | None,
                    heavy_lmax_s: list[str] = ()) -> list[Finding]:
    """What CPMD would run silently on this region: a spin its electrons cannot have, heavy
    atoms whose pseudopotentials prepqm wrote with no p channel."""
    out: list[Finding] = []
    if heavy_lmax_s:
        out.append(PP_LMAX_ALL_S.finding(
            f"the QM region's {', '.join(heavy_lmax_s)} carry LMAX=S",
            means="prepqm gives every species LMAX=S when no pseudopotential table names its "
            "channels, and CPMD then computes a heavy atom's nonlocal term with too few "
            "projectors and says nothing",
            suggestion="qm_region with pp_info naming each element's file and LMAX"))
    if (electrons is not None and multiplicity is not None
            and electrons % 2 != (multiplicity - 1) % 2):
        out.append(MULTIPLICITY_PARITY.finding(
            f"multiplicity {multiplicity} for {electrons} electrons: a state the region "
            "cannot have"))
    return out


def element_guess_findings(manifest, selected: list[int], guessed: dict[str, str]) -> list[Finding]:
    """Compare prepqm's guessed types with mass-derived elements on the selected atom identities."""
    if not guessed:
        return []
    mismatches, unknown = [], []
    for ordinal in selected:
        found = manifest.atom(ordinal) if manifest is not None else None
        if found is None:
            unknown.append(ordinal)
            continue
        component, atom = found
        if atom.atom_type is None:
            unknown.append(ordinal)
            continue
        if atom.atom_type not in guessed:
            continue
        if atom.element is None:
            unknown.append(ordinal)
        elif atom.element != guessed[atom.atom_type]:
            mismatches.append({"atom": ordinal, "component": component, "name": atom.name,
                               "type": atom.atom_type, "manifest": atom.element,
                               "guessed": guessed[atom.atom_type]})
    findings = []
    if mismatches:
        findings.append(ELEMENT_GUESS.finding(
            "Preparer element guesses differ from topology masses.").model_copy(
                update={"details": {"mismatches": mismatches}}))
    if unknown:
        findings.append(Finding(id="QM_ELEMENT_GUESS_UNVERIFIED",
                                message="Manifest elements cannot verify these guesses.",
                                details={"atoms": unknown}))
    return findings
