"""Read and record partition chemistry and selection evidence without deciding chemistry."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from myrmidon.core.artifacts import ArtifactRef
from myrmidon.core.contracts import declare_identity
from myrmidon.core.mandate import Decision, Stage
from myrmidon.core.manifest import SelectionDefinition
from myrmidon.core.tool import ToolContext
from myrmidon.core.validation import Finding
from myrmidon.core.workspace import Workspace
from myrmidon.engines.facts import system_manifest
from myrmidon.engines.gromacs.index import ndx_groups
from myrmidon.engines.mimic.cpmd_input import get_keyword, parse_cpmd
from myrmidon.engines.mimic.pseudopotentials import SpeciesCounts, pp_facts, pseudopotential_species
from myrmidon.engines.mimic.qm_region import (
    SELECTION_FILE,
    element_guess_findings,
    guessed_elements,
    raw_selections,
    region_chemistry,
    rounded_charge,
)
from myrmidon.engines.mimic.view import MimicView
from myrmidon.engines.process import Completed
from myrmidon.engines.qm import PartitionRequest, RegionQuestions
from myrmidon.engines.reading import Reading

PARTITION_TOOL = "qm_region"
declare_identity("qm_selection", replaced_by=PARTITION_TOOL)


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


def open_chemistry(ws: Workspace, stages: list[Stage], decisions: list[Decision],
                   selected_for: str | None = None) -> RegionQuestions:
    """What the latest QM selection (for a stage, if named) left open of the region's chemistry
    and no stage or decision settles: a charge whose atoms sum to no integer is the researcher's
    unless they locked it, a multiplicity the electrons do not decide unless a stage states it."""
    from myrmidon.core.lineage import latest_outputs

    regions = [s.qm_region for s in stages if s.qm_region is not None]
    side = latest_outputs(ws, PARTITION_TOOL, selected_for).get("provenance")
    if not regions or side is None:
        return RegionQuestions()
    reading = _read_chemistry(ws.resolve(side))
    if reading.unread:
        return RegionQuestions(findings=reading.findings(side))
    left = reading.value
    questions = []
    from myrmidon.core.mandate import charge_lock

    # a lock settles the charge of the stage it names, and no other stage's
    named = [selected_for] if selected_for else [s.name for s in stages]
    decided = any(charge_lock(decisions, n) is not None for n in named)
    if left.get("charge") is None and not decided:
        questions.append("What is the QM region's net charge? (the selected atoms' topology "
                         "charges sum to no integer: say what the selection cuts)")
    if left.get("multiplicity") is None and any(r.multiplicity is None for r in regions):
        questions.append(f"What is the QM region's spin multiplicity? ({left.get('spin_why')})")
    return RegionQuestions(questions)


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
                                        "pseudopotentials", "pseudopotential_library")
                     if k in data}
    if "cut_bonds" not in data:
        reading.skip("cut_bonds", str(record), "the partition record states no cut bonds")
    return reading


def record_partition(ctx: ToolContext, params: PartitionRequest, proc: Completed,
                     stage: Path, view: MimicView, topology: Path, coords: Path) -> PartitionRecord:
    """Read prepqm's artifacts and retain chemistry, exact selections and source evidence."""
    inp, ndx = stage / "cpmd.inp", stage / "index.ndx"
    gmx = ctx.engines.get("gromacs")
    data_dir = gmx.data_dir if gmx else None
    sections = parse_cpmd(inp.read_text())
    root = ctx.workspace.root
    selection = stage / SELECTION_FILE
    selection.write_text("\n".join(params.selections) + "\n")
    declared = get_keyword(sections.get("SYSTEM", []), "CHARGE")
    declared_charge = (
        int(float(declared)) if declared and re.match(r"^-?\d+(\.0*)?$", declared) else None
    )
    rounded_from = rounded_charge(proc.stderr + proc.stdout)
    guessed = guessed_elements(proc.stderr + proc.stdout)
    chemistry, findings = region_chemistry(
        sections, None if rounded_from is not None else declared_charge,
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
    pp = pseudopotential_species(sections, stage)
    chemistry.update(pp_facts(pp.value, chemistry["charge"]))
    findings.extend(pp.findings(ctx.workspace.relpath(inp)))
    sidecar = inp.with_name(inp.name + ".myrmidon.json")
    # what the components named resolved to, apart from the commands the call added itself
    named = {"components": [c.model_dump(mode="json") if isinstance(c, SelectionDefinition)
                             else c for c in params.components],
             "resolved": {name: {"sha256": proof.sha256, "manifest": proof.manifest,
                                  "findings": [f.model_dump(mode="json") for f in proof.findings]}
                          for name, proof in params.resolution.evidence.items()}}
    if not params.components:
        named = {}
    sidecar.write_text(json.dumps({"written_by": PARTITION_TOOL, **chemistry, **named,
                                  "resolved_commands": resolved_commands},
                                  indent=1))
    artifacts = [ArtifactRef.from_path(inp, "cpmd_input", root=root),
                 ArtifactRef.from_path(ndx, "index", root=root),
                 ArtifactRef.from_path(selection, "qm_selection", root=root),
                 ArtifactRef.from_path(sidecar, "provenance", root=root),
                 *(ArtifactRef.from_path(path, "system_view", root=root)
                   for path in view.written)]
    return PartitionRecord(sections, chemistry, findings, pp, declared_charge, rounded_from,
                           guessed, resolved_commands, artifacts)
