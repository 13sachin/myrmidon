"""Pseudopotential dependencies checked against the configured generated-run launch."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

from myrmidon.core.tool import Refused, ToolContext
from myrmidon.core.validation import Finding, Precondition
from myrmidon.engines.file_origin import read_sidecar
from myrmidon.engines.mimic.cpmd_input import parse_cpmd
from myrmidon.engines.mimic.pp_library import (
    Species,
    SpeciesCounts,
    pp_library,
    pseudopotential_species,
)
from myrmidon.engines.reading import Reading
from myrmidon.execution.envscript import capture_env_values

_PP_VARIABLES = ("CPMD_PP_LIBRARY_PATH", "PP_LIBRARY_PATH")


@dataclass(frozen=True)
class PPLookup:
    """One selected library prefix; local fallback always belongs to the actual run directory."""

    library: Path | None


@dataclass
class RuntimePotentials:
    """Observed dependencies and blocking findings before a generated launch."""

    lookup: PPLookup
    counts: SpeciesCounts
    findings: list[Finding] = field(default_factory=list)


def launch_lookup(ctx: ToolContext, directory: Path, *,
                  argv_library: str | None = None) -> Reading[PPLookup]:
    """CPMD argv2 takes precedence over the configured script's final PP variables."""
    reading = Reading(PPLookup(None))
    if argv_library is not None:
        reading.value = PPLookup(Path(argv_library))
        return reading
    script = ctx.config.env_script
    try:
        values = (capture_env_values(Path(script), _PP_VARIABLES, directory) if script else
                  {name: os.environ.get(name) for name in _PP_VARIABLES})
        reading.value = PPLookup(pp_library({k: v for k, v in values.items() if v is not None}))
    except (OSError, RuntimeError) as exc:
        reading.skip("pseudopotential launch environment", str(script), str(exc), file=str(script))
    return reading


def prepared_potentials(ctx: ToolContext, sections: dict[str, list[str]],
                        directory: Path) -> Reading[SpeciesCounts]:
    """Read preparation species under the configured launch environment, including unsets."""
    lookup = launch_lookup(ctx, directory)
    if lookup.unread:
        return Reading({"species": [], "valence_sum": None, "atomic_number_sum": None},
                       lookup.unread)
    return pseudopotential_species(sections, directory, library=lookup.value.library, environ={})


def check_dependencies(ctx: ToolContext, run_input: Path,
                       run_dir: Path | None = None) -> RuntimePotentials:
    """Compare prepared identities with launch lookup; a new run has no unstaged local PPs.

    An absolute external library is the supported generated-run contract. A local file in
    the preparation directory does not accompany the new run. Native inventories provide
    explicit local transport when a calculation requires it.
    """
    lookup = launch_lookup(ctx, run_dir or ctx.workspace.root)
    empty: SpeciesCounts = {"species": [], "valence_sum": None, "atomic_number_sum": None}
    result = RuntimePotentials(lookup.value, empty, lookup.findings(str(run_input)))
    if lookup.unread:
        result.findings.append(Precondition(id="PP_RUNTIME_CONTEXT_UNREAD",
            message="The configured launch pseudopotential environment cannot be read.",
            suggestion="repair the configured environment script and prepare the stage again"))
        return result
    library = lookup.value.library
    if library is None or not library.is_absolute():
        result.findings.append(Precondition(id="PP_RUNTIME_LIBRARY_REQUIRED",
            message="Generated runs require an absolute pseudopotential library; preparation-local "
                    "files are not staged into the run directory.",
            suggestion="configure an absolute PP library and prepare again, or supply an approved "
                       "native inventory with explicit local dependencies"))
        return result
    result.lookup = PPLookup(library.resolve())
    # With no allocated run directory, only the external library can provide evidence.
    current = pseudopotential_species(parse_cpmd(run_input.read_text()), run_dir,
                                       library=result.lookup.library, environ={})
    result.counts = current.value
    result.findings.extend(current.findings(str(run_input)))
    prepared = read_sidecar(run_input.parent, run_input.name)
    result.findings.extend(prepared.findings(str(run_input.with_name(
        run_input.name + ".myrmidon.json"))))
    record = prepared.value or {}
    expected = record.get("pseudopotentials")
    actual = current.value["species"]
    local = [row["name"] for row in actual if row["metadata"] is not None
             and row["metadata"]["resolution"] != "library"]
    if (prepared.unread or not dependencies_match(
            expected, record.get("pseudopotential_library"), current) or local
            or record.get("pseudopotential_library") != str(result.lookup.library)):
        result.findings.append(Precondition(id="PP_DEPENDENCY_REPREPARE",
            message="The generated input's pseudopotential dependencies are missing, changed, "
                    "shadowed or differ from the prepared species evidence.",
            suggestion="prepare the region and stage again with the intended exact PP files",
            details={"prepared": expected, "observed": actual,
                     "library": str(result.lookup.library), "unstaged_local": local}))
    return result


def dependencies_match(expected: list[Species] | None, library: str | None,
                       current: Reading[SpeciesCounts]) -> bool:
    """Whether all prepared species identities match readable current dependency evidence."""
    from myrmidon.engines.mimic.partition_record import pp_facts

    actual = current.value["species"]
    return (not current.unread and isinstance(expected, list) and bool(expected) and bool(actual)
            and _identity(expected) == _identity(actual)
            and library == pp_facts(current.value, None)["pseudopotential_library"])



def _identity(species: list[Species]) -> list[str]:
    """Compare every species instance and its file/header evidence, independent of order."""
    return sorted(json.dumps(row, sort_keys=True) for row in species)


def checked_launch(ctx: ToolContext, run_input: Path, run_dir: Path) -> RuntimePotentials:
    """Recheck construction's actual directory even after the shared submission gate passes."""
    checked = check_dependencies(ctx, run_input, run_dir)
    blocking = [f for f in checked.findings if f.severity == "block"]
    if blocking:
        raise Refused([*blocking, *(f for f in checked.findings if f.severity != "block")])
    return checked


def retain_dependencies(run_input: Path, checked: RuntimePotentials) -> Path:
    """Keep the checked evidence beside the run input, without claiming immutable consumption."""
    sidecar = run_input.with_name(run_input.name + ".myrmidon.json")
    record = json.loads(sidecar.read_text())
    record["pseudopotentials"] = checked.counts["species"]
    record["pseudopotential_library"] = str(checked.lookup.library)
    record["pseudopotential_dependency_check"] = (
        "pre-submit external files; runtime mutation possible")
    sidecar.write_text(json.dumps(record, indent=1))
    return sidecar


def frame_dependencies(sections: dict[str, list[str]], directory: Path,
                       manifest: dict, log: Path) -> bool:
    """Validate each generated frame against the checked launch manifest before publishing it."""
    library = manifest.get("pseudopotential_library")
    current = pseudopotential_species(sections, directory,
                                       library=Path(library) if library else None, environ={})
    from myrmidon.engines.registry import adapter

    assignment = species_assignment(sections, current.value, manifest["mm_atoms"])
    partner = adapter("gromacs").partner
    if partner is None:
        raise ValueError("the MM engine has no coupled-run capability")
    index = partner.index_atoms(directory / "index.ndx", manifest["qm_group"])
    expected = manifest.get("atom_pseudopotentials")
    matches = (not assignment.unread and bool(expected) and assignment.value == expected
               and not index.unread and sorted(map(str, index.value)) == sorted(expected))
    current.unread.extend([*assignment.unread, *index.unread])
    if dependencies_match(manifest.get("pseudopotentials"), library, current) and matches:
        return True
    evidence = {"prepared_assignment": expected, "observed_assignment": assignment.value,
                "index_atoms": index.value, "prepared": manifest.get("pseudopotentials"),
                "observed": current.value["species"],
                "findings": [f.model_dump(mode="json") for f in current.findings(str(directory))]}
    with log.open("a") as stream:
        stream.write(f"{directory.name}: PP_DEPENDENCY_REPREPARE "
                     + json.dumps(evidence, sort_keys=True) + "\n")
    return False


def species_assignment(sections: dict[str, list[str]], counts: SpeciesCounts,
                       n_mm: int) -> Reading[dict[str, str]]:
    """Associate each global MM identity with its actual ATOMS potential species."""
    from myrmidon.engines.mimic.atom_mapping import qm_atom_order

    species = [row["name"] for row in counts["species"] for _ in range(row["count"])]
    order = qm_atom_order(sections, len(species), n_mm)
    return Reading(dict(zip(map(str, order.value), species, strict=not order.unread)), order.unread)


def checked_assignment(run_input: Path, checked: RuntimePotentials,
                       n_mm: int) -> dict[str, str]:
    """Bind frame regeneration to the checked template's per-atom species roles."""
    assignment = species_assignment(parse_cpmd(run_input.read_text()), checked.counts, n_mm)
    if assignment.unread or not assignment.value:
        raise Refused([Precondition(id="PP_DEPENDENCY_REPREPARE",
            message="The frame template cannot establish each QM atom's potential identity.",
            suggestion="prepare the region and stage again"),
            *assignment.findings(str(run_input))])
    return assignment.value
