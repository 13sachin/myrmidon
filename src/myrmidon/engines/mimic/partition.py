"""Execute the typed MiMiC quantum partition capability through focused owners."""

from dataclasses import replace
from pathlib import Path

from myrmidon.core.artifacts import sha256_file
from myrmidon.core.observation import Observation, failed, refused
from myrmidon.core.tool import Refused, ToolContext, precheck
from myrmidon.core.validation import Finding, Precondition
from myrmidon.engines import process
from myrmidon.engines.inputs import resolve_in_ws
from myrmidon.engines.mimic.boundary import (
    BoundaryState,
    boundary_refusal,
    potential_table_refusal,
    refusal_for,
    validate_boundary,
)
from myrmidon.engines.mimic.cpmd_input import qm_geometry
from myrmidon.engines.mimic.partition_prepare import prepare_partition as prepare_partition
from myrmidon.engines.mimic.partition_prepare import region_settings as region_settings
from myrmidon.engines.mimic.partition_record import (
    PARTITION_TOOL,
    PartitionRecord,
    record_partition,
)
from myrmidon.engines.mimic.partition_record import open_chemistry as open_chemistry
from myrmidon.engines.mimic.partition_validation import (
    command_findings,
    missing_pp_findings,
    output_refusal,
    pp_requirements,
    renumbered_findings,
)
from myrmidon.engines.mimic.pp_library import SpeciesCounts
from myrmidon.engines.mimic.qm_region import mimicpy_bin, parse_pp_info, prepqm_argv
from myrmidon.engines.mimic.system import qm_pseudopotentials
from myrmidon.engines.mimic.view import MimicView, system_view
from myrmidon.engines.qm import PartitionRequest
from myrmidon.engines.reading import Reading
from myrmidon.engines.registry import HARNESS_CONVERSION_FAILED, ViewFailed, adapter
from myrmidon.errors import MyrmidonError

tool = PARTITION_TOOL
requires = frozenset({"mimicpy"})
kinds: tuple[str, ...] = ("cpmd_input", "index", "qm_selection")


def atom_selections(spans: list[tuple[int, int]]) -> list[str]:
    """The prepqm commands that add exactly these atoms, by their 1-based ids in MiMiCPy's
    selection grammar (mimicpy/topology/mpt.py: ``id``, ``is``, ``>=``, ``<=``, ``and``):
    one command per span, which the caller gives disjoint: prepqm takes an atom added twice
    into the region twice."""
    out = []
    for a, b in spans:
        out.append(f"add id is {a}" if a == b else f"add id >= {a} and id <= {b}")
    return out


def partition_qm(ctx: ToolContext, params: PartitionRequest) -> Observation:
    """prepqm on ``params``' selection commands, into the stage the coupled runs belong to (a
    directory of its own when the stage already holds a selection's input), and what the
    region it wrote holds."""
    precheck(ctx, command_findings(params))
    stage = ctx.workspace.stage(params.stage)
    if (stage / "cpmd.inp").exists():  # a mandate may hold what an earlier selection wrote
        stage = ctx.workspace.run_dir(stage, "selection")
    gmx = ctx.engines.get("gromacs")
    data_dir = gmx.data_dir if gmx else None
    topology, coords = resolve_in_ws(ctx, params.topology), resolve_in_ws(ctx, params.coords)
    try:
        view = system_view(ctx, {"topology": topology, "structure": coords})
    except ViewFailed as exc:  # No data lost: its cause is the refusal's message
        return failed(
            HARNESS_CONVERSION_FAILED, str(exc),
            "Myrmidon could not derive the form of the system prepqm reads: this is the "
            "harness's limitation to report with its cause, not a file to repair; carry on "
            "with what does not depend on this partition, or stop this branch",
            summary="the QM region could not be partitioned: Myrmidon could not give prepqm "
            "the system's topology in the form it reads",
            selections=params.selections)
    renumbered = renumbered_findings(params, view)
    if renumbered:  # a silent wrong residue in any check mode: always a stop
        raise Refused(renumbered)
    params, boundary = _boundary_request(ctx, params, view, coords)
    argv = prepqm_argv(
        mimicpy_bin(ctx), view, coords, stage, params.qm_group, params.padding_nm, data_dir,
        resolve_in_ws(ctx, params.template) if params.template else None,
        resolve_in_ws(ctx, params.pp_info) if params.pp_info else None, params.atomtypes_map)
    stdin = "\n".join(params.selections) + f"\n{ctx.config.mimicpy_quit_cmd}\n"
    proc = process.run(ctx, "mimicpy", argv, stage, stdin=stdin)
    ndx, inp = stage / "index.ndx", stage / "cpmd.inp"
    rejection = output_refusal(ctx, params, argv, proc, inp, ndx)
    if rejection is not None:
        return rejection
    record = record_partition(ctx, params, proc, stage, view, topology, coords, boundary)
    return partition_observation(ctx, params, argv, inp, record)


def _boundary_request(ctx: ToolContext, params: PartitionRequest, view: MimicView,
                      coords: Path) -> tuple[PartitionRequest, BoundaryState | None]:
    if not params.boundaries:
        return params, None
    manifest = params.resolution.manifest
    partner = adapter("gromacs").partner
    if manifest is None or partner is None:
        raise Refused([boundary_refusal(
            "boundary graph requires a resolved manifest and MM partner")])
    graph = partner.topology_graph(ctx, view.topology, coords, manifest.context)
    if graph.value is None or graph.unread:
        raise Refused([boundary_refusal("topology connectivity is unread"),
                       *graph.findings(str(view.topology))])
    try:
        table = resolve_in_ws(ctx, params.pp_info) if params.pp_info else None
    except Refused:  # outside what the session may read: that refusal stands as it is
        raise
    except MyrmidonError as exc:  # a path that names no file, or the table's text given as one
        raise Refused([potential_table_refusal(str(exc))]) from exc
    try:
        state = validate_boundary(params, graph.value, parse_pp_info(table) if table else {})
    except ValueError as exc:
        # No data lost: the precise source/chemistry mismatch is the blocking finding.
        raise Refused([refusal_for(exc)]) from exc
    state = replace(state, source_identity=sha256_file(view.record))
    commands = [*params.selections, *(f"add-bound id is {p.cap}" for p in state.pairs)]
    return params.model_copy(update={"selections": commands}), state


def _unchosen(ctx: ToolContext, params: PartitionRequest, pp: Reading[SpeciesCounts]
              ) -> list[Precondition]:
    """A species prepqm wrote that the call's table names nowhere: prepqm's own default
    (``{El}_MT_BLYP.psp``, LMAX S) for an element the table lacks."""
    if not params.pp_info:
        return []
    named = {v for k, v in parse_pp_info(resolve_in_ws(ctx, params.pp_info)).items()
             if k.endswith((".pp_name", ".pp_bound_name"))}
    return [Precondition(
        id="QM_PP_SPECIES_UNCHOSEN", needs=["hamiltonian.qm"],
        message=f"prepqm wrote {row['name']}, which the potential table names nowhere: its "
                "default for an element the choices lack",
        suggestion="the element's file and LMAX in hamiltonian.qm",
        details={"species": row["name"]}) for row in pp.value["species"]
        if row["name"] not in named]


def coupled_charge(declared_charge: int | None, chemistry: dict
                   ) -> tuple[float | None, float | None, Finding | None]:
    """(the MM charge left outside a covalent region, the coupled system's charge with the
    region's declared charge, the finding naming both when that is not neutral)."""
    remaining = chemistry.get("mm_remaining_charge")
    if remaining is None or declared_charge is None:
        return remaining, None, None
    total = round(declared_charge + remaining, 6)
    if abs(total) <= 0.01:
        return remaining, total, None
    remainders = chemistry.get("mm_residue_remainders", [])
    return remaining, total, Finding(
        id="QM_MM_COUPLED_CHARGE_NONZERO",
        message=f"the coupled system's charge is {total:g}: the QM region's {declared_charge} "
        f"plus the {remaining:g} the MM atoms outside it keep (residue remainders: "
        + (", ".join(f"{r['residue']} {r['charge']:g}" for r in remainders) or "none") + ")",
        means="a net charge on the periodic coupled system is neutralised by a uniform "
        "background in the electrostatics, which energies and forces then include",
        details={"qm_charge": declared_charge, "mm_remaining_charge": remaining,
                 "total_coupled_charge": total, "mm_residue_remainders": remainders})


def partition_observation(ctx: ToolContext, params: PartitionRequest, argv: list[str],
                          inp: Path, record: PartitionRecord) -> Observation:
    """Report retained partition evidence, refusing unread PP metadata before acceptance."""
    sections, chemistry, findings = record.sections, record.chemistry, record.findings
    pp, artifacts = record.potentials, record.artifacts
    declared_charge, rounded_from = record.declared_charge, record.rounded_from
    guessed, resolved_commands = record.guessed, record.resolved_commands
    uncovered = [*missing_pp_findings(pp), *pp_requirements(pp), *_unchosen(ctx, params, pp)]
    uncovered.extend(f for f in findings if isinstance(f, Precondition))
    geometry = qm_geometry(sections, source=ctx.workspace.relpath(inp))
    geom = geometry.value or {}
    findings.extend(geometry.findings(ctx.workspace.relpath(inp)))
    qm_atoms = geom.get("n_atoms")
    if uncovered:
        return refused(
            [*uncovered, *findings],
            summary="the QM region has missing or unread pseudopotential evidence: "
            + "; ".join(w.message for w in uncovered),
            command=argv, artifacts=artifacts,
            selections=params.selections, qm_atoms=qm_atoms,
            pseudopotentials=qm_pseudopotentials(sections),
        )
    if rounded_from is not None and not params.boundaries:
        findings.append(Finding(
            id="QM_CHARGE_ROUNDED",
            message=f"the selected atoms' MM charges sum to {rounded_from:g}, which prepqm "
            f"rounded to {declared_charge}: the region's QM charge is the researcher's, not "
            "the rounding's",
        ))
    multiplicity = chemistry["multiplicity"]
    remaining, total, charge_finding = coupled_charge(declared_charge, chemistry)
    if charge_finding is not None:
        findings.append(charge_finding)
    return Observation(
        ok=True,
        summary=f"QM region selected: {qm_atoms if qm_atoms is not None else '?'} atoms; "
        f"declared charge {declared_charge if declared_charge is not None else 'absent'}"
        + (f" (prepqm rounded the selection's MM charges, {rounded_from:g})"
           if rounded_from is not None else "")
        + (f", multiplicity {multiplicity}" if multiplicity is not None
           else f", multiplicity open ({chemistry['spin_why']})")
        + (f"; QM cell {'x'.join(str(v) for v in geom['cell_bohr'])} bohr, "
           f"min vacuum {geom['min_vacuum_bohr']} bohr" if geom else ""),
        command=argv,
        artifacts=artifacts,
        findings=findings,
        qm_atoms=qm_atoms,
        declared_charge=declared_charge,
        mm_residue_remainders=chemistry.get("mm_residue_remainders"),
        mm_remaining_charge=remaining,
        total_coupled_charge=total,
        rounded_from=rounded_from,
        derived_multiplicity=multiplicity,
        cut_bonds=chemistry["cut_bonds"],
        electrons=chemistry["electrons"],
        guessed_elements=guessed,
        resolved_commands=resolved_commands,
        selections=params.selections,
        qm_cell_bohr=geom.get("cell_bohr"),
        qm_extent_bohr=geom.get("extent_bohr"),
        min_vacuum_bohr=geom.get("min_vacuum_bohr"),
        pseudopotentials=qm_pseudopotentials(sections),
    )
