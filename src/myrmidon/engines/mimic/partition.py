"""Execute the typed MiMiC quantum partition capability through focused owners."""

from dataclasses import dataclass, field, replace
from pathlib import Path

from myrmidon.core.artifacts import fresh_path, sha256_file
from myrmidon.core.observation import Observation, failed, refused
from myrmidon.core.tool import Refused, ToolContext, precheck
from myrmidon.core.validation import Finding, Precondition
from myrmidon.engines import process
from myrmidon.engines.gromacs.index import ndx_groups
from myrmidon.engines.inputs import resolve_in_ws
from myrmidon.engines.mimic.boundary import (
    BoundaryState,
    boundary_refusal,
    potential_table_refusal,
    refusal_for,
    validate_boundary,
)
from myrmidon.engines.mimic.cpmd_input import qm_geometry
from myrmidon.engines.mimic.partition_prepare import PartitionRefresh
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
from myrmidon.engines.mimic.periodic import (
    BOND_TOLERANCE_NM,
    checked_geometry,
    make_whole,
    qm_extent_nm,
    read_gro,
    region_bonds,
    split_axes,
    write_gro,
)
from myrmidon.engines.mimic.pp_library import SpeciesCounts
from myrmidon.engines.mimic.preparation import compile_structure as compile_structure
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
    if isinstance(params, PartitionRefresh) or (stage / "cpmd.inp").exists():
        # A recorded partition can have other inputs still held by an earlier submission.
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
    inp = stage / "cpmd.inp"
    argv, proc, rejection = _prepqm(ctx, params, view, coords, stage, data_dir)
    if rejection is not None:
        return rejection
    # prepqm selected the region on the frame as given; where that region is torn across
    # the box, prepqm runs again on the frame made whole, the same atoms in one image
    image = region_image(ctx, params, view, coords, stage)
    if image.whole is not None:
        argv, proc, rejection = _prepqm(ctx, params, view, image.whole, stage, data_dir)
        if rejection is not None:
            return rejection
        image.refusal.extend(_selection_changed(stage, params.qm_group, image))
    if image.refusal:
        return refused(image.refusal, command=argv, selections=params.selections,
                       periodic=image.facts)
    record = record_partition(ctx, params, proc, stage, view, topology, coords, boundary,
                              image.facts, image.whole)
    # Where the bonds are unread, an extent inside half the box along every axis is the check
    # a fresh partition passes; a regenerated one is held to the same check, not a stricter one.
    periodic = record.periodic
    if periodic.get("checked_by") == "extent_within_half_box":
        periodic = {k: v for k, v in periodic.items() if k != "unread"}
    if isinstance(params, PartitionRefresh) and not checked_geometry(
            periodic, qm_geometry(record.sections).value):
        reason = periodic.get("unread") or (
            "the QM cell and extent in the CPMD input differ from those measured on the "
            "prepared frame")
        return refused([Precondition(
            id="QM_REGION_GEOMETRY_UNVERIFIED",
            message=f"The regenerated QM region cannot be verified: {reason}.",
            suggestion="provide a starting frame whose QM molecules are whole in one image "
            "(gmx trjconv -pbc mol) and a topology whose bonds GROMACS reads, then call "
            "stage_prepare again")],
            command=argv, artifacts=record.artifacts, periodic=record.periodic)
    return partition_observation(ctx, params, argv, inp, record)


def _prepqm(ctx: ToolContext, params: PartitionRequest, view: MimicView, coords: Path,
            stage: Path, data_dir: str | None):
    """(prepqm's command, what it did, why its files are not the region asked for or None)
    on the frame ``coords``."""
    argv = prepqm_argv(
        mimicpy_bin(ctx), view, coords, stage, params.qm_group, params.padding_nm, data_dir,
        resolve_in_ws(ctx, params.template) if params.template else None,
        resolve_in_ws(ctx, params.pp_info) if params.pp_info else None, params.atomtypes_map)
    stdin = "\n".join(params.selections) + f"\n{ctx.config.mimicpy_quit_cmd}\n"
    proc = process.run(ctx, "mimicpy", argv, stage, stdin=stdin)
    return argv, proc, output_refusal(ctx, params, argv, proc, stage / "cpmd.inp",
                                      stage / "index.ndx")


def _selection_changed(stage: Path, group: str, image: "RegionImage") -> list[Precondition]:
    """Where prepqm, run again on the frame made whole, selected other atoms than on the
    frame given (a selection by distance, say): the region is not the one asked for."""
    try:
        now = sorted(dict(ndx_groups((stage / "index.ndx").read_text())).get(group) or [])
    except (OSError, ValueError):  # No data lost: an unreadable group is a changed one
        now = []
    if now == image.qm_atoms:
        return []
    return [Precondition(
        id="QM_REGION_CHANGED_ON_WHOLE_FRAME",
        message=f"prepqm selected {len(now)} QM atoms on {image.facts['structure']}, the frame "
        f"made whole, and {len(image.qm_atoms)} on {image.facts['source']}: the same commands "
        "select another region once only periodic images change",
        suggestion="selection commands that name atoms by identity, not by distance",
        details={"given": image.qm_atoms, "whole": now})]


#: the call a still-split region is accepted on
_WHOLE_FRAME = ("qm_region on a frame whose QM molecules are whole and in one image, such as "
                "gmx trjconv -pbc mol with the QM atoms as the centring group")


@dataclass
class RegionImage:
    """The periodic image a region is prepared in: what the record states of it, the whole
    frame written when atoms moved, and why the region is still split."""

    facts: dict
    whole: Path | None = None
    refusal: list[Precondition] = field(default_factory=list)
    #: the QM atoms prepqm selected on the frame as given
    qm_atoms: list[int] = field(default_factory=list)


def _covalent_graph(ctx: ToolContext, params: PartitionRequest, view: MimicView,
                    coords: Path):
    """The topology's covalent graph under the context its manifest was read in; None
    where no partner engine reads one."""
    from myrmidon.core.manifest import Context, manifest_location, read_manifest

    partner = adapter("gromacs").partner
    if partner is None:
        return None
    manifest = params.resolution.manifest
    if manifest is None:
        location = manifest_location(ctx.workspace, view.source)
        manifest = read_manifest(location) if location.is_file() else None
    context = manifest.context if manifest is not None else Context()
    return partner.topology_graph(ctx, view.topology, coords, context)


def region_image(ctx: ToolContext, params: PartitionRequest, view: MimicView, coords: Path,
                 stage: Path) -> RegionImage:
    """The QM region prepqm selected into ``stage`` made whole across the periodic box
    (engines/mimic/periodic.py), and every bond of a QM atom checked in the frame prepqm
    then reads."""
    ws = ctx.workspace
    facts: dict = {"source": ws.relpath(coords), "unwrapped": False,
                   "bond_tolerance_nm": BOND_TOLERANCE_NM,
                   "longest_internal_bond": {"unavailable_reason": "frame_or_selection_unread"}}
    try:
        qm = dict(ndx_groups((stage / "index.ndx").read_text())).get(params.qm_group) or []
        frame = read_gro(coords)
    except (OSError, ValueError) as exc:  # No data lost: the record says what is unchecked
        facts["unread"] = f"the frame or the QM group is unreadable: {exc}"
        return RegionImage(facts)
    if not qm or max(qm) > len(frame.positions):
        facts["unread"] = "the QM group names no atoms of the frame"
        return RegionImage(facts)
    facts["box_nm"] = [round(float(frame.box[k, k]), 5) for k in range(3)]
    facts["qm_extent_given_nm"] = qm_extent_nm(frame.positions, qm)
    graph = _covalent_graph(ctx, params, view, coords)
    usable = (graph is not None and graph.value is not None and not graph.unread
              and len(graph.value.names) == len(frame.positions))
    if not usable:
        why = ("; ".join(f"{u.section}: {u.reason}" for u in graph.unread[:3])
               if graph is not None and graph.unread else "no covalent graph matches the frame")
        facts["unread"] = f"the topology's covalent graph is unread ({why}): nothing moved"
        facts["longest_internal_bond"] = {"unavailable_reason": "connectivity_unavailable"}
        facts["qm_extent_nm"] = facts["qm_extent_given_nm"]
        axes = split_axes(frame.positions, frame.box, qm)
        if not axes:
            facts["checked_by"] = "extent_within_half_box"
        refusal = [] if not axes else [Precondition(
            id="QM_REGION_SPLIT_ACROSS_BOX",
            message=f"the QM region is split across the periodic box: its atoms extend "
            f"{facts['qm_extent_nm']} nm along x, y, z in a box of {facts['box_nm']} nm, "
            f"over half the box along {', '.join(axes)}, in {facts['source']}",
            means="prepqm would size the QM cell over the split and place bonded atoms a "
            "box apart; the topology's bonds, unread here, are needed to make it whole",
            suggestion=_WHOLE_FRAME,
            details={"axes": axes, **facts})]
        return RegionImage(facts, refusal=refusal)
    # chemical bonds only: a restraint between two atoms joins no molecule
    edges = graph.value.chemical if graph.value.chemical is not None else graph.value.edges
    unwrapped = make_whole(frame.positions, frame.box, edges, qm)
    positions, whole = frame.positions, None
    if unwrapped.moved:
        whole = fresh_path(stage / f"{coords.stem}_whole.gro")
        write_gro(frame, unwrapped.positions, whole)
        positions = read_gro(whole).positions  # what prepqm reads, in the frame's precision
        facts.update(unwrapped=True, structure=ws.relpath(whole),
                     moved_atoms=len(unwrapped.moved), qm_molecules=unwrapped.molecules)
    facts["qm_extent_nm"] = qm_extent_nm(positions, qm)
    names = graph.value.names
    split, longest = region_bonds(positions, edges, qm)
    if longest is None:
        facts["longest_internal_bond"] = {"unavailable_reason": "no_internal_bond"}
    else:
        distance, a, b = longest
        facts["longest_internal_bond"] = {
            "distance_nm": round(distance, 6),
            "atoms": [{"serial": i, "name": names[i - 1]} for i in (a, b)],
        }
    if not split:
        return RegionImage(facts, whole, qm_atoms=sorted(qm))
    said = "; ".join(f"{names[a - 1]} {a} - {names[b - 1]} {b} {row['distance_nm']} nm "
                     f"({row['kind']})" for row in split[:5] for a, b in [row["atoms"]])
    return RegionImage(facts, whole, [Precondition(
        id="QM_REGION_SPLIT_ACROSS_BOX",
        message=f"the QM region is split across the periodic box: {len(split)} bond(s) of "
        f"QM atoms are longer than {BOND_TOLERANCE_NM} nm in "
        f"{facts.get('structure', facts['source'])}: {said}",
        means="CPMD would place bonded atoms a box apart in a QM cell as long as the box",
        suggestion=_WHOLE_FRAME,
        details={"bonds": split, **facts})], sorted(qm))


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
           f"min vacuum {geom['min_vacuum_bohr']} bohr" if geom else "")
        + (f"; the region was split across the periodic box and is prepared whole from "
           f"{record.periodic['structure']} ({record.periodic['moved_atoms']} atoms moved by "
           "box vectors)" if record.periodic.get("unwrapped") else ""),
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
        periodic=record.periodic,
        min_vacuum_bohr=geom.get("min_vacuum_bohr"),
        pseudopotentials=qm_pseudopotentials(sections),
    )
