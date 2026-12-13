"""Plan and reuse a generated partition from resolved selections and recorded inputs."""

from collections.abc import Sequence
from pathlib import Path

from myrmidon.core.artifacts import ArtifactRef, fresh_path, sha256_file
from myrmidon.core.provenance import ProvenanceEvent
from myrmidon.core.simulation import QMRegion, SimulationSpec, Stage
from myrmidon.core.tool import ToolContext, precheck
from myrmidon.core.validation import Precondition
from myrmidon.core.workspace import Workspace
from myrmidon.engines.mimic.partition_record import PARTITION_TOOL, _read_chemistry
from myrmidon.engines.mimic.periodic import checked_geometry
from myrmidon.engines.qm import (
    WHOLE_STRUCTURE,
    PartitionPreparation,
    PartitionRequest,
    PreparedPartition,
    QMSelection,
    RegionSettings,
)


class PartitionRefresh(PartitionRequest):
    """Replace recorded partition artifacts with checked evidence in a new directory."""


def prepare_partition(ctx: ToolContext,
                      request: PartitionPreparation) -> PreparedPartition | None:
    """The partition call and files prepared for it, or None when its selection still holds.

    The caller resolves names against the pinned manifest. Reuse compares those commands
    with the recorded selection artifact and input hashes, for old and current calls.
    """
    spec, stage = request.spec, request.stage
    structure, topology = request.structure, request.topology
    region = stage.qm_region
    if region is None or region.charge is None or stage.regime == "mm" or not structure:
        return None  # a region with no charge is refused before anything is partitioned
    begins = spec.starts_from(stage)
    if begins is not None and begins.regime != "mm" and begins.name != stage.name:
        return None
    ws = ctx.workspace
    if not topology or not ws.resolve(structure).is_file():
        return None
    made = [ev for ev in ws.ledger.events()
            if ev.tool == PARTITION_TOOL and ev.ok and ev.kind == "call"]
    if not made and any(f.kind == "qm_selection" for f in spec.system.files):
        return None
    settings = region_settings(ctx, spec, stage, request.selection, request.rules)
    precheck(ctx, list(settings.refusals))
    padding, table = settings.padding_nm, settings.pp_table
    manual_commands = None
    refresh = False
    selection_stage = stage.name
    wanted = _commands(request.selection)
    latest = next((ev for ev in reversed(made) if ev.params.get("stage") == stage.name),
                  made[-1] if made else None)
    if latest is not None:
        selected = next((ref for ref in latest.outputs if ref.role == "qm_selection"), None)
        given = None
        if selected is not None and ws.resolve(selected.path).is_file():
            path = ws.resolve(selected.path)
            if sha256_file(path) == selected.sha256:
                given = path.read_text().splitlines()
        read = {i.role: i for i in latest.inputs}
        sources_match = all(role in read and ws.resolve(path).is_file()
                            and read[role].sha256 == sha256_file(ws.resolve(path))
                            for role, path in (("coords", structure), ("topology", topology)))
        sources_verified = all(
            role in read and ws.resolve(read[role].path).is_file()
            and sha256_file(ws.resolve(read[role].path)) == read[role].sha256
            for role in ("coords", "topology"))
        previous = request.previous.get(latest.event_id)
        commands = given if given is not None else latest.params.get("selections") or []
        manual = previous is not None and commands and commands != _commands(previous)
        if manual and not region.boundaries:
            precheck(ctx, [] if given is not None and sources_verified else [Precondition(
                id="QM_SELECTION_NOT_AS_RECORDED",
                message="The recorded expert QM selection or its source files are unavailable "
                        "or changed; stage components cannot replace its commands",
                needs=["selections"],
                suggestion="the explicit QM selection again, on the intended source files")])
            if _same_chemistry(ctx, latest, region, table, padding):
                return None
            # Refresh dependencies without replacing expert commands or their source coordinates.
            manual_commands = given
            selection_stage = latest.params.get("stage") or stage.name
            structure, topology = read["coords"].path, read["topology"].path
        stated = region.padding_nm
        same_selection = given is not None and given == wanted and sources_match
        if (same_selection and (not stated or latest.params.get("padding_nm") == stated)
                and _same_chemistry(ctx, latest, region, table, padding)
                and _boundary_source_current(ctx, latest, request)):
            return None
        refresh = manual_commands is not None or same_selection
        if refresh and padding is None:
            padding = latest.params.get("padding_nm")
    call = {"topology": topology, "coords": structure,
            "components": region.components, "boundaries": region.boundaries,
            "charge": region.charge, "multiplicity": region.multiplicity,
            "stage": selection_stage, **({"padding_nm": padding} if padding else {})}
    if manual_commands is not None:
        call["components"] = []
        call["selections"] = manual_commands
    if refresh:
        call["atomtypes_map"] = latest.params.get("atomtypes_map", {})
    artifacts = []
    if table:
        path = fresh_path(ws.stage(stage.name) / "pp_info.dat")
        path.write_text(table)
        call["pp_info"] = ws.relpath(path)
        artifacts.append(ArtifactRef.from_path(path, "pp_info", root=ws.root))
    request_type = PartitionRefresh if refresh else PartitionRequest
    return PreparedPartition(request_type.model_validate(call), artifacts)


def _commands(selection: QMSelection) -> list[str]:
    return [*selection.commands, *(f"add-bound id is {p.cap}" for p in selection.boundaries)]


def _same_chemistry(ctx: ToolContext, event: ProvenanceEvent, region: QMRegion,
                    table: str, padding: float | None) -> bool:
    """Every stated partition chemistry choice and potential table participates in reuse."""
    from hashlib import sha256

    if padding is not None and event.params.get("padding_nm") != padding:
        return False
    boundaries = [pair.model_dump(mode="json") for pair in region.boundaries]
    if event.params.get("boundaries", []) != boundaries:
        return False
    for name in ("charge", "multiplicity"):
        if (boundaries or name in event.params) and event.params.get(name) != getattr(region, name):
            return False
    ref = next((r for r in event.inputs if r.role == "pp_info"), None)
    if bool(table) != bool(ref):
        return False
    if table and (ref.sha256 != sha256(table.encode()).hexdigest()
                  or not ctx.workspace.resolve(ref.path).is_file()
                  or sha256_file(ctx.workspace.resolve(ref.path)) != ref.sha256):
        return False
    return _dependencies_current(ctx, event)


def _dependencies_current(ctx: ToolContext, event: ProvenanceEvent) -> bool:
    from myrmidon.engines.mimic.pp_runtime import dependencies_match, prepared_potentials

    verified = verified_partition(ctx.workspace, event)
    if verified is None:
        return False
    path, sections, record = verified
    current = prepared_potentials(ctx, sections, path.parent)
    return dependencies_match(record.get("pseudopotentials"),
                              record.get("pseudopotential_library"), current)


def verified_partition(ws: Workspace, event: ProvenanceEvent) -> tuple[Path, dict, dict] | None:
    """The recorded deck, its sections and sidecar when they verify the same whole region."""
    from myrmidon.engines.mimic.cpmd_input import parse_cpmd, qm_geometry

    source = next((r for r in event.outputs if r.role == "cpmd_input"), None)
    side = next((r for r in event.outputs if r.role == "provenance"), None)
    coords = next((r for r in event.inputs if r.role == "coords"), None)
    if source is None or side is None or coords is None:
        return None
    path = ws.resolve(source.path)
    sidecar = path.with_name(path.name + ".myrmidon.json")
    if sidecar != ws.resolve(side.path):
        return None
    try:
        if sha256_file(path) != source.sha256 or sha256_file(sidecar) != side.sha256:
            return None
        sections = parse_cpmd(path.read_text())
        recorded = _read_chemistry(sidecar)
        periodic = recorded.value.get("periodic")
        if (recorded.unread or not checked_geometry(periodic, qm_geometry(sections).value)
                or periodic.get("source") != ws.relpath(ws.resolve(coords.path))):
            return None
        whole = next((r for r in event.outputs if r.role == WHOLE_STRUCTURE), None)
        if periodic.get("unwrapped") is True:
            if whole is None or periodic.get("structure") != whole.path:
                return None
            if sha256_file(ws.resolve(whole.path)) != whole.sha256:
                return None
        elif whole is not None or "structure" in periodic:
            return None
    except (OSError, UnicodeError):
        # No data lost: unreadable artifacts cannot authorize reuse or waive the split check.
        return None
    return path, sections, recorded.value


def _boundary_source_current(ctx: ToolContext, event: ProvenanceEvent,
                             request: PartitionPreparation) -> bool:
    from myrmidon.engines.mimic.view import system_view
    from myrmidon.engines.registry import ViewFailed

    if not request.stage.qm_region or not request.stage.qm_region.boundaries:
        return True
    side = next((r for r in event.outputs if r.role == "provenance"), None)
    if side is None or not request.structure or not request.topology:
        return False
    recorded = _read_chemistry(ctx.workspace.resolve(side.path))
    try:
        view = system_view(ctx, {"topology": ctx.workspace.resolve(request.topology),
                                "structure": ctx.workspace.resolve(request.structure)})
    except ViewFailed:
        # No data lost: invalidate reuse; ordinary preparation retains the full source failure.
        return False
    return (not recorded.unread and recorded.value.get("boundary_source_sha256")
            == sha256_file(view.record))


def region_settings(ctx: ToolContext, spec: SimulationSpec, stage: Stage,
                    selection: QMSelection | None = None, rules: Sequence = ()
                    ) -> RegionSettings:
    """The padding in nm and prepqm's potential table a stage's region is partitioned with:
    the stage's padding, else its QM method's; the table of every element the choices name,
    and what refuses the selection's own elements (every chosen one with no selection)."""
    from myrmidon.engines.mimic.pseudopotentials import (
        Atoms,
        pp_table,
        qm_values,
        resolve_species,
    )
    from myrmidon.knowledge.methods import element_counts

    qm = qm_values(spec)
    region = stage.qm_region
    padding = region.padding_nm if region and region.padding_nm else qm.get("qm_cell_padding_nm")
    if not qm:
        return RegionSettings(padding, "")
    found = {}
    if selection is not None and selection.manifest is not None:
        core = element_counts(selection.manifest, selection.atoms)
        caps = element_counts(selection.manifest, [b.cap for b in selection.boundaries])
        if core is not None and caps is not None:
            found = {stage.name: Atoms(core, caps, selection.atoms)}
    plan = resolve_species(ctx, spec, qm, found, rules)
    return RegionSettings(padding, pp_table(qm), tuple(plan.refusals))
