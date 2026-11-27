"""Plan and reuse a generated partition from resolved selections and recorded inputs."""

from myrmidon.core.artifacts import ArtifactRef, fresh_path, sha256_file
from myrmidon.core.mandate import Mandate, QMRegion, Stage
from myrmidon.core.provenance import ProvenanceEvent
from myrmidon.core.tool import ToolContext, precheck
from myrmidon.core.validation import Precondition
from myrmidon.engines.mimic.partition_record import PARTITION_TOOL
from myrmidon.engines.qm import (
    PartitionParameters,
    PartitionPreparation,
    PreparedPartition,
    QMSelection,
    RegionSettings,
)


def prepare_partition(ctx: ToolContext,
                      request: PartitionPreparation) -> PreparedPartition | None:
    """The partition call and files prepared for it, or None when its selection still holds.

    The caller resolves names against the pinned manifest. Reuse compares those commands
    with the recorded selection artifact and input hashes, for old and current calls.
    """
    mandate, stage = request.mandate, request.stage
    structure, topology = request.structure, request.topology
    region = stage.qm_region
    if region is None or region.charge is None or stage.regime == "mm" or not structure:
        return None  # a region with no charge is refused before anything is partitioned
    begins = mandate.method.starts_from(stage)
    if begins is not None and begins.regime != "mm" and begins.name != stage.name:
        return None
    ws = ctx.workspace
    if not topology or not ws.resolve(structure).is_file():
        return None
    made = [ev for ev in ws.ledger.events()
            if ev.tool == PARTITION_TOOL and ev.ok and ev.kind == "call"]
    if not made and any(f.kind == "qm_selection" for f in mandate.system.files):
        return None
    settings = region_settings(ctx, mandate, stage, request.selection)
    precheck(ctx, list(settings.species.refusals) if settings.species else [])
    padding, table = settings.padding_nm, settings.pp_table
    manual_commands = None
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
        sources_match = all(role in read and read[role].sha256 == sha256_file(ws.resolve(path))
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
                suggestion="repeat the explicit QM selection on the intended source files "
                           "and prepare the stage again")])
            if _same_chemistry(ctx, latest, region, table, padding):
                return None
            # Refresh dependencies without replacing expert commands or their source coordinates.
            manual_commands = given
            selection_stage = latest.params.get("stage") or stage.name
            structure, topology = read["coords"].path, read["topology"].path
        stated = region.padding_nm
        if (given is not None and given == wanted and sources_match
                and (not stated or latest.params.get("padding_nm") == stated)
                and _same_chemistry(ctx, latest, region, table, padding)
                and _boundary_source_current(ctx, latest, request)):
            return None
    call: PartitionParameters = {"topology": topology, "coords": structure,
            "components": region.components, "boundaries": region.boundaries,
            "charge": region.charge, "multiplicity": region.multiplicity,
            "stage": selection_stage, **({"padding_nm": padding} if padding else {})}
    if manual_commands is not None:
        call["components"] = []
        call["selections"] = manual_commands
    artifacts = []
    if table:
        path = fresh_path(ws.stage(stage.name) / "pp_info.dat")
        path.write_text(table)
        call["pp_info"] = ws.relpath(path)
        artifacts.append(ArtifactRef.from_path(path, "pp_info", root=ws.root))
    return PreparedPartition(call, artifacts)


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
    from myrmidon.engines.mimic.cpmd_input import parse_cpmd
    from myrmidon.engines.mimic.partition_record import _read_chemistry
    from myrmidon.engines.mimic.pp_runtime import dependencies_match, prepared_potentials

    source = next((r for r in event.outputs if r.role == "cpmd_input"), None)
    side = next((r for r in event.outputs if r.role == "provenance"), None)
    if source is None or side is None:
        return False
    for ref in (source, side):
        path = ctx.workspace.resolve(ref.path)
        if not path.is_file() or sha256_file(path) != ref.sha256:
            return False
    path = ctx.workspace.resolve(source.path)
    recorded = _read_chemistry(ctx.workspace.resolve(side.path))
    current = prepared_potentials(ctx, parse_cpmd(path.read_text()), path.parent)
    return not recorded.unread and dependencies_match(recorded.value.get("pseudopotentials"),
        recorded.value.get("pseudopotential_library"), current)


def _boundary_source_current(ctx: ToolContext, event: ProvenanceEvent,
                             request: PartitionPreparation) -> bool:
    from myrmidon.engines.mimic.partition_record import _read_chemistry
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


def region_settings(ctx: ToolContext, mandate: Mandate, stage: Stage,
                    selection: QMSelection | None = None) -> RegionSettings:
    """The padding in nm and prepqm's potential table a stage's region is partitioned with:
    the stage's padding, else its QM method's; every element the choices name and every
    element of the selection and its caps, resolved against the run's library. The table does
    not change with the selection when its elements are all chosen ones."""
    from myrmidon.engines.mimic.pp_select import MimicSpecies, pp_table
    from myrmidon.knowledge.methods import MethodStore, element_counts, methods_for
    from myrmidon.knowledge.qm_method import qm_choices

    methods = methods_for(mandate, MethodStore.default(), None)
    qm = {name: value for name, (value, _) in methods.values.get("qm", {}).items()}
    region = stage.qm_region
    padding = region.padding_nm if region and region.padding_nm else qm.get("qm_cell_padding_nm")
    choices = qm_choices(methods)
    if choices is None:
        return RegionSettings(padding, "")
    core, caps = choices.elements()
    known = selection is not None and selection.manifest is not None
    if selection is not None and selection.manifest is not None:
        for counts, atoms in ((core, selection.atoms), (caps, [b.cap for b in
                                                               selection.boundaries])):
            found = element_counts(selection.manifest, atoms)
            known = known and found is not None
            for element, n in sorted((found or {}).items()):
                counts[element] = counts.get(element, 0) + n
    plan = MimicSpecies().resolve_species(ctx, choices, core, caps, regions_known=known)
    return RegionSettings(padding, pp_table(plan), plan)
