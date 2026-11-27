"""Plan and reuse a generated partition from resolved selections and recorded inputs."""

from myrmidon.core.artifacts import ArtifactRef, fresh_path, sha256_file
from myrmidon.core.mandate import Mandate, Stage
from myrmidon.core.tool import ToolContext, precheck
from myrmidon.core.validation import Precondition
from myrmidon.engines.mimic.partition_record import PARTITION_TOOL
from myrmidon.engines.mimic.pseudopotentials import pp_table
from myrmidon.engines.qm import (
    PartitionParameters,
    PartitionPreparation,
    PreparedPartition,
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
    if not made and any(f.kind == "qm_selection" and not f.native_only
                        for f in mandate.system.files):
        return None
    settings = region_settings(mandate, stage)
    padding, table = settings.padding_nm, settings.pp_table
    wanted = request.selection.commands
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
        manual = previous is not None and commands and commands != previous.commands
        if manual:
            precheck(ctx, [] if given is not None and sources_verified else [Precondition(
                id="QM_SELECTION_NOT_AS_RECORDED",
                message="The recorded expert QM selection or its source files are unavailable "
                        "or changed; stage components cannot replace its commands",
                needs=["selections"],
                suggestion="repeat the explicit QM selection on the intended source files "
                           "and prepare the stage again")])
            return None
        stated = region.padding_nm
        if (given is not None and given == wanted and sources_match
                and (not stated or latest.params.get("padding_nm") == stated)):
            return None
    call: PartitionParameters = {"topology": topology, "coords": structure,
            "components": region.components,
            "stage": stage.name, **({"padding_nm": padding} if padding else {})}
    artifacts = []
    if table:
        path = fresh_path(ws.stage(stage.name) / "pp_info.dat")
        path.write_text(table)
        call["pp_info"] = ws.relpath(path)
        artifacts.append(ArtifactRef.from_path(path, "pp_info", root=ws.root))
    return PreparedPartition(call, artifacts)


def region_settings(mandate: Mandate, stage: Stage) -> RegionSettings:
    """(the padding in nm, prepqm's pseudopotential table) a stage's region is partitioned
    with: the stage's padding, else its QM method's; the method's pseudopotentials."""
    from myrmidon.knowledge.methods import MethodStore, methods_for

    qm = {name: value for name, (value, _) in methods_for(
        mandate, MethodStore.default(), None).values.get("qm", {}).items()}
    region = stage.qm_region
    return RegionSettings(
        region.padding_nm if region and region.padding_nm else qm.get("qm_cell_padding_nm"),
        pp_table(qm))
