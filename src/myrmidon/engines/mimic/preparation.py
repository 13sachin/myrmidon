"""Inputs and partition evidence for coupled stage preparation."""

from __future__ import annotations

from collections.abc import Sequence

from myrmidon.core.tool import ToolContext
from myrmidon.core.validation import Finding, Precondition
from myrmidon.engines.mimic.cpmd_input import (
    parse_cpmd,
)
from myrmidon.engines.mimic.supplied import (
    coupled_seed,
    seed_findings,
    supplied_files,
)
from myrmidon.engines.qm import WHOLE_STRUCTURE


def prepare_findings(ctx: ToolContext, spec, stage, structure: str | None,
                     rules: Sequence = ()) -> list[Finding]:
    """What keeps a stage's QM region from being the approved one on these coordinates: chemistry
    its selection leaves open; atoms none of the mandate's selections holds; and, on a coupled
    fresh start, where CPMD takes the QM atoms from the input the selection wrote and GROMACS the
    rest from the structure, a selection made on other coordinates. A stage that restarts takes
    both from what it restarts."""
    from myrmidon.core.artifacts import sha256_file
    from myrmidon.engines.mimic.partition_record import open_chemistry

    if stage.qm_region is None:
        return seed_findings(ctx, stage)
    if stage.qm_region.charge is None:  # the researcher's to state, or the topology's to read
        return [Precondition(
            id="QM_REGION_OPEN",
            message=f"stage {stage.name}'s QM region states no charge",
            suggestion="protocol_write again: it reads the charge from the topology")]
    ws = ctx.workspace
    locks = list(rules)
    chemistry = open_chemistry(ws, [stage], locks, stage.name)
    found: list[Finding] = [
        Precondition(id="QM_REGION_OPEN", message=question,
                     suggestion="the researcher's answer: a multiplicity in the stage's "
                     "qm_region, a charge in a decision locking qm_region.charge")
        for question in chemistry.questions] + list(chemistry.findings)
    events = list(ws.ledger.events())
    selected = stage_partition(ws, spec, stage, events)
    if selected is None:
        return found
    declared, charge_findings = _sidecar_charge(ws, selected)
    found.extend(f for f in charge_findings if f not in found)
    # a charge the researcher decided is theirs to differ from the topology's (an oxidised
    # state, a radical cation of a neutral ligand); any other is the atoms' own
    from myrmidon.core.simulation import charge_lock

    decided = charge_lock(locks, stage.name) is not None
    if declared is not None and not decided and declared != stage.qm_region.charge:
        found.append(Precondition(
            id="QM_CHARGE_DISAGREES",
            message=f"the atoms of stage {stage.name}'s QM region sum to charge {declared} in "
            f"the topology it was partitioned from, and the stage states "
            f"{stage.qm_region.charge}: CPMD would run the region at a charge its atoms do not "
            "carry",
            suggestion="protocol_write again, or a researcher's lock on "
            f"{stage.name}.qm_region.charge"))
    approved = [f.path for f in spec.system.files if f.kind == "qm_selection"
                and ws.resolve(f.path).is_file()]
    wrote = next((a for a in selected.outputs if a.role == "qm_selection"), None)
    if approved and wrote and not _selection_agrees(ws, events, selected, approved):
        found.append(Precondition(
            id="QM_SELECTION_NOT_APPROVED",
            message=f"the QM selection this stage reads ({wrote.path}) is none the approved "
            f"mandate holds ({', '.join(approved)}): which atoms are quantum is the researcher's",
            suggestion="the approved selection, or a revised mandate whose system_files hold "
            "this one"))
    coords = next((i for i in selected.inputs if i.role == "coords"), None)
    whole = next((a for a in selected.outputs if a.role == WHOLE_STRUCTURE), None)
    # the frame the partition was given, or the one it made whole from it: the same
    # configuration, the QM atoms in the image the QM input was written in
    read = {ref.sha256 for ref in (coords, whole) if ref is not None}
    if (_fresh_start(spec, stage) and coords is not None
            and structure is not None and ws.resolve(structure).is_file()
            and sha256_file(ws.resolve(structure)) not in read):
        found.append(Precondition(
            id="QM_REGION_ON_OTHER_COORDINATES",
            message=f"the QM region was selected on {coords.path}, and stage {stage.name} starts "
            f"from {structure}: the QM and MM halves would hold different configurations",
            suggestion="qm_region again on the structure the stage starts from"))
    return found


def stage_partition(ws, spec, stage, events: list | None = None):
    """The partition call that wrote the CPMD input the stage reads, whichever stage it was
    made for (a recorded selection reused carries the stage it was made for); None where
    none did."""
    from myrmidon.core.lineage import system_file
    from myrmidon.engines.mimic.partition_record import PARTITION_TOOL

    merged = system_file(ws, spec, "cpmd_input", stage.name)
    events = list(ws.ledger.events()) if events is None else events
    return next((ev for ev in reversed(events)
                 if ev.tool == PARTITION_TOOL and ev.ok and ev.kind == "call"
                 and any(a.path == merged for a in ev.outputs)), None)


def _fresh_start(spec, stage) -> bool:
    """Whether a coupled stage takes its coordinates from its structure and the QM input,
    not from a coupled run it restarts; a scan's frames are each partitioned on their own
    coordinates, in its job."""
    from myrmidon.engines.mimic.batch import is_scan

    begins = spec.starts_from(stage)
    coupled_before = begins is not None and begins.regime != "mm" and begins.name != stage.name
    return stage.regime != "mm" and not coupled_before and not is_scan(stage)


def compile_structure(ctx: ToolContext, spec, stage, structure: str | None
                      ) -> tuple[str | None, list[Finding]]:
    """(the frame a coupled stage's run input is compiled on, what stops it): on a fresh
    start, the frame the partition that wrote the stage's CPMD input made whole across the
    periodic box from ``structure``, so GROMACS holds the QM atoms in the image their QM input
    was written in; else ``structure``. A whole frame recorded but missing or changed, or a
    region whose CPMD input is split across the box with no whole frame, stops the stage
    rather than compile it on split coordinates. Coordinates other than the partition's are
    ``prepare_findings``' to refuse."""
    from myrmidon.core.artifacts import sha256_file

    ws = ctx.workspace
    if stage.qm_region is None or structure is None or not _fresh_start(spec, stage):
        return structure, []
    selected = stage_partition(ws, spec, stage)
    given = ws.resolve(structure)
    if selected is None or not given.is_file():
        return structure, []
    coords = next((i for i in selected.inputs if i.role == "coords"), None)
    whole = next((a for a in selected.outputs if a.role == WHOLE_STRUCTURE), None)
    sha = sha256_file(given)
    if whole is not None and sha in {whole.sha256, coords.sha256 if coords else None}:
        path = ws.resolve(whole.path)
        if path.is_file() and sha256_file(path) == whole.sha256:
            return whole.path, []
        return structure, [Precondition(
            id="QM_REGION_WHOLE_FRAME_MISSING",
            message=f"the QM region was prepared from {whole.path}, the frame made whole "
            f"across the periodic box from {structure}, which is missing or changed: the run "
            "input would hold the region split across the box",
            suggestion="qm_region again on the structure the stage starts from")]
    if coords is None or sha != coords.sha256:
        return structure, []  # other coordinates: prepare_findings refuses them
    return structure, _split_stop(ws, selected, "qm_region again on the structure the stage "
                                  "starts from, which makes the region whole")


def _split_stop(ws, partition, suggestion: str) -> list[Finding]:
    """The stop for a partition with no frame made whole whose CPMD input holds the QM
    region split across the box."""
    if any(a.role == WHOLE_STRUCTURE for a in partition.outputs):
        return []
    split = _split_input(ws, partition)
    return [Precondition(
        id="QM_REGION_SPLIT_ACROSS_BOX",
        message=f"the QM region is split across the periodic box: {split}, and no frame "
        "made whole is recorded for it", suggestion=suggestion)] if split else []


def _split_input(ws, partition) -> str:
    """An extent over half the MM box suggests a split only without verified bond checks."""
    from myrmidon.engines.mimic.cpmd_deck import value_line
    from myrmidon.engines.mimic.cpmd_input import qm_geometry
    from myrmidon.engines.mimic.partition_prepare import verified_partition

    written = next((a for a in partition.outputs if a.role == "cpmd_input"), None)
    path = ws.resolve(written.path) if written is not None else None
    if path is None or not path.is_file():
        return ""
    sections = parse_cpmd(path.read_text())
    extent = (qm_geometry(sections).value or {}).get("extent_bohr")
    try:
        box = [float(v) for v in (value_line(sections, "MIMIC", "BOX") or "").split()]
    except ValueError:  # No data lost: an unread box decides nothing here
        return ""
    if not extent or len(box) != 3 or min(box) <= 0:  # no box stated: nothing to split over
        return ""
    axes = [axis for k, axis in enumerate("xyz") if extent[k] > box[k] / 2]
    if not axes or verified_partition(ws, partition) is not None:
        return ""
    return (f"{written.path} holds its QM atoms over {extent} bohr along x, y, z in an MM box "
            f"of {box} bohr, over half the box along {', '.join(axes)}")


def _sidecar_charge(ws, partition) -> tuple[int | None, list[Finding]]:
    """The recorded partition charge, distinguishing absent charge from unread chemistry."""
    from myrmidon.engines.mimic.partition_record import _read_chemistry

    side = next((a.path for a in partition.outputs if a.role == "provenance"), None)
    if side is None:
        return None, []
    reading = _read_chemistry(ws.resolve(side))
    return reading.value.get("charge"), reading.findings(side)


def _commands(path) -> tuple[str, ...]:
    """A selection file's commands, one a line, blank lines and margins dropped."""
    return tuple(s for raw in path.read_text().splitlines() if (s := raw.strip()))


def _qmatoms(path) -> tuple[int, ...] | None:
    """The serials of an index file's ``QMatoms`` group, None where it holds no such group:
    a selection file, or a file that is no index (a topology's ``[ moleculetype ]``)."""
    from myrmidon.engines.gromacs.index import ndx_groups

    try:
        atoms = dict(ndx_groups(path.read_text())).get("QMatoms")
    except (OSError, ValueError):  # UnicodeDecodeError is a ValueError
        # No data lost: a file read as no index is compared by its commands instead
        return None
    return tuple(sorted(atoms)) if atoms else None


def _selected(ws, partition) -> tuple[tuple[str, ...] | None, tuple[int, ...] | None]:
    """What a partition call selected: the commands of the selection it wrote and the
    ``QMatoms`` of the index it wrote, each None where it wrote no such file."""
    wrote = {a.role: ws.resolve(a.path) for a in partition.outputs}
    sele, ndx = wrote.get("qm_selection"), wrote.get("index")
    return (_commands(sele) if sele is not None and sele.is_file() else None,
            _qmatoms(ndx) if ndx is not None and ndx.is_file() else None)


def _selection_agrees(ws, events: list, selected, approved: list[str]) -> bool:
    """Whether the partition ``selected`` selected what one approved QM selection file holds:
    a file a partition call wrote (its selection or its index) stands for everything that call
    selected, and the two agree on the commands and on the ``QMatoms`` where both hold them; a
    file no call wrote is its ``QMatoms`` group, or else its commands."""
    from myrmidon.engines.mimic.partition_record import PARTITION_TOOL

    ours = _selected(ws, selected)
    for path in approved:
        wrote = next((ev for ev in reversed(events)
                      if ev.tool == PARTITION_TOOL and ev.ok and ev.kind == "call"
                      and any(a.path == path for a in ev.outputs)), None)
        if wrote is not None:
            theirs = _selected(ws, wrote)
        else:
            atoms = _qmatoms(ws.resolve(path))
            theirs = (None, atoms) if atoms else (_commands(ws.resolve(path)), None)
        held = [(a, b) for a, b in zip(ours, theirs, strict=True)
                if a is not None and b is not None]
        if held and all(a == b for a, b in held):
            return True
    return False


def stage_inputs(ctx: ToolContext, spec, stage, prepared: dict, continuing: bool
                 ) -> tuple[dict, list[Finding]]:
    """What a coupled stage's run reads besides what was prepared: the restart and the geometry
    the run it starts from left, when its input asks to restart, and the structure its layout
    divides. An input with no RESTART line starts fresh and reads neither."""
    from myrmidon.core.lineage import stage_left, stage_parameters, stage_run, system_file
    from myrmidon.engines.mimic.batch import frames_in, is_scan
    from myrmidon.engines.mimic.cpmd_deck import has_keyword

    if coupled_seed(stage):  # transported as approved: nothing beside it is read
        return _supplied_inputs(ctx, stage, prepared)
    out: dict[str, str] = {}
    findings: list[Finding] = []
    named = next((f.path for f in spec.system.files if f.kind == "structure"), None)
    if named and "structure" not in prepared:
        out["structure"] = named
    if is_scan(stage):  # each frame is partitioned in the job, from the system's files
        begins = spec.starts_from(stage)
        run = stage_run(ctx.workspace, begins.name) if begins is not None else None
        written = [a.path for a in (run[0] if run else []) if a.role == "trajectory"]
        # the compressed trajectory carries the stride the stage states, unless it holds fewer
        # atoms than the structure: the one the structure reads, the compressed first
        written.sort(key=lambda p: not p.endswith(".xtc"))
        found = written[0] if written else None
        for path in written if named else []:
            reading = frames_in(ctx.workspace.resolve(named), ctx.workspace.resolve(path))
            findings.extend(reading.findings(path))
            if reading.value is not None:
                found = path
                break
        out |= {k: v for k, v in (
            ("trajectory", found),
            ("topology", stage_parameters(ctx.workspace, spec, stage)[0]),
            ("qm_selection", system_file(ctx.workspace, spec, "qm_selection", stage.name)))
            if v and k not in prepared}
        return out, findings
    if "cpmd_input" not in prepared:
        return out, findings
    sections = parse_cpmd(ctx.workspace.resolve(prepared["cpmd_input"]).read_text())
    restarts = has_keyword(sections, "CPMD", "RESTART")
    if not continuing and not restarts and _fresh_start(spec, stage):
        # a run input prepared before its region was made whole is checked as prepare would
        selected = stage_partition(ctx.workspace, spec, stage)
        if selected is not None:
            findings.extend(_split_stop(ctx.workspace, selected, f"stage_prepare stage="
                                        f"{stage.name}, which partitions the region whole"))
    if continuing:
        outputs = stage_left(ctx.workspace, stage.name)
    else:
        begins = spec.starts_from(stage)
        if begins is None or not restarts:
            return out, findings
        run = stage_run(ctx.workspace, begins.name)
        outputs = run[0] if run else []
    left = {a.role: a.path for a in outputs}
    for kind in ("restart", "geometry") if restarts else ("restart",):
        if kind in left and kind not in prepared:
            out[kind] = left[kind]
    return out, findings


def _supplied_inputs(ctx: ToolContext, stage, prepared: dict) -> tuple[dict, list[Finding]]:
    """A coupled compiled seed's run inputs: its prepared copies, each standing for its pin
    (``core/lineage.py::supplied_identity``)."""
    from myrmidon.core.supplied import supplied_identity

    _, findings, _ = supplied_files(ctx, stage)
    chosen = {}
    for file in stage.seed.files:
        key = stage.seed.key(file)
        path = ctx.workspace.resolve(prepared[key]) if key in prepared else None
        if file.pin is None or path is None or not supplied_identity(
                ctx.workspace, stage.name, path, file.pin):
            findings.append(Precondition(id="SEED_PREPARATION_CHANGED",
                suggestion=f"stage_prepare stage={stage.name}",
                message=f"{file.destination} has no unchanged prepared copy"))
        else:
            chosen[key] = ctx.workspace.relpath(path)
    return chosen, findings
