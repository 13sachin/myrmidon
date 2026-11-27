"""Inputs and partition evidence for coupled stage preparation."""

from __future__ import annotations

from myrmidon.core.tool import ToolContext
from myrmidon.core.validation import Finding, Precondition
from myrmidon.engines.mimic.cpmd_input import (
    parse_cpmd,
)
from myrmidon.engines.mimic.supplied import (
    coupled_seed,
    seed_findings,
    supplied_files,
    supplied_key,
)


def prepare_findings(ctx: ToolContext, mandate, stage, structure: str | None) -> list[Finding]:
    """What keeps a stage's QM region from being the approved one on these coordinates: chemistry
    its selection leaves open; atoms none of the mandate's selections holds; and, on a coupled
    fresh start, where CPMD takes the QM atoms from the input the selection wrote and GROMACS the
    rest from the structure, a selection made on other coordinates. A stage that restarts takes
    both from what it restarts."""
    from myrmidon.core.artifacts import sha256_file
    from myrmidon.core.lineage import system_file
    from myrmidon.engines.mimic.partition_record import PARTITION_TOOL, open_chemistry

    if stage.qm_region is None:
        return seed_findings(ctx, stage)
    if stage.qm_region.charge is None:  # the researcher's to state, or the topology's to read
        return [Precondition(
            id="QM_REGION_OPEN",
            message=f"stage {stage.name}'s QM region states no charge",
            suggestion="mandate_write reads it from the topology, or asks the researcher: "
            "write the mandate again and answer what it asks")]
    ws = ctx.workspace
    chemistry = open_chemistry(ws, [stage], mandate.decisions.yours, stage.name)
    found: list[Finding] = [
        Precondition(id="QM_REGION_OPEN", message=question,
                     suggestion="ask the researcher, then revise the mandate: a stated "
                     "multiplicity goes in the stage's qm_region, a charge in a decision locking "
                     "qm_region.charge")
        for question in chemistry.questions] + list(chemistry.findings)
    merged = system_file(ws, mandate, "cpmd_input", stage.name)
    selected = next((ev for ev in reversed(list(ws.ledger.events()))
                     if ev.tool == PARTITION_TOOL and ev.ok and ev.kind == "call"
                     and any(a.path == merged for a in ev.outputs)), None)
    if selected is None:
        return found
    declared, charge_findings = _sidecar_charge(ws, selected)
    found.extend(f for f in charge_findings if f not in found)
    # a charge the researcher decided is theirs to differ from the topology's (an oxidised
    # state, a radical cation of a neutral ligand); any other is the atoms' own
    from myrmidon.core.mandate import charge_lock

    decided = charge_lock(mandate.decisions.yours, stage.name) is not None
    if declared is not None and not decided and declared != stage.qm_region.charge:
        found.append(Precondition(
            id="QM_CHARGE_DISAGREES",
            message=f"the atoms of stage {stage.name}'s QM region sum to charge {declared} in "
            f"the topology it was partitioned from, and the stage states "
            f"{stage.qm_region.charge}: CPMD would run the region at a charge its atoms do not "
            "carry",
            suggestion="write the mandate again so the charge is read from the topology as it "
            "is, or, for a charge the researcher means otherwise, a decision of theirs locking "
            f"{stage.name}.qm_region.charge"))
    approved = [f.path for f in mandate.system.files if f.kind == "qm_selection"
                and ws.resolve(f.path).is_file()]
    wrote = next((a for a in selected.outputs if a.role == "qm_selection"), None)
    if approved and wrote and ws.resolve(wrote.path).read_text() not in {
            ws.resolve(path).read_text() for path in approved}:
        found.append(Precondition(
            id="QM_SELECTION_NOT_APPROVED",
            message=f"the QM selection this stage reads ({wrote.path}) is none the approved "
            f"mandate holds ({', '.join(approved)}): which atoms are quantum is the researcher's",
            suggestion="select the approved atoms, or revise the mandate with the reason, "
            "stating system_files with this selection: a revision keeps the files it held"))
    from myrmidon.engines.mimic.batch import is_scan

    begins = mandate.method.starts_from(stage)
    coupled_before = begins is not None and begins.regime != "mm" and begins.name != stage.name
    coords = next((i for i in selected.inputs if i.role == "coords"), None)
    # a scan's frames are each partitioned on their own coordinates, in its job
    if (stage.regime != "mm" and not coupled_before and not is_scan(stage) and coords is not None
            and structure is not None and ws.resolve(structure).is_file()
            and sha256_file(ws.resolve(structure)) != coords.sha256):
        found.append(Precondition(
            id="QM_REGION_ON_OTHER_COORDINATES",
            message=f"the QM region was selected on {coords.path}, and stage {stage.name} starts "
            f"from {structure}: the QM and MM halves would hold different configurations",
            suggestion="qm_region again on the structure the stage starts from"))
    return found


def _sidecar_charge(ws, partition) -> tuple[int | None, list[Finding]]:
    """The recorded partition charge, distinguishing absent charge from unread chemistry."""
    from myrmidon.engines.mimic.partition_record import _read_chemistry

    side = next((a.path for a in partition.outputs if a.role == "provenance"), None)
    if side is None:
        return None, []
    reading = _read_chemistry(ws.resolve(side))
    return reading.value.get("charge"), reading.findings(side)


def stage_inputs(ctx: ToolContext, mandate, stage, prepared: dict, continuing: bool
                 ) -> tuple[dict, list[Finding]]:
    """What a coupled stage's run reads besides what was prepared: the restart and the geometry
    the run it starts from left, when its input asks to restart, and the structure its layout
    divides. An input with no RESTART line starts fresh and reads neither."""
    from myrmidon.core.lineage import stage_left, stage_parameters, stage_run, system_file
    from myrmidon.engines.mimic.batch import frames_in, is_scan
    from myrmidon.engines.mimic.cpmd_values import has_keyword

    if coupled_seed(stage):  # transported as approved: nothing beside it is read
        return _supplied_inputs(ctx, stage, prepared)
    out: dict[str, str] = {}
    findings: list[Finding] = []
    named = next((f.path for f in mandate.system.files if f.kind == "structure"), None)
    if named and "structure" not in prepared:
        out["structure"] = named
    if is_scan(stage):  # each frame is partitioned in the job, from the system's files
        begins = mandate.method.starts_from(stage)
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
            ("topology", stage_parameters(ctx.workspace, mandate, stage)[0]),
            ("qm_selection", system_file(ctx.workspace, mandate, "qm_selection", stage.name)))
            if v and k not in prepared}
        return out, findings
    if "cpmd_input" not in prepared:
        return out, findings
    sections = parse_cpmd(ctx.workspace.resolve(prepared["cpmd_input"]).read_text())
    restarts = has_keyword(sections, "CPMD", "RESTART")
    if continuing:
        outputs = stage_left(ctx.workspace, stage.name)
    else:
        begins = mandate.method.starts_from(stage)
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
    from myrmidon.core.lineage import supplied_identity

    _, findings, _ = supplied_files(ctx, stage)
    chosen = {}
    for file in stage.seed.files:
        key = supplied_key(file)
        path = ctx.workspace.resolve(prepared[key]) if key in prepared else None
        if file.pin is None or path is None or not supplied_identity(
                ctx.workspace, stage.name, path, file.pin):
            findings.append(Precondition(id="SEED_PREPARATION_CHANGED",
                suggestion=f"stage_prepare stage={stage.name}",
                message=f"{file.destination} has no unchanged prepared copy"))
        else:
            chosen[key] = ctx.workspace.relpath(path)
    return chosen, findings
