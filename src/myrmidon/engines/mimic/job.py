"""A coupled stage as a job: its executable commands and staged run inputs, a frame scan's
one job over its frames, and the preconditions that stop its submission."""

from __future__ import annotations

import json
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path

from myrmidon.core.artifacts import ArtifactRef, sha256_file
from myrmidon.core.tool import CALL_INPUTS, Refused, ToolContext, precheck
from myrmidon.core.validation import Finding, Precondition
from myrmidon.engines.file_origin import read_sidecar, rewrite_for_run, sidecar_path
from myrmidon.engines.mimic.batch import (
    RUN_INPUT,
    RUN_TPR,
    frames_in,
    frames_to_run,
    is_scan,
    point_name,
)
from myrmidon.engines.mimic.cpmd_input import (
    caller_keywords,
    parse_cpmd,
    render_cpmd,
)
from myrmidon.engines.mimic.input_validation import coupled_findings, coupled_geometry
from myrmidon.engines.mimic.launch import (
    align_mimic_paths,
    stage_geometry,
    stage_restart,
)
from myrmidon.engines.mimic.pace import _continuing, _last_log_facts, _steps_left
from myrmidon.engines.mimic.pp_runtime import (
    check_dependencies,
    checked_assignment,
    checked_launch,
    retain_dependencies,
)
from myrmidon.engines.mimic.supplied import coupled_seed, supplied_files
from myrmidon.engines.partner import PartnerCommandRequest, PartnerEngine
from myrmidon.engines.reading import Reading
from myrmidon.engines.registry import HARNESS_CONVERSION_FAILED, StageJob, ViewFailed, adapter
from myrmidon.execution.backend import CoupledCmd, JobSpec
from myrmidon.knowledge.methods import spin_multiplicity


def _reads_geometry(run_input: Path, run_dir: Path) -> Path:
    """The run input with GEOFILE on its RESTART line, so CPMD takes the ions from the GEOMETRY
    a snapshot gave it: a copy in the run's directory, with its sidecar beside it."""
    sections = parse_cpmd(run_input.read_text())
    sections["CPMD"] = [f"{line} GEOFILE" if line.strip().upper().startswith("RESTART")
                        and "GEOFILE" not in line.upper() else line
                        for line in sections.get("CPMD", [])]
    return rewrite_for_run(run_input, run_dir / run_input.name, render_cpmd(sections))


def build_job(ctx: ToolContext, stage, inputs: dict[str, Path], layout, request) -> StageJob:
    """A coupled stage as a job: CPMD and GROMACS started together in a directory of their own,
    never reused, since CPMD's output names are fixed and a second run would erase the first."""
    if coupled_seed(stage):
        return _supplied_job(ctx, stage, inputs, layout, request)
    if is_scan(stage):
        return scan_job(ctx, stage, inputs, layout, request)
    root = ctx.workspace.root
    run_dir = ctx.workspace.run_dir(ctx.workspace.stage(stage.name), stage.name)
    if ctx.recovery is not None:
        _check_input_copy(ctx, "cpmd_input", inputs["cpmd_input"])
    checked_launch(ctx, inputs["cpmd_input"], run_dir)
    run_input, aligned = align_mimic_paths(inputs["cpmd_input"], run_dir)
    if request.continue_run:
        run_input = _continuing(run_input, run_dir, ctx, request, stage)
    if request.snapshot:
        run_input = _reads_geometry(run_input, run_dir)
    staged = {}
    if "restart" in inputs:
        staged["restart"] = stage_restart(inputs["restart"], run_dir)
    sections = parse_cpmd(run_input.read_text(errors="replace"))
    if any(line.strip().upper().startswith("RESTART") and "GEOFILE" in line.upper()
           for line in sections.get("CPMD", [])):
        geometry = inputs.get("geometry") or coupled_geometry(
            ctx, None, ctx.workspace.relpath(inputs["restart"]) if "restart" in inputs else None)
        staged["geometry"] = stage_geometry(geometry, run_dir)
    checked = checked_launch(ctx, run_input, run_dir)
    if run_input.parent != run_dir:
        run_input = rewrite_for_run(run_input, run_dir / run_input.name, run_input.read_text())
    provenance = retain_dependencies(run_input, checked)
    source_tpr = inputs["tpr"]
    run_tpr = run_dir / source_tpr.name
    with source_tpr.open("rb") as source, run_tpr.open("xb") as target:
        shutil.copyfileobj(source, target)
    tpr_artifact = ArtifactRef.from_path(run_tpr, "tpr", root=root)
    _check_input_copy(ctx, "tpr", run_tpr, digest=tpr_artifact.sha256)
    artifacts = [ArtifactRef.from_path(run_input, "cpmd_input", root=root),
                 ArtifactRef.from_path(provenance, "provenance", root=root), tpr_artifact]
    source_sidecar = sidecar_path(source_tpr.parent, source_tpr.name)
    if source_sidecar.is_file():
        run_sidecar = sidecar_path(run_dir, run_tpr.name)
        with source_sidecar.open("rb") as source, run_sidecar.open("xb") as target:
            shutil.copyfileobj(source, target)
        artifacts.append(ArtifactRef.from_path(run_sidecar, "provenance", root=root))
    staged_inputs = [run_input, run_tpr, *staged.values()]
    if ctx.recovery is not None:
        _check_input_copy(ctx, "cpmd_input", inputs["cpmd_input"])
        for role, path in staged.items():
            if role in inputs:
                _check_input_copy(ctx, role, path)
            artifacts.append(ArtifactRef.from_path(path, "submitted_input", root=root))
        staged_inputs.extend(root / a.path for a in artifacts if a.role == "provenance")
    threads = {"OMP_NUM_THREADS": str(layout.cpus_per_task)}
    spec = JobSpec(
        argv=[ctx.engines["cpmd"].path, str(run_input), str(checked.lookup.library)],
        cwd=run_dir, stdout="cpmd.out",
        stderr="cpmd.err", mpi_ranks=layout.ntasks, env=threads,
        # what the node reads: the run input as aligned into the run directory, the tpr, and
        # the restart and geometry staged beside them
        receipt_inputs=list(map(str, staged_inputs)),
        resources=request.resources(),
        coupled=[partner_command(ctx, run_tpr, stage.name, layout.partner_ntasks)])
    return StageJob(
        spec=spec, kind="mimic", label=f"stage:{stage.name}",
        meta={"deffnm": stage.name, "pseudopotential_library": str(checked.lookup.library)},
        artifacts=artifacts,
        summary=f"CPMD x{layout.ntasks} + GROMACS x{layout.partner_ntasks} in "
        f"{ctx.workspace.relpath(run_dir)}" + (f". {aligned}" if aligned else ""))


def _check_input_copy(ctx: ToolContext, role: str, path: Path, *,
                      digest: str | None = None) -> None:
    recorded = CALL_INPUTS.get()
    if recorded is None and ctx.recovery is None:
        return  # Standalone job construction outside a recorded submission.
    approved = next((a for a in recorded or () if a.role == f"inputs.{role}"), None)
    if approved is None or approved.sha256 != (digest or sha256_file(path)):
        raise Refused([Precondition(
            id="RECOVERY_INPUT_UNBOUND" if ctx.recovery is not None else "RECEIPT_INPUT_CHANGED",
            message=f"{path.name} does not match the recorded input {role}",
            suggestion="verify the stage inputs before submitting again")])


def _supplied_job(ctx: ToolContext, stage, inputs: dict[str, Path], layout,
                  request) -> StageJob:
    """A coupled compiled seed as a job: its CPMD input and tpr copied into a run directory of
    their own, each held to its pin (``core/lineage.py::supplied_identity``), the CPMD input's
    &MIMIC PATHS its one recorded execution edit; its companions follow (``stage_companions``)."""
    from myrmidon.core.supplied import supplied_identity
    from myrmidon.engines.file_origin import copy_supplied

    root = ctx.workspace.root
    run_dir = ctx.workspace.run_dir(ctx.workspace.stage(stage.name), stage.name)
    staged, artifacts = {}, []
    for role in ("cpmd_input", "tpr"):
        file = stage.seed.deck(role)
        if not supplied_identity(ctx.workspace, stage.name, inputs[role], file.pin):
            raise Refused([Precondition(id="SEED_INPUT_IDENTITY",
                message=f"{file.destination} is neither the approved bytes nor the splices "
                "its preparation recorded", suggestion=f"stage_prepare stage={stage.name}")])
        target = run_dir / file.destination
        if role == "cpmd_input":
            target, _ = align_mimic_paths(inputs[role], run_dir, supplied=True, target=target,
                                          expected_sha256=sha256_file(inputs[role]))
        else:
            copy_supplied(inputs[role], target, file.pin.sha256)
        staged[role] = target
        artifacts += [ArtifactRef.from_path(target, role, root=root),
                      ArtifactRef.from_path(sidecar_path(target.parent, target.name),
                                            "provenance", root=root)]
    _, _, coverage = supplied_files(ctx, stage)
    spec = JobSpec(argv=[ctx.engines["cpmd"].path, str(staged["cpmd_input"])],
        cwd=run_dir, stdout="cpmd.out", stderr="cpmd.err", mpi_ranks=layout.ntasks,
        env={"OMP_NUM_THREADS": str(layout.cpus_per_task)}, resources=request.resources(),
        receipt_inputs=[str(path) for path in staged.values()],
        coupled=[partner_command(ctx, staged["tpr"], stage.name, layout.partner_ntasks)])
    return StageJob(spec=spec, kind="mimic", label=f"stage:{stage.name}",
        meta={"deffnm": stage.name, "seed_coverage": coverage}, artifacts=artifacts,
        findings=[Finding(id="SEED_SCIENCE_UNVERIFIED", details=coverage, message=(
            "the supplied scientific bytes are preserved; their interpretation and external "
            "runtime dependencies remain unverified"))],
        summary=f"supplied coupled input in {ctx.workspace.relpath(run_dir)}")


def partner_engine() -> PartnerEngine:
    """The MM adapter's typed coupled-run capability."""
    partner = adapter("gromacs").partner
    if partner is None:
        raise ValueError("the MM engine has no coupled-run capability")
    return partner


def partner_command(ctx: ToolContext, run_input: Path, prefix: str, ranks: int) -> CoupledCmd:
    """Place an engine-owned portable command on the coupled MPI ranks."""
    command = partner_engine().command(ctx, PartnerCommandRequest(run_input, prefix))
    return CoupledCmd(argv=list(command.argv), mpi_ranks=ranks,
                      stdout=command.stdout, stderr=command.stderr)


# Coupled frame-scan job construction with checked external dependencies.
def scan_job(ctx, stage, inputs: dict[str, Path], layout, request):
    """The frames this run computes, as one job: the prelude prepares a directory per frame
    with the partition the stage's region was made with, and CPMD and GROMACS run in each."""
    import MDAnalysis as mda

    from myrmidon.core.simulation import read_protocol
    from myrmidon.engines.mimic.partition_prepare import region_settings
    from myrmidon.engines.mimic.partition_record import PARTITION_TOOL
    from myrmidon.engines.mimic.qm_region import mimicpy_bin
    from myrmidon.engines.mimic.view import system_view

    ws = ctx.workspace
    try:  # made at protocol_write for the system the stage runs on, so reused here
        view = system_view(ctx, {"topology": inputs["topology"],
                                 "structure": inputs["structure"]})
    except ViewFailed as exc:  # No data lost: its cause is the refusal's message
        precheck(ctx, [Precondition(
            id=HARNESS_CONVERSION_FAILED, message=f"the frames cannot be partitioned: {exc}",
            suggestion="Myrmidon could not derive the form of the system MiMiC reads: a "
            "harness limitation to report with its cause, not a file to repair")])
    frames, findings = frames_to_run(ctx, stage, getattr(request, "frames", []))
    made = [ev for ev in ws.ledger.events()
            if ev.tool == PARTITION_TOOL and ev.ok and ev.kind == "call"]
    selection = next((ev for ev in reversed(made) if ev.params.get("stage") == stage.name),
                     made[-1] if made else None)
    run_dir = ws.run_dir(ws.stage(stage.name), f"{stage.name}_frames")
    checked = checked_launch(ctx, inputs["cpmd_input"], run_dir)
    n_mm = len(mda.Universe(str(inputs["structure"])).atoms)
    assignment = checked_assignment(inputs["cpmd_input"], checked, n_mm)
    gmx = ctx.engines.get("gromacs")
    region = stage.qm_region
    # each frame is partitioned as the stage's region was: by the call that made it, else as
    # the stage and its method state
    settings = region_settings(ctx, read_protocol(ws), stage)
    padding, table = settings.padding_nm, settings.pp_table
    partner = adapter("gromacs").partner
    if partner is None:
        precheck(ctx, [Precondition(id="MM_PARTNER_UNAVAILABLE",
            message="The MM adapter has no coupled command capability", needs=["engine"])])
    command = partner.command(ctx, PartnerCommandRequest(
        run_input=Path(RUN_TPR), prefix=stage.name))
    pp_info = (ws.resolve(selection.params["pp_info"])
               if selection and selection.params.get("pp_info") else None)
    if selection is None and table:
        pp_info = run_dir / "pp_info.dat"
        pp_info.write_text(table)
    driver = {
        "run_dir": str(run_dir), "frames": frames, "mimicpy": mimicpy_bin(ctx),
        "gmx": command.argv[0], "data_dir": gmx.data_dir if gmx else None,
        "structure": str(inputs["structure"]), "trajectory": str(inputs["trajectory"]),
        "view": {"source": str(view.source), "topology": str(view.topology),
                 "record": str(view.record), "changed": list(view.changed)},
        "mdp": str(inputs["mdp"]),
        "method_input": str(inputs["cpmd_input"]),
        "pseudopotentials": checked.counts["species"],
        "atom_pseudopotentials": assignment, "mm_atoms": n_mm,
        "pseudopotential_library": str(checked.lookup.library),
        "pseudopotential_dependency_check": "pre-submit external files; runtime mutation possible",
        "selections": (inputs["qm_selection"].read_text().split("\n")
                       if "qm_selection" in inputs else []),
        "padding_nm": selection.params.get("padding_nm") if selection else padding,
        "pp_info": str(pp_info) if pp_info else None,
        "atomtypes_map": selection.params.get("atomtypes_map", {}) if selection else {},
        "qm_group": selection.params.get("qm_group", "QMatoms") if selection else "QMatoms",
        "quit_cmd": ctx.config.mimicpy_quit_cmd,
        "charge": region.charge, "multiplicity": spin_multiplicity(region.multiplicity),
        **_caller_keywords(ctx, inputs["cpmd_input"])}
    driver["selections"] = [c for c in driver["selections"] if c.strip()]
    params_file = run_dir / "frames_params.json"
    params_file.write_text(json.dumps(driver, indent=1) + "\n")
    threads = {"OMP_NUM_THREADS": str(layout.cpus_per_task)}
    spec = JobSpec(
        argv=[ctx.engines["cpmd"].path, RUN_INPUT, str(checked.lookup.library)],
        cwd=run_dir, stdout="cpmd.out",
        stderr="cpmd.err", mpi_ranks=layout.ntasks, env=threads,
        prelude=[sys.executable, "-m", "myrmidon.engines.mimic.batch", str(params_file)],
        points=[point_name(f) for f in frames], point_reads=[RUN_INPUT, RUN_TPR],
        receipt_inputs=[str(params_file), *(str(inputs[k]) for k in (
            "cpmd_input", "mdp", "trajectory", "topology", "qm_selection") if k in inputs)],
        resources=request.resources(),
        coupled=[CoupledCmd(
            argv=list(command.argv),
            mpi_ranks=layout.partner_ntasks, stdout=f"{stage.name}.stdout",
            stderr=f"{stage.name}.stderr")])
    return StageJob(
        spec=spec, kind="mimic_scan", label=f"stage:{stage.name}:{len(frames)} frames",
        artifacts=[ArtifactRef.from_path(params_file, "provenance", root=ws.root)],
        meta={"deffnm": stage.name, "frames": frames,
              "pseudopotential_library": str(checked.lookup.library),
              "findings": [f.model_dump(mode="json") for f in findings]},
        summary=f"{len(frames)} frame(s) of {inputs['trajectory'].name}, each partitioned by "
        f"prepqm and run coupled, in {ws.relpath(run_dir)}")


def _caller_keywords(ctx, method_input: Path) -> dict:
    """The keywords the stage input's caller set (its sidecar's ``user`` origins), which each
    frame keeps over what its own prepqm writes; an unread record stops the scan, since its
    frames would not be the stage input it compiled."""
    reading = read_sidecar(method_input.parent, method_input.name)
    if reading.unread:
        precheck(ctx, [Precondition(id="SCAN_INPUT_RECORD_UNREAD",
            message=f"the provenance of {method_input.name} cannot be read, so the keys its "
            "caller set cannot be carried to each frame",
            suggestion="stage_prepare the stage"), *reading.findings(str(method_input))])
    record = reading.value or {}
    user, lsd = caller_keywords(record.get("values") or {}, record.get("origin") or {})
    return {"user_keywords": sorted(user), "lsd": lsd}


def _length_locked(ctx: ToolContext, stage, inputs: dict[str, Path], rules: Sequence
                   ) -> list[tuple[str, str]]:
    """The researcher's locks among ``rules`` on the stage's length (core/lineage.py), over
    the parameter files a run on ``inputs`` reads, as the submission gate finds them."""
    from myrmidon.core.lineage import length_locks, lineage
    from myrmidon.core.simulation import read_protocol
    from myrmidon.engines.mimic.cpmd_deck import LENGTH_KEYS
    from myrmidon.knowledge.catalog import load

    ws = ctx.workspace
    lin = lineage(ws)
    read = [ArtifactRef.from_path(path, f"inputs.{kind}", root=ws.root)
            for kind, path in inputs.items() if path.is_file()]
    return length_locks(lin, read_protocol(ws), list(rules), stage.name,
                        lin.parameter_files("stage_run", read), LENGTH_KEYS,
                        load("cpmd").identity)


# Preconditions for submitting coupled stages.
def job_findings(ctx: ToolContext, stage, inputs: dict[str, Path], walltime_min: int,
                 extend_ps: float | None = None, continuing: bool = False,
                 rules: Sequence = ()) -> list[Finding]:
    """What stops a coupled stage's run under the researcher's lock ``rules``: the gate on its
    input, its compiled MM half, and the state it restarts from. A continuation's RESTART
    line is added when its job is built."""
    if coupled_seed(stage):
        return _supplied_findings(ctx, stage, inputs)
    if is_scan(stage):
        found = _scan_findings(ctx, stage, inputs)
        if "cpmd_input" in inputs and inputs["cpmd_input"].is_file():
            found.extend(check_dependencies(ctx, inputs["cpmd_input"]).findings)
        return found
    missing = [k for k in ("cpmd_input", "tpr") if k not in inputs]
    if missing:
        return [Precondition(
            id="STAGE_NOT_PREPARED",
            message=f"stage {stage.name} has no {' and no '.join(missing)}",
            suggestion=f"stage_prepare stage={stage.name}")]

    def rel(kind: str) -> str | None:
        return ctx.workspace.relpath(inputs[kind]) if kind in inputs else None

    runtime = (check_dependencies(ctx, inputs["cpmd_input"])
               if inputs["cpmd_input"].is_file() else None)
    found, _ = coupled_findings(ctx, rel("cpmd_input"), rel("tpr"), rel("restart"),
                                rel("geometry"), pp_lookup=runtime.lookup if runtime else None,
                                rules=rules)
    if runtime is not None:
        found.extend(runtime.findings)
    if continuing:
        found = [f for f in found if f.id != "CPMD_RESTART_FILE_UNUSED"]
        if not extend_ps and not _steps_left(ctx, stage, parse_cpmd(
                inputs["cpmd_input"].read_text()), _last_log_facts(ctx, stage)):
            from myrmidon.core.lineage import REVISION

            locked = _length_locked(ctx, stage, inputs, rules)
            found.append(Precondition(
                id="STAGE_NOTHING_TO_CONTINUE",
                message=f"stage {stage.name}'s last run reached every step it was asked",
                suggestion=(f"its length is locked (\"{locked[0][1]}\"): to extend it, "
                            + REVISION if locked else "stage_run continue_run with extend_ps")))
    sections = parse_cpmd(inputs["cpmd_input"].read_text())
    restarts = any(line.strip().upper().startswith("RESTART")
                   for line in sections.get("CPMD", []))
    if "geometry" in inputs and not restarts and not continuing:
        found.append(Precondition(
            id="STAGE_SNAPSHOT_UNREAD",
            message=f"stage {stage.name}'s input has no RESTART line, so CPMD would start from "
            f"the coordinates it states and never read {inputs['geometry'].name}",
            suggestion="qm_region on the snapshot's structure, then stage_prepare from it"))
    return found


def _supplied_findings(ctx: ToolContext, stage, inputs: dict[str, Path]) -> list[Finding]:
    """A coupled compiled seed's submission: every supplied deck its approved bytes or its
    preparation's recorded splices, both engines here, and a tpr compiled for MiMiC."""
    from myrmidon.core.supplied import supplied_identity

    expected, found, _ = supplied_files(ctx, stage)
    pins = {stage.seed.key(file): file.pin for file in stage.seed.files if file.pin}
    if set(inputs) != set(expected) or any(
            not supplied_identity(ctx.workspace, stage.name, path, pins[key])
            for key, path in inputs.items() if key in pins):
        found.append(Precondition(id="SEED_INPUT_IDENTITY",
            suggestion=f"stage_prepare stage={stage.name}; submit without input overrides",
            message="submitted files are not the approved seed or its recorded splices"))
    for name in ("cpmd", "gromacs"):
        engine = ctx.engines.get(name)
        if engine is None or not engine.available:
            found.append(Precondition(id="SEED_ENGINE_UNAVAILABLE",
                suggestion=f"the {name} binary in the machine config (myrmidon doctor)",
                message=f"a coupled compiled seed requires available {name}"))
    if not found:

        facts = partner_engine().facts(ctx, inputs["tpr"])
        found.extend(facts.findings(str(inputs["tpr"])))
        if facts.value.integrator != "mimic":
            found.append(Precondition(id="SEED_PARTNER_INTEGRATOR",
                suggestion="supply a TPR compiled for MiMiC",
                message="the supplied TPR must identify the MiMiC integrator for the "
                        "coupled process to communicate; read "
                        + repr(facts.value.integrator)))
    return found


def _scan_findings(ctx: ToolContext, stage, inputs: dict[str, Path]) -> list[Finding]:
    """Frame availability and requested indices before a scan is booked."""
    absent = [k for k in ("cpmd_input", "mdp", "trajectory", "topology", "qm_selection")
              if k not in inputs]
    if absent:
        return [Precondition(
            id="STAGE_NO_FRAMES" if "trajectory" in absent else "STAGE_NOT_PREPARED",
            message=f"stage {stage.name} computes single points over frames, and has no "
            + ", ".join(absent),
            suggestion="inputs {trajectory: <path>}" if absent == ["trajectory"]
            else f"stage_prepare stage={stage.name}")]
    reading = (frames_in(inputs["structure"], inputs["trajectory"])
               if "structure" in inputs else Reading(None))
    total = reading.value
    findings = reading.findings(ctx.workspace.relpath(inputs["trajectory"]))
    past = [f for f in stage.scan.values if total is not None and not 0 <= int(f) < total]
    return ([Precondition(
        id="STAGE_FRAMES_OUT_OF_RANGE",
        message=f"frame index out of range {past}: the trajectory has {total} frames",
        suggestion="the trajectory that holds the scan's frames, or a revised scan",
        needs=["inputs"])
    ] if past else []) + findings
