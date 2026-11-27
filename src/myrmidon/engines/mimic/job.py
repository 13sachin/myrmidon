"""Coupled executable commands and staged run inputs."""

from __future__ import annotations

from pathlib import Path

from myrmidon.core.artifacts import ArtifactRef
from myrmidon.core.tool import ToolContext
from myrmidon.core.validation import Finding
from myrmidon.engines.file_origin import rewrite_for_run
from myrmidon.engines.mimic.cpmd_input import (
    parse_cpmd,
    render_cpmd,
)
from myrmidon.engines.mimic.input_validation import coupled_geometry
from myrmidon.engines.mimic.launch import (
    align_mimic_paths,
    stage_geometry,
    stage_restart,
)
from myrmidon.engines.mimic.pace import _continuing
from myrmidon.engines.mimic.pp_runtime import checked_launch, retain_dependencies
from myrmidon.engines.mimic.supplied import coupled_seed, supplied_files
from myrmidon.engines.partner import PartnerCommandRequest, PartnerEngine
from myrmidon.engines.registry import StageJob, adapter
from myrmidon.execution.backend import CoupledCmd, JobSpec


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
    from myrmidon.engines.mimic.batch import is_scan
    from myrmidon.engines.mimic.batch_job import scan_job

    if coupled_seed(stage):
        return _supplied_job(ctx, stage, inputs, layout, request)
    if is_scan(stage):
        return scan_job(ctx, stage, inputs, layout, request)
    root = ctx.workspace.root
    run_dir = ctx.workspace.run_dir(ctx.workspace.stage(stage.name), stage.name)
    checked_launch(ctx, inputs["cpmd_input"], run_dir)
    run_input, aligned = align_mimic_paths(inputs["cpmd_input"], run_dir)
    if request.continue_run:
        run_input = _continuing(run_input, run_dir, ctx, request, stage)
    if request.snapshot:
        run_input = _reads_geometry(run_input, run_dir)
    staged = []
    if "restart" in inputs:
        staged.append(stage_restart(inputs["restart"], run_dir))
    sections = parse_cpmd(run_input.read_text(errors="replace"))
    if any(line.strip().upper().startswith("RESTART") and "GEOFILE" in line.upper()
           for line in sections.get("CPMD", [])):
        geometry = inputs.get("geometry") or coupled_geometry(
            ctx, None, ctx.workspace.relpath(inputs["restart"]) if "restart" in inputs else None)
        staged.append(stage_geometry(geometry, run_dir))
    checked = checked_launch(ctx, run_input, run_dir)
    if run_input.parent != run_dir:
        run_input = rewrite_for_run(run_input, run_dir / run_input.name, run_input.read_text())
    provenance = retain_dependencies(run_input, checked)
    threads = {"OMP_NUM_THREADS": str(layout.cpus_per_task)}
    spec = JobSpec(
        argv=[ctx.engines["cpmd"].path, str(run_input), str(checked.lookup.library)],
        cwd=run_dir, stdout="cpmd.out",
        stderr="cpmd.err", mpi_ranks=layout.ntasks, env=threads,
        # what the node reads: the run input as aligned into the run directory, the tpr, and
        # the restart and geometry staged beside them
        receipt_inputs=[str(run_input), str(inputs["tpr"]), *map(str, staged)],
        resources=request.resources(),
        coupled=[partner_command(ctx, inputs["tpr"], stage.name, layout.partner_ntasks)])
    return StageJob(
        spec=spec, kind="mimic", label=f"stage:{stage.name}",
        meta={"deffnm": stage.name, "pseudopotential_library": str(checked.lookup.library)},
        artifacts=[ArtifactRef.from_path(run_input, "cpmd_input", root=root),
                   ArtifactRef.from_path(provenance, "provenance", root=root)],
        summary=f"CPMD x{layout.ntasks} + GROMACS x{layout.partner_ntasks} in "
        f"{ctx.workspace.relpath(run_dir)}" + (f". {aligned}" if aligned else ""))


def _supplied_job(ctx: ToolContext, stage, inputs: dict[str, Path], layout,
                  request) -> StageJob:
    """A coupled compiled seed as a job: its CPMD input and tpr copied into a run directory of
    their own, each held to its pin (``core/lineage.py::supplied_identity``), the CPMD input's
    &MIMIC PATHS its one recorded execution edit; its companions follow (``stage_companions``)."""
    from myrmidon.core.artifacts import sha256_file
    from myrmidon.core.supplied import supplied_identity
    from myrmidon.core.tool import Refused
    from myrmidon.core.validation import Precondition
    from myrmidon.engines.file_origin import copy_supplied, sidecar_path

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
