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
from myrmidon.engines.mimic.native import native_bundle, native_key
from myrmidon.engines.mimic.pace import _continuing
from myrmidon.engines.mimic.pp_runtime import checked_launch, retain_dependencies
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

    if getattr(stage, "native", None) is not None:
        from myrmidon.engines.file_origin import copy_native, sidecar_path

        root = ctx.workspace.root
        run_dir = ctx.workspace.run_dir(ctx.workspace.stage(stage.name), stage.name)
        staged, artifacts = {}, []
        from myrmidon.core.artifacts import derived_from, sha256_file

        sources, _, _ = native_bundle(ctx, stage)
        for file in stage.native.files:  # each the approved bytes or their recorded splices
            key = native_key(file)
            target = run_dir / file.destination
            source = sources.get(key)
            if source is None or not derived_from(inputs[key], source, file.pin.sha256):
                from myrmidon.core.tool import Refused
                from myrmidon.core.validation import Precondition

                raise Refused([Precondition(id="NATIVE_INPUT_IDENTITY",
                    message=f"{file.destination} is neither the approved bytes nor their "
                    "recorded splices", suggestion=f"stage_prepare stage={stage.name}")])
            if file.role == "cpmd_input":
                target, _ = align_mimic_paths(inputs[key], run_dir, native=True,
                    target=target, expected_sha256=sha256_file(inputs[key]))
            else:
                copy_native(inputs[key], target, file.pin.sha256)
            staged[key] = target
            artifacts.extend([ArtifactRef.from_path(target, key, root=root),
                ArtifactRef.from_path(sidecar_path(target.parent, target.name),
                                      "provenance", root=root)])
        _, _, coverage = native_bundle(ctx, stage)
        spec = JobSpec(argv=[ctx.engines["cpmd"].path, str(staged["cpmd_input"])],
            cwd=run_dir, stdout="cpmd.out", stderr="cpmd.err", mpi_ranks=layout.ntasks,
            env={"OMP_NUM_THREADS": str(layout.cpus_per_task)}, resources=request.resources(),
            receipt_inputs=[str(path) for path in staged.values()],
            coupled=[partner_command(ctx, staged["tpr"], stage.name, layout.partner_ntasks)])
        return StageJob(spec=spec, kind="mimic", label=f"stage:{stage.name}",
            meta={"deffnm": stage.name, "native_coverage": coverage}, artifacts=artifacts,
            findings=[Finding(id="NATIVE_SCIENCE_UNVERIFIED", message=
                "Native scientific bytes are preserved; scientific interpretation and "
                "external runtime dependencies remain unverified", details=coverage)],
            summary=f"supplied native input in {ctx.workspace.relpath(run_dir)}")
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
