"""Coupled frame-scan job construction with checked external dependencies."""

import json
import sys
from pathlib import Path

from myrmidon.core.artifacts import ArtifactRef
from myrmidon.engines.mimic.batch import RUN_INPUT, RUN_TPR, frames_to_run, point_name
from myrmidon.engines.mimic.pp_runtime import checked_assignment, checked_launch
from myrmidon.knowledge.methods import spin_multiplicity


def scan_job(ctx, stage, inputs: dict[str, Path], layout, request):
    """The frames this run computes, as one job: the prelude prepares a directory per frame
    with the partition the stage's region was made with, and CPMD and GROMACS run in each."""
    import MDAnalysis as mda

    from myrmidon.core.mandate import read_mandate
    from myrmidon.core.tool import precheck
    from myrmidon.core.validation import Precondition
    from myrmidon.engines.mimic.partition_prepare import region_settings
    from myrmidon.engines.mimic.partition_record import PARTITION_TOOL
    from myrmidon.engines.mimic.qm_region import mimicpy_bin
    from myrmidon.engines.mimic.view import system_view
    from myrmidon.engines.partner import PartnerCommandRequest
    from myrmidon.engines.registry import HARNESS_CONVERSION_FAILED, StageJob, ViewFailed, adapter
    from myrmidon.execution.backend import CoupledCmd, JobSpec

    ws = ctx.workspace
    try:  # made at mandate_write for the system the stage runs on, so reused here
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
    settings = region_settings(ctx, read_mandate(ws), stage)
    padding, table = settings.padding_nm, settings.pp_table
    partner = adapter("gromacs").partner
    if partner is None:
        precheck(ctx, [Precondition(id="MM_PARTNER_UNAVAILABLE",
            message="The MM adapter has no coupled command capability", needs=["engine"],
            suggestion="configure an MM engine with coupled partner support")])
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
    from myrmidon.core.tool import precheck
    from myrmidon.core.validation import Precondition
    from myrmidon.engines.file_origin import read_sidecar
    from myrmidon.engines.mimic.cpmd_compose import caller_keywords

    reading = read_sidecar(method_input.parent, method_input.name)
    if reading.unread:
        precheck(ctx, [Precondition(id="SCAN_INPUT_RECORD_UNREAD",
            message=f"the provenance of {method_input.name} cannot be read, so the keys its "
            "caller set cannot be carried to each frame", suggestion="stage_prepare the stage "
            "again"), *reading.findings(str(method_input))])
    record = reading.value or {}
    user, lsd = caller_keywords(record.get("values") or {}, record.get("origin") or {})
    return {"user_keywords": sorted(user), "lsd": lsd}
