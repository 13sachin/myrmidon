"""Preconditions for submitting coupled stages."""

from __future__ import annotations

from pathlib import Path

from myrmidon.core.tool import ToolContext
from myrmidon.core.validation import Finding, Precondition
from myrmidon.engines.mimic.cpmd_input import (
    parse_cpmd,
)
from myrmidon.engines.mimic.input_validation import coupled_findings
from myrmidon.engines.mimic.pace import _last_log_facts, _steps_left
from myrmidon.engines.mimic.pp_runtime import check_dependencies
from myrmidon.engines.mimic.supplied import coupled_seed, supplied_files, supplied_key
from myrmidon.engines.reading import Reading


def job_findings(ctx: ToolContext, stage, inputs: dict[str, Path], walltime_min: int,
                 extend_ps: float | None = None, continuing: bool = False) -> list[Finding]:
    """What stops a coupled stage's run: the gate on its input, its compiled MM half, and the
    state it restarts from. A continuation's RESTART line is added when its job is built."""
    from myrmidon.engines.mimic.batch import is_scan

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
                                rel("geometry"), pp_lookup=runtime.lookup if runtime else None)
    if runtime is not None:
        found.extend(runtime.findings)
    if continuing:
        found = [f for f in found if f.id != "CPMD_RESTART_FILE_UNUSED"]
        if not extend_ps and not _steps_left(ctx, stage, parse_cpmd(
                inputs["cpmd_input"].read_text()), _last_log_facts(ctx, stage)):
            found.append(Precondition(
                id="STAGE_NOTHING_TO_CONTINUE",
                message=f"stage {stage.name}'s last run reached every step it was asked",
                suggestion="extend_ps, to take the stage further"))
    sections = parse_cpmd(inputs["cpmd_input"].read_text())
    restarts = any(line.strip().upper().startswith("RESTART")
                   for line in sections.get("CPMD", []))
    if "geometry" in inputs and not restarts and not continuing:
        found.append(Precondition(
            id="STAGE_SNAPSHOT_UNREAD",
            message=f"stage {stage.name}'s input has no RESTART line, so CPMD would start from "
            f"the coordinates it states and never read {inputs['geometry'].name}",
            suggestion="qm_region on the snapshot's structure, then stage_prepare with it as "
            "structure: a fresh stage starts from that"))
    return found


#: the stage terms a supplied CPMD input cannot be held to: its own instructions state them
_TERMS = ("ensemble", "temperature_k", "pressure_bar", "duration_ps", "steps", "sampling_ps",
          "scan", "converge")


def _supplied_findings(ctx: ToolContext, stage, inputs: dict[str, Path]) -> list[Finding]:
    """A coupled compiled seed's submission: every supplied deck its approved bytes or its
    preparation's recorded splices, both engines here, a tpr compiled for MiMiC, and no stage
    term the harness would have to read off the supplied instructions."""
    from myrmidon.core.lineage import supplied_identity

    expected, found, _ = supplied_files(ctx, stage)
    pins = {supplied_key(file): file.pin for file in stage.seed.files if file.pin}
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
                suggestion="doctor lists missing engines; configure the required binary "
                           "before retrying",
                message=f"a coupled compiled seed requires available {name}"))
    if not found:
        from myrmidon.engines.mimic.job import partner_engine

        facts = partner_engine().facts(ctx, inputs["tpr"])
        found.extend(facts.findings(str(inputs["tpr"])))
        if facts.value.integrator != "mimic":
            found.append(Precondition(id="SEED_PARTNER_INTEGRATOR",
                suggestion="supply a TPR compiled for MiMiC, then revise and approve the seed",
                message="the supplied TPR must identify the MiMiC integrator for the "
                        "coupled process to communicate; read "
                        + repr(facts.value.integrator)))
    stated = [term for term in _TERMS if getattr(stage, term, None) is not None]
    if stated or stage.restraints:
        found.append(Precondition(id="SEED_ASSERTION_UNREAD",
            suggestion="state the operation in the seed and leave the stage's terms unset "
                       "(kind task), or seed a deck the harness compiles",
            message=f"stage {stage.name} states {', '.join(stated or ['restraints'])}, which "
                    "the harness cannot hold a supplied CPMD input to"))
    return found


def _scan_findings(ctx: ToolContext, stage, inputs: dict[str, Path]) -> list[Finding]:
    """Frame availability and requested indices before a scan is booked."""
    from myrmidon.engines.mimic.batch import frames_in

    absent = [k for k in ("cpmd_input", "mdp", "trajectory", "topology", "qm_selection")
              if k not in inputs]
    if absent:
        return [Precondition(
            id="STAGE_NO_FRAMES" if "trajectory" in absent else "STAGE_NOT_PREPARED",
            message=f"stage {stage.name} computes single points over frames, and has no "
            + ", ".join(absent),
            suggestion=f"stage_prepare stage={stage.name}, and name the trajectory the "
            "frames are in (inputs {trajectory: <path>}) unless a stage it starts from "
            "wrote one")]
    reading = (frames_in(inputs["structure"], inputs["trajectory"])
               if "structure" in inputs else Reading(None))
    total = reading.value
    findings = reading.findings(ctx.workspace.relpath(inputs["trajectory"]))
    past = [f for f in stage.scan.values if total is not None and not 0 <= int(f) < total]
    return ([Precondition(
        id="STAGE_FRAMES_OUT_OF_RANGE",
        message=f"frame index out of range {past}: the trajectory has {total} frames",
        suggestion="the frames are the stage's scan, as the mandate states it: give "
        "the trajectory that holds them, or revise the scan (mandate_write with "
        "revise=true and the reason)", needs=["inputs"])
    ] if past else []) + findings
