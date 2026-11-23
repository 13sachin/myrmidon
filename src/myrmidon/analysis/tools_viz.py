"""Visualization tools: drive a live ChimeraX session, render grounded figures.

The protocol is a feedback loop, not a one-shot script: ``viz_open`` loads a
structure and reports what is actually in it (atoms, chains, ligands — parsed
from ChimeraX, never assumed), ``viz_command`` iterates on the scene with a
quick draft snapshot after every batch so the agent can look at what it did,
and ``viz_command`` with an ``output`` renders the final high-resolution figure
with a style preset. Every snapshot is an artifact in the ledger; the camera matrix is
recorded so the exact view can be restored."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field

from myrmidon.analysis.viz import presets
from myrmidon.analysis.viz.commands import cxc_quote, next_draft, session_notes, view_matrix
from myrmidon.analysis.viz.session import CommandResult, VizSession
from myrmidon.core.artifacts import ArtifactRef, fresh_path
from myrmidon.core.observation import Observation, failed
from myrmidon.core.stage_run import StageRunError
from myrmidon.core.tool import ToolContext, tool
from myrmidon.core.validation import Finding
from myrmidon.engines.inputs import resolve_in_ws
from myrmidon.errors import MyrmidonError


def _session(ctx: ToolContext) -> tuple[VizSession, bool]:
    info = ctx.engines.get("chimerax")
    if info is None or not info.available:
        hint = getattr(info, "hint", "") or "chimerax not discovered on this machine"
        raise MyrmidonError(f"ChimeraX unavailable: {hint}")
    return VizSession.ensure(info.path, ctx.workspace.state_dir)


def _snapshot(ctx, session, stage, name: str, width: int, height: int | None,
              supersample: int = 1, transparent: bool = False) -> tuple[str, ArtifactRef]:
    out = stage / name
    cmd = f"save {cxc_quote(str(out))} width {width}"
    if height:
        cmd += f" height {height}"
    cmd += f" supersample {supersample}"
    if transparent:
        cmd += " transparentBackground true"
    result = session.run(cmd)
    if not result.ok or not out.exists():
        raise MyrmidonError(f"snapshot failed: {result.error or 'no file written'}")
    role = "figure" if supersample > 1 else "snapshot"
    return ctx.workspace.relpath(out), ArtifactRef.from_path(
        out, role, root=ctx.workspace.root
    )


class VizOpenParams(BaseModel):
    structure: str = Field(default="", description="structure file (.pdb/.gro/.cif), "
                           "workspace-relative")
    structures: list[str] = Field(default_factory=list, description="several structure files "
                                  "opened together, in order (an end state beside a start)")
    stage: str = Field(default="", description="a collected stage: the frames of its run's "
                       "trajectory given in `frames` are written as structures and opened")
    frames: list[int] = Field(default_factory=list, description="0-based frames of the stage's "
                              "trajectory, negative from its end; unset: the first and last")
    align: bool = Field(default=True, description="with more than one model opened afresh, "
                        "superpose each later one on the first (matchmaker) before the "
                        "snapshot")
    close_existing: bool = Field(
        default=True, description="close previously opened models first"
    )


def _stage_frames(ctx: ToolContext, params: VizOpenParams
                  ) -> tuple[list[Path], list[ArtifactRef], list[ArtifactRef]]:
    """(the frames of the stage's run written as .pdb files in viz/, the run's files they
    were read from, the written files). StageRunError when the stage left no run."""
    import MDAnalysis as mda

    from myrmidon.core.stage_run import StageRun

    run = StageRun.of(ctx.workspace, params.stage)
    structure = run.artifact("structure")
    trajectories = [run.verified(a) for a in run.files("trajectory")]
    if not trajectories:
        raise StageRunError(f"the run of stage {params.stage} left no trajectory")
    root = ctx.workspace.root
    u = mda.Universe(str(root / structure.path), [str(root / a.path) for a in trajectories])
    n = len(u.trajectory)
    asked = list(params.frames) or [0, -1]
    past = [f for f in asked if not -n <= f < n]
    if past:
        raise StageRunError(f"frame index out of range {past}: the run of stage "
                            f"{params.stage} has {n} frames")
    stage = ctx.workspace.stage("viz")
    written, made = [], []
    for frame in dict.fromkeys(f % n for f in asked):
        u.trajectory[frame]
        out = fresh_path(stage / f"{params.stage}_frame{frame}.pdb")
        u.atoms.write(str(out))
        written.append(out)
        made.append(ArtifactRef.from_path(out, "structure", root=root))
    return written, [structure, *trajectories], made


@tool(
    "viz_open",
    counts_as_work=False,
    description="Open structures in the live ChimeraX session: a file, several, or frames of "
    "a stage's trajectory, superposed on the first. Reports atom count, chains and "
    "non-polymer residues parsed from the files, plus a draft snapshot; build all "
    "selections from these reported identifiers.",
    tags={"viz"},
    requires={"chimerax"},
)
def viz_open(ctx: ToolContext, params: VizOpenParams) -> Observation:
    named = [p for p in ([params.structure] if params.structure else []) + params.structures]
    paths = [resolve_in_ws(ctx, p) for p in named]
    read: list[ArtifactRef] = [ArtifactRef.from_path(p, "structure", root=ctx.workspace.root)
                               for p in paths if p.is_file()]
    made: list[ArtifactRef] = []
    if params.stage:
        try:
            frames, of_run, made = _stage_frames(ctx, params)
        except StageRunError as exc:
            return failed("VIZ_STAGE_FRAMES_UNREAD", f"stage {params.stage}: {exc}",
                          "run and collect the stage, or set frames within its run")
        paths += frames
        read += of_run
    if not paths:
        return failed("VIZ_NOTHING_TO_OPEN", "name a structure, structures, or a stage",
                      "set structure, structures or stage")
    stage = ctx.workspace.stage("viz")
    session, started = _session(ctx)
    executed: list[str] = []
    if params.close_existing:
        session.run("close session")
        executed.append("close session")

    for path in paths:
        opened = session.run(f"open {cxc_quote(str(path))}")
        executed.append(opened.command)
        if not opened.ok:
            return failed(
                "VIZ_OPEN_FAILED", f"ChimeraX could not open {ctx.workspace.relpath(path)}: "
                f"{opened.error}", "set structure to a file ChimeraX reads (.pdb, .gro, .cif)",
                session_started=started,
                executed=executed,
                log_tail=session_notes([opened]) or None,
            )
    notes: list[Finding] = []
    if params.align and params.close_existing and len(paths) > 1:  # models #1..#n
        matched = session.run(f"matchmaker #2-{len(paths)} to #1")
        executed.append(matched.command)
        if not matched.ok:
            notes.append(Finding(id="VIZ_NOT_SUPERPOSED", message="the models are shown as "
                                 f"their files place them: matchmaker said {matched.error}"))

    models = session.run("info models attribute num_atoms")
    n_models, n_atoms = 0, 0
    for entry in models.json_values or [[]]:
        for model in entry if isinstance(entry, list) else []:
            if isinstance(model, dict) and isinstance(model.get("value"), int):
                n_models += 1
                n_atoms += model["value"]

    chains: dict[str, int] = {}
    chain_info = session.run("info chains")
    for entry in chain_info.json_values or [[]]:
        for chain in entry if isinstance(entry, list) else []:
            if isinstance(chain, dict) and chain.get("value"):
                chains[str(chain["value"])] = len(chain.get("residues") or [])

    ligands: list[str] = []
    # ``info residues`` reports attribute ``name`` by default: keep it next to
    # the spec so the agent can tell NAP from ICT without guessing.
    ligand_info = session.run("info residues ligand")
    for entry in ligand_info.json_values or [[]]:
        for res in entry if isinstance(entry, list) else []:
            if isinstance(res, dict) and res.get("spec"):
                name = res.get("value") if res.get("attribute") == "name" else None
                ligands.append(f"{res['spec']} {name}" if name else str(res["spec"]))
    executed += [models.command, chain_info.command, ligand_info.command]

    image, artifact = _snapshot(ctx, session, stage, next_draft(stage), 800, 600)
    chain_desc = ", ".join(f"{c} ({n} res)" for c, n in chains.items()) or "none parsed"
    shown = ", ".join(ctx.workspace.relpath(p) for p in paths)
    return Observation(
        ok=True,
        summary=f"Opened {shown}: {n_atoms or '?'} atoms, "
        f"chains {chain_desc}, {len(ligands)} ligand residue(s). "
        f"Draft snapshot at {image}.",
        session_started=started,
        n_models=n_models,
        n_atoms=n_atoms or None,
        chains=chains,
        ligands=ligands[:50],
        image=image,
        executed=executed,
        inputs=read,
        findings=notes,
        artifacts=[*made, artifact],
    )


class VizCommandParams(BaseModel):
    commands: list[str] = Field(
        default_factory=list,
        description="ChimeraX commands, run in order (e.g. 'color :AKG byhetero')",
    )
    preset: str | None = Field(
        default=None, description="apply a style preset first: paper | flat | qmmm"
    )
    qm_selection: str | None = Field(
        default=None, description="QM-region selection, required by the qmmm preset"
    )
    snapshot: bool = Field(default=True, description="render a png afterwards: a draft "
                           "(800 px) unless output is given")
    output: str | None = Field(
        default=None, description="render a publication figure to this filename (png/tiff) "
        "instead of a draft: width_px wide, supersampled, the camera matrix recorded so "
        "the exact view can be restored — pair with preset='paper'")
    width_px: int = Field(default=2400, description="figure width (2400 ≈ 8 in @ 300 dpi)")
    height_px: int | None = Field(default=None, description="figure height (default: aspect)")
    supersample: int = Field(default=3, description="figure antialiasing supersample factor")
    transparent_background: bool = Field(default=False)
    close_session: bool = Field(default=False, description="close the workspace's ChimeraX "
                                "session and its window instead of running anything")


@tool(
    "viz_command",
    counts_as_work=False,
    description="Drive the live ChimeraX session: run commands in order and return a draft "
                "snapshot (stops at the first failing command); with output=, render a publication"
                " figure with its camera recorded; close_session=true closes it.",
    tags={"viz"},
    requires={"chimerax"},
)
def viz_command(ctx: ToolContext, params: VizCommandParams) -> Observation:
    if params.close_session:
        session = VizSession.attach(ctx.workspace.state_dir)
        if session is None:
            return Observation(ok=True, summary="no live visualization session")
        session.close(ctx.workspace.state_dir)
        return Observation(ok=True, summary="ChimeraX session closed")
    stage = ctx.workspace.stage("viz")
    session, started = _session(ctx)
    commands = list(params.commands)
    if params.preset:
        commands = presets.resolve(params.preset, params.qm_selection) + commands
    if not commands and not params.snapshot and not params.output:
        return failed("VIZ_NOTHING_TO_DO", "nothing to do: no commands, no snapshot",
                      "set commands, preset, snapshot or output")

    executed: list[str] = []
    results: list[CommandResult] = []
    for command in commands:
        result = session.run(command)
        executed.append(command)
        results.append(result)
        if not result.ok:
            return failed(
                "VIZ_COMMAND_FAILED", f"command failed: '{command}' — {result.error} "
                f"({len(executed) - 1} command(s) before it succeeded)",
                "correct that command in commands; the ones before it have run",
                session_started=started,
                executed=executed,
                log_tail=session_notes(results) or None,
            )

    if params.output:
        image, artifact = _snapshot(
            ctx, session, stage, params.output,
            params.width_px, params.height_px,
            supersample=params.supersample,
            transparent=params.transparent_background,
        )
        return Observation(
            ok=True,
            summary=(f"{len(executed)} command(s) ran clean; " if executed else "")
            + f"figure rendered to {image} ({params.width_px} px wide, "
            f"supersample {params.supersample})",
            session_started=started,
            image=image,
            view_matrix=view_matrix(session),
            executed=executed,
            artifacts=[artifact],
        )
    image, artifacts = None, []
    if params.snapshot:
        image, artifact = _snapshot(ctx, session, stage, next_draft(stage), 800, 600)
        artifacts = [artifact]
    return Observation(
        ok=True,
        summary=f"{len(executed)} command(s) ran clean"
        + (f"; draft snapshot at {image}" if image else ""),
        session_started=started,
        image=image,
        executed=executed,
        artifacts=artifacts,
    )
