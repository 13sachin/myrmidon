"""Live ChimeraX session driven over its REST interface, and the steps that drive it:
``viz_open`` opens structures and reports what is in them, ``viz_command`` runs commands and
renders a draft snapshot or a publication figure.

One ChimeraX process per workspace, launched on first use and reused across
tool calls: the structure stays loaded, so each iteration of a figure is a
sub-second command against existing state instead of a cold reload. Session
coordinates (pid, port) live in the workspace state dir.

Response shape (``remotecontrol rest start ... json true``) of ChimeraX 1.12:

    {"json values": [...], "python values": [...],
     "log messages": {"note": [...], "warning": [...], "error": [...], "bug": [...]},
     "error": null | {"type": "UserError", "message": "..."}}

On macOS the GUI must run (offscreen rendering is Linux-only), which doubles
as a live view the user can watch and grab; on Linux we pass
``--nogui --offscreen``.
"""

from __future__ import annotations

import contextlib
import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, Field

from myrmidon.core.artifacts import ArtifactRef, fresh_path
from myrmidon.core.observation import Observation, failed
from myrmidon.core.stage_run import StageRunError
from myrmidon.core.tool import ToolContext, recorded
from myrmidon.core.validation import Finding
from myrmidon.engines.inputs import resolve_in_ws
from myrmidon.errors import MyrmidonError

STATE_FILENAME = "viz_session.json"
_STARTUP_TIMEOUT_S = 90  # GUI cold start on a laptop can take a while


class VizSessionError(MyrmidonError):
    pass


@dataclass
class CommandResult:
    command: str
    ok: bool
    error: str | None
    notes: list[str]
    warnings: list[str]
    json_values: list  # decoded from the JSON-encoded strings ChimeraX returns

    def text(self) -> str:
        return "".join(self.notes)


class VizSession:
    def __init__(self, port: int, pid: int):
        self.port = port
        self.pid = pid

    # -- lifecycle -----------------------------------------------------------

    @classmethod
    def _state_path(cls, state_dir: Path) -> Path:
        return state_dir / STATE_FILENAME

    @classmethod
    def attach(cls, state_dir: Path) -> VizSession | None:
        """Reattach to a previously launched session, or None if it is gone."""
        path = cls._state_path(state_dir)
        if not path.is_file():
            return None
        try:
            state = json.loads(path.read_text())
            session = cls(port=int(state["port"]), pid=int(state["pid"]))
        except (json.JSONDecodeError, KeyError, ValueError):
            path.unlink(missing_ok=True)
            return None
        if not session.alive():
            path.unlink(missing_ok=True)
            return None
        return session

    @classmethod
    def launch(cls, chimerax_bin: str, state_dir: Path) -> VizSession:
        port = _free_port()
        args = [chimerax_bin]
        if sys.platform != "darwin":
            args += ["--nogui", "--offscreen"]
        args += ["--cmd", f"remotecontrol rest start port {port} json true"]
        # --nogui ChimeraX reads commands from stdin and exits (code 0) on EOF,
        # so an inherited /dev/null or closed stdin kills the REST server the
        # instant it starts. Hand it a pipe whose
        # write end it also inherits: nobody ever closes it, so no EOF, and the
        # process outlives whichever tool call launched it.
        stdin_r, stdin_w = os.pipe()
        try:
            proc = subprocess.Popen(  # noqa: S603
                args,
                stdin=stdin_r,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                pass_fds=(stdin_w,),
                cwd=state_dir,  # anything it drops (core files!) stays out of the repo
                start_new_session=True,  # outlive the tool call, die on close_session
            )
        finally:
            os.close(stdin_r)
            os.close(stdin_w)
        session = cls(port=port, pid=proc.pid)
        deadline = time.monotonic() + _STARTUP_TIMEOUT_S
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise VizSessionError(
                    f"ChimeraX exited with code {proc.returncode} during startup "
                    f"(command: {' '.join(args)})"
                )
            if session.alive(timeout=2):
                cls._state_path(state_dir).write_text(
                    json.dumps({"port": port, "pid": proc.pid})
                )
                return session
            time.sleep(0.5)
        proc.terminate()
        raise VizSessionError(
            f"ChimeraX REST interface did not answer on port {port} within "
            f"{_STARTUP_TIMEOUT_S}s"
        )

    @classmethod
    def ensure(cls, chimerax_bin: str, state_dir: Path) -> tuple[VizSession, bool]:
        """Attach to the workspace's session, launching if needed.

        Returns (session, started) where started is True on a fresh launch.
        """
        session = cls.attach(state_dir)
        if session is not None:
            return session, False
        return cls.launch(chimerax_bin, state_dir), True

    def close(self, state_dir: Path) -> None:
        if sys.platform == "darwin":
            # GUI session: a clean `exit` closes the window the user is watching.
            with contextlib.suppress(VizSessionError):  # REST already gone — signal below
                self.run("exit", timeout=10)
        else:
            # --nogui ChimeraX 1.12 aborts on `exit` sent over REST and dumps a
            # ~400 MB core; SIGTERM ends it cleanly and the
            # session holds no state worth a graceful shutdown.
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.kill(self.pid, 15)
        for _ in range(20):
            if not _pid_alive(self.pid):
                break
            time.sleep(0.25)
        else:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.kill(self.pid, 15)
        self._state_path(state_dir).unlink(missing_ok=True)

    def alive(self, timeout: float = 5) -> bool:
        try:
            self._request("version", timeout=timeout)
            return True
        except (urllib.error.URLError, OSError, TimeoutError):
            return False

    # -- command execution ---------------------------------------------------

    def _request(self, command: str, timeout: float) -> dict:
        # The command MUST travel in the query string: ChimeraX's REST server
        # ignores urlencoded POST bodies ("command" parameter missing).
        query = urllib.parse.urlencode({"command": command})
        url = f"http://127.0.0.1:{self.port}/run?{query}"
        with urllib.request.urlopen(url, timeout=timeout) as resp:  # noqa: S310
            return json.loads(resp.read().decode())

    def run(self, command: str, timeout: float = 120) -> CommandResult:
        """Run one ChimeraX command; never raises on command errors, only on
        transport failure (session died)."""
        try:
            raw = self._request(command, timeout=timeout)
        except (urllib.error.URLError, OSError, TimeoutError) as exc:
            raise VizSessionError(
                f"lost the ChimeraX session while running '{command}': {exc}"
            ) from exc
        logs = raw.get("log messages") or {}
        error = raw.get("error")
        message = None
        if error:
            message = error.get("message") or str(error)
        elif logs.get("error"):
            # Some failures surface only as log-level errors while the
            # top-level "error" stays null (seen on ChimeraX 1.12).
            message = " ".join(logs["error"]).strip()
        json_values = []
        for value in raw.get("json values") or []:
            if isinstance(value, str):
                try:
                    json_values.append(json.loads(value))
                except json.JSONDecodeError:
                    json_values.append(value)
            else:
                json_values.append(value)
        return CommandResult(
            command=command,
            ok=message is None,
            error=message,
            notes=list(logs.get("note") or []),
            warnings=list(logs.get("warning") or []),
            json_values=json_values,
        )


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _pid_alive(pid: int) -> bool:
    # A session this process launched is its child: after it exits it stays a zombie, which
    # `kill(pid, 0)` still finds, until it is reaped — so it is reaped here, or every close
    # would wait its full five seconds for a process that has ended. Another process's
    # session is not ours to reap, and falls through to the signal check.
    with contextlib.suppress(ChildProcessError):
        if os.waitpid(pid, os.WNOHANG) != (0, 0):
            return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _session(ctx: ToolContext) -> tuple[VizSession, bool]:
    info = ctx.engines.get("chimerax")
    if info is None or not info.available:
        hint = getattr(info, "hint", "") or "chimerax not discovered on this machine"
        raise MyrmidonError(f"ChimeraX unavailable: {hint}")
    return VizSession.ensure(info.path, ctx.workspace.state_dir)


def _snapshot(ctx, session, stage, name: str, width: int, height: int | None,
              supersample: int = 1, transparent: bool = False) -> tuple[str, ArtifactRef]:
    from myrmidon.analysis.viz.commands import cxc_quote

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


class VizOpenRequest(BaseModel):
    """Structures opened in the live ChimeraX session."""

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


def _stage_frames(ctx: ToolContext, params: VizOpenRequest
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


@recorded("viz_open", counts_as_work=False, requires={"chimerax"})
def open_viz(ctx: ToolContext, params: VizOpenRequest) -> Observation:
    """Structures opened in the live ChimeraX session — files, or frames of a stage's
    trajectory superposed on the first — with what ChimeraX reports of them (atoms, chains,
    non-polymer residues) and a draft snapshot."""
    from myrmidon.analysis.viz.commands import cxc_quote, next_draft, session_notes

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


class VizCommandRequest(BaseModel):
    """Commands run in the live ChimeraX session, and the snapshot or figure after."""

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


@recorded("viz_command", counts_as_work=False, requires={"chimerax"})
def run_viz_command(ctx: ToolContext, params: VizCommandRequest) -> Observation:
    """Commands run in order in the live ChimeraX session (stopping at the first that
    fails), then a draft snapshot, or a publication figure with its camera recorded; or the
    session closed."""
    from myrmidon.analysis.viz import presets
    from myrmidon.analysis.viz.commands import next_draft, session_notes, view_matrix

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
