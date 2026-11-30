"""ChimeraX as a scene's renderer: one live session per study, driven over its REST
interface, told what a revision holds command by command.

    models not yet open ──► opened; each one's id is the one ChimeraX lists for it after,
                            never a count of the files opened
    the topology's bonds ──► set by atom order in place of ChimeraX's own
    a pose ──► ``view matrix camera``: the pose's axes as the camera's, then the view fitted
               to what the pose frames (ChimeraX's orthographic width has no command)
    atom vectors ──► arrows in a BILD file
    a volume ──► moved by its shift, contoured, and zoned to the focus, under the id
                 ChimeraX lists for it; the level ChimeraX chose is read from its log

Atoms are named by the serial numbers of the coordinate files written for the scene, which
are the system's ordinals up to 99,999 atoms; a larger system is VMD's to draw.

The session is launched on first use and reused across calls: the structures stay loaded,
so each change is a sub-second command against existing state. Its coordinates (pid, port)
live in the study's state directory. On macOS the GUI runs (offscreen rendering is
Linux-only), a live view the researcher can watch; on Linux it runs ``--nogui --offscreen``.

Response shape (``remotecontrol rest start ... json true``) of ChimeraX 1.12:

    {"json values": [...], "python values": [...],
     "log messages": {"note": [...], "warning": [...], "error": [...], "bug": [...]},
     "error": null | {"type": "UserError", "message": "..."}}
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from myrmidon.analysis.viz.backend import MAX_SERIAL, VizRenderError
from myrmidon.analysis.viz.camera import CameraPose
from myrmidon.analysis.viz.scene import (
    AtomVectorManifest,
    SceneRevision,
    VectorOverlay,
    VolumeOverlay,
)
from myrmidon.core.tool import ToolContext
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


#: asked before each view; refused by ChimeraX 1.12 offscreen, whose view stays perspective
ORTHOGRAPHIC = "camera ortho"
#: in what ChimeraX 1.12 logs opening a map: the contour level it chose to show it at
_SHOWN_LEVEL = re.compile(r"shown at level (\S+?),")
#: run by ChimeraX (``open`` of a Python file): the models named get the bond table's bonds
BONDS_SCRIPT = """\
import json
pairs = json.load(open({table!r}))
for model in session.models:
    if model.id_string in {ids!r}:
        model.bonds.delete()
        atoms = model.atoms
        for a, b in pairs:
            model.new_bond(atoms[a - 1], atoms[b - 1])
"""


def named(name: str, model_id: str, spans) -> str:
    """The command that names 1-based inclusive spans of a model's atoms ``name``, for
    every later command to use: ChimeraX takes an attribute test in no parentheses, so a
    union of spans cannot stand inside another specifier, and a name can."""
    return f"name frozen {name} " + " | ".join(
        f"{model_id}@@serial_number>={a} & {model_id}@@serial_number<={b}" for a, b in spans)


def camera_commands(pose: CameraPose, target: str) -> list[str]:
    """The pose as ChimeraX's camera: its axes the columns of the camera's matrix, looking
    at its centre, then the view fitted to ``target`` (everything, when empty) without
    turning. The first asks for an orthographic camera, which ChimeraX 1.12 drawing
    offscreen refuses; the view is then its perspective one."""
    rotation = np.array(pose.rotation)
    position = np.array(pose.center) + 4.0 * pose.half_width_angstrom * rotation[2]
    matrix = np.column_stack([rotation.T, position])
    return [ORTHOGRAPHIC, "view matrix camera " + ",".join(f"{v:.6f}" for v in matrix.ravel()),
            # a focus is fitted with room for the residues around it
            *([f"view {target}", "zoom 0.6"] if target else ["view"])]


def scene_commands(scene: SceneRevision, held: SceneRevision | None) -> list[str]:
    """The commands that take a session from ``held`` to ``scene``: how a scene just opened
    (``held`` None) is drawn — cartoons on white, the focus (``vizfocus``) and the residues
    around it, each later model in its ensemble's colour, what stands in front of the focus
    see-through — and a preset newly chosen or QM atoms newly named (``vizqm``). Models are
    named by their ids."""
    from myrmidon.analysis.viz import presets

    commands: list[str] = []
    if held is None:
        first = scene.models[0].id
        commands += ["set bgColor white", "hide atoms; show cartoons; color lightgray target c"]
        focus = scene.spans.get("focus")
        if focus:
            for n, model in enumerate(scene.models[1:], 2):
                commands += [named(f"vizfocus{n}", model.id, focus), f"show vizfocus{n} atoms"]
            commands += [named("vizfocus", first, focus), "show vizfocus atoms",
                         "style vizfocus ball",
                         f"show ((vizfocus :< {scene.shell_angstrom:g}) & {first}) atoms"]
        else:
            commands.append("show ligand atoms; show ions atoms")
        occluders = [s for p in scene.poses for s in p.occluder_spans]
        if occluders:
            commands += [named("vizoccluders", first, occluders),
                         "transparency vizoccluders 85 target c"]
        commands += [f"hide {m.id} cartoons; color {m.id} "
                     f"{'orange' if m.ensemble == 'compare' else 'cyan'} target a"
                     for m in scene.models[1:]]
    qm = scene.spans.get("qm_selection")
    if scene.preset and (held is None or scene.preset != held.preset
                         or qm != held.spans.get("qm_selection")):
        if qm:
            commands.append(named("vizqm", scene.models[0].id, qm))
        commands += presets.resolve(scene.preset, "vizqm" if qm else None)
    return commands


def volume_commands(grid: str, volume: VolumeOverlay, zone: str) -> list[str]:
    """The commands that draw ``volume``, opened as ``grid``: moved by its shift (nm, here
    ChimeraX's Å), contoured at its isovalues as a mesh or a see-through surface the atoms
    inside stay visible through, and shown only within its zone radius of the atoms ``zone``
    names."""
    commands = []
    if volume.density_shift_nm is not None:
        x, y, z = (10.0 * v for v in volume.density_shift_nm)
        commands.append(f"view matrix models {grid},1,0,0,{x:.4f},0,1,0,{y:.4f},0,0,1,{z:.4f}")
    levels = "".join(f" level {v:g}" for v in volume.isovalues)
    transparency = 0.65 if volume.density_style == "surface" else 0.35
    commands.append(f"volume {grid} step 1{levels} style {volume.density_style} "
                    f"color steelblue transparency {transparency}")
    if volume.density_zone_angstrom is not None:
        commands.append(
            f"volume zone {grid} nearAtoms {zone} range {volume.density_zone_angstrom:g}")
    return commands


def vector_arrows(scene: SceneRevision, root: Path) -> str:
    """The scene's atom vectors as BILD arrows, each from its atom in the first model."""
    from myrmidon.analysis.trajectory import universe

    vectors = AtomVectorManifest.model_validate_json((root / scene.vectors.path).read_text())
    at = universe(root / scene.models[0].path).atoms.positions
    return ".color red\n" + "".join(
        ".arrow " + " ".join(f"{v:.4f}" for v in (
            *at[atom - 1], *(at[atom - 1] + scene.vectors.angstrom_per_unit * np.array(vector))))
        + " 0.09 0.22 0.6\n"
        for atom, vector in zip(vectors.atoms, vectors.vectors, strict=True))


class ChimeraXBackend:
    name = "chimerax"

    def __init__(self, held: SceneRevision | None = None):
        #: the revision the study's session holds; None when nothing of a scene is in it
        self._held = held

    def _session(self, ctx: ToolContext) -> VizSession:
        session, started = VizSession.ensure(ctx.engines["chimerax"].path,
                                             ctx.workspace.state_dir)
        if started:  # a session just launched holds nothing
            self._held = None
        return session

    def _do(self, session, command: str) -> CommandResult:
        result = session.run(command)
        if not result.ok:
            raise VizRenderError(f"ChimeraX refused '{command}': {result.error}")
        return result

    def _model_ids(self, session) -> list[str]:
        listed = self._do(session, "info models").json_values
        return [str(m["spec"]) for entry in listed for m in (entry if isinstance(entry, list)
                                                             else []) if "spec" in m]

    def _opened(self, session, path: Path) -> tuple[str, str]:
        """The id ChimeraX gave the model it opened from ``path``, and what it logged."""
        before = set(self._model_ids(session))
        log = self._do(session, f'open "{path}"').text()
        new = [m for m in self._model_ids(session) if m not in before]
        if not new:
            raise VizRenderError(f"ChimeraX lists no model for {path.name}")
        return new[0], log

    def _arrows(self, session, scene: SceneRevision, root: Path, stem: Path) -> VectorOverlay:
        arrows = stem.with_name(stem.name + ".vectors.bild")
        arrows.write_text(vector_arrows(scene, root))
        return scene.vectors.model_copy(update={"id": self._opened(session, arrows)[0]})

    def _grid(self, session, scene: SceneRevision, root: Path, stem: Path) -> VolumeOverlay:
        grid, log = self._opened(session, root / scene.volume.path)
        volume = scene.volume.model_copy(update={"id": grid})
        shown = _SHOWN_LEVEL.search(log)
        if shown and not volume.isovalues:  # the level ChimeraX chose is the one recorded
            volume.isovalues = [float(shown.group(1))]
        zone = "vizfocus" if scene.spans.get("focus") else scene.models[0].id
        for command in volume_commands(grid, volume, zone):
            self._do(session, command)
        return volume

    def _synced(self, ctx, scene: SceneRevision) -> SceneRevision:
        """The session brought from the revision it holds (none of this scene: it is opened
        afresh) to ``scene``, which comes back with its models' ids."""
        root, stem = ctx.workspace.root, ctx.workspace.stage("viz") / (
            f"{scene.scene_id}.r{scene.revision}")
        session = self._session(ctx)
        held = self._held if self._held and self._held.scene_id == scene.scene_id else None
        if held is None:
            if any(b > MAX_SERIAL for spans in scene.spans.values() for _, b in spans):
                raise VizRenderError(
                    f"the scene names atoms past {MAX_SERIAL}, the last serial ChimeraX reads "
                    "from the coordinate files")
            self._do(session, "close session")
            scene = scene.model_copy(update={"models": [
                m.model_copy(update={"id": self._opened(session, root / m.path)[0]})
                for m in scene.models]})
            if scene.alignment == "matchmaker" and not session.run(
                    f"matchmaker #{','.join(m.id.lstrip('#') for m in scene.models[1:])} "
                    f"to {scene.models[0].id}").ok:
                scene = scene.model_copy(update={"alignment": "none"})
            if scene.bonds:
                script = stem.with_name(stem.name + ".bonds.py")
                script.write_text(BONDS_SCRIPT.format(
                    table=str(root / scene.bonds), ids=[m.id.lstrip("#") for m in scene.models]))
                self._do(session, f'open "{script}"')
        else:  # the models are the ones the session opened, under the ids it gave them
            scene = scene.model_copy(update={"models": [
                m.model_copy(update={"id": h.id})
                for m, h in zip(scene.models, held.models, strict=True)]})
        for command in scene_commands(scene, held):
            self._do(session, command)
        for kind, opened in (("vectors", self._arrows), ("volume", self._grid)):
            new, old = getattr(scene, kind), getattr(held, kind, None)
            if new is None:
                continue
            if old is not None and new.model_copy(update={"id": old.id}) == old:
                # still the one the session holds, under the id it gave it
                scene = scene.model_copy(update={kind: old})
                continue
            if old is not None and old.id:  # the one it replaces leaves the session
                self._do(session, f"close {old.id}")
            scene = scene.model_copy(update={kind: opened(session, scene, root, stem)})
        self._held = scene
        return scene

    def render_scene(self, ctx, scene, stem, *, width, height, supersample=1,
                     transparent=False):
        session = self._session(ctx)
        scene = self._synced(ctx, scene)
        focus = scene.spans.get("focus")
        images = []
        for pose in scene.poses or [None]:
            image = stem.with_name(stem.name + (f".{pose.name}" if pose else "") + ".png")
            if pose is not None:
                ask, *rest = camera_commands(
                    pose, "vizfocus" if focus and pose.name != "overview" else "")
                session.run(ask)
                for command in rest:
                    self._do(session, command)
            self._do(session, f'save "{image}" width {width} height {height} supersample '
                     f"{supersample}" + (" transparentBackground true" if transparent else ""))
            if not image.is_file():
                raise VizRenderError(f"ChimeraX wrote no {image.name}")
            images.append(image)
        return scene, images

    def run_raw_commands(self, ctx, scene, commands):
        session = self._session(ctx)
        self._synced(ctx, scene)
        for n, command in enumerate(commands):
            result = session.run(command)
            if not result.ok:
                return n, result.error
        return len(commands), None

    def close(self, ctx) -> None:
        session = VizSession.attach(ctx.workspace.state_dir)
        if session is not None:
            session.close(ctx.workspace.state_dir)
