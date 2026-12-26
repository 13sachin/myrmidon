"""``myrmidon client``: an agent client, in this directory, wired to the harness.

The loop, the sessions and the terminal UI are the user's own agent client; what this
install owns is the domain — the tools, the gates, the ledger, the jobs and the input
sets. So the launcher is deliberately thin: make the directory a project if
it is not one (the same `init_project` a person can run by hand), start the session's tool
server outside the client, on a socket in a private runtime directory, and exec the
client in it. The client's server entry names the bridge (`server/bridge.py`), which joins
the client to that socket; a client started by hand gets the server as its own child, on
stdio.

Under enforcement the subscription clients get fresh state and a session token.
Only the relay reads their login. The project still supplies guidance and Claude's
MCP entry. Codex reads its bridge and provider from the session's config.toml.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import TYPE_CHECKING

import myrmidon.client_registry as registry
from myrmidon.client_registry import REGISTRY, ClientDescriptor

if TYPE_CHECKING:
    from myrmidon.config import SessionEnvelope

NESTED_HINT = (
    "already inside {display}: the myrmidon tools are here in this session "
    "(`/mcp` lists them). Run `myrmidon client` from a plain terminal to start a new one."
)


class LaunchError(RuntimeError):
    """Something the user can fix, said in a sentence rather than a traceback."""


def client_binary(desc: ClientDescriptor | str = "claude") -> str:
    """This machine's copy of the client, by env var or PATH."""
    desc = registry.get(desc) if isinstance(desc, str) else desc
    if not desc.launchable:
        raise LaunchError(f"{desc.display} is wired by `init-project`, not started by "
                          "myrmidon: open the directory in it yourself.")
    path = (os.environ.get(desc.bin_env) if desc.bin_env else None) or shutil.which(desc.binary)
    if not path:
        raise LaunchError(desc.install_hint)
    return path


def claude_binary() -> str:
    return client_binary("claude")


def launch_argv(binary: str, *, model: str = "", continue_: bool = False,
                resume: str = "", prompt: str = "",
                client: ClientDescriptor | str = "claude", headless: bool = False) -> list[str]:
    """The client's own command line, and nothing of ours.

    The descriptor names the interactive and headless commands and spells each
    option in the client's own flags. Report unsupported options before launch.
    """
    desc = registry.get(client) if isinstance(client, str) else client
    if headless and not desc.headless_args:
        raise LaunchError(f"{desc.display} has no headless launch command.")
    argv = [binary, *(desc.headless_args if headless else desc.launch_subcommand)]
    wanted = (("model", model), ("continue", continue_), ("resume", resume),
              ("prompt", prompt))
    for option, value in wanted:
        if not value:
            continue
        if option not in desc.flag_map:
            how = desc.unsupported.get(option)
            raise LaunchError(
                f"{desc.display} has no --{option.replace('_', '-')} to pass this to"
                + (f"; its own way is {how}." if how else "."))
        flags = desc.flag_map[option]
        argv += list(flags)
        if value is not True:
            argv.append(value)
    return argv


#: the clients `myrmidon` starts when nothing names one, first found on the machine first
PREFERRED = ("pi", "hermes", "claude", "codex", "qwen", "goose")


def resolve_client(flag: str = "") -> tuple[str, str]:
    """Which client `myrmidon` starts, and where that came from: the ``--client`` flag,
    else the ``client`` key of the nearest project `.myrmidon.toml`, else the machine
    config's, else the first of ``PREFERRED`` this machine has (Pi, whose extension puts
    the approval dialog and the study views beside the person, ahead of the rest), else
    Pi so the error names its install. The key is one flat line so a project can state
    it; the source is named so `doctor` can say which file it was."""
    import tomllib

    from myrmidon.config import MyrmidonConfig

    if flag:
        return flag, "--client"
    for path in MyrmidonConfig.candidates():
        if not path.is_file():
            continue
        try:
            data = tomllib.loads(path.read_text())
        except tomllib.TOMLDecodeError:
            continue
        if isinstance(data.get("client"), str):
            return data["client"], str(path)
    here = wired_here()
    return next((k for k in PREFERRED if k in here), PREFERRED[0]), "default"


def wired_here() -> list[str]:
    """The launchable clients whose binary this machine has — the alternatives named
    when the resolved one is missing, so the user picks rather than myrmidon."""
    out = []
    for desc in REGISTRY.values():
        if not desc.launchable:
            continue
        if (desc.bin_env and os.environ.get(desc.bin_env)) or shutil.which(desc.binary):
            out.append(desc.key)
    return out


def ensure_project(directory: Path, client: str = "claude") -> list[tuple[str, str]]:
    """Make the directory a myrmidon project, quietly. Returns what actually changed —
    not the "not written" row a user-config-only client prints on every run."""
    from myrmidon.server.install import init_project

    result = init_project(directory, (client,))
    return [(path, what) for path, what in result.files
            if what not in ("unchanged", "already installed")
            and not what.startswith("not written")]


def _user_scope_wired(desc: ClientDescriptor) -> bool:
    from myrmidon.client_entries import find_client_entries

    return any(e["client"] == desc.key and e["scope"] == "user"
               for e in find_client_entries())


def launch(directory: Path | None = None, *, model: str = "", continue_: bool = False,
           resume: str = "", prompt: str = "", client: str = "", headless: bool = False,
           exec_fn=None, server_fn=None, relay_fn=None, confine_fn=None) -> list[str]:
    """Ensure the project, start the session's tool server outside the client
    (``start_server``, its port named to the bridge in ``MYRMIDON_SERVER_PORT``) and
    the model relay (``start_relay``; its address and token named to the client in
    ``MYRMIDON_RELAY``), confine this process under ``[sandbox] mode = "enforce"``
    (``confine_session``), then become the client. Returns the argv when ``exec_fn`` does
    not replace the process (tests).

    ``client`` empty means: resolve it (``resolve_client``). A resolved client whose
    binary is missing is an error naming the alternatives on this machine, never a
    silent fallback to another — which model stack runs is the user's decision."""
    key, source = resolve_client(client)
    desc = registry.get(key)
    if desc.nested_env and os.environ.get(desc.nested_env):
        raise LaunchError(NESTED_HINT.format(display=desc.display))
    if not desc.launchable:
        raise LaunchError(f"{desc.display} is not started by myrmidon: the project is wired "
                          f"by `myrmidon init-project --client {key}`; open it there yourself.")
    try:
        binary = client_binary(desc)
    except LaunchError as exc:
        others = [k for k in wired_here() if k != key]
        where = "" if source in ("--client", "default") else f" (client = {key!r} in {source})"
        alt = (f" Wired here instead: {', '.join(others)} — `myrmidon --client <name>`."
               if others else "")
        raise LaunchError(f"{exc}{where}{alt}") from None
    cwd = Path(directory or Path.cwd()).resolve()
    argv = launch_argv(binary, model=model, continue_=continue_, resume=resume,
                       prompt=prompt, client=desc, headless=headless)
    import secrets
    import uuid

    from myrmidon.config import MyrmidonConfig, validate_backend
    from myrmidon.errors import ConfigError

    os.chdir(cwd)  # the project's own config is found from here, as the client finds it
    try:
        config = MyrmidonConfig.load()
        validate_backend(config.backend, require_extra=True)
    except ConfigError as exc:
        raise LaunchError(str(exc)) from None
    mode = config.sandbox.mode
    subscription = key if mode == "enforce" and desc.subscription else ""
    if not subscription and desc.project_config is None and not _user_scope_wired(desc):
        # nothing in the project can name the server for this client: a session started
        # now would simply have no myrmidon tools, and nothing would say so
        raise LaunchError(f"{desc.display} has no myrmidon extension in its user config — "
                          f"run `myrmidon mcp install --client {key}` first.")
    changed = ensure_project(cwd, key)
    session = uuid.uuid4().hex[:12]
    # No approval channel or inheritable approval pipe for a subscription client.
    secret = "" if desc.subscription else secrets.token_urlsafe(32)
    keys = endpoint_keys()  # out of this environment before any child inherits it
    if mode == "enforce":
        for name in ("CLAUDE_CODE_OAUTH_TOKEN", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_API_KEY",
                     "OPENAI_API_KEY", "CODEX_API_KEY", "CODEX_ACCESS_TOKEN"):
            os.environ.pop(name, None)
    token = secrets.token_urlsafe(32)
    socket = (server_fn or start_server)(cwd, desc, session, mode, secret, token)
    os.environ.update({PORT_ENV: socket.read_text().strip(), TOKEN_ENV: token})
    relay = (relay_fn or start_relay)(Path(socket).parent, config.session, secret,
                                      keys, Path(config.studies_root).expanduser().resolve(),
                                      subscription=subscription)
    os.environ[RELAY_ENV] = json.dumps({k: relay[k] for k in ("base", "token", "endpoints")})
    ports = (relay["port"], int(os.environ[PORT_ENV]))
    if secret:
        person = hand_over(secret, Path(socket).parent)
        os.environ.update(person)
        ports += (int(person[PERSON_PORT_ENV]),)
    lines = startup_lines(cwd, changed, f"127.0.0.1:{os.environ[PORT_ENV]}", mode)  # read
    # before the confinement
    if mode == "enforce":
        (confine_fn or confine_session)(cwd, desc, binary, Path(socket).parent, ports)
    if exec_fn is None:
        exec_fn = _exec
    exec_fn(binary, argv, cwd, lines)
    return argv


#: the session's server, as the client's bridge reaches it: its loopback port and the token
#: a connection says first
PORT_ENV, TOKEN_ENV = "MYRMIDON_SERVER_PORT", "MYRMIDON_SERVER_TOKEN"


def endpoint_keys() -> dict[str, str]:
    """The model endpoints' keys, taken out of this process's environment so that neither the
    server, its scripts, nor the client inherit them; the relay alone is handed them."""
    from myrmidon.server.endpoints import load_endpoints

    try:
        names = {ep.key_env for ep in load_endpoints().values()}
    except (OSError, ValueError):
        names = set()
    return {name: os.environ.pop(name) for name in names if name in os.environ}
#: how long the launcher waits for a new server to bind its socket
SERVER_START_S = 60.0


def runtime_dir(session: str) -> Path:
    """The session's private directory (mode 0700): ``$XDG_RUNTIME_DIR/myrmidon/<session>``
    when that variable is set, else one under the session's temporary directory."""
    import tempfile

    base = (Path(os.environ["XDG_RUNTIME_DIR"]) / "myrmidon"
            if os.environ.get("XDG_RUNTIME_DIR")
            else Path(tempfile.gettempdir()) / f"myrmidon-{os.getuid()}")
    for path in (base, base / session):
        path.mkdir(mode=0o700, exist_ok=True)
        path.chmod(0o700)
    return base / session


def session_socket(session: str) -> Path:
    """Where the session's server listens; a path longer than a Unix socket address holds
    is a refusal that names it."""
    from myrmidon.server.mcp_server import SOCKET_PATH_MAX

    path = runtime_dir(session) / "server.sock"
    if len(os.fsencode(path)) > SOCKET_PATH_MAX:
        raise LaunchError(f"the session's socket {path} is longer than a Unix socket address "
                          f"holds ({SOCKET_PATH_MAX} bytes): set XDG_RUNTIME_DIR or TMPDIR to "
                          "a shorter directory")
    return path


def entry_server_args(cwd: Path, desc: ClientDescriptor) -> list[str] | None:
    """The server options the project's entry for this client names after ``serve`` (a
    delivery limit, ``--mock``): the server the launcher starts outside the client is the one
    the entry describes. None when the project holds no entry for it."""
    from myrmidon.client_entries import READERS, SERVER_NAME

    reader = READERS.get(desc.config_format)
    path = desc.project_config(cwd) if desc.project_config else None
    if reader is None or path is None or not path.is_file():
        return None
    entry = reader(path).get(SERVER_NAME)
    args = [str(a) for a in (entry or {}).get("args", [])]
    return args[args.index("serve") + 1:] if "serve" in args else None


def start_server(cwd: Path, desc: ClientDescriptor, session: str, sandbox: str = "off",
                 secret: str = "", token: str = "") -> Path:
    """Start the session's server outside the client, in its own process group, and
    return its port file once written: the server listens on a loopback port and serves the
    connection that first says the session's ``token`` (both on its stdin, never its command
    line). It ends when the process that started it (the launcher, which becomes the client)
    has exited; its log is beside the port file. It records the session, its sandbox and its
    client in each study the session reaches, and takes the person's acts on a loopback port
    of their own (``person.port``) when given the session's ``secret``."""
    import subprocess
    import time

    from myrmidon.server.install import server_command

    path = runtime_dir(session) / "server.port"
    command, args = server_command()
    named = entry_server_args(cwd, desc)
    log = (path.parent / "server.log").open("ab")
    proc = subprocess.Popen([command, *args, "--port-file", str(path),
                             "--parent", str(os.getpid()), "--session", session,
                             "--sandbox", sandbox, "--client", desc.key,
                             *(["--person"] if secret else []),
                             *(desc.server_args if named is None else named)],
                            cwd=cwd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                            stderr=log, start_new_session=True)
    proc.stdin.write("".join(f"{line}\n" for line in (secret, token) if line).encode())
    proc.stdin.close()
    log.close()
    deadline = time.monotonic() + SERVER_START_S
    while not path.exists():
        if proc.poll() is not None or time.monotonic() > deadline:
            if proc.poll() is None:
                proc.terminate()
            raise LaunchError(f"the tool server did not start (its log: "
                              f"{path.parent / 'server.log'})")
        time.sleep(0.05)
    return path


#: the variable that tells the client's extension where the relay is: its address, the
#: session token, and each endpoint's models
RELAY_ENV = "MYRMIDON_RELAY"


def start_relay(runtime: Path, session: SessionEnvelope, person: str = "",
                keys: dict[str, str] | None = None, studies_root: Path | None = None,
                subscription: str = "") -> dict:
    """Start the session's model relay outside the client (server/relay.py), handing it the
    session token, the person's secret, the session's token ceilings and circuit limits, and
    the studies root the confined client's observations are written under, on a pipe; return
    what the client is told: the relay's address, the token and the endpoints' models."""
    import json
    import secrets
    import subprocess
    import sys

    token = secrets.token_urlsafe(32)
    proc = subprocess.Popen([sys.executable, "-m", "myrmidon.server.relay"],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=(runtime / "relay.log").open("ab"),
                            start_new_session=True, text=True)
    proc.stdin.write(json.dumps({"token": token, "person": person,
                                 "max_tokens": session.max_tokens,
                                 "max_uncached_tokens": session.max_uncached_tokens,
                                 "max_stall_turns": session.max_stall_turns,
                                 "max_repeated_refusals": session.max_repeated_refusals,
                                 "keys": keys or {}, "parent": os.getpid(),
                                 "subscription": subscription,
                                 "usage": str(runtime / "relay-usage.json"),
                                 "studies_root": str(studies_root or "")}) + "\n")
    proc.stdin.close()
    line = proc.stdout.readline()
    if not line:
        raise LaunchError(f"the model relay did not start (its log: {runtime / 'relay.log'})")
    said = json.loads(line)
    if "error" in said:
        raise LaunchError(said["error"])
    return {"base": f"http://127.0.0.1:{said['port']}", "port": said["port"], "token": token,
            "endpoints": said["endpoints"]}


#: the descriptor the client's extension reads the person's secret from, once; and the
#: loopback port it takes the person's acts to
PERSON_FD_ENV, PERSON_PORT_ENV = "MYRMIDON_PERSON_FD", "MYRMIDON_PERSON_PORT"


def hand_over(secret: str, runtime: Path) -> dict[str, str]:
    """The session's secret on a pipe the client inherits and its extension reads once and
    closes: the environment names the descriptor and the person's socket, never the secret,
    and no file holds it."""
    read, write = os.pipe()
    os.write(write, secret.encode())
    os.close(write)
    os.set_inheritable(read, True)
    return {PERSON_FD_ENV: str(read),
            PERSON_PORT_ENV: (runtime / "person.port").read_text().strip()}


def _client_state(desc: ClientDescriptor, runtime: Path) -> dict[str, str]:
    """Give subscription clients empty state and Pi a filtered copy of its settings."""
    if desc.subscription:
        from myrmidon.server.install import client_entry, codex_server

        # Codex refuses to create its helper binaries beneath TMPDIR.
        state = runtime / "client"
        state.mkdir(mode=0o700, exist_ok=True)
        relay = json.loads(os.environ[RELAY_ENV])
        base = f"{relay['base']}/{desc.key}"
        if desc.key == "claude":
            return {desc.state_env: str(state), "ANTHROPIC_BASE_URL": base,
                    "CLAUDE_CODE_OAUTH_TOKEN": relay["token"]}
        # Codex asks before each MCP call and cancels it when nobody can answer. The server
        # holds every call to the mandate, and no tool of it approves one, so this session's
        # own config, and no other server or file, lets the calls through.
        (state / "config.toml").write_text(
            f"""model_provider = "myrmidon"
[model_providers.myrmidon]
name = "Myrmidon"
base_url = {json.dumps(base)}
env_key = "MYRMIDON_RELAY_TOKEN"
wire_api = "responses"
requires_openai_auth = false
supports_websockets = false

{codex_server(client_entry(desc))}
env_vars = ["{PORT_ENV}", "{TOKEN_ENV}"]
default_tools_approval_mode = "approve"
""")
        return {desc.state_env: str(state), "MYRMIDON_RELAY_TOKEN": relay["token"]}
    if not (desc.state_env and desc.state_dir):
        return {}
    source = desc.state_dir(Path(os.environ.get("HOME") or Path.home()))
    copy = runtime / "client"
    copy.mkdir(mode=0o700, exist_ok=True)
    if source.is_dir():
        for item in source.iterdir():
            if item.is_file() and item.name not in desc.state_withheld:
                shutil.copy2(item, copy / item.name)
    for name in desc.state_writes:
        written = copy / name
        if not written.exists():
            written.write_text("{}\n")
    return {desc.state_env: str(copy)}


def _found_engines(runtime: Path) -> tuple[Path, ...]:
    """The engine installs and data directories the session's server wrote beside its port."""
    try:
        return tuple(Path(p) for p in json.loads((runtime / "engines.json").read_text()))
    except (OSError, ValueError):
        return ()


def _release_of(binary: Path, manifest: str) -> Path | None:
    """The standalone release holding ``binary``, resolved: the directory whose ``manifest``
    names it as the entry point. Its helper programs lie beside it."""
    for parent in binary.parents if manifest else ():
        try:
            entry = json.loads((parent / manifest).read_text())["entrypoint"]
            if (parent / entry).resolve() == binary:
                return parent
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return None


def session_allowlist(cwd: Path, desc: ClientDescriptor, binary: str, runtime: Path,
                      ports: tuple[int, ...]):
    """What the confined client may reach: the system, its own install, the bridge's
    interpreter and file, the project directory, the project's studies (read, and each
    study's ``workspace/`` written), the engines the server found, the session's temporary
    and client directories, the person's ``[sandbox]`` roots, and the ports of the tool
    server, relay and any approval channel. Refuse roots containing credentials, the
    configuration or the harness package."""
    import sys

    import myrmidon
    from myrmidon.config import MyrmidonConfig, login_files
    from myrmidon.core.access import SessionPolicy
    from myrmidon.core.workspace import META_FILENAME, Workspace, of_project
    from myrmidon.execution.access import (
        allowlist,
        exposes,
        protected,
        python_reads,
        software_reads,
    )
    from myrmidon.execution.sandbox import SYSTEM, Allowlist
    from myrmidon.server.endpoints import secrets_path
    from myrmidon.server.install import bridge_path

    config = MyrmidonConfig.load()
    root = Path(config.studies_root).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    temp, state = runtime / "tmp", runtime / "client"
    temp.mkdir(mode=0o700, exist_ok=True)
    writable = state if desc.subscription else state / "sessions"
    writable.mkdir(mode=0o700, parents=True, exist_ok=True)
    listed = (tuple(Path(p).expanduser().resolve() for p in config.sandbox.read),
              tuple(Path(p).expanduser().resolve() for p in config.sandbox.write))
    logins = login_files() if desc.subscription else ()
    kept = protected(*logins) if logins else protected(secrets_path())
    for granted in (cwd, root, *listed[0], *listed[1]):
        if (held := exposes(granted, kept)) is not None:
            raise LaunchError(f"the session would be granted {granted}, which holds {held}: "
                              "start it from a project directory that does not, and list "
                              "no such directory under [sandbox]")
    found = [p for p in sorted(root.iterdir()) if (p / META_FILENAME).is_file()]
    own = [p for p in found if of_project(p, str(cwd))]

    def narrowest(wide: Path, narrow: Path) -> Path:
        return narrow if exposes(wide, kept) is not None else wide

    binary_path = Path(binary)
    install = ()
    if desc.subscription:
        # A lone executable owns no siblings. Only a package or release boundary identifies
        # supporting files reached through a link from the command directory.
        binary_path = binary_path.resolve()
        for parent in binary_path.parents:
            if (parent.match(f"node_modules/{desc.npm_package}")
                    and (parent / "package.json").is_file()):
                install = (narrowest(parent, binary_path),)
                break
        else:
            if release := _release_of(binary_path, desc.release_manifest):
                install = (narrowest(release, binary_path),)
    elif installed := shutil.which(desc.binary or ""):
        directory = Path(installed).parent
        install = (narrowest(directory.parent, directory),)
    software = software_reads(exclude=(binary_path,) if desc.subscription else ())
    # the startup file every shell the client starts sources (a site's module system), with
    # the tree it belongs to
    startup = Path(os.environ["BASH_ENV"]).resolve() if os.environ.get("BASH_ENV") else None
    tty = Path(os.ttyname(0)) if os.isatty(0) else None
    allow = SYSTEM | Allowlist(
        read=(*install, binary_path,
              *python_reads(Path(sys.executable)), *software, bridge_path(), cwd,
              *listed[0],
              *(Path(myrmidon.__file__).parent / f for f in desc.loads),
              *([narrowest(startup.parent.parent, startup)] if startup else []),
              # the engines' installs and data the session's server found (engines.json)
              *(p for p in _found_engines(runtime) if exposes(p, kept) is None),
              # the root itself when it is this project's alone, so a study made in the session
              # is read too
              *([root] if len(own) == len(found) else [])),
        # Fresh state is disposable. In Pi's copy keep settings and extensions read-only.
        write=(temp, writable, *(state / f for f in desc.state_writes), *listed[1],
               *([tty] if tty else [])),
        lock=(*(cwd / d for d in desc.lock_dirs), state),
        tcp=ports, sealed=logins)
    for study in own:
        Workspace.open(study).workspace_dir  # noqa: B018 — made before the kernel grants it
        allow |= allowlist(SessionPolicy(study=study.resolve(), project=cwd, studies=root,
                                         read=listed[0], write=listed[1], temp=temp, logins=logins))
    return allow


def client_environment(desc: ClientDescriptor, runtime: Path) -> dict[str, str]:
    """What a confined client's environment sets: its temporary directory, its state copy,
    and what its descriptor names (no compiled-code cache where the model writes)."""
    return {"TMPDIR": str(runtime / "tmp"), **_client_state(desc, runtime),
            **desc.confined_env}


def confine_session(cwd: Path, desc: ClientDescriptor, binary: str, runtime: Path,
                    ports: tuple[int, ...]) -> None:
    """Confine this process, about to become the client, to ``session_allowlist``; set the
    client's temporary directory and state copy. A kernel that cannot is a refusal that
    names what it lacks."""
    import time

    from myrmidon.execution.sandbox import SandboxUnavailable, confine

    deadline = time.monotonic() + SERVER_START_S  # the engines the server found, once found
    while not (runtime / "engines.json").exists() and time.monotonic() < deadline:
        time.sleep(0.1)
    allow = session_allowlist(cwd, desc, binary, runtime, ports)
    os.environ.update(client_environment(desc, runtime))
    try:
        confine(allow)
    except SandboxUnavailable as exc:
        raise LaunchError(str(exc)) from None


def destination(project: Path | None = None) -> str:
    """Where studies will land — the first thing a new user looks for and the last place
    they think to look, because it is not in the directory they are standing in. On a
    cluster that is deliberate: computation belongs on a filesystem
    the compute nodes can see, and the project holds only what the client reads. A
    project's own ``.myrmidon.toml`` is read first, as the server started there reads it."""
    import tomllib

    from myrmidon.config import MyrmidonConfig

    own = (project or Path.cwd()) / ".myrmidon.toml"
    try:
        stated = tomllib.loads(own.read_text()) if own.is_file() else {}
        if stated.get("studies_root"):
            return f"  workspaces  {stated['studies_root']}  (studies_root in {own})"
        root = MyrmidonConfig.load().studies_root
    except Exception:  # no config yet, or one that will not parse: `init` says so
        return "  workspaces  (not configured — run `myrmidon init`)"
    return f"  workspaces  {root}  (studies_root in the machine config)"


def status_lines(cwd: Path) -> list[str]:
    """What this project's study is doing — for the person, in their terminal.

    Reopening a session shows an empty screen: the session-start hook's output goes into
    the model's context, not onto the terminal, and the model says nothing until it is
    spoken to. So the launcher says it. Each pending job is polled, because
    the answer that matters after a break is whether the thing finished — the job store
    alone would still say RUNNING.

    Best effort: a status line is not worth failing a launch over.
    """
    lines = []
    try:
        from myrmidon.config import MyrmidonConfig
        from myrmidon.core.studies import active_workspace_path
        from myrmidon.core.tool import ToolContext
        from myrmidon.core.workspace import Workspace
        from myrmidon.execution.collect import pending_lines
        from myrmidon.server.mcp_server import build_backend

        config = MyrmidonConfig.load()
        lines.append(f"  backend     {config.backend}")
        path = active_workspace_path(Path(config.studies_root), cwd)
        if path is None:
            return lines
        ws = Workspace.open(path)
        ctx = ToolContext(config=config, workspace=ws, backend=build_backend(config))
        jobs = pending_lines(ctx)
    except Exception:
        return lines
    lines.append(f"  study       {ws.meta.get('name', ws.root.name)}  {ws.root}")
    lines += [f"  job         {line}" for line in jobs]
    if not jobs:
        lines.append("  jobs        none running or waiting to be collected")
    return lines


def startup_lines(cwd: Path, changed: list[tuple[str, str]], socket: str,
                  mode: str) -> list[str]:
    """What the launcher says before the client takes the terminal: what it changed in the
    project, where studies go, where the server listens, the sandbox, the study's state."""
    lines = []
    for path, what in changed:
        try:
            shown = Path(path).relative_to(cwd)
        except ValueError:
            shown = Path(path)
        lines.append(f"  {what:10s} {shown}")
    lines += [destination(), f"  server      outside the client, on {socket}",
              "  sandbox     enforce: the client reads and writes only what the session "
              "allows ([sandbox] in the machine config)" if mode == "enforce" else
              "  sandbox     OFF: the client runs unconfined ([sandbox] mode = \"off\"), "
              "recorded in the ledger"]
    return lines + status_lines(cwd)


def _exec(binary: str, argv: list[str], cwd: Path, lines: list[str]) -> None:
    import typer

    for line in lines:
        typer.echo(line)
    os.chdir(cwd)
    os.execv(binary, argv)
