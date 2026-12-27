"""Run one assignment in the installed Codex CLI, on the person's ChatGPT subscription.

    conductor ──► Codex.run(request, cancel)
      ├─ relay (this process) holds the login, checks and meters every model request
      └─ codex app-server (confined) ◄── JSON-RPC over stdio ──► this process
           ├─ item/tool/call ──► request.channel.call ──► the observation, whole
           └─ model request ──► relay ──► ChatGPT

The model is offered the role's tools and none of Codex's own.
"""

import json
import re
import secrets
import subprocess
import time
from contextlib import ExitStack
from dataclasses import replace
from itertools import count
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread

from myrmidon.errors import ConfigError
from myrmidon.orchestration.roles import ROLE_SECONDS, RoleRequest, RoleResult
from myrmidon.server.launch import LaunchError, client_binary
from myrmidon.server.relay import AssignmentMeter, Ceiling, Relay
from myrmidon.server.supervisor import (
    POLL_SECONDS,
    RuntimeScope,
    confined,
    revocation,
    stopped,
)

#: the release series whose experimental ``dynamicTools`` and ``environments`` are qualified
SERIES = "0.178"
#: a model's catalogue entry without the tools Codex would add for it
TOOLS_OFF = {"apply_patch_tool_type": None, "tool_mode": None, "supports_search_tool": False,
             "experimental_supported_tools": [], "shell_type": "disabled",
             "multi_agent_version": None}
CONFIG = """\
model_provider = "myrmidon"
model_catalog_json = {catalogue}
model_auto_compact_token_limit = 1000000000
web_search = "disabled"
sandbox_mode = "read-only"
approval_policy = "never"
project_doc_max_bytes = 0
include_apps_instructions = false
include_permissions_instructions = false
include_collaboration_mode_instructions = false
include_environment_context = false

[model_providers.myrmidon]
name = "Myrmidon"
base_url = {base}
env_key = "MYRMIDON_RELAY_TOKEN"
wire_api = "responses"
requires_openai_auth = false
supports_websockets = false
request_max_retries = 0
stream_max_retries = 0

[features]
shell_tool = false
unified_exec = false
view_image = false
apps = false
plugins = false
goals = false
sleep_tool = false
image_generation = false
hooks = false
memories = false
tool_suggest = false
browser_use = false
computer_use = false
in_app_browser = false
skill_mcp_dependency_install = false
workspace_dependencies = false
shell_snapshot = false
model_catalog_in_context = false
model_catalog_lookup = false
daemon_auto_start = false
daemon_updates = false

[skills]
include_instructions = false
[skills.bundled]
enabled = false
[agents]
enabled = false
[tools.experimental_request_user_input]
enabled = false
[history]
persistence = "none"
[analytics]
enabled = false
"""


def _ask(binary: Path, *args: str) -> str:
    """What the CLI prints, run in an empty home without the person's settings or login."""
    with TemporaryDirectory() as home:
        return subprocess.check_output([binary, *args], text=True, stderr=subprocess.DEVNULL,
                                       env={"HOME": home, "CODEX_HOME": home}, timeout=30)


def installed() -> tuple[Path, str]:
    """The native Codex binary of the qualified series and its version."""
    try:
        binary = Path(client_binary("codex")).resolve(strict=True)
        with binary.open("rb") as fh:
            native = fh.read(4) == b"\x7fELF"
        said = _ask(binary, "--version") if native else ""
    except (LaunchError, OSError, subprocess.SubprocessError):
        native = False
    if not native:
        raise ConfigError(f"Install the standalone Codex CLI {SERIES} release and put codex on "
                          "PATH, or set MYRMIDON_CODEX_BIN to its binary.")
    version = said.strip().removeprefix("codex-cli ")
    if not re.fullmatch(re.escape(SERIES) + r"\.\d+", version):
        raise ConfigError(f"Codex {version!r} is not supported as a role. Install a Codex "
                          f"{SERIES} release, or set MYRMIDON_CODEX_BIN to one.")
    return binary, version


def catalogue(binary: Path, model: str, effort: str) -> dict:
    """The release's own entry for ``model``, offering no tool and cutting no result."""
    entries = {m["slug"]: m for m in json.loads(_ask(binary, "debug", "models", "--bundled"))[
        "models"]}
    if model not in entries:
        raise ConfigError(f"This Codex release does not list the model {model!r}. It lists "
                          f"{', '.join(entries)}.")
    entry = entries[model]
    efforts = [level["effort"] for level in entry["supported_reasoning_levels"]]
    if effort not in efforts:
        raise ConfigError(f"{model} takes a reasoning effort of {', '.join(efforts)}, "
                          f"not {effort!r}.")
    return {"models": [{**entry, **TOOLS_OFF, "truncation_policy": {
        "mode": "tokens", "limit": entry["context_window"]}}]}


class _Conversation:
    """JSON-RPC lines with the app server. Its tool calls are answered while a reply is read."""

    def __init__(self, child: subprocess.Popen, call):
        self.child, self.call = child, call
        self.serial = count(1)

    def send(self, **message) -> None:
        self.child.stdin.write(json.dumps(message).encode() + b"\n")
        self.child.stdin.flush()

    def receive(self) -> dict:
        """The next response or notification."""
        while line := self.child.stdout.readline():
            message = json.loads(line)
            if "method" not in message or "id" not in message:
                return message
            if message["method"] == "item/tool/call":
                self.send(id=message["id"], result=self.call(**{
                    key: message["params"][key] for key in ("tool", "arguments")}))
            else:
                self.send(id=message["id"], error={
                    "code": -32601, "message": "Not available to this assignment."})
        raise EOFError

    def ask(self, method: str, **params) -> dict:
        serial = next(self.serial)
        self.send(id=serial, method=method, params=params)
        while (message := self.receive()).get("id") != serial:
            pass
        if "error" in message:
            raise RuntimeError(message["error"]["message"])
        return message["result"]


class Codex:
    """A ``Runner`` for one model of the subscription at one reasoning effort."""

    def __init__(self, model: str, effort: str = "medium"):
        self.model, self.effort = model, effort
        binary, self.version = installed()
        self.catalogue = catalogue(binary, model, effort)
        self.argv = [str(binary), "app-server", "--listen", "stdio://"]
        self.runtime: tuple[Path, ...] = ()

    def run(self, request: RoleRequest, cancel: Event) -> RoleResult:
        request = replace(request, model_route=self.model)
        meter = AssignmentMeter(request, request.journal, cancel, effort=self.effort)
        token = secrets.token_urlsafe()
        relay = Relay({}, {}, token, "", Ceiling(0, 0), meter=meter)
        try:
            relay.use_subscription("codex")
        except ValueError as exc:
            return stopped(request, meter, str(exc))
        stop = revocation(relay, meter)
        ending, talk = {"status": "", "error": None}, None
        try:
            with ExitStack() as stack:
                server = stack.enter_context(relay.serve())
                Thread(target=server.serve_forever, args=(POLL_SECONDS,), daemon=True).start()
                stack.callback(server.shutdown)
                port = server.server_address[1]
                work = request.runtime_dir / "work"
                files = {"models.json": json.dumps(self.catalogue), "config.toml": CONFIG.format(
                    catalogue=json.dumps(str(work / "models.json")),
                    base=json.dumps(f"http://127.0.0.1:{port}/codex"))}
                env = {"CODEX_HOME": str(work), "MYRMIDON_RELAY_TOKEN": token}
                child = stack.enter_context(confined(
                    request, self.argv, self.runtime, stop, files=files, env=env, tcp=(port,)))
                talk = Thread(target=self._converse, daemon=True,
                              args=(child, request, meter, cancel, str(work), ending))
                talk.start()
                until = time.monotonic() + ROLE_SECONDS
                while talk.is_alive() and not cancel.is_set() and time.monotonic() < until:
                    talk.join(POLL_SECONDS)
                if talk.is_alive() and not cancel.is_set():
                    ending = {"status": "timeout", "error": None}
        except RuntimeScope:
            ending = {"status": "runtime_scope", "error": None}
        except (OSError, subprocess.SubprocessError) as exc:
            ending = {"status": "launch", "error": type(exc).__name__}
        finally:
            stop()
            if talk and talk.ident:
                talk.join(stop())
        if meter.failure:
            ending = {"status": meter.failure, "error": None}
        elif cancel.is_set():
            ending = {"status": "INTERRUPTED", "error": None}
        return stopped(request, meter, **ending) or RoleResult(
            "completed", "", meter.final_text, dict(meter.usage), request.assignment_id)

    def _converse(self, child, request, meter, cancel, cwd, ending) -> None:
        """Hold the one turn of the assignment, and state in ``ending`` why it has no answer."""

        def call(tool: str, arguments: dict) -> dict:
            if meter.closed or cancel.is_set():
                raise EOFError
            result = request.channel.call(tool, arguments)
            return {"success": result.ok, "contentItems": [
                {"type": "inputText", "text": result.model_dump_json()}]}

        talk = _Conversation(child, call)
        try:
            talk.ask("initialize", capabilities={"experimentalApi": True}, clientInfo={
                "name": "myrmidon", "title": "Myrmidon", "version": "1"})
            talk.send(method="initialized")
            tools = [{"type": "function", "name": f["name"], "description": f["description"],
                      "inputSchema": f["parameters"]}
                     for f in (tool["function"] for tool in request.tools)]
            thread = talk.ask("thread/start", model=self.model, cwd=cwd, dynamicTools=tools,
                              baseInstructions=request.instructions, environments=[],
                              ephemeral=True)["thread"]["id"]
            _, *images = meter.opening[1]["content"]
            talk.ask("turn/start", threadId=thread, effort=self.effort, input=[
                {"type": "text", "text": request.task},
                *({"type": "image", "url": part["image_url"]["url"]} for part in images)])
            while (event := talk.receive()).get("method") != "turn/completed":
                pass
            turn = event["params"]["turn"]
            # The relay settles a call before Codex reads its end, so the usage is final here.
            if turn["status"] != "completed" or meter.final_text is None:
                ending.update(status="codex_turn", error=(turn.get("error") or {}).get(
                    "message") or "Codex ended its turn without an answer.")
        except (EOFError, OSError):
            ending.update(status="exit", error="Codex ended before its turn did.")
        except RuntimeError as exc:
            ending.update(status="codex_request", error=str(exc))
        except (ValueError, KeyError, TypeError):
            ending.update(status="protocol")
        except Exception as exc:
            ending.update(status=f"supervisor: {type(exc).__name__}")
