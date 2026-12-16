"""Launch a fake subscription client under real confinement and join the MCP server."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest
from tests.unit.execution.test_sandbox import kernel

_CLIENT = r'''
import errno, json, os, socket, subprocess, sys, tomllib
from http.client import HTTPConnection
from pathlib import Path

env = os.environ
relay = json.loads(env["MYRMIDON_RELAY"])
client = Path(sys.argv[0]).name
assert Path(__file__).resolve().with_name("resource").read_text() == "installed"
assert "MYRMIDON_PERSON_FD" not in env and "MYRMIDON_PERSON_PORT" not in env
assert "fixture-login" not in str(env) + str(sys.argv)
if client == "codex":
    state = Path(env["CODEX_HOME"])
    config = tomllib.loads((state / "config.toml").read_text())
    provider = config["model_providers"][config["model_provider"]]
    assert provider["wire_api"] == "responses"
    assert provider["base_url"] == relay["base"] + "/codex"
    assert env[provider["env_key"]] == relay["token"]
    entry = config["mcp_servers"]["myrmidon"]
    bridge_env = {name: env[name] for name in entry["env_vars"]}
else:
    state = Path(env["CLAUDE_CONFIG_DIR"])
    assert env["ANTHROPIC_BASE_URL"] == relay["base"] + "/claude"
    assert env["CLAUDE_CODE_OAUTH_TOKEN"] == relay["token"]
    entry = json.loads(Path(".mcp.json").read_text())["mcpServers"]["myrmidon"]
    bridge_env = env
assert not state.is_relative_to(Path(env["TMPDIR"]))
assert not (state / "auth.json").exists()
assert not (state / ".credentials.json").exists()
for root in (state, Path(env["TMPDIR"])):
    locked = root / "session"
    locked.mkdir()
    (locked / "history").write_text("ok")
    (locked / "outside").symlink_to(Path.cwd())
    locked.chmod(0)
for path in ("secrets.env", "codex/auth.json", "claude/.credentials.json"):
    try:
        (Path(env["HOME"]) / path).read_bytes()
    except PermissionError:
        continue
    raise AssertionError(path)
try:
    Path(__file__).resolve().with_name("resource").write_text("changed")
except PermissionError:
    pass
else:
    raise AssertionError("writable install")
with socket.socket() as sock:
    assert sock.connect_ex(("127.0.0.1", 1)) == errno.EACCES
connection = HTTPConnection(relay["base"].removeprefix("http://"), timeout=5)
connection.request("POST", "/_ceiling", "{}", {"X-Myrmidon-Person": relay["token"]})
assert connection.getresponse().status == 403
connection.close()
with subprocess.Popen([entry["command"], *entry["args"]], env=bridge_env,
                      stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as bridge:
    def send(**request):
        print(json.dumps({"jsonrpc": "2.0", **request}), file=bridge.stdin, flush=True)
    send(method="initialize", id=1, params={"protocolVersion": "test", "capabilities": {},
                                           "clientInfo": {"name": "fake", "version": "1"}})
    assert "result" in json.loads(bridge.stdout.readline())
    send(method="notifications/initialized")
    send(method="tools/list", id=2)
    tools = json.loads(bridge.stdout.readline())["result"]["tools"]
    names = {tool["name"] for tool in tools}
    assert "study_open" in names and "approve" not in names
    bridge.stdin.close()
print(json.dumps([sys.argv[1:], str(state)]))
'''


@kernel
@pytest.mark.parametrize(("client", "args", "expected"), [
    ("claude", [], []),
    ("codex", [], ["--no-daemon"]),
    ("claude", ["--headless", "question"], ["--strict-mcp-config", "--mcp-config",
        ".mcp.json", "--allowedTools", "mcp__myrmidon", "--print", "question"]),
    ("codex", ["--headless", "question"], ["exec", "--skip-git-repo-check", "question"]),
])
def test_confined_subscription_client(cli_env, tmp_path, client, args, expected):
    project = tmp_path / "project"
    project.mkdir()
    mode = project.stat().st_mode
    package = {"claude": "@anthropic-ai/claude-code", "codex": "@openai/codex"}[client]
    install = tmp_path / "node_modules" / package
    target = install / "bin" / client
    target.parent.mkdir(parents=True)
    (install / "package.json").write_text(json.dumps({"name": package}))
    target.write_text(f"#!{sys.executable} -I\n" + _CLIENT)
    target.chmod(0o700)
    target.with_name("resource").write_text("installed")
    (tmp_path / "no-engines" / client).symlink_to(target)
    for name in ("codex", "claude"):
        (tmp_path / name).mkdir()
    (tmp_path / "codex/auth.json").write_text(json.dumps({
        "tokens": {"access_token": "fixture-login", "refresh_token": "fixture-login"}}))
    (tmp_path / "claude/.credentials.json").write_text("fixture-login")
    (tmp_path / "secrets.env").write_text("export CLAUDE_CODE_OAUTH_TOKEN=fixture-login\n")
    env = {k: os.environ[k] for k in ("MYRMIDON_CONFIG", "PATH")}
    env.update(HOME=str(tmp_path), CODEX_HOME=str(tmp_path / "codex"),
               CLAUDE_CONFIG_DIR=str(tmp_path / "claude"), XDG_RUNTIME_DIR=str(tmp_path),
               PYTHONPATH=str(Path(__file__).resolve().parents[2] / "src"))
    for name in ("CLAUDE_CODE_OAUTH_TOKEN", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_API_KEY",
                 "OPENAI_API_KEY", "CODEX_API_KEY", "CODEX_ACCESS_TOKEN"):
        env[name] = "fixture-login"
    result = subprocess.run([sys.executable, "-m", "myrmidon.cli", "client",
                             "--client", client, *args], env=env, cwd=project,
                            capture_output=True, text=True, timeout=90)
    assert result.returncode == 0, (result.stderr, result.stdout)
    launched, state = json.loads(result.stdout.splitlines()[-1])
    assert launched == expected
    deadline = time.monotonic() + 5
    disposable = (Path(state), Path(state).with_name("tmp"))
    while any(p.exists() for p in disposable) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert [p for p in disposable if p.exists()] == []
    assert project.stat().st_mode == mode
