"""What the launcher grants the confined client: nothing that holds the secrets, the
person's configuration or the harness's package."""

from __future__ import annotations

import errno
import json
import sys
import tomllib
from pathlib import Path

import pytest
from tests.unit.execution.test_sandbox import confined, kernel

from myrmidon.client_registry import get
from myrmidon.execution.access import exposes
from myrmidon.server.install import init_project
from myrmidon.server.launch import LaunchError, session_allowlist


def _grants(project: Path, runtime: Path):
    runtime.mkdir(exist_ok=True)
    return session_allowlist(project, get("pi"), sys.executable, runtime, (1,))


def test_the_clients_grants_expose_no_protected_path(cli_env, tmp_path, monkeypatch):
    project = tmp_path / "project"
    project.mkdir()
    init_project(project, ("pi",), studies_root=str(cli_env))
    monkeypatch.chdir(project)
    allow = _grants(project, tmp_path / "runtime")
    assert [p for p in (*allow.read, *allow.write, *allow.lock) if exposes(p)] == []


def test_a_project_holding_the_configuration_is_refused_by_name(cli_env, tmp_path,
                                                                monkeypatch):
    monkeypatch.chdir(tmp_path)  # the test's config file lives here
    with pytest.raises(LaunchError) as refused:
        _grants(tmp_path, tmp_path / "runtime")
    assert str(tmp_path) in str(refused.value)


def test_a_confined_client_keeps_no_compiled_code_where_the_model_writes(tmp_path):
    from myrmidon.server.launch import client_environment

    assert client_environment(get("pi"), tmp_path)["JITI_FS_CACHE"] == "false"


def test_the_engines_the_server_found_are_read_and_none_that_holds_the_configuration(
        cli_env, tmp_path, monkeypatch):
    project, engine = tmp_path / "project", tmp_path / "engines" / "gromacs"
    project.mkdir()
    engine.mkdir(parents=True)
    init_project(project, ("pi",), studies_root=str(cli_env))
    monkeypatch.chdir(project)
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    (runtime / "engines.json").write_text(json.dumps([str(engine), str(tmp_path)]))
    allow = _grants(project, runtime)
    assert (engine in allow.read, tmp_path in allow.read) == (True, False)


@kernel
def test_client_cannot_read_a_projects_sealed_files(cli_env, tmp_path, monkeypatch):
    from myrmidon.core.workspace import Workspace

    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.chdir(project)
    ws = Workspace.create(cli_env / "study", "study", origin=project)
    held = project / "held"
    held.write_text("hidden")
    ws.restrict_access((held.name,), blinded=False)
    work = ws.root / "work"
    work.write_text("available")
    allow = _grants(project, tmp_path / "runtime")
    assert confined(tmp_path, allow, f"print(json.dumps([attempt(lambda: open(p).read()) "
                    f"for p in ({str(held)!r}, {str(work)!r})]))") == [errno.EACCES, 0]


@pytest.mark.parametrize(("client", "variable", "filename"), [
    ("codex", "CODEX_HOME", "auth.json"),
    ("claude", "CLAUDE_CONFIG_DIR", ".credentials.json"),
])
def test_a_project_containing_a_login_is_refused(
        cli_env, tmp_path, monkeypatch, client, variable, filename):
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.setenv(variable, str(project))
    (project / filename).write_text("private")
    (tmp_path / "runtime").mkdir()
    with pytest.raises(LaunchError):
        session_allowlist(project, get(client), sys.executable, tmp_path / "runtime", (1,))


@kernel
@pytest.mark.parametrize("client,source,prefix_readable", [
    ("claude", "link", False), ("codex", "link", False), ("codex", "direct", False),
    ("codex", "override", False), ("pi", "link", True), ("pi", "override", False),
    ("hermes", "override", False), ("goose", "override", False), ("qwen", "override", False),
])
def test_standalone_binary_grants_no_siblings(
        cli_env, tmp_path, monkeypatch, client, source, prefix_readable):
    from myrmidon.server.launch import client_binary

    desc = get(client)
    project = tmp_path / "project"
    project.mkdir()
    target = tmp_path / "downloads" / client
    target.parent.mkdir()
    target.write_text("executable")
    target.chmod(0o700)
    private = target.with_name("unrelated")
    private.write_text("private")
    prefix = tmp_path / "prefix"
    (prefix / "bin").mkdir(parents=True)
    resource = prefix / "resource"
    resource.write_text("installed")
    link = prefix / "bin" / client
    link.symlink_to(target)
    path, override = {"direct": (target.parent, ""), "link": (link.parent, ""),
                      "override": (tmp_path / "no-engines", str(link))}[source]
    monkeypatch.setenv("PATH", str(path))
    monkeypatch.setenv(desc.bin_env, override)
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    binary = client_binary(desc)
    allow = session_allowlist(project, desc, binary, runtime, (1,))
    paths = [binary, str(private), str(resource)]
    found = confined(tmp_path, allow, f"print(json.dumps([attempt(lambda: open(p).read()) "
                     f"for p in {paths!r}]))")
    assert found == [0, errno.EACCES, 0 if prefix_readable else errno.EACCES]


@kernel
@pytest.mark.parametrize("install,marker,entrypoint,login_in,host", [
    ("release/1.0", "codex-package.json", "bin/codex", "", 0),
    ("release/1.0", "codex-package.json", "bin/another", "", errno.EACCES),
    ("release/1.0", "codex-package.json", "bin/codex", "release/1.0", errno.EACCES),
    ("node_modules/@openai/codex", "package.json", None, "", 0),
])
def test_a_codex_install_is_read_whole_and_its_state_is_not(
        cli_env, tmp_path, monkeypatch, install, marker, entrypoint, login_in, host):
    """The release directory lies inside Codex's state directory, beside the login."""
    from myrmidon.server.launch import client_binary

    home = tmp_path / "codex-home"
    release = home / install
    (release / "bin").mkdir(parents=True)
    (home / "sessions").mkdir()
    binary, helper = release / "bin" / "codex", release / "bin" / "codex-code-mode-host"
    login = home / login_in / "auth.json"
    private = [login, home / "config.toml", home / "sessions" / "log"]
    for path in (binary, helper, *private):
        path.write_text("text")
    binary.chmod(0o700)
    (release / marker).write_text(json.dumps({"entrypoint": entrypoint}))
    current, commands = home / "current", tmp_path / "commands"
    current.symlink_to(release)
    commands.mkdir()
    (commands / "codex").symlink_to(current / "bin" / "codex")
    linked = tmp_path / "linked-home"
    linked.symlink_to(home)
    monkeypatch.setenv("CODEX_HOME", str(linked / login_in))
    monkeypatch.setenv("PATH", str(commands))
    monkeypatch.delenv("MYRMIDON_CODEX_BIN", raising=False)
    project, runtime = tmp_path / "project", tmp_path / "runtime"
    project.mkdir()
    runtime.mkdir()
    desc = get("codex")
    allow = session_allowlist(project, desc, client_binary(desc), runtime, (1,))
    paths = [str(p) for p in (commands / "codex", helper, *private, linked / "config.toml")]
    found = confined(tmp_path, allow, f"print(json.dumps([[attempt(lambda: open(p).read()) "
                     f"for p in {paths!r}], attempt(lambda: open({str(helper)!r}, 'a'))]))")
    assert found == [[0, host, *[errno.EACCES] * 4], errno.EACCES]


def test_only_the_private_codex_config_approves_the_servers_tools(tmp_path, monkeypatch):
    from myrmidon.server.install import show
    from myrmidon.server.launch import RELAY_ENV, client_environment

    monkeypatch.setenv(RELAY_ENV, json.dumps({"base": "http://127.0.0.1:1", "token": "t"}))
    state = Path(client_environment(get("codex"), tmp_path)["CODEX_HOME"])
    config = tomllib.loads((state / "config.toml").read_text())
    server = config["mcp_servers"].pop("myrmidon")
    assert server["default_tools_approval_mode"] == "approve"
    assert server["tool_timeout_sec"] == get("pi").entry_extra["timeout"]
    assert config["mcp_servers"] == {} and "approval_policy" not in config
    pasted = tomllib.loads(show("codex"))["mcp_servers"]["myrmidon"]
    assert "default_tools_approval_mode" not in pasted
    assert pasted["tool_timeout_sec"] == server["tool_timeout_sec"]
    # The server takes seconds to start: Codex waits for it rather than send a turn without it.
    for entry in (server, pasted):
        assert entry["required"] is True and entry["startup_timeout_sec"] == 60
