"""What the launcher grants the confined client: nothing that holds the secrets, the
person's configuration or the harness's package."""

from __future__ import annotations

import sys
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
    import json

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
    import errno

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
    import errno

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
