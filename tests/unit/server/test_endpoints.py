"""Named model endpoints: several servers side by side, chosen per run, and a key that is
handed to the model call and to nothing else."""


import os

import pytest
from typer.testing import CliRunner

from myrmidon.cli import app
from myrmidon.server.endpoints import ANTHROPIC_API_VERSION, EndpointError, load_endpoints

KEY = "sk-test-0123456789-must-never-be-written"
TOML = """
[endpoints.site-a]
api_base = "https://site-a.example/v1/"
key_env = "SITE_A_KEY"

[endpoints.site-b]
api_base = "https://site-b.example/v1"
key_env = "SITE_B_KEY"
context_window = 262144
vision = false
"""


@pytest.fixture
def endpoints_file(tmp_path, monkeypatch):
    path = tmp_path / "endpoints.toml"
    path.write_text(TOML)
    monkeypatch.setenv("MYRMIDON_ENDPOINTS", str(path))
    return path



@pytest.mark.parametrize("env_value,expected", [(None, KEY), ("shell-key", "shell-key")])
def test_named_endpoint_resolves_key_without_exporting_it(
        endpoints_file, monkeypatch, env_value, expected):
    from myrmidon.server import endpoints

    monkeypatch.delenv("SITE_A_KEY", raising=False)
    if env_value is not None:
        monkeypatch.setenv("SITE_A_KEY", env_value)
    monkeypatch.setattr(endpoints, "load_secrets", lambda: {"SITE_A_KEY": KEY})
    endpoint = load_endpoints(endpoints_file)["site-a"]

    assert endpoint.call_kwargs() == {"api_base": endpoint.api_base, "api_key": expected}
    assert os.environ.get("SITE_A_KEY") == env_value
    assert KEY not in str(endpoint.record())

# (the endpoint name, the endpoint table, the refusal)
BAD_ENDPOINTS = [
    ("x", 'api_base = "https://x/v1"\nkey_env = "X"\napi_key = "sk-1"',
     "belongs in the environment"),
    ("x", 'api_base = "https://x/v1"\nkey_env = "sk-abc def"', "names an environment variable"),
    ("x", 'api_base = "x.example"\nkey_env = "X"', "http"),
    pytest.param("none", 'api_base = "https://x/v1"\nkey_env = "X"', "reserved",
                 id="direct-provider-name"),
]


@pytest.mark.parametrize("name,body,refusal", BAD_ENDPOINTS)
def test_invalid_endpoint_definitions_are_refused(tmp_path, name, body, refusal):
    path = tmp_path / "e.toml"
    path.write_text(f"[endpoints.{name}]\n{body}\n")
    with pytest.raises(EndpointError, match=refusal):
        load_endpoints(path)


class _Resp:
    def __init__(self, data, status=200):
        self._data, self.status_code = data, status

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self):
        return self._data


def test_the_endpoints_command_says_set_or_not_and_never_the_key(endpoints_file,
                                                                monkeypatch):
    monkeypatch.setenv("SITE_A_KEY", KEY)
    monkeypatch.delenv("SITE_B_KEY", raising=False)
    out = CliRunner().invoke(app, ["endpoints"]).output
    assert "site-a" in out and "$SITE_A_KEY set" in out and "$SITE_B_KEY NOT SET" in out
    assert KEY not in out


def test_an_endpoint_written_by_setup_keeps_the_others_context(endpoints_file):
    """`setup` rewrites endpoints.toml from what it holds: a context set by hand survives."""
    from myrmidon.server.endpoints import write_endpoint

    assert write_endpoint("site-c", "https://site-c.example/v1", "SITE_C_KEY",
                          endpoints_file) == "updated"
    assert write_endpoint("site-b", "https://site-b.example/v1", "SITE_B_KEY",
                          endpoints_file) == "unchanged"
    endpoints = load_endpoints(endpoints_file)
    assert endpoints["site-b"].context_window == 262144 and "site-c" in endpoints


def test_endpoint_vision_flag_defaults_true_and_parses_false(endpoints_file):
    # a client strips a figure from a request to a text-only endpoint's models
    loaded = load_endpoints(endpoints_file)
    assert (loaded["site-a"].vision, loaded["site-b"].vision) == (True, False)


BEARER = {"Authorization": f"Bearer {KEY}"}
X_API_KEY = {"x-api-key": KEY, "anthropic-version": ANTHROPIC_API_VERSION}
# (the base URL, the api its entry states, the dialect it speaks, where its models are
# listed, the headers that carry its key)
DIALECTS = [
    ("https://api.anthropic.com/v1", "", "anthropic-messages",
     "https://api.anthropic.com/v1/models", X_API_KEY),
    ("https://api.anthropic.com", "", "anthropic-messages",
     "https://api.anthropic.com/v1/models", X_API_KEY),
    ("https://api.anthropic.com/v1", 'api = "openai-completions"', "openai-completions",
     "https://api.anthropic.com/v1/models", BEARER),
    ("https://proxy.example/anthropic", 'api = "anthropic-messages"', "anthropic-messages",
     "https://proxy.example/anthropic/v1/models", X_API_KEY),
    ("https://site-a.example/v1", "", "openai-completions",
     "https://site-a.example/v1/models", BEARER),
]


@pytest.mark.parametrize("api_base,stated,api,models_url,headers", DIALECTS)
def test_an_endpoint_speaks_the_dialect_its_entry_states_else_its_hosts(
        tmp_path, monkeypatch, api_base, stated, api, models_url, headers):
    """The dialect and a text-only flag set by hand outlive the file's rewrite; the models are
    listed where, and with the credential, the dialect says."""
    import httpx

    from myrmidon.server.endpoints import list_models, write_endpoint

    path = tmp_path / "endpoints.toml"
    path.write_text(f'[endpoints.ep]\napi_base = "{api_base}"\nkey_env = "EP_KEY"\n'
                    f"{stated}\nvision = false\n")
    monkeypatch.setenv("EP_KEY", KEY)
    write_endpoint("other", "https://other.example/v1", "OTHER_KEY", path)
    ep = load_endpoints(path)["ep"]
    seen: list[tuple[str, dict]] = []
    monkeypatch.setattr(httpx, "get", lambda url, timeout, headers: (
        seen.append((url, headers)) or _Resp({"data": [{"id": "m1"}]})))
    list_models(ep)
    assert (ep.api, ep.vision, write_endpoint("ep", api_base, "EP_KEY", path), seen) == (
        api, False, "unchanged", [(models_url, headers)])
