"""Named model endpoints: several servers side by side, chosen per run, and a key that is
handed to the model call and to nothing else."""


import pytest
from typer.testing import CliRunner

from myrmidon.cli import app
from myrmidon.server.endpoints import EndpointError, load_endpoints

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


# (the endpoint table, the refusal). A secret never sits in the config file.
BAD_ENDPOINTS = [
    ('api_base = "https://x/v1"\nkey_env = "X"\napi_key = "sk-1"', "belongs in the environment"),
    ('api_base = "https://x/v1"\nkey_env = "sk-abc def"', "names an environment variable"),
    ('api_base = "x.example"\nkey_env = "X"', "http"),
]


@pytest.mark.parametrize("body,refusal", BAD_ENDPOINTS)
def test_a_key_written_into_the_file_is_refused(tmp_path, body, refusal):
    path = tmp_path / "e.toml"
    path.write_text(f"[endpoints.x]\n{body}\n")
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
