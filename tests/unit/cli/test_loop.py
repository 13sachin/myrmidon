"""`myrmidon approve`: the researcher reads the mandate and signs the digest they read."""

import json

import pytest
from typer.testing import CliRunner

from myrmidon.cli import app
from myrmidon.client_registry import REGISTRY as CLIENTS
from myrmidon.core import mandate as mandates
from myrmidon.core.tool import REGISTRY


def _approve(*args):
    return CliRunner().invoke(app, ["approve", *args])


@pytest.fixture
def written(ws_ctx, cli_env, monkeypatch):
    """A mandate written in the study, and a terminal that is no agent's shell."""
    for desc in CLIENTS.values():  # the command refuses inside an agent's shell
        if desc.nested_env:
            monkeypatch.delenv(desc.nested_env, raising=False)
    (ws_ctx.workspace.stage("input") / "conf.gro").write_text("acetone in water\n")
    obs = REGISTRY.call("mandate_write", ws_ctx, {
        "question": "Equilibrate the box", "ceiling_core_h": 10.0,
        "system_files": [{"path": "01_input/conf.gro", "kind": "structure"}]})
    return obs, ws_ctx.workspace


def test_the_mandate_is_shown_with_the_digest_a_signature_names(written):
    obs, ws = written
    view = json.loads(_approve("--show", "--json", "--study", str(ws.root)).output)
    assert (view["kind"], view["digest"], view["blocked"]) == ("mandate", obs.digest, "")


# (whether the detail is asked, whether the text holds the full digest, the recovery terms
# and the system's files): the researcher reads the system, the stages and the receipt; the
# model and an auditor read the files, the recovery terms and the full digest
@pytest.mark.parametrize("detail", [False, True])
def test_the_detail_shows_the_files_the_recovery_terms_and_the_full_digest(written, detail):
    obs, ws = written
    text = json.loads(_approve("--show", "--json", *(["--detail"] if detail else []),
                               "--study", str(ws.root)).output)["text"]
    files = mandates.read_mandate(ws).system.files
    assert (obs.digest in text, "RECOVERY" in text, {f.path in text for f in files}) == (
        detail, detail, {detail})


def test_a_signature_on_another_digest_records_no_approval(written):
    _, ws = written
    stale = _approve("--yes", "--study", str(ws.root), "--digest", "0" * 12)
    assert (stale.exit_code, mandates.approvals(ws)) == (1, [])


def test_a_mandate_file_that_does_not_parse_is_not_shown(written):
    _, ws = written
    file = ws.root / mandates.MANDATE_FILE
    file.write_text(file.read_text() + "added_by_hand: 1\n")  # a field the file does not define
    assert _approve("--show", "--study", str(ws.root)).exit_code == 1


def test_a_signature_on_the_digest_read_records_the_approval(written):
    obs, ws = written
    signed = _approve("--yes", "--study", str(ws.root), "--digest", obs.digest[:12], "--json")
    (approval,) = mandates.approvals(ws)
    assert (signed.exit_code, approval.digest, approval.event_id) == (
        0, obs.digest, json.loads(signed.output)["event"])
