"""The person's acts reach the session's server on a channel of their own, with the
session's secret: the approval is bound to the digest shown and to a challenge used once;
the model's shell, which holds no secret, is refused."""

from __future__ import annotations

import json
import os

from myrmidon.server.launch import PERSON_FD_ENV, hand_over
from myrmidon.server.mcp_server import (
    APPROVAL_CHALLENGE_UNKNOWN,
    APPROVAL_DIGEST_NOT_SHOWN,
    APPROVAL_NOT_PERSON,
    PersonChannel,
)

SECRET, DIGEST = "the-session-secret", "d" * 64


class Harness:
    """The harness commands the channel runs, answered as the CLI answers them: the
    approval view names the mandate's digest; every command run is kept."""

    def __init__(self):
        self.ran: list[list[str]] = []

    def __call__(self, argv: list[str]) -> tuple[int, str, str]:
        self.ran.append(argv)
        if "--show" in argv:
            return 0, json.dumps({"digest": DIGEST, "study": "/s"}), ""
        return 0, json.dumps({"event": "ev-1", "approver": "researcher", "summary": "ok"}), ""


def test_an_approval_is_recorded_for_the_study_the_view_showed():
    harness = Harness()
    channel = PersonChannel(SECRET, harness)
    shown = channel.handle({"secret": SECRET, "act": "approval"})
    channel.handle({"secret": SECRET, "act": "approve", "study": "/elsewhere", "digest": DIGEST,
                    "challenge": shown["challenge"]})
    assert harness.ran[-1][1:3] == ["--study", "/s"]


def _approved(channel: PersonChannel, **change) -> dict:
    shown = channel.handle({"secret": SECRET, "act": "approval"})
    return channel.handle({"secret": SECRET, "act": "approve", "study": "/s", "digest": DIGEST,
                           "challenge": shown["challenge"], **change})


def test_an_approval_with_the_session_secret_is_recorded():
    harness = Harness()
    assert _approved(PersonChannel(SECRET, harness))["ok"]
    assert harness.ran[-1][:6] == ["approve", "--study", "/s", "--digest", DIGEST, "--yes"]


def test_an_approval_without_the_secret_is_refused():
    harness = Harness()
    channel = PersonChannel(SECRET, harness)
    refused = channel.handle({"secret": "", "act": "approve", "study": "/s", "digest": DIGEST})
    assert (refused["code"], harness.ran) == (APPROVAL_NOT_PERSON, [])


def test_a_replayed_challenge_is_refused():
    channel = PersonChannel(SECRET, Harness())
    shown = channel.handle({"secret": SECRET, "act": "approval"})
    yes = {"secret": SECRET, "act": "approve", "study": "/s", "digest": DIGEST,
           "challenge": shown["challenge"]}
    first, again = channel.handle(yes), channel.handle(yes)
    assert (first["ok"], again["code"]) == (True, APPROVAL_CHALLENGE_UNKNOWN)


def test_an_approval_names_one_digest_and_no_other():
    assert _approved(PersonChannel(SECRET, Harness()), digest="e" * 64)["code"] == \
        APPROVAL_DIGEST_NOT_SHOWN


def test_a_view_outside_the_persons_views_is_refused():
    harness = Harness()
    refused = PersonChannel(SECRET, harness).handle(
        {"secret": SECRET, "act": "view", "argv": ["call", "stage_run"]})
    assert (refused["ok"], harness.ran) == (False, [])


def test_the_secret_is_in_no_environment_file_or_inherited_descriptor(tmp_path):
    (tmp_path / "person.port").write_text("4321")  # as the session's server writes it
    env = hand_over(SECRET, tmp_path)
    fd = int(env[PERSON_FD_ENV])
    read_once = (os.read(fd, 1024), os.read(fd, 1024))
    os.close(fd)
    files = [p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()]
    assert (SECRET in json.dumps(env), read_once, any(SECRET.encode() in f for f in files)) == (
        False, (SECRET.encode(), b""), False)
