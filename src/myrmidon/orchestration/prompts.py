"""Unattended role instructions and verified images for a study opening."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

from myrmidon.core.access import SessionPolicy, authorize, require_unsealed
from myrmidon.core.tool import Refused
from myrmidon.core.validation import Precondition

_GUIDANCE = Path(__file__).parents[1] / "server"

#: Said by both native preambles: what driving the registry means, and what not to supply.
_REGISTRY = (
    "every tool call goes straight to the harness registry, so the gates and the "
    "provenance ledger apply to you exactly as they do to a person typing `myrmidon call`."
)
_NO_ESTIMATES = ("Do not estimate, recall or infer a quantity an engine or a tool should "
                 "have computed.")

#: The unattended preamble to the shared guidance.
LOOP_PREAMBLE = f"""\
You are a molecular-simulation research agent. You are driving myrmidon yourself: {_REGISTRY}

One thing is true of you that is not true of a session with a person watching: \
**nobody is at the keyboard.** A finding that is the researcher's to accept — spend outside \
an approved mandate, a value they decided set otherwise — cannot be accepted here. When one blocks \
the work, stop and report what it was and what it would cost — that is a correct answer, \
not a failure. {_NO_ESTIMATES}

Work step by step, verify each stage from the observations, and finish with a concise \
report of what was done and what was measured.

The rules below are the same ones a session with a person is given.
"""


def default_system_prompt() -> str:
    """Read the same guidance the installer supplies, with the unattended preamble."""
    guidance = (_GUIDANCE / "guidance.md").read_text().strip()
    return f"{LOOP_PREAMBLE}\n{guidance}\n"


def role_instructions(role: str) -> str:
    """What a conducted role is told at the start of its session, on every harness: the
    laboratory and how work flows in it, then the role's own part."""
    text = (_GUIDANCE / "orientation.md").read_text()
    parts = dict(re.findall(r"^# (\w+)\n+(.*?)(?=^# |\Z)", text, re.M | re.S))
    return f"{parts['Laboratory'].strip()}\n\n{parts[role.capitalize()].strip()}\n"


#: the image media types a request carries, each with the bytes a file of it starts with: a
#: raster image a model's server reads as pixels. A vector drawing is text to it, so none is
#: sent as an image
IMAGE_SIGNATURES = {"image/png": b"\x89PNG\r\n\x1a\n"}
#: the largest image one request carries, in bytes
MAX_ATTACHMENT_BYTES = 5 * 1024 * 1024


def read_attachment(ctx, part: dict) -> bytes:
    """The content of the image ``part`` refers to (``transcript.image_part``), when the
    session may read the file, it is an image of the stated type within the size a request
    carries, and its content is the one the part's digest names; else a refusal with the
    reason as its finding's id."""
    path, media_type = part["path"], part["media_type"]

    def refuse(code: str, message: str, suggestion: str):
        return Refused([Precondition(id=code, message=f"{path}: {message}",
                                     suggestion=suggestion)])

    signature = IMAGE_SIGNATURES.get(media_type)
    if signature is None:
        raise refuse("ATTACHMENT_TYPE_UNSUPPORTED",
                     f"an image of type {media_type} is not shown to a model "
                     f"({', '.join(IMAGE_SIGNATURES)} is)", "attach the figure's PNG")
    if ctx.workspace is None:
        raise refuse("FILE_NOT_FOUND", "no study is open to hold the image",
                     "open the study the figure belongs to")
    policy = SessionPolicy.of(ctx)
    target = authorize(policy, ctx.workspace.root / path, "read", named=path)
    if not target.is_file():
        raise refuse("FILE_NOT_FOUND", "the study holds no such file",
                     "attach a figure the study's report lists")
    require_unsealed(policy, target)
    size = target.stat().st_size
    if size > MAX_ATTACHMENT_BYTES:
        raise refuse("ATTACHMENT_TOO_LARGE",
                     f"{size} bytes, over the {MAX_ATTACHMENT_BYTES} one request carries",
                     "save the figure at a lower resolution")
    data = target.read_bytes()
    if not data.startswith(signature):
        raise refuse("ATTACHMENT_TYPE_UNSUPPORTED",
                     f"the file's content is not {media_type}", "attach the figure's PNG")
    found = hashlib.sha256(data).hexdigest()
    if found != part["sha256"]:
        raise refuse("ATTACHMENT_DIGEST_MISMATCH",
                     f"its content ({found[:12]}) is not the one attached "
                     f"({str(part['sha256'])[:12]})",
                     "attach the figure as the study holds it")
    return data
