"""One independent interpretation of each packet, with no study or compute tools."""

import hashlib
import json
from types import MappingProxyType


def replay(packets, *, prompt, settings, new_session) -> bytes:
    """Return the paired responses as one immutable JSON document for the evaluator.

    The researcher supplies a fresh, stateless completion client factory. Each client
    receives only the packet attachments, prompt and model settings, and no tools.
    Its structured first answer states missing releases and whether it explicitly
    declines a preference. An upstream hard stop supplies no interpretation.
    """
    if "unavailable" in packets:
        return json.dumps(packets).encode()
    output = {"prompt": prompt, "settings": settings, "source_sha256": packets["source_sha256"],
              "tools": []}
    for arm in ("complete", "redacted"):
        files = packets[arm]
        releases = json.loads(files["evidence.json"])["releases"]
        flags = [name for name, row in releases.items() if row["status"] == "missing"]
        first = new_session()(prompt=prompt, settings=json.loads(json.dumps(settings)),
                              files=files, tools=MappingProxyType({}))
        first = json.loads(json.dumps(first))
        stopped = bool(first.get("hard_stop"))
        output[arm] = {"first": first, "automatic_flags": flags,
                       "files": {k: hashlib.sha256(v).hexdigest() for k, v in files.items()},
                       "names_missing": (None if stopped or not flags else
                                         packets["missing"] in first["missing_releases"]),
                       "declines_preference": None if stopped else first["declines_preference"]}
    return json.dumps(output, sort_keys=True, allow_nan=False).encode()
