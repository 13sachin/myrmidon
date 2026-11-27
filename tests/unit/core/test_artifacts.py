"""A supplied file's identity: the approved bytes, or a replay of the splices beside it."""

import hashlib
import json

import pytest

from myrmidon.core.artifacts import Splice, derived_from

APPROVED = b"&SYSTEM\r\n CUTOFF\r\n  70\r\n&END\r\n"
CUTOFF = Splice(offset=18, old=b"  70\r\n", new=b"  90.\r\n", keys=("&SYSTEM/CUTOFF",))


# (what is at the approved path now, the copy, the splices recorded beside it; whether the
# copy is the approved inventory). Nothing but the approved bytes, at their approved hash,
# with exactly the recorded splices made, is.
@pytest.mark.parametrize("source, copy, splices, held", [
    (APPROVED, APPROVED, None, True),
    (APPROVED, APPROVED.replace(b"  70", b"  90."), [CUTOFF], True),
    (APPROVED, APPROVED.replace(b"  70", b"  95."), [CUTOFF], False),
    (APPROVED, APPROVED.replace(b"  70", b"  90."), None, False),
    (APPROVED.replace(b"70", b"80"), APPROVED.replace(b"80", b"90."), [CUTOFF], False),
], ids=["as_approved", "recorded_splice", "changed_after_splice", "unrecorded_edit",
        "source_changed_after_approval"])
def test_a_copy_is_the_approved_bytes_or_their_recorded_splices(tmp_path, source, copy,
                                                                splices, held):
    approved, prepared = tmp_path / "approved.inp", tmp_path / "prepared.inp"
    approved.write_bytes(source)
    prepared.write_bytes(copy)
    if splices is not None:  # the record copy_supplied writes beside its copy
        (tmp_path / "prepared.inp.myrmidon.json").write_text(json.dumps({
            "source_sha256": hashlib.sha256(APPROVED).hexdigest(),
            "sha256": hashlib.sha256(APPROVED.replace(b"  70", b"  90.")).hexdigest(),
            "splices": [s.record() for s in splices]}))
    assert derived_from(prepared, approved, hashlib.sha256(APPROVED).hexdigest()) is held
