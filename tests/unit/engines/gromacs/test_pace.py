"""Unread log evidence accompanies unavailable rates."""

import pytest

from myrmidon.engines.gromacs.pace import gromacs_pace, stopped_pace
from myrmidon.execution.backend import Resources


@pytest.mark.parametrize("reader", [gromacs_pace, stopped_pace])
def test_missing_log_has_unread_evidence(tmp_path, reader):
    log = tmp_path / "missing.log"
    pace, findings = reader(log, Resources(), "here")
    assert pace is None
    assert findings[0].id == "READER_DATA_UNREAD"
    assert findings[0].details["file"] == str(log)
