"""A collected job has an explicit kind."""

import pytest


def test_a_job_without_a_kind_does_not_guess_its_engine():
    from types import SimpleNamespace

    from myrmidon.execution.collect import kind_of

    with pytest.raises(ValueError, match="kind"):
        kind_of(SimpleNamespace(meta={}, job_id="job"))
