"""Running the tests never spends real compute unless the developer says so.

On a slurm machine the integration tests find real engines; finding them is not
permission to queue a job, so a bare `pytest` must not collect them at all.
"""

import tomllib
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_bare_pytest_never_collects_the_integration_tests():
    config = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())
    assert config["tool"]["pytest"]["ini_options"]["testpaths"] == ["tests/unit",
                                                                     "tests/workflow"]


def _gate(monkeypatch, authorised: bool):
    """The integration tests' collection hook, as a run with or without the authorisation
    reads it."""
    import importlib.util

    monkeypatch.delenv("MYRMIDON_REAL_ENGINES", raising=False)
    spec = importlib.util.spec_from_file_location(
        "integration_gate", REPO_ROOT / "tests" / "integration" / "conftest.py")
    gate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gate)
    monkeypatch.setattr(gate, "AUTHORISED", authorised)
    return gate


def _skipped(gate) -> list[bool]:
    from types import SimpleNamespace as NS

    marks: list = []
    item = NS(path=REPO_ROOT / "tests" / "integration" / "test_real_gromacs.py",
              add_marker=marks.append)
    gate.pytest_collection_modifyitems(None, [item])
    return [m.name == "skip" for m in marks]


# (whether the developer authorised real engines, an integration test is skipped)
@pytest.mark.parametrize("authorised,skipped", [(False, [True]), (True, [])])
def test_integration_tests_run_only_when_explicitly_authorised(monkeypatch, authorised,
                                                               skipped):
    assert _skipped(_gate(monkeypatch, authorised)) == skipped
