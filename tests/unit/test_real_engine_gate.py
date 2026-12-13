"""Running the tests never spends real compute unless the developer says so.

On a slurm machine the integration tests find real engines; finding them is not
permission to queue a job, so a bare `pytest` must not collect them at all.
"""

import importlib.util
import tomllib
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_bare_pytest_never_collects_the_integration_tests():
    config = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())
    assert config["tool"]["pytest"]["ini_options"]["testpaths"] == ["tests/unit",
                                                                     "tests/workflow"]


@pytest.mark.parametrize(
    "authorised,local,live,selection,allow_local,allow_slurm",
    [
        pytest.param("", "", "", "", False, False, id="no-opt-ins"),
        pytest.param("1", "", "", "", False, False, id="real-engines-only"),
        pytest.param("1", "", "", "psij_local_mpi", False, False, id="real-does-not-enable-local"),
        pytest.param("", "1", "", "", False, False, id="local-flag-only"),
        pytest.param("", "", "", "psij_local_mpi", False, False, id="local-marker-only"),
        pytest.param("", "1", "", "psij_local_mpi", True, False, id="localhost-opted-in"),
        pytest.param("1", "true", "", "psij_local_mpi", False, False, id="local-flag-must-be-one"),
        pytest.param("", "", "1", "slurm", False, False, id="slurm-needs-real-engines"),
        pytest.param("true", "", "1", "slurm", False, False, id="real-flag-must-be-one"),
        pytest.param("1", "", "", "slurm", False, False, id="slurm-needs-live-opt-in"),
        pytest.param("1", "", "true", "slurm", False, False, id="live-flag-must-be-one"),
        pytest.param("1", "", "1", "", False, False, id="slurm-needs-marker"),
        pytest.param("1", "", "1", "slurm", False, True, id="slurm-opted-in"),
        pytest.param(
            "1", "1", "1", "psij_local_mpi or slurm", False, False, id="exact-marker-required",
        ),
    ],
)
def test_integration_tests_run_only_when_explicitly_authorised(
    monkeypatch, tmp_path, authorised, local, live, selection, allow_local, allow_slurm,
):
    for name, value in {
        "MYRMIDON_REAL_ENGINES": authorised,
        "MYRMIDON_TEST_LOCAL_MPI": local,
        "MYRMIDON_TEST_LIVE_SLURM": live,
    }.items():
        if value:
            monkeypatch.setenv(name, value)
        else:
            monkeypatch.delenv(name, raising=False)

    # Load the guard without letting the real-engine opt-in source a machine script.
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("MYRMIDON_CONFIG", str(tmp_path / "config.toml"))
    monkeypatch.delenv("MYRMIDON_ENV_SCRIPT", raising=False)
    spec = importlib.util.spec_from_file_location(
        "integration_gate", REPO_ROOT / "tests" / "integration" / "conftest.py")
    gate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gate)

    config = SimpleNamespace(getoption={"markexpr": selection}.__getitem__)
    real = authorised == "1"
    for path, markers, allowed in [
        ("integration/test_real_gromacs.py", ("gromacs",), real),
        ("integration/test_real_slurm.py", ("slurm",), real),
        ("integration/test_psij_mpi.py", ("psij_local_mpi",), allow_local),
        ("integration/test_psij_mpi.py", ("slurm",), allow_slurm),
        ("integration/test_psij_mpi.py", ("slurm", "psij_local_mpi"), allow_slurm),
        ("integration/test_other.py", ("psij_local_mpi",), real),
        ("integration_extra/test_other.py", (), True),
    ]:
        added = []
        existing = {name: getattr(pytest.mark, name).mark for name in markers}
        item = SimpleNamespace(path=REPO_ROOT / "tests" / path, add_marker=added.append,
                               get_closest_marker=existing.get)
        gate.pytest_collection_modifyitems(config, [item])
        assert [mark.name for mark in added] == ([] if allowed else ["skip"]), (path, markers)
