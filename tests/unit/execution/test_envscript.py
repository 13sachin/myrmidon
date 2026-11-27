import os

import pytest

from myrmidon.execution.envscript import capture_env, capture_env_values


@pytest.mark.parametrize("body,expected", [
    ("unset CPMD_PP_LIBRARY_PATH\nexport PP_LIBRARY_PATH=/chosen\n",
     {"CPMD_PP_LIBRARY_PATH": None, "PP_LIBRARY_PATH": "/chosen"}),
    ("unset CPMD_PP_LIBRARY_PATH PP_LIBRARY_PATH\n",
     {"CPMD_PP_LIBRARY_PATH": None, "PP_LIBRARY_PATH": None}),
    ("export CPMD_PP_LIBRARY_PATH=/primary\nexport PP_LIBRARY_PATH=/secondary\n",
     {"CPMD_PP_LIBRARY_PATH": "/primary", "PP_LIBRARY_PATH": "/secondary"}),
])
def test_launch_capture_preserves_final_values_and_explicit_unsets(tmp_path, monkeypatch,
                                                                  body, expected):
    for name in expected:
        monkeypatch.setenv(name, "/inherited")
    script = tmp_path / "engines.sh"
    script.write_text(body)
    assert capture_env_values(script, tuple(expected), tmp_path) == expected
    assert {name: os.environ[name] for name in expected} == dict.fromkeys(expected, "/inherited")


def test_contribution_capture_keeps_its_startup_semantics(tmp_path, monkeypatch):
    monkeypatch.setenv("MYRMIDON_TEST_UNSET", "old")
    monkeypatch.setenv("MYRMIDON_TEST_UNCHANGED", "same")
    script = tmp_path / "engines.sh"
    script.write_text("unset MYRMIDON_TEST_UNSET\nexport MYRMIDON_TEST_NEW=new\n")
    changes = capture_env(script)
    assert changes["MYRMIDON_TEST_NEW"] == "new"
    assert "MYRMIDON_TEST_UNSET" not in changes and "MYRMIDON_TEST_UNCHANGED" not in changes


def test_launch_capture_sources_in_the_stated_directory(tmp_path):
    script = tmp_path / "engines.sh"
    script.write_text('export CPMD_PP_LIBRARY_PATH="$PWD/potentials"\n')
    assert capture_env_values(script, ("CPMD_PP_LIBRARY_PATH",), tmp_path) == {
        "CPMD_PP_LIBRARY_PATH": str(tmp_path / "potentials")}
