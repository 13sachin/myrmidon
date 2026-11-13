import pytest

from myrmidon.core.tool import REGISTRY


@pytest.fixture
def in_project(ctx, tmp_path, monkeypatch):
    """A session started in a project directory holding the researcher's structure."""
    project = tmp_path / "project"
    (project / "inputs").mkdir(parents=True)
    (project / "inputs" / "conf.gro").write_text("x\n")
    monkeypatch.chdir(project)
    return ctx


def test_a_new_study_lists_the_projects_files_by_the_kind_a_tool_reads_them_as(in_project):
    made = REGISTRY.call("study_create", in_project, {"name": "s", "description": "a question"})
    assert {"path": "inputs/conf.gro", "kind": "structure"} in made.project_files


def test_looking_for_a_study_where_there_is_none_is_no_failure(in_project):
    assert REGISTRY.call("study_open", in_project, {}).ok
