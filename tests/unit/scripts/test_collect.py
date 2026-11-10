from myrmidon.scripts.collect import git_state


def test_a_script_no_repository_holds_has_no_commit(tmp_path):
    script = tmp_path / "analysis" / "a.py"
    script.parent.mkdir()
    script.write_text("print(1)\n")
    assert git_state(None, script) == (None, None)
