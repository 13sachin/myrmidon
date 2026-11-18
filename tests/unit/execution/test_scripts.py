import re

from myrmidon.execution.backend import JobState
from myrmidon.execution.scripts import ScriptCollection, git_state, script_observation
from myrmidon.execution.tools_scripts import ScriptRunParams


def test_a_script_no_repository_holds_has_no_commit(tmp_path):
    script = tmp_path / "analysis" / "a.py"
    script.parent.mkdir()
    script.write_text("print(1)\n")
    assert git_state(None, script) == (None, None)


def test_a_script_that_left_a_declared_output_unwritten_is_told_to_set_its_outputs():
    obs = script_observation("script:sum", JobState.COMPLETED, 0, ScriptCollection(
        missing=["sum.txt"], looked_in=["the study root"]), "done")
    named = set(re.findall(r"\w+", obs.error.hint)) & set(ScriptRunParams.model_fields)
    assert (obs.error.code, "outputs" in named) == ("SCRIPT_OUTPUTS_MISSING", True)
