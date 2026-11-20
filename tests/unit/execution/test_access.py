import pytest

from myrmidon.core.tool import Refused

# (the directory a script would write, as the tmp root joins it, and whether it may): its own
# stage and the study's workspace/; an earlier stage, the job store, the study's root, a
# sibling study, the project and anything outside are not
SCRIPT_WRITES = [("studies/s1/03_scripts", True), ("studies/s1/workspace/out", True),
                 ("studies/s1/01_nvt", False), ("studies/s1/.myrmidon/jobs", False),
                 ("studies/s1", False), ("studies/s2", False), ("home", False),
                 ("elsewhere", False)]


@pytest.mark.parametrize("path,allowed", SCRIPT_WRITES)
def test_a_script_writes_its_own_stage_and_the_workspace_alone(session, path, allowed):
    from myrmidon.execution.access import script_writes

    policy, root = session
    try:
        script_writes(policy, [root / path], policy.study / "03_scripts")
        reached = True
    except Refused:
        reached = False
    assert reached is allowed
