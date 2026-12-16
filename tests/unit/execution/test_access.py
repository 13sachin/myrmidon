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


# (a path file_write is asked to write, the refusal): outside the study, also through a
# link that leaves it; the mandate, whose digest an approval binds; the state directory the
# harness alone writes; through a link to files the study shares. A stage's file is written.
WRITE_TARGETS = [("../elsewhere.txt", "FILE_OUTSIDE_STUDY"),
                 ("out/x.itp", "FILE_OUTSIDE_STUDY"),
                 ("mandate.yaml", "FILE_IS_MANDATE"),
                 (".myrmidon/jobs.json", "FILE_IS_RECORD"),
                 ("project/.myrmidon/allowance.jsonl", "FILE_IS_RECORD"),
                 ("project/.myrmidon/studies", "FILE_IS_RECORD"),
                 ("02_run/ff/x.itp", "FILE_THROUGH_SYMLINK"),
                 ("02_run/em.mdp", None)]


@pytest.mark.parametrize("path,code", WRITE_TARGETS)
def test_a_file_is_written_inside_the_study_alone(ws_ctx, tmp_path, path, code):
    from myrmidon.execution.files import FileWriteRequest, write_file

    root = ws_ctx.workspace.root
    (root / "common").mkdir()
    (root / "02_run").mkdir()
    (root / "02_run" / "ff").symlink_to(root / "common")
    (root / "out").symlink_to(tmp_path)
    obs = write_file(ws_ctx, FileWriteRequest(path=path, content="x\n"))
    assert (obs.error.code if obs.error else None, (root / "common" / "x.itp").exists(),
            (tmp_path / "x.itp").exists()) == (code, False, False)


def test_a_sealed_file_cannot_be_overwritten(ws_ctx):
    from myrmidon.execution.files import FileWriteRequest, write_file

    ws = ws_ctx.workspace
    held = ws.root / "held"
    held.write_text("reserved")
    ws.restrict_access((held.name,), blinded=False)
    obs = write_file(ws_ctx, FileWriteRequest(path=held.name, content="replacement"))
    assert (held.read_text(), obs.error.code if obs.error else None) == ("reserved", "FILE_SEALED")
