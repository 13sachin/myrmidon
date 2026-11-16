from dataclasses import replace

import pytest

from myrmidon.core.tool import Refused
from myrmidon.execution.access import SessionPolicy, authorize

SECRET = "API_KEY=never-shown\n"


@pytest.fixture
def session(tmp_path):
    """A study, the project directory it was made from (a home directory, with its hidden
    secrets), another directory the person listed to read, and one nobody listed."""
    project, study, shared, elsewhere = (tmp_path / n for n in ("home", "studies/s1",
                                                                 "shared", "elsewhere"))
    for d in (project / ".config", study, shared, elsewhere):
        d.mkdir(parents=True)
    (project / ".config" / "secrets.env").write_text(SECRET)
    for f in (project / "conf.gro", study / "topol.top", shared / "data.csv",
              elsewhere / "other.gro"):
        f.write_text("x\n")
    policy = SessionPolicy(study=study.resolve(), project=project.resolve(),
                           studies=study.parent.resolve(), read=(shared.resolve(),))
    return policy, tmp_path


# (the path, as the tmp root joins it, and whether the session may read it): the study,
# the project, a listed root; an unlisted directory and a `..` out of the study are not
READS = [("studies/s1/topol.top", True), ("home/conf.gro", True), ("shared/data.csv", True),
         ("elsewhere/other.gro", False), ("studies/s1/../../elsewhere/other.gro", False)]


@pytest.mark.parametrize("path,allowed", READS)
def test_a_path_is_authorized_by_where_it_resolves(session, path, allowed):
    policy, root = session
    try:
        authorize(policy, root / path, "read")
        reached = True
    except Refused:
        reached = False
    assert reached is allowed


def test_a_link_out_of_the_roots_is_refused(session):
    policy, root = session
    link = policy.study / "innocent.txt"
    link.symlink_to(root / "elsewhere" / "other.gro")
    with pytest.raises(Refused) as refused:
        authorize(policy, link, "read")
    assert refused.value.findings[0].id == "ACCESS_OUTSIDE_SESSION"


def test_a_hidden_path_under_the_project_is_refused(session):
    policy, root = session
    with pytest.raises(Refused):
        authorize(policy, root / "home/.config/secrets.env", "read")


def test_a_refusal_holds_no_byte_of_the_file(session):
    policy, root = session
    with pytest.raises(Refused) as refused:
        authorize(policy, root / "home/.config/secrets.env", "read")
    assert "never-shown" not in str(refused.value.findings[0].model_dump())


# (the path in the study, and whether a session writes it): its workspace/, and nothing else
WRITES = [("workspace/analysis.py", True), ("myrmidon.ledger.jsonl", False),
          ("myrmidon.workspace.json", False), ("mandate.yaml", False),
          ("01_minimise/em.mdp", False), (".myrmidon/jobs/job-1.json", False)]


@pytest.mark.parametrize("path,allowed", WRITES)
def test_a_session_writes_the_workspace_directory_and_no_record_of_the_study(session, path,
                                                                              allowed):
    policy, _ = session
    try:
        authorize(policy, policy.study / path, "write_workspace")
        reached = True
    except Refused:
        reached = False
    assert reached is allowed


@pytest.mark.parametrize("path", ["shared/out.csv", "tmp/scratch.txt"])
def test_a_listed_write_root_and_the_session_temp_are_workspace_writes(session, path):
    policy, root = session
    policy = replace(policy, write=((root / "shared").resolve(),), temp=(root / "tmp").resolve())
    assert authorize(policy, root / path, "write_workspace") == (root / path).resolve()


def test_a_project_file_is_not_a_workspace_write(session):
    policy, root = session
    with pytest.raises(Refused):
        authorize(policy, root / "home/conf.gro", "write_workspace")


def _study(root, name: str, origin):
    from myrmidon.core.workspace import Workspace

    ws = Workspace.create(root / "studies" / name, name, origin=origin)
    (ws.root / "result.txt").write_text("x\n")
    return ws.root


@pytest.fixture
def siblings(session):
    """Beside the session's study, another study of its project and one of another project."""
    policy, root = session
    ours = _study(root, "s2", policy.project)
    theirs = _study(root, "s3", root / "elsewhere")
    return policy, ours, theirs


def test_another_study_of_the_project_is_read(siblings):
    policy, ours, _ = siblings
    assert authorize(policy, ours / "result.txt", "read") == (ours / "result.txt").resolve()


def test_a_study_of_another_project_is_refused(siblings):
    policy, _, theirs = siblings
    with pytest.raises(Refused):
        authorize(policy, theirs / "result.txt", "read")


def test_a_link_into_a_study_of_another_project_is_refused(siblings):
    policy, _, theirs = siblings
    link = policy.study / "borrowed.txt"
    link.symlink_to(theirs / "result.txt")
    with pytest.raises(Refused):
        authorize(policy, link, "read")


def test_a_scratch_study_made_within_the_session_reads_what_the_session_reads(session):
    policy, root = session
    scratch = policy.study / ".myrmidon" / "preview" / "t1"
    scratch.mkdir(parents=True)
    assert authorize(policy.beside(scratch), root / "home/conf.gro", "read") == (
        root / "home/conf.gro").resolve()


def test_a_project_directory_inside_the_studies_root_is_read(tmp_path):
    """A studies root that also holds the project directory: the project's files are read."""
    from myrmidon.core.workspace import Workspace

    project = tmp_path / "work" / "lyso"
    project.mkdir(parents=True)
    (project / "conf.gro").write_text("x\n")
    ws = Workspace.create(tmp_path / "work" / "s1", "s1", origin=project)
    policy = SessionPolicy(study=ws.root, project=project.resolve(), studies=ws.root.parent,
                           home=ws.root)
    assert authorize(policy, project / "conf.gro", "read") == (project / "conf.gro").resolve()


def test_a_listed_directory_inside_the_studies_root_is_read(siblings):
    """A study of another project the person listed to read is theirs to open."""
    policy, _, theirs = siblings
    widened = replace(policy, read=(*policy.read, theirs.resolve()))
    assert authorize(widened, theirs / "result.txt", "read") == (theirs / "result.txt").resolve()


def test_another_study_of_the_project_is_listed(siblings):
    policy, ours, _ = siblings
    assert authorize(policy, ours, "read") == ours.resolve()


def test_a_held_policy_is_used_only_for_the_study_it_was_made_for(session):
    from types import SimpleNamespace as NS

    policy, root = session
    other = root / "studies" / "s9"
    other.mkdir(parents=True)
    ctx = NS(workspace=NS(root=other, origin=""), config=None, policy=policy)
    assert SessionPolicy.of(ctx).study == other.resolve()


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


# a view of the study the harness derives: the status page, a result's detail file
@pytest.mark.parametrize("view", ["STATUS.md", "observations/observation-1.json"])
def test_a_view_of_the_study_is_written_by_the_harness_alone(session, view):
    from myrmidon.execution.access import is_record

    policy, _ = session
    assert is_record(policy.study, policy.study / view)
