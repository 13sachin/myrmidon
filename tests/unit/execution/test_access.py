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


def test_a_study_record_is_not_a_workspace_write(session):
    policy, _ = session
    with pytest.raises(Refused):
        authorize(policy, policy.study / "myrmidon.ledger.jsonl", "write_workspace")


def test_a_project_file_is_not_a_workspace_write(session):
    policy, root = session
    with pytest.raises(Refused):
        authorize(policy, root / "home/conf.gro", "write_workspace")
