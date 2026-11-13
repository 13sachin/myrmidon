import pytest

from myrmidon.core.evidence import Basis, Reference, resolves, unresolved


@pytest.fixture
def study(tmp_path):
    from myrmidon.core.workspace import Workspace

    ws = Workspace.create(tmp_path / "study", name="study", description="a test study")
    (ws.root / "notes.txt").write_text("a measured pKa\n")
    return ws


# (a reference, whether it names something the study holds; None: not the study's to say)
REFERENCES = [
    (Reference(kind="file", ref="notes.txt", claim="a measured pKa"), True),
    (Reference(kind="file", ref="absent.txt", claim="nothing"), False),
    (Reference(kind="event", ref="ev-none", claim="nothing"), False),
    (Reference(kind="file", ref="/etc/hostname", claim="a file outside the study"), False),
    (Reference(kind="source", ref="a paper, 2001", claim="a pKa of 12"), None),
    (Reference(kind="researcher", ref="neutral, they said", claim="the state"), None),
]


@pytest.mark.parametrize("reference,held", REFERENCES)
def test_a_reference_resolves_only_to_what_the_study_holds(study, reference, held):
    assert resolves(reference, study) is held


def test_a_reference_the_study_does_not_hold_is_a_refusal(study):
    basis = Basis(says="as measured", references=[
        Reference(kind="file", ref="absent.txt", claim="nothing")])
    assert [f.id for f in unresolved(basis, study)] == ["BASIS_REFERENCE_UNRESOLVED"]
