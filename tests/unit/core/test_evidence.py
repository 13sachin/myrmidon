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


def test_a_knowledge_reference_to_another_version_is_unresolved(study):
    basis = Basis(says="the method", references=[Reference(
        kind="knowledge", ref="method:light@v2#cutoff", claim="the cutoff")])
    findings = unresolved(basis, study,
                          knowledge_exists=lambda ref: ref == "method:light@v1#cutoff")
    assert [f.id for f in findings] == ["BASIS_REFERENCE_UNRESOLVED"]


def test_a_knowledge_reference_is_checked_by_the_supplied_resolver(study):
    basis = Basis(says="the method", references=[Reference(
        kind="knowledge", ref="method:light@v1#cutoff", claim="the cutoff")])
    assert unresolved(basis, study,
                      knowledge_exists=lambda ref: ref == "method:light@v1#cutoff") == []


def test_a_knowledge_reference_without_a_resolver_is_unresolved(study):
    basis = Basis(says="the method", references=[Reference(
        kind="knowledge", ref="method:light@v1", claim="the method")])
    assert [f.id for f in unresolved(basis, study)] == ["BASIS_REFERENCE_UNRESOLVED"]
