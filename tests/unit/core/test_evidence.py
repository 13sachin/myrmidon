import json

import pytest

from myrmidon.core.evidence import Basis, Reference, resolves, unresolved


@pytest.fixture
def study(tmp_path):
    from myrmidon.core.provenance import ProvenanceEvent
    from myrmidon.core.workspace import Workspace

    ws = Workspace.create(tmp_path / "study", name="study", description="a test study")
    (ws.root / "notes.txt").write_text("a measured pKa\n")
    ws.ledger.append(ProvenanceEvent(tool="stage_run", event_id="ev-held"))
    return ws


# (a reference, whether it names something the study holds; None: not the study's to say);
# an event cited by the run it started is the event the run id names
REFERENCES = [
    (Reference(kind="file", ref="notes.txt", claim="a measured pKa"), True),
    (Reference(kind="event", ref="ev-held", claim="the run"), True),
    (Reference(kind="event", ref="nvt@ev-held", claim="the run"), True),
    (Reference(kind="event", ref="nvt@ev-none", claim="nothing"), False),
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
        Reference(kind="file", ref="absent.txt", claim="nothing"),
        Reference(kind="event", ref="nvt@ev-held", claim="the run"),
        Reference(kind="event", ref="nvt@ev-none", claim="nothing")])
    findings = unresolved(basis, study)
    assert [f.details["received"] for f in findings] == ["absent.txt", "ev-none"]
    assert all(f.means and f.details["expected"] and f.suggestion for f in findings)
    assert [f.id for f in findings] == ["BASIS_REFERENCE_UNRESOLVED"] * 2
    # the event a run id names is what the decision records
    assert [r.ref for r in basis.references] == ["absent.txt", "ev-held", "ev-none"]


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


@pytest.mark.parametrize("ref", ["template:cpmd@v1#cutoff", "inputset:cpmd@v1#cutoff"])
def test_an_inputset_reference_resolves_as_the_template_it_names(study, ref):
    reference = Reference(kind="knowledge", ref=ref, claim="the cutoff")
    assert resolves(reference, study,
                    knowledge_exists=lambda r: r == "template:cpmd@v1#cutoff") is True


def test_a_knowledge_reference_without_a_resolver_is_unresolved(study):
    basis = Basis(says="the method", references=[Reference(
        kind="knowledge", ref="method:light@v1", claim="the method")])
    findings = unresolved(basis, study)
    assert [f.details["received"] for f in findings] == ["method:light@v1"]
    assert all(f.means and f.details["expected"] and f.suggestion for f in findings)
    assert [f.id for f in findings] == ["BASIS_REFERENCE_UNRESOLVED"]


def test_the_studys_decisions_are_read_from_its_ledger_in_order():
    """A recorded decision and a prepared molecular form, the modeling decision it is; a
    failed call decided nothing."""
    from myrmidon.core.evidence import PreparedForm, StudyDecision, study_decisions
    from myrmidon.core.provenance import ProvenanceEvent

    window = StudyDecision(category="analysis", subject="production window",
                           choice="discard the first 2 ns", by="model",
                           basis=Basis(says="the backbone RMSD plateaus after 2 ns"))
    form = PreparedForm(molecule="LIG", hydrogens=12, net_charge=-1, mode="smiles")
    events = [ProvenanceEvent(tool="decision_record", result=window),
              ProvenanceEvent(tool="decision_record", ok=False, result=window),
              ProvenanceEvent(tool="ligand_parametrize", result=form)]
    assert ([(d.category, d.subject) for _, d in study_decisions(events)],
            [d.subject for _, d in study_decisions(events, category="modeling")]) == (
        [("analysis", "production window"), ("modeling", "LIG")], ["LIG"])


def _valid(**fields) -> bool:
    from pydantic import ValidationError

    from myrmidon.core.evidence import EvidenceAvailability

    try:
        EvidenceAvailability(**fields)
    except ValidationError:
        return False
    return True


LOG = {"path": "md/md.log", "role": "log", "sha256": "0" * 64, "size_bytes": 1}

# (the record, whether it stands): a zero read from a file is available; nothing read is
# not; every state but available says why, as a code and in words
AVAILABILITY = [
    ({"state": "available", "sources": [LOG]}, True),
    ({"state": "available"}, False),
    ({"state": "available", "sources": [LOG], "reason_code": "X", "reason": "x"}, False),
    ({"state": "not_inspected", "reason_code": "WARNING_STREAM_ABSENT",
      "reason": "the run left no stderr"}, True),
    ({"state": "not_inspected"}, False),
    ({"state": "stale", "reason_code": "ARTIFACT_BYTES_CHANGED"}, False),
    ({"state": "partial", "reason_code": "TERM_MISSING_IN_SEGMENT", "reason": "segment 2",
      "coverage": {"segments": 2, "omitted": ["segment 2"]}}, True),
]


@pytest.mark.parametrize(("fields", "stands"), AVAILABILITY)
def test_evidence_availability_enforces_reason_and_distinguishes_uninspected_from_zero(
        fields, stands):
    assert _valid(**fields) == stands


_CITED = {"says": "one sentence",
          "references": [{"kind": "source", "ref": "a paper, 2001", "claim": "a pKa of 12"}]}


# (a basis as a call spells it; what it reads as, None for a refusal). A plain sentence is
# the basis's own; an empty or no-value spelling, or broken JSON, is no basis.
@pytest.mark.parametrize("spelled, read", [
    ("one sentence", {"says": "one sentence", "references": []}),
    (_CITED, _CITED), ('{"text": "wrong"}', None),
    ("", None), ("null", None), ("None", None), ('{"bad', None),
])
def test_a_basis_spelled_as_its_sentence_alone_reads_as_that_sentence(spelled, read):
    from pydantic import ValidationError

    if read is None:
        with pytest.raises(ValidationError):
            Basis.model_validate(spelled)
    else:
        assert Basis.model_validate(spelled).model_dump(exclude_none=True) == read


# (a basis as a call spells it, whether the published schema admits it): a string alone
@pytest.mark.parametrize("spelled, admitted", [
    ("one sentence", True), (json.dumps(_CITED), True), (_CITED, False), ("", False),
    (42, False),
])
def test_the_published_basis_schema_is_a_plain_string(spelled, admitted):
    from jsonschema import Draft202012Validator

    from myrmidon.tools.study import DecisionRecordParams

    call = {"category": "analysis", "subject": "production window",
            "choice": "discard the first 2 ns", "basis": spelled}
    schema = DecisionRecordParams.model_json_schema()
    assert Draft202012Validator(schema).is_valid(call) is admitted


@pytest.mark.parametrize("spelled", ["null", ""])
def test_a_ligand_basis_spelled_as_no_value_is_none(spelled):
    from myrmidon.core.tool import lenient
    from myrmidon.execution.jobs import LigandRequest

    assert lenient(LigandRequest, {"basis": spelled})["basis"] is None


def test_citation_hides_link_destination(study, tmp_path):
    target = tmp_path / "other" / "data.txt"
    target.parent.mkdir()
    target.touch()
    (study.root / "sample").symlink_to(target)
    basis = Basis(says="data", references=[Reference(kind="file", ref="sample", claim="x")])
    problem, = unresolved(basis, study)
    assert target.name not in problem.model_dump_json()
    assert str(tmp_path) not in problem.model_dump_json()
    assert problem.details["resolved"] is None
