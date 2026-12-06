"""The mandate as the guardrails an approval signs: what it reads, what its digest binds, the
protocol an approval keeps as it was when given, and an older study's mandate read as the
history it is."""

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from myrmidon.core.mandate import LockRule, Mandate, compute_digest, mandate_of
from myrmidon.core.simulation import pin_file

FIXTURE = Path(__file__).parents[2] / "fixtures" / "mandate" / "approved_mandate.yaml"


def test_a_schema_1_mandate_is_refused_when_read():
    """A schema 1 file's stages were words with no digest form: it is refused, not hashed."""
    with pytest.raises(ValidationError) as exc:
        Mandate.model_validate({"schema": 1, "question": "q", "digest": "d"})
    assert [e["type"] for e in exc.value.errors()] == ["MANDATE_SCHEMA_UNSUPPORTED"]


# (a lock as written, as read): a lock of nothing on a list field is the empty list
LOCKS = [({"production.restraints": None}, {"production.restraints": []}),
         ({"production.duration_ps": 1000}, {"production.duration_ps": 1000})]


@pytest.mark.parametrize("given,read", LOCKS)
def test_a_lock_of_nothing_on_a_list_field_is_the_empty_list(given, read):
    assert LockRule.model_validate({"said": "x", "locks": given}).locks == read


def test_a_mandate_approved_before_keeps_its_digest_and_reads_as_its_guardrails():
    """A schema 3 mandate written by an earlier release (fixtures/mandate/README.md): hashed
    as written, its researcher's decisions read as locks, its ceiling as the ceiling."""
    data = yaml.safe_load(FIXTURE.read_text())
    mandate = mandate_of(data)
    assert (compute_digest(None, mandate), [r.said for r in mandate.locks],
            mandate.ceiling_core_h) == (
        data["digest"], [d["said"] for d in data["decisions"]["yours"]],
        data["cost"]["ceiling_core_h"])


# (a stage as an older mandate states it): hashed as written, so the approval it was given
# still holds
@pytest.mark.parametrize("kind", ["minimize", "dynamics", "single_point", "parameter_fit"])
def test_an_older_stage_kind_is_hashed_as_written(kind):
    stage = {"name": "s", "kind": kind, **({"ensemble": "NVE", "steps": 10}
                                           if kind == "dynamics" else {}),
             **({"fit_mode": "charges"} if kind == "parameter_fit" else {})}
    mandate = mandate_of({"schema": 3, "question": "q", "method": {"stages": [stage]}})
    assert mandate.body()["method"]["stages"][0]["kind"] == kind


# (which file's bytes change, whether the approval still holds): the pinned copy is what the
# approval binds, not the source it was copied from
@pytest.mark.parametrize("changed,unchanged", [("original", True), ("pin", False),
                                               ("removed", False)])
def test_an_approval_binds_the_pinned_bytes(ws_ctx, changed, unchanged):
    ws = ws_ctx.workspace
    original = ws.root / "original"
    original.write_bytes(b"supplied bytes")
    pin = pin_file(ws, "native.inp", original.read_bytes())
    mandate = Mandate(question="q", system_pins=[pin])
    digest = compute_digest(ws, mandate)
    if changed == "removed":
        ws.resolve(pin.path).unlink()
    else:
        {"original": original, "pin": ws.resolve(pin.path)}[changed].write_bytes(b"changed")
    assert (compute_digest(ws, mandate) == digest) == unchanged


def test_the_approval_shows_the_protocols_method_evidence():
    from myrmidon.core.mandate import render
    from myrmidon.core.simulation import Hamiltonian, SimulationSpec

    evidence = "light: covers H,C; compatible; cutoff 70 Ry (tutorial)"
    spec = SimulationSpec(hamiltonian=Hamiltonian(qm={"method": "light"},
                                                  evidence=[evidence]))
    assert evidence in render(Mandate(question="q"), spec)


# (the schema key of the mandate file on disk, the refusal it is): schema 2 and 3 are history
@pytest.mark.parametrize("text,code", [
    ("schema: 1\nquestion: q\n", "MANDATE_SCHEMA_UNSUPPORTED"),
    ("schema: 2\nquestion: q\n", "MANDATE_SCHEMA_FROZEN"),
    ("schema: 3\nquestion: q\n", "MANDATE_SCHEMA_FROZEN"),
    ("schema: 4\nquestion: q\n", None),
    (None, None),
])
def test_a_mandate_file_older_than_schema_4_is_refused_for_what_it_is(ws_ctx, text, code):
    from myrmidon.core.mandate import MANDATE_FILE, schema_refusal

    if text is not None:
        (ws_ctx.workspace.root / MANDATE_FILE).write_text(text)
    refusal = schema_refusal(ws_ctx.workspace)
    assert (refusal.id if refusal else None) == code


# (a measuring call, what it is told under an approved mandate measuring RMSD two ways and the
# potential energy over stage production): an RMSD otherwise than both sharing its property; the
# energy of a file that stage nvt's run wrote, not production's; a call that matches a
# deliverable wholly, or shares no first parameter with any, is told nothing
@pytest.mark.parametrize("params,said", [
    ({"property": "rmsd", "selection": "protein"}, ["DELIVERABLE_MEASURED_OTHERWISE"] * 2),
    ({"property": "potential_energy", "energy_file": "nvt/0/nvt.edr"},
     ["DELIVERABLE_STAGE_MISMATCH"]),
    ({"property": "rmsd", "selection": "backbone"}, []),
    ({"property": "rmsd", "selection": "name CA"}, []),
    ({"property": "min_distance"}, []),
])
def test_a_measurement_otherwise_than_the_protocols_deliverables_is_said(ws_ctx, params, said):
    from tests.conftest import planted_segments, write_study

    from myrmidon.core import mandate as mandates

    (ws_ctx.workspace.stage("input") / "conf.gro").write_text("acetone in water\n")
    stage = {"kind": "molecular_dynamics", "temperature_k": 300, "duration_ps": 100}
    assert write_study(ws_ctx, {
        "question": "Equilibrate the box", "ceiling_core_h": 10.0,
        "system_files": [{"path": "01_input/conf.gro", "kind": "structure"}],
        "hamiltonian": {"mm": "amber"},
        "stages": [{"name": "nvt", "ensemble": "NVT", **stage},
                   {"name": "production", "ensemble": "NVT", **stage}],
        "observables": {
            "ligand RMSD": {"tool": "observable_measure",
                            "params": {"property": "rmsd", "selection": "backbone"}},
            "backbone RMSD": {"tool": "observable_measure",
                              "params": {"property": "rmsd", "selection": "name CA"}},
            "potential energy": {"tool": "observable_measure", "over": "production",
                                 "params": {"property": "potential_energy"}}}}).ok
    ws = ws_ctx.workspace
    mandates.record_approval(ws, mandates.read_mandate(ws), approver="researcher",
                             via="terminal")
    planted_segments(ws_ctx, "nvt", [{"energy": ("nvt/0/nvt.edr", "energy")}])
    assert [f.id for f in mandates.deliverable_findings(ws, "observable_measure", params)] == said


def test_every_revision_written_is_kept_beside_the_mandate(ws_ctx):
    from myrmidon.core.mandate import ARCHIVE_DIR, write_mandate

    ws = ws_ctx.workspace
    for revision in (1, 2):
        write_mandate(ws, Mandate(question="q", revision=revision, ceiling_core_h=revision))
    assert sorted(p.name.split("-")[0] for p in (ws.state_dir / ARCHIVE_DIR).iterdir()) == [
        "r1", "r2"]


_SAMPLE = {"name": "sample", "kind": "molecular_dynamics", "ensemble": "NVE", "steps": 100}
_APPROVED = {
    "stages": [{"name": "condition", "kind": "molecular_dynamics", "ensemble": "NVE",
                "steps": 10}, _SAMPLE],
    "observables": {"gap": {"property": "potential_energy", "over": "sample"}},
    "active_site": {"kind": "single_state", "state": "bound", "production": ["sample"],
                    "primary": [{"stage": "sample", "deliverable": "gap"}]}}


def _approved_before_baselines(ws, mandate, **who):
    """An approval as a release that kept no baseline recorded it."""
    from myrmidon.core.mandate import APPROVE_EVENT
    from myrmidon.core.provenance import ProvenanceEvent

    return ws.ledger.append(ProvenanceEvent(
        tool=APPROVE_EVENT, kind="call", ok=True, mandate=mandate.digest,
        params={"digest": mandate.digest, "revision": mandate.revision, **who}))


def _approved_now(ws, mandate, **who):
    from myrmidon.core.mandate import record_approval

    return record_approval(ws, mandate, **who)


# (how the approval was recorded, the protocol's part written again after it; what a resumed
# study reads against that approval: whether it kept a baseline, whether the design and the
# file moved, and each stage length changed as (stage, approved steps, steps now, whether the
# researcher's locks still hold)). A stage lengthened outside the locks is a permitted
# adjustment reported apart from a changed design; a length a lock holds is not; an approval
# that kept no baseline says so and nothing is rebuilt from the file as it is now
RESUMED = [
    (_approved_now, {}, ("recorded", False, False, [])),
    (_approved_now, {"stages": [_APPROVED["stages"][0], {**_SAMPLE, "steps": 400}]},
     ("recorded", False, True, [("sample", 100, 400, True)])),
    (_approved_now, {"stages": [{**_APPROVED["stages"][0], "steps": 20}, _SAMPLE]},
     ("recorded", False, True, [("condition", 10, 20, False)])),
    (_approved_now, {"stages": [*_APPROVED["stages"], {**_SAMPLE, "name": "repeat"}]},
     ("recorded", False, True, [("repeat", None, 100, True)])),
    (_approved_now, {"active_site": {**_APPROVED["active_site"], "state": "free"}},
     ("recorded", True, True, [])),
    (_approved_before_baselines, {"stages": [_APPROVED["stages"][0],
                                             {**_SAMPLE, "steps": 400}]},
     ("not_recorded", None, None, [])),
]


@pytest.mark.parametrize("approve,rewritten,read", RESUMED)
def test_a_resumed_study_reads_its_protocol_against_the_one_approved(ws_ctx, approve,
                                                                     rewritten, read):
    from myrmidon.core import mandate as mandates
    from myrmidon.core.simulation import SimulationSpec, write_protocol

    ws = ws_ctx.workspace
    write_protocol(ws, SimulationSpec.model_validate(_APPROVED))
    held = mandates.write_mandate(ws, Mandate(question="q", status="ready", locks=[
        {"said": "ten steps of conditioning", "locks": {"condition.steps": 10}}]))
    event = approve(ws, held, approver="researcher", via="terminal")
    write_protocol(ws, SimulationSpec.model_validate({**_APPROVED, **rewritten}))

    resumed = mandates.approval_deviations(ws)
    steps = [(d["stage"], (d["approved"] or {}).get("steps"), d["current"]["steps"],
              d["within_locks"]) for d in resumed["stage_lengths"]]
    assert (resumed["approval"], mandates.applicable_approval(ws, revision=1).event_id,
            mandates.holding(ws) is not None,
            (resumed["baseline"], resumed["design_changed"], resumed["protocol_changed"],
             steps)) == (event, event, True, read)


#: the atoms a protocol's references resolved to: a named selection, and two the stages
#: state inline, which have no name to be read by
_RESOLVED = ("site", "selection:" + "b" * 64, "atom:7")

# (whether the mandate is rendered in detail; the resolved atoms it lists, the decisions it
# lists): the researcher's rendering names the selections that have a name and the latest
# decision of each subject; the detail keeps every pin and the decisions since replaced
@pytest.mark.parametrize("detail,pins,listed", [(False, ["site"], 2),
                                                (True, list(_RESOLVED), 3)])
def test_the_researchers_mandate_shows_named_atoms_and_each_subjects_latest_decision(
        detail, pins, listed):
    from myrmidon.core.evidence import Basis, StudyDecision
    from myrmidon.core.mandate import decision_lines, protocol_lines, superseded
    from myrmidon.core.simulation import Pin, SimulationSpec

    spec = SimulationSpec(system={"resolved": {
        name: Pin(path=f"system/{n}.selection.json", sha256=str(n) * 64, atoms=n + 1)
        for n, name in enumerate(_RESOLVED)}})
    decided = [StudyDecision(category="modeling", subject=subject, choice=choice, by="model",
                             basis=Basis(says="its contacts"))
               for subject, choice in (("A:HIS12", "HID"), ("A:GLU30", "charged"),
                                       ("A:HIS12", "HIE"))]
    shown = [line.strip() for line in protocol_lines(spec, detail=detail)]
    assert ([name for name in _RESOLVED if any(line.startswith(f"{name}:") for line in shown)],
            superseded(decided), len(decision_lines(decided, detail=detail))) == (
        pins, [True, False, False], listed)
