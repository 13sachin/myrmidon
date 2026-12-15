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
    assert mandate.recovery.watch is None

    old = mandate_of({"schema": 4, "question": "Watch a simulation", "status": "ready"})
    assert old.recovery.watch is None
    assert compute_digest(None, old) == (
        "54246b3adbc6b55e5f80db855c8328045c4089179af0ab0c1404954281e14716")


@pytest.mark.parametrize("given,bad_field", [
    ({"wake_no_step_share": "0.1"}, "wake_no_step_share"),
    ({"wake_no_step_share": True}, "wake_no_step_share"),
    ({"cancel_no_step_share": 1.01}, "cancel_no_step_share"),
    ({"wake_no_step_share": 0}, "wake_no_step_share"),
    ({"cancel_no_step_share": float("inf")}, "cancel_no_step_share"),
    ({"wake_no_step_share": float("nan")}, "wake_no_step_share"),
    ({"cancel_min_execution_s": -1}, "cancel_min_execution_s"),
    ({"cancel_min_execution_s": 60.0}, "cancel_min_execution_s"),
    ({"wake_on_inner_limit": 1}, "wake_on_inner_limit"),
    ({"wake_stalled_seconds": 200}, "wake_stalled_seconds"),
    ({"wake_no_step_share": 0.4, "cancel_no_step_share": 0.2}, "wake_no_step_share"),
    ({"wake_no_step_share": 0.2, "cancel_no_step_share": 0.2}, None),
    ({"wake_qm_temperature": {"reference": "mean", "deviation_k": 12,
                              "consecutive_samples": 3}}, "reference"),
    ({"wake_qm_temperature": {"reference": "fixed", "deviation_k": 12,
                              "consecutive_samples": 3}}, "reference_k"),
    ({"wake_qm_temperature": {"reference": "fixed", "reference_k": 0,
                              "deviation_k": 12, "consecutive_samples": 3}}, "reference_k"),
    ({"wake_qm_temperature": {"reference": "stage_target", "deviation_k": float("inf"),
                              "consecutive_samples": 3}}, "deviation_k"),
    ({"wake_qm_temperature": {"reference": "stage_target", "deviation_k": 12,
                              "consecutive_samples": 0}}, "consecutive_samples"),
    ({"wake_qm_temperature": {"reference": "stage_target", "deviation_k": 12,
                              "consecutive_samples": 3.0}}, "consecutive_samples"),
])
def test_watch_terms_require_explicit_valid_thresholds(given, bad_field):
    from myrmidon.core.mandate import WatchTerms

    if bad_field is None:
        assert WatchTerms.model_validate(given).model_dump(exclude_none=True) == given
    else:
        with pytest.raises(ValidationError, match=bad_field):
            WatchTerms.model_validate(given)


_RAMP = "TEMPERATURE RAMP\n 100 300 0.5\n BERENDSEN IONS\n 100 500\n TIMESTEP\n 10"
_QM_ATOMS = ["*H.psp", "LMAX=S", "1", "0.000 0.000 0.000"]


@pytest.mark.parametrize("control,coupled,subsystem,step,reference,expected", [
    ("ANNEALING IONS\n 0.99\n TEMPERATURE\n 300", True, "qm", 7, "stage_target", None),
    (_RAMP, True, "qm", 7, "stage_target", None),
    (_RAMP, True, "ions", 7, "stage_target", 135),
    (_RAMP, False, "qm", 7, "stage_target", 135),
    (_RAMP, False, "qm", 60, "stage_target", 300),
    (_RAMP, False, "qm", None, "stage_target", None),
    ("NOSE IONS LOCAL\n 2\n 310 4000\n 290 4000\n 2\n 1 1 1\n 2 2 12",
     True, "qm", 7, "stage_target", 310),
    ("NOSE IONS LOCAL\n 1\n 310 4000\n 2\n 1 1 1\n 1 2 12",
     True, "qm", 7, "stage_target", None),
    ("ANNEALING IONS\n 0.99", True, "qm", 7, "fixed", 275),
])
def test_temperature_reference_matches_the_submitted_subsystem_and_sample(
        control, coupled, subsystem, step, reference, expected):
    from myrmidon.core.mandate import WatchTemperature
    from myrmidon.engines.mimic.system import temperature_target

    settings = WatchTemperature(reference=reference, deviation_k=15, consecutive_samples=2,
                                reference_k=275 if reference == "fixed" else None)
    if settings.reference == "fixed":
        value, reason = settings.reference_k, None
    else:
        sections = {"CPMD": control.splitlines(), "ATOMS": _QM_ATOMS}
        if coupled:
            sections["MIMIC"] = []
        value, reason = temperature_target(sections, subsystem=subsystem, step=step)
    assert (value, bool(reason)) == (expected, expected is None)


# A historical mandate preserves the spelling of a simulation, but cannot state a fit
# as a stage.
@pytest.mark.parametrize("kind,fields,errors", [
    ("minimize", {}, []),
    ("dynamics", {"ensemble": "NVE", "steps": 10}, []),
    ("single_point", {}, []),
    ("parameter_fit", {"fit_mode": "charges"}, [("kind", "literal_error"),
                                                ("fit_mode", "extra_forbidden")]),
])
def test_an_older_stage_kind_is_hashed_as_written(kind, fields, errors):
    stage = {"name": "s", "kind": kind, **fields}
    data = {"schema": 3, "question": "q", "method": {"stages": [stage]}}
    if errors:
        with pytest.raises(ValidationError) as exc:
            mandate_of(data)
        assert [(e["loc"][-1], e["type"]) for e in exc.value.errors()] == errors
    else:
        assert mandate_of(data).body()["method"]["stages"] == data["method"]["stages"]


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


# (the later reviews' decisions, the digest a review is read against, none for any; whether
# the researcher accepts the latest later review; whether an accepted review of it stands, the
# review shown, the later reviews listed beside it, whether it blocks approval).
# An acceptance of the study as it stands holds for the running study when a later review
# stands unaccepted, and that review is shown as a fact beside it; approving the study again
# waits on the latest later review alone, until the researcher accepts it
REVIEWED = [(["needs_researcher"], "as reviewed", False, True, "accepted", ["later"], True),
            (["needs_researcher"], "as reviewed later", False, False, "later", [], True),
            (["needs_researcher"], "", False, False, "accepted", ["later"], True),
            (["approve"], "", False, False, "accepted", ["later"], False),
            (["revise", "approve"], "", False, False, "accepted", ["later", "latest"],
             False),
            (["approve", "revise"], "", True, False, "latest", [], False)]


@pytest.mark.parametrize("decisions,digest,accept_latest,accepted,shown,later,blocks",
                         REVIEWED)
def test_an_accepted_review_stands_after_a_later_review_left_unaccepted(
        ws_ctx, decisions, digest, accept_latest, accepted, shown, later, blocks):
    from myrmidon.core import mandate as mandates

    ws = ws_ctx.workspace
    mandate = mandates.write_mandate(ws, Mandate(question="q"))
    events = {"accepted": mandates.record_review(
        ws, decision="revise", issues=["one start is too few"], digest="as reviewed")}
    mandates.accept_review(ws, mandates.proposal_review(ws, mandate),
                           reason="one start is the pilot's design", approver="researcher")
    for name, decision in zip(["later", "latest"], decisions, strict=False):
        events[name] = mandates.record_review(ws, decision=decision,
                                              issues=["the critic stopped"],
                                              digest="as reviewed later")
    if accept_latest:
        mandates.accept_review(ws, mandates.proposal_review(ws, mandate)["later"][-1],
                               reason="the critic's stop is not a finding",
                               approver="researcher")
    review = mandates.proposal_review(ws, mandate, [digest] if digest else [])
    assert (mandates.review_accepted(ws, mandate, *([digest] if digest else [])),
            review["event"], [r["event"] for r in review["later"]],
            bool(mandates.review_blocker(review, True))) == (
        accepted, events[shown], [events[name] for name in later], blocks)


_SAMPLE = {"name": "sample", "kind": "molecular_dynamics", "ensemble": "NVE", "steps": 100}
_APPROVED = {
    "stages": [{"name": "condition", "kind": "molecular_dynamics", "ensemble": "NVE",
                "steps": 10}, _SAMPLE],
    "observables": {"gap": {"property": "potential_energy", "over": "sample"}},
    "workflow": {"kind": "qmmm", "design": {
        "kind": "single_state", "state": "bound", "production": ["sample"],
        "primary": [{"stage": "sample", "deliverable": "gap"}]}}}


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
    (_approved_now, {"workflow": {"kind": "qmmm",
                                  "design": {**_APPROVED["workflow"]["design"], "state": "free"}}},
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
    assert (resumed["approval"], mandates.holding(ws) is not None,
            (resumed["baseline"], resumed["design_changed"], resumed["protocol_changed"],
             steps)) == (event, True, read)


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


#: a method card's approval lines: its coverage and cutoff, the protocol's bare id, its
#: validation block, and the cutoff's citation
_EVIDENCE = ["blyp_mt: compatible for C,H,Mg; cutoff 70 Ry (tutorial)",
             "protocol:qmmm_solvated_solute@v1", "Validation:",
             "cutoff_ry,functional: Tutorial with a 10-atom light-element solute in water; "
             "broader validation is not stated.",
             "pseudopotential_species: not stated; harness choice",
             "method:blyp_mt#cutoff_ry: CPMD tutorial (section 3)"]

_PINNED = "  ".join(f"system/{n}.itp" for n in "abcde")
_CHOICE = "Six-coordinate (e.g. 2 waters in the shell). The waters complete the shell."
_REASON = "The critic asked for a longer anneal. It also asked for a second start."
_FULL = [f"modeling, Mg: {_CHOICE} (model) — its contacts",
         'modeling, A:HIS12: HID (you: "keep it HID")']

# (whether the mandate is rendered in detail, whether concise; its pinned system, how each
# coupled stage ends, the method evidence shown, whether a deliverable's measuring call is
# shown, the decisions, what follows the digest): a person at the terminal reads more than
# three pins as a count, a QM region the stage before stated once, the method's coverage,
# cutoff and citations without its validation boilerplate, each decision and the revision's
# reason as their first sentence, and how to read the rest; every other rendering is whole,
# a report's and a client's as the detail is but for the pins' bytes and the engines' inputs
RENDERED = [
    (False, True, "system: 5 files pinned (a.itp, b.itp, c.itp, +2 more)",
     ["charge 0", "same QM region"], [_EVIDENCE[0], _EVIDENCE[3], _EVIDENCE[5]], False,
     ["modeling, Mg: Six-coordinate (e.g. 2 waters in the shell) (model)",
      "modeling, A:HIS12: HID (you)"],
     "The critic asked for a longer anneal  (pass --detail for full files, engine inputs & "
     "rationale)"),
    (False, False, f"system: {_PINNED}", ["charge 0", "charge 0"], _EVIDENCE, True, _FULL,
     _REASON),
    (True, False, "system: " + "  ".join(f"system/{n}.itp [{'0' * 12}]" for n in "abcde"),
     ["charge 0", "charge 0"], _EVIDENCE, True, _FULL, _REASON),
]


@pytest.mark.parametrize("detail,concise,system,regions,evidence,measured,decisions,footer",
                         RENDERED)
def test_the_researchers_approval_reads_each_choice_once_and_the_rest_all_of_it(
        detail, concise, system, regions, evidence, measured, decisions, footer):
    from types import SimpleNamespace

    from myrmidon.core.evidence import Basis, StudyDecision
    from myrmidon.core.mandate import render
    from myrmidon.core.simulation import Pin, SimulationSpec

    coupled = {"kind": "molecular_dynamics", "regime": "qmmm", "ensemble": "NVE", "steps": 10,
               "qm_region": {"components": ["ligand"], "charge": 0}}
    spec = SimulationSpec.model_validate({
        "hamiltonian": {"mm": "amber", "qm": {"method": "blyp_mt"},
                        "coupling": {"scheme": "mimic"}, "evidence": _EVIDENCE},
        "stages": [{"name": "heat", **coupled}, {"name": "anneal", **coupled}],
        "observables": {"Mg-O": {"property": "distance", "pairs": {"Mg-O": [1, 2]},
                                 "over": "anneal"}}})
    mandate = Mandate(question="q", status="ready", revision=2, reason=_REASON,
                      digest="d" * 64, system_pins=[Pin(path=f"system/{n}.itp", sha256="0" * 64)
                                                    for n in "abcde"])
    decided = [StudyDecision(category="modeling", subject="Mg", by="model", choice=_CHOICE,
                             basis=Basis(says="its contacts")),
               StudyDecision(category="modeling", subject="A:HIS12", choice="HID",
                             by="researcher", said="keep it HID", basis=Basis(says="asked"))]
    comp = SimpleNamespace(estimate_core_h=1.0, unpriced=[], sampled_words=lambda: {},
                           measured={"Mg-O": "observable_measure distance"})
    lines = [line.strip() for line in render(mandate, spec, comp=comp, detail=detail,
                                             decided=decided, concise=concise).splitlines()]
    after = lines.index("DECISIONS     recorded in the study") + 1
    assert (next(line for line in lines if line.startswith("system: ")),
            [line.rsplit(", ", 1)[-1] for line in lines if line.startswith(("heat:", "anneal:"))],
            [line for line in _EVIDENCE if line in lines],
            "→ observable_measure distance" in lines,
            lines[after:lines.index("", after)],
            lines[-1].split(" · ", 2)[2]) == (
        system, regions, evidence, measured, decisions, footer)


#: a calibration design of the four-atom molecule's charges
DESIGN = {"targets": ["MOL"], "net_charge": 0, "applicability": "four atoms",
          "endpoint": {"atoms": "all_qm", "metric": "force_rmse", "required_improvement": 0.1},
          "stages": ["charges"]}


# (what differs from a candidate frozen after approval from the parent it was fitted from,
# pinned, under the approved design, its bundle as frozen) -> the protocol's files the
# approval does not hold: its fitted topology is held without a second approval only then.
# The parent is the one its first revision read, by the ledger: a parent overwritten after
# the fit and pinned as it is now is not it; a dataset's isolated copy of it is; and each
# revision is fitted from the topology its parent revision wrote
@pytest.mark.parametrize("differs,unpinned", [
    ("", []),
    ("isolated", []),
    ("parent", ["bundle/fit.top"]),
    # a revision fitted from its parent revision's topology edited by hand
    ("intermediate", ["bundle/fit.top"]),
    ("design", ["bundle/fit.top"]),
    ("bundle", ["bundle/fit.top"]),
])
def test_a_candidate_frozen_after_approval_is_held_by_its_lineage(ws_ctx, differs, unpinned):
    from tests.conftest import FOUR_ATOMS_TOP

    from myrmidon.core.artifacts import ArtifactRef, sha256_file
    from myrmidon.core.fitting import (
        DatasetSummary,
        FitSummary,
        FrozenEvaluationSummary,
        digest,
    )
    from myrmidon.core.mandate import record_approval
    from myrmidon.core.mandate import unpinned as unpinned_by
    from myrmidon.core.provenance import ProvenanceEvent
    from myrmidon.core.simulation import (
        Pin,
        SimulationSpec,
        write_protocol,
    )
    from myrmidon.workflows.force_matching.spec import ForceMatchingDesign

    ws = ws_ctx.workspace
    (ws.root / "bundle").mkdir()
    for name, text in (("parent.top", FOUR_ATOMS_TOP), ("isolated.top", FOUR_ATOMS_TOP + ";"),
                       ("fit.top", FOUR_ATOMS_TOP + "; fit"),
                       ("bundle/fit.top", FOUR_ATOMS_TOP + "; fit")):
        (ws.root / name).write_text(text)

    def ref(name):
        return ArtifactRef.from_path(ws.root / name, "topology", root=ws.root)

    ws.ledger.append(ProvenanceEvent(
        tool="force_matching_dataset", inputs=[ref("parent.top")],
        outputs=[ref("isolated.top")], result=DatasetSummary(
            name="d", reference="r", trajectory="t", topology="isolated.top", coords="c",
            selection="s", index="i", parameters="m", frames=1, training_frames=[0],
            held_out_frames=[])))
    ws.ledger.append(ProvenanceEvent(
        tool="force_matching_fit",
        inputs=[ref("isolated.top" if differs == "isolated" else "parent.top")],
        outputs=[ref("fit.top")],
        result=FitSummary(fit="fit_001.r0", dataset="d", stage="charges", topology="fit.top")))
    selected = "fit_001.r0"
    if differs == "intermediate":
        (ws.root / "fit.top").write_text(FOUR_ATOMS_TOP + "; edited")
        (ws.root / "fit2.top").write_text(FOUR_ATOMS_TOP + "; fit2")
        ws.ledger.append(ProvenanceEvent(
            tool="force_matching_fit", inputs=[ref("fit.top")], outputs=[ref("fit2.top")],
            result=FitSummary(fit="fit_001.r1", dataset="d", stage="charges",
                              topology="fit2.top", parent_fit=selected)))
        selected = "fit_001.r1"
    if differs == "parent":  # overwritten after the fit, before the mandate pins it
        (ws.root / "parent.top").write_text(FOUR_ATOMS_TOP + "; another")
    spec = SimulationSpec.model_validate({"system": {"files": [
        {"path": "parent.top", "kind": "topology"}]},
        "workflow": {"kind": "force_matching", "design": DESIGN}})
    write_protocol(ws, spec)
    held = Mandate(question="q", status="ready", digest="d",
                   system_pins=[Pin(path="parent.top",
                                    sha256=sha256_file(ws.root / "parent.top"))])
    (ws.root / "mandate.yaml").write_text("question: q\n")
    record_approval(ws, held, approver="researcher", via="terminal")
    stated = {**DESIGN, "endpoint": {**DESIGN["endpoint"], "required_improvement": 0.2}} \
        if differs == "design" else DESIGN
    ws.ledger.append(ProvenanceEvent(
        tool="force_matching_evaluate", outputs=[ref("bundle/fit.top")],
        result=FrozenEvaluationSummary(
            dataset="d", final_sha256=["x"], selected_fit=selected,
            design_digest=digest(ForceMatchingDesign.model_validate(stated)
                                 .model_dump(mode="json")),
            parent_topology_sha256=sha256_file(ws.root / "parent.top"),
            topology="bundle/fit.top", bundle="bundle",
            bundle_files={"fit.top": sha256_file(ws.root / "bundle/fit.top")},
            bundle_manifest_sha256="m", final_frames=1)))
    if differs == "bundle":
        (ws.root / "bundle/fit.top").write_text(FOUR_ATOMS_TOP + "; edited")
    fitted = spec.model_copy(update={"system": spec.system.model_copy(update={"files": [
        *spec.system.files, *SimulationSpec.model_validate({"system": {"files": [
            {"path": "bundle/fit.top", "kind": "topology"}]}}).system.files]})})
    assert unpinned_by(ws, fitted, held) == unpinned
