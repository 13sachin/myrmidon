
import pytest
from pydantic import ValidationError

from myrmidon.core.mandate import Decision, Decisions, Mandate, Proposal, choices
from myrmidon.core.simulation import Hamiltonian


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
    assert Decision.model_validate({"said": "x", "locks": given}).locks == read


def test_the_approval_lists_each_proposed_choice_one_line_the_charge_first():
    proposed = [Proposal(what="2 fs time step with h-bond constraints", source="protocol"),
                Proposal(what="the ligand at net charge -1",
                         keys={"net_charge": -1}, target="ligand_parametrize",
                         source="its carboxylate deprotonated at pH 7")]
    listed = choices(Decisions(proposed=proposed))
    shown_at = [next(i for i, line in enumerate(listed) if p.what in line) for p in proposed]
    assert shown_at[1] < shown_at[0]


# (a stage as an older mandate states it, the kind it is now): read by its present name,
# hashed as written, so the approval it was given still holds
LEGACY_KINDS = [
    ({"kind": "minimize"}, "energy_minimization"),
    ({"kind": "dynamics", "ensemble": "NVE", "steps": 10}, "molecular_dynamics"),
    ({"kind": "single_point"}, "single_point_calculation"),
    ({"kind": "parameter_fit", "fit_mode": "charges"}, "force_matching"),
]


@pytest.mark.parametrize("stage,now", LEGACY_KINDS)
def test_an_older_stage_kind_reads_as_its_present_name_and_is_hashed_as_written(stage, now):
    mandate = Mandate.model_validate({"question": "q", "method": {"stages": [
        {"name": "s", **stage}]}})
    assert (mandate.method.stages[0].kind, mandate.body()["method"]["stages"][0]["kind"]) == (
        now, stage["kind"])


def test_a_mandate_approved_before_keeps_its_digest():
    """A mandate written before proposals could carry an event or references
    (fixtures/mandate/README.md)."""
    from pathlib import Path

    import yaml

    from myrmidon.core.mandate import compute_digest

    text = (Path(__file__).parents[2] / "fixtures" / "mandate" / "approved_mandate.yaml")
    mandate = Mandate.model_validate(yaml.safe_load(text.read_text()))
    assert compute_digest(None, mandate) == mandate.digest


def test_approval_shows_the_preparation_held_by_a_researcher_decision():
    from myrmidon.core.mandate import Decision, proposal_lines

    prepared = Proposal(what="LIG prepared with 12 hydrogens", event="ev-prepared",
                        source="the supplied form")
    decisions = Decisions(yours=[Decision(said="use this form", preparations=[prepared])])
    listed = choices(decisions)
    assert all(line in listed for line in proposal_lines(prepared))




def test_approval_shows_the_recorded_method_evidence():
    from myrmidon.core.mandate import System, render

    evidence = "light: covers H,C; compatible; cutoff 70 Ry (tutorial)"
    mandate = Mandate(question="q", system=System(hamiltonian=Hamiltonian(
        qm={"method": "light"}, evidence=[evidence])))
    assert evidence in render(mandate)


@pytest.mark.parametrize("changed,destination,role,unchanged", [
    ("original", "input.inp", "cpmd_input", True),
    ("pin", "input.inp", "cpmd_input", False),
    ("original", "other.inp", "cpmd_input", False),
    ("original", "input.inp", "companion", False),
])
def test_a_seeds_identity_is_its_pinned_bytes_and_places(ws_ctx, changed, destination, role,
                                                         unchanged):
    from myrmidon.core.mandate import Mandate, compute_digest
    from myrmidon.core.simulation import pin_file

    ws = ws_ctx.workspace
    original = ws.root / "original"
    original.write_bytes(b"supplied bytes")
    pin = pin_file(ws, "native.inp", original.read_bytes())
    mandate = Mandate.model_validate({"question": "q", "method": {"stages": [{
        "name": "run", "kind": "task", "regime": "qmmm", "seed": {"files": [
            {"source": "original", "destination": "input.inp", "role": "cpmd_input",
             "pin": pin.model_dump()}, {"source": "t", "destination": "run.tpr",
                                        "role": "tpr", "pin": pin.model_dump()}]}}]}})
    digest = compute_digest(ws, mandate)
    seed = mandate.method.stages[0].seed
    seed.files[0].role = role
    seed.files[0].destination = destination
    {"original": original, "pin": ws.resolve(pin.path)}[changed].write_bytes(b"changed bytes")
    assert (compute_digest(ws, mandate) == digest) == unchanged



def test_a_missing_seed_pin_changes_approval_identity(ws_ctx):
    from myrmidon.core.mandate import compute_digest, pinned_changes
    from myrmidon.core.simulation import pin_file

    pin = pin_file(ws_ctx.workspace, "supplied.mdp", b"supplied")
    mandate = Mandate(question="q", method={"stages": [{"name": "supplied", "kind": "task",
        "seed": {"files": [{"source": "a", "destination": "a", "role": "mdp", "pin": pin}]}}]})
    digest = compute_digest(ws_ctx.workspace, mandate)
    ws_ctx.workspace.resolve(pin.path).unlink()
    assert compute_digest(ws_ctx.workspace, mandate) != digest
    assert pinned_changes(ws_ctx.workspace, mandate)



@pytest.mark.parametrize("schema", [2, 3])
def test_a_qm_part_named_by_its_preset_is_hashed_as_it_was_approved(schema):
    """The orthogonal QM fields, unset, leave the digest's input as it was."""
    mandate = Mandate.model_validate({
        "question": "q", "schema": schema,
        "system": {"hamiltonian": {"mm": "amber", "qm": {"method": "blyp_mt", "cutoff_ry": 70}}}})
    assert mandate.body()["system"]["hamiltonian"]["qm"] == {"method": "blyp_mt",
                                                             "cutoff_ry": 70.0}



# (the schema key of the mandate file on disk, the refusal it is): a schema 2 study is history
@pytest.mark.parametrize("text,code", [
    ("schema: 1\nquestion: q\n", "MANDATE_SCHEMA_UNSUPPORTED"),
    ("schema: 2\nquestion: q\n", "MANDATE_SCHEMA_FROZEN"),
    ("schema: 3\nquestion: q\n", None),
    (None, None),
])
def test_a_mandate_file_older_than_schema_3_is_refused_for_what_it_is(ws_ctx, text, code):
    from myrmidon.core.mandate import MANDATE_FILE, schema_refusal

    if text is not None:
        (ws_ctx.workspace.root / MANDATE_FILE).write_text(text)
    refusal = schema_refusal(ws_ctx.workspace)
    assert (refusal.id if refusal else None) == code

