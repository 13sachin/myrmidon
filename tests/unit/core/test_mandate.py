"""The mandate as the guardrails an approval signs: what it reads, what its digest binds, and
an older study's mandate read as the history it is."""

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


def _pin(name: str, digit: str) -> dict:
    return {"path": f"system/{name}.json", "sha256": digit * 64}


MD = {"name": "md", "kind": "molecular_dynamics", "ensemble": "NVT", "temperature_k": 300,
      "steps": 10, "restraints": ["protein"]}
SAMPLED = {**MD, "name": "sampled", "sampling_ps": 1}
HELD = {"hamiltonian": {"mm": "amber"}, "system": {"resolved": {"protein": _pin("protein", "0")}},
        "stages": [MD, SAMPLED]}


# (the protocol's part written again, as it is then; whether a stage prepared before stands):
# what is measured over a stage that states its sampling, or the atoms only a measurement
# names, is not what is run; an observable over a stage that states none sets its frames
@pytest.mark.parametrize("part,written,stands", [
    ("observables", {"energy": {"property": "potential_energy", "over": "sampled"}}, True),
    ("observables", {"energy": {"property": "potential_energy", "over": "md"}}, False),
    ("system", {"selections": {"pocket": {"of": "protein", "residues": ["57"]}},
                "resolved": {"protein": _pin("protein", "0"), "pocket": _pin("pocket", "1")}},
     True),
    ("system", {"resolved": {"protein": _pin("protein", "2")}}, False),
    ("stages", [{**MD, "temperature_k": 310}, SAMPLED], False),
    ("hamiltonian", {"mm": "charmm36"}, False),
])
def test_a_stage_prepared_stands_while_what_is_simulated_is_unchanged(ws_ctx, part, written,
                                                                       stands):
    from myrmidon.core.mandate import prepared_under, write_mandate
    from myrmidon.core.simulation import SimulationSpec, write_protocol

    ws = ws_ctx.workspace
    write_protocol(ws, SimulationSpec.model_validate(HELD))
    write_mandate(ws, Mandate(question="q"))
    under = prepared_under(ws)
    write_protocol(ws, SimulationSpec.model_validate({**HELD, part: written}))
    assert (prepared_under(ws) == under) == stands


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
