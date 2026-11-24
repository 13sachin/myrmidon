"""A refusal says what stopped the call and the one move that changes it.

A tool checks its own preconditions inline (`precheck`): a blocking finding stops the call
with the finding as the error; a finding that is a person's stops a model's call and not a
person's own; anything else rides on the result. The registry records a stopped call as
refused, never as run."""

import pytest
from pydantic import BaseModel

from myrmidon.core.observation import Observation
from myrmidon.core.tool import ToolRegistry, precheck, tool
from myrmidon.core.validation import Finding, Precondition, Theirs


def _checked(finding: Finding) -> ToolRegistry:
    reg = ToolRegistry()

    class P(BaseModel):
        hours: int = 24

    @tool("spend", description="submit", registry=reg)
    def spend(ctx, params: P) -> Observation:
        precheck(ctx, [finding])
        return Observation(ok=True, summary="ran")

    return reg


_FIELDS = {"id": "SOMETHING", "message": "it cannot run",
           "suggestion": "give it what it needs"}


# (the finding's severity, a person makes the call, the call runs)
CHECKS = [
    ("block", False, False),
    ("block", True, False),
    ("warn", False, False),
    ("warn", True, True),
    ("info", False, True),
]


@pytest.mark.parametrize("severity,person,runs", CHECKS)
def test_a_tools_own_check_stops_or_informs(ws_ctx, severity, person, runs):
    ws_ctx.person = "researcher" if person else None
    kind = {"block": Precondition, "warn": Theirs, "info": Finding}[severity]
    obs = _checked(kind(**_FIELDS)).call("spend", ws_ctx, {})
    assert obs.ok is runs
    assert [f.id for f in obs.findings] == ["SOMETHING"]
    event = list(ws_ctx.workspace.ledger.events())[-1]
    if runs:
        assert obs.error is None and event.kind == "call"
    else:
        assert obs.error.code == "SOMETHING" and event.kind == "gate_refused"
        assert obs.error.hint == ("give it what it needs" if severity == "block"
                                  else obs.error.hint)


# --- the choices of a study -------------------------------------------------------------


def test_a_choice_of_an_undeclared_kind_is_not_a_choice():
    from pydantic import ValidationError

    from myrmidon.core.validation import ModelingChoice

    with pytest.raises(ValidationError):
        ModelingChoice(id="mood:x", kind="mood", subject="x", candidates=())


def test_only_the_harness_settles_a_choice_by_the_method():
    from pydantic import ValidationError

    from myrmidon.core.validation import ChoiceSettlement

    with pytest.raises(ValidationError):
        ChoiceSettlement(choice_id="shade:x", by="method")


def test_a_settlement_by_the_method_reads_back_from_the_harness_record():
    from myrmidon.core.validation import ChoiceSettlement

    written = ChoiceSettlement.by_harness(choice_id="shade:x", by="method", chosen="red")
    assert ChoiceSettlement.by_harness(**written.model_dump()).by == "method"


def _identifiers() -> set[str]:
    """Every name a model addresses the harness by: each tool's name, and each of its
    parameters' names and literal values that is written as an identifier (with an
    underscore), as distinct from a word of the field's language."""
    import typing

    import myrmidon.tools
    from myrmidon.core.tool import REGISTRY

    myrmidon.tools.register_all()
    names = set()
    for spec in REGISTRY.specs():
        names.add(spec.name)
        for name, field in spec.params_model.model_fields.items():
            names.add(name)
            stack = [field.annotation]
            while stack:
                kind = stack.pop()
                stack += list(typing.get_args(kind))
                if isinstance(kind, str):
                    names.add(kind)
    return {name for name in names if "_" in name}


def _choice_texts() -> list[str]:
    """Every text of a choice a researcher reads, for a ligand of two states with a
    deposited contact: the question with its states, notes and facts, the result's
    statement of them, and the approval's lines for each way the choice can be settled."""
    from myrmidon.core.evidence import PreparedForm
    from myrmidon.core.mandate import derived_choice, proposal_lines
    from myrmidon.core.provenance import ProvenanceEvent
    from myrmidon.core.validation import NOBODY, ChoiceSettlement, ModelingChoice
    from myrmidon.engines.structure.prepare import contact_facts
    from myrmidon.knowledge.databases import candidate_states

    heavy = {"C1": "C", "N1": "N", "N2": "N"}
    drawn = {"hydrogens": 4, "charge": 0, "attached": {"C1": 1, "N1": 1, "N2": 2}}
    record = {**drawn, "cid": 1}
    cation = {"hydrogens": 5, "charge": 1, "attached": {"C1": 1, "N1": 2, "N2": 2},
              "started_from": "compound_record", "tautomer_atoms": "N1,N2"}
    computed = {"ph": 7.4, "started_from": "compound_record", "states": [cation], "unread": []}
    unread = {"ph": 7.4, "states": [], "unread": ["the model failed"]}
    pocket = {"cutoff_a": 3.5, "looked_for": True, "contacts": [
        {"ligand_atom": "N1", "partner": "A:ASP10:OD1", "distance_a": 2.9, "kept": False}]}
    texts = []
    for at_ph in (computed, unread):
        found = candidate_states(heavy, {"from_dictionary": drawn, "from_record": record,
                                         "add_at_ph": at_ph})
        choice = ModelingChoice(
            id="ligand_state:LIG", kind="ligand_state", subject="LIG", about="LIG.pdb",
            candidates=found["candidates"],
            facts=(*contact_facts(pocket, "1abc.cif"), *found["not_computed"]))
        texts.append(choice.question())
        form = PreparedForm(molecule="LIG", hydrogens=5, net_charge=1, mode="x")
        for who in ({"by": "researcher", "said": "the cation"},
                    {"by": "model", "said": "you decide", "basis": "its contacts"},
                    {"by": "model", "said": NOBODY, "basis": "its contacts"},
                    {"by": "protocol", "protocol": "dimorphite_dl"},
                    {"by": "method"}):
            event = ProvenanceEvent(tool="t", choices_settled=[ChoiceSettlement.by_harness(
                choice_id=choice.id, chosen=choice.candidates[-1].key, **who)])
            texts += proposal_lines(derived_choice(event, form, choice))
    return texts


def test_no_text_of_a_choice_names_a_tool_a_parameter_or_a_mode():
    import re

    words = set(re.findall(r"[A-Za-z_]+", " ".join(_choice_texts())))
    assert words & _identifiers() == set()
