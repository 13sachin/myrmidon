"""What an approval binds: a mandate changed only by a revision the researcher approves, never
written over when its schema is older, and a protocol written again under it held to the
researcher's locks and the pinned system."""

import pytest
from tests.conftest import COMPLEX_STAGES as STAGES
from tests.conftest import MOVING, _approved

from myrmidon.core import mandate as mandates
from myrmidon.orchestration.mandate import (
    MandateShowRequest,
    MandateStatement,
    show_mandate,
    write_mandate,
)
from myrmidon.orchestration.protocol import ProtocolStatement, write_study_protocol


@pytest.fixture
def approved(ws_ctx, complex_system):
    """The complex's protocol and mandate written, and the mandate approved by the researcher."""
    _approved(ws_ctx, complex_system)
    return ws_ctx


#: the step a row calls, and the statement it reads the call as
STEPS = {"mandate": (write_mandate, MandateStatement),
         "protocol": (write_study_protocol, ProtocolStatement)}
REVISION = {"ceiling_core_h": 600.0, "revise": True, "reason": "more"}

# (the schema the mandate file states, the step called, what it is called with, the code it
# is refused with): an approved mandate changes only by a revision that says why; one older
# than schema 4 is read as the history it is and never written over, nor written under
WRITTEN = [
    (4, "mandate", {**REVISION, "reason": "a longer production"}, None),
    (4, "mandate", {"question": "Run 2 ns of production", "ceiling_core_h": 600.0},
     "MANDATE_CHANGE_NOT_A_REVISION"),
    (3, "mandate", REVISION, "MANDATE_SCHEMA_FROZEN"),
    (2, "mandate", REVISION, "MANDATE_SCHEMA_FROZEN"),
    (1, "mandate", REVISION, "MANDATE_SCHEMA_UNSUPPORTED"),
    (3, "protocol", {"stages": STAGES}, "MANDATE_SCHEMA_FROZEN"),
]


@pytest.mark.parametrize("schema,step,call,code", WRITTEN)
def test_an_approved_mandate_changes_only_by_a_revision(approved, schema, step, call, code):
    ws = approved.workspace
    held = ws.root / mandates.MANDATE_FILE
    held.write_text(held.read_text().replace("schema: 4", f"schema: {schema}", 1))
    before = (held.read_bytes(), (ws.root / "protocol.yaml").read_bytes())
    write, statement = STEPS[step]
    written = write(approved, statement.model_validate(call))
    assert ((written.error.code if written.error else None),
            before == (held.read_bytes(), (ws.root / "protocol.yaml").read_bytes())) == (
        code, code is not None)


def test_a_study_with_no_mandate_has_none_to_show(ws_ctx):
    assert show_mandate(ws_ctx, MandateShowRequest()).error.code == "MANDATE_ABSENT"


# (what the protocol is written again with, the code it is refused with): within the
# researcher's locks and the pinned system the approval stands; what breaks either is theirs
REWRITTEN = [
    ({"stages": [STAGES[0], {**STAGES[1], "duration_ps": 200}, *STAGES[2:]]}, None),
    ({"observables": {"pose": {"property": "rmsd", "target": "ligand",
                               "over": "production"}}}, None),
    ({"stages": [*STAGES[:3], {**STAGES[3], "duration_ps": 500}]}, "MANDATE_DECISION"),
    ({"stages": [STAGES[0], {**STAGES[1], "temperature_k": 310}, *STAGES[2:]]},
     "MANDATE_DECISION"),
    ({"system_files": [{"path": MOVING, "kind": "structure"},
                       {"path": "01_input/topol.top", "kind": "topology"}]}, "MANDATE_SYSTEM"),
]


@pytest.mark.parametrize("change,code", REWRITTEN)
def test_a_protocol_written_again_within_the_approval_leaves_it_standing(approved, change,
                                                                        code):
    ws = approved.workspace
    before = (ws.root / "protocol.yaml").read_bytes()
    written = write_study_protocol(approved, ProtocolStatement.model_validate(change))
    assert ((written.error.code if written.error else None), mandates.holding(ws) is not None,
            (ws.root / "protocol.yaml").read_bytes() == before) == (code, True, code is not None)
