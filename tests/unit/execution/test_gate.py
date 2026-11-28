"""The submission gate: a real booking on files a simulated run wrote."""

import pytest

from myrmidon.core.tool import REGISTRY


def test_a_real_booking_on_what_a_simulated_run_wrote_is_refused(ws_ctx, nvt_ran_once):
    """The study ran simulated; its continuation booked for real would run on placeholders."""
    from tests.unit.findings_catalog import blocking

    from myrmidon.execution.local import LocalBackend

    ws_ctx.backend = LocalBackend()
    obs = REGISTRY.call("stage_run", ws_ctx, {"stage": "nvt", "continue_run": True,
                                              "extend_ps": 1.0, "preview": True})
    assert "BOOKING_ON_SYNTHETIC_INPUT" in {f.id for f in blocking(obs)}



@pytest.mark.parametrize("case,code", [("allowed", None), ("budget", "MANDATE_CEILING"),
    ("violated_key", "MANDATE_DECISION"), ("unread_lock", "MANDATE_DECISION"),
    ("no_protocol", "MANDATE_DECISION")])
def test_a_compiled_seeds_submission_authority(supplied_study, case, code):
    from myrmidon.core import mandate as mandates
    from myrmidon.core.tool import CALL_MANDATE
    from myrmidon.execution.gate import submission_gate
    from myrmidon.tools.stage import StageRunParams

    ctx, ws = supplied_study, supplied_study.workspace
    mandate = mandates.read_mandate(ws)
    if case == "budget":
        mandate.ceiling_core_h = 0.0001
    if case == "violated_key":
        mandate.locks.append(mandates.LockRule(said="one step", target="supplied",
                                               keys={"&CPMD/MAXSTEP": 1}))
    if case == "no_protocol":  # a lock on a stage no protocol on disk states binds the job
        mandate.locks.append(mandates.LockRule(said="one step", target="supplied",
                                               locks={"supplied.steps": 1}))
    if case == "unread_lock":
        mandate.locks.append(mandates.LockRule(said="chosen temperature",
                                               locks={"supplied.temperature_k": 300}))
    mandate = mandates.write_mandate(ws, mandate)
    mandates.record_approval(ws, mandate, approver="researcher", via="terminal")
    params = StageRunParams(stage="supplied", walltime_min=1, cores=2).sized(ctx)
    if case == "no_protocol":
        (ws.root / "protocol.yaml").unlink()
    token = CALL_MANDATE.set(mandate.digest)
    try:
        found, checked = submission_gate(ctx, params, "stage_run")
    finally:
        CALL_MANDATE.reset(token)
    assert "mandate_system" in checked
    assert (code in {f.id for f in found}) if code else not [
        f for f in found if f.severity in {"block", "warn"}]
    assert not any(event.tool == "stage_run" and event.ok for event in ws.ledger.events())


def test_no_job_is_booked_under_an_older_schemas_mandate(supplied_study):
    from myrmidon.core import mandate as mandates
    from myrmidon.core.tool import CALL_MANDATE
    from myrmidon.execution.gate import submission_gate
    from myrmidon.tools.stage import StageRunParams

    ctx, ws = supplied_study, supplied_study.workspace
    mandate = mandates.read_mandate(ws)
    held = ws.root / mandates.MANDATE_FILE
    held.write_text(held.read_text().replace("schema: 4", "schema: 3", 1))
    params = StageRunParams(stage="supplied", walltime_min=1, cores=2).sized(ctx)
    token = CALL_MANDATE.set(mandate.digest)
    try:
        found, checked = submission_gate(ctx, params, "stage_run")
    finally:
        CALL_MANDATE.reset(token)
    assert ("mandate_schema" in checked, [f.id for f in found if f.severity == "block"]) == (
        True, ["MANDATE_SCHEMA_FROZEN"])
