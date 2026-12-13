"""protocol_write's params as a model writes them: a stage's restraints and its QM region's
components as one name, a line of names or a JSON list as text."""

import pytest

from myrmidon.tools.mandate import ProtocolWriteParams

MD = {"name": "nvt", "kind": "molecular_dynamics", "ensemble": "NVT", "temperature_k": 300,
      "duration_ps": 100}
QM = {"name": "hot", "kind": "molecular_dynamics", "regime": "qmmm", "ensemble": "NVT",
      "temperature_k": 300, "steps": 100}

# (what the stage states, its restraints as (target, atoms), its QM region's components): a
# restraint named by its target alone is that target; null is none; ``subsystems`` names the
# components
COERCED = [
    ({**MD, "restraints": "protein"}, [("protein", None)], None),
    ({**MD, "restraints": "protein, ligand"}, [("protein", None), ("ligand", None)], None),
    ({**MD, "restraints": '["protein", {"target": "ligand", "atoms": "all"}]'},
     [("protein", None), ("ligand", "all")], None),
    ({**MD, "restraints": ["protein", {"target": "ligand", "atoms": "backbone"}]},
     [("protein", None), ("ligand", "backbone")], None),
    ({**MD, "restraints": None}, [], None),
    ({**QM, "qm_region": {"components": "ligand", "charge": 0}}, [], ["ligand"]),
    ({**QM, "qm_region": {"subsystems": "ligand water", "charge": 0}}, [],
     ["ligand", "water"]),
    ({**QM, "qm_region": {"components": '["ligand"]', "charge": 0}}, [], ["ligand"]),
]


@pytest.mark.parametrize("stated,restraints,components", COERCED)
def test_restraints_and_qm_components_are_read_as_a_model_writes_them(stated, restraints,
                                                                      components):
    stage = ProtocolWriteParams.model_validate({"stages": [stated]}).stages[0].stage()
    assert ([(r.target, r.atoms) for r in stage.restraints],
            stage.qm_region.components if stage.qm_region else None) == (
        restraints, components)


def test_watch_authority_round_trips_through_the_model_tool_schema(ws_ctx):
    from myrmidon.core import mandate as mandates
    from myrmidon.core.tool import REGISTRY

    schema = REGISTRY.get("mandate_write").params_model.model_json_schema()
    terms = schema["$defs"]["WatchTerms"]
    defaults = {"wake_no_step_share": 0.1, "wake_on_inner_limit": True,
                "cancel_no_step_share": 0.25}
    assert terms["additionalProperties"] is False
    assert set(terms["properties"]) == {*defaults, "wake_stalled_share", "wake_qm_temperature"}
    assert schema["properties"]["watch"]["default"] is None
    assert schema["$defs"]["WatchTemperature"]["required"] == [
        "reference", "deviation_k", "consecutive_samples"]

    ws = ws_ctx.workspace
    (ws.root / "system.txt").write_text("synthetic system")
    proposal = {"question": "Observe the simulation", "ceiling_core_h": 1,
                "system_files": ["system.txt"]}
    draft = REGISTRY.call("mandate_write", ws_ctx, proposal)
    assert draft.ok and draft.watch == {} and draft.watch_suggestions == defaults
    assert "watch" not in mandates.read_mandate(ws).body()["recovery"]
    assert "request cancellation at 25%" in draft.text

    empty = REGISTRY.call("mandate_write", ws_ctx, {**proposal, "watch": {}})
    assert empty.ok and empty.watch == empty.watch_suggestions == {}
    shown = REGISTRY.call("mandate_show", ws_ctx, {})
    assert shown.watch == shown.watch_suggestions == {}

    edited = {"wake_no_step_share": draft.watch_suggestions["wake_no_step_share"],
              "wake_on_inner_limit": False}
    written = REGISTRY.call("mandate_write", ws_ctx, {**proposal, "watch": edited})
    assert written.ok and written.watch == edited
    assert "10% of the effective booking duration" in written.text
    assert "During a client outage only the scheduler's own limit" in written.text
    mandate = mandates.read_mandate(ws)
    assert mandates.approved_watch(ws, booking_digest=written.digest) is None
    mandates.record_approval(ws, mandate, approver="researcher", via="terminal")

    shown = REGISTRY.call("mandate_show", ws_ctx, {})
    assert shown.ok and shown.approved and shown.digest == written.digest
    assert shown.watch == edited and shown.watch_suggestions == {}
    assert mandates.approved_watch(ws, booking_digest=written.digest) == mandate.recovery.watch
    assert mandates.approved_watch(ws, booking_digest=draft.digest) is None

    path = ws.root / mandates.MANDATE_FILE
    path.write_text(path.read_text().replace("wake_no_step_share: 0.1",
                                            "wake_no_step_share: 0.2"))
    assert mandates.approved_watch(ws, booking_digest=written.digest) is None
