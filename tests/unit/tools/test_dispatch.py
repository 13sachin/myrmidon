"""Each tool reaching its step: a model's call read by the tool's params, run, and recorded
on the ledger under the step's name. What each step does with the call is held at its
owner; a loud refusal from the step itself proves the call reached it."""

from pathlib import Path

import pytest

import myrmidon.tools as basic
from myrmidon.core.tool import REGISTRY, STEPS

basic.register_all()

GMX = Path(__file__).parents[2] / "fixtures" / "gromacs"
S, T = "01_input/conf.gro", "01_input/topol.top"
FAILS = {"returncode": 1, "stderr": "Fatal error"}

#: how a call that reached its step ended: it succeeded, the step returned a refusal stating
#: its code, or the step raised a refusal of its own (a crash is none of these)
OK, REFUSED, RAISED = "ok", "refused", "raised"

# each registered tool: (a minimal call of it on the protein and ligand under an approved
# NVT stage, how it ends). A call to an outside service is refused offline, a quick engine
# call not answered below fails as the engine did, a scene is refused where no renderer
# is discovered, and stage_run walks its stages with through.
DISPATCH = {
    "catalog_lookup": ({}, OK),
    "complex_assemble": ({"structure": S, "topology": T, "ligand_structure": S,
                          "ligand_itp": T}, REFUSED),
    "decision_record": ({"category": "method", "subject": "thermostat",
                         "choice": "v-rescale", "basis": {"says": "the stage's ensemble"}},
                        OK),
    "doctor": ({}, OK),
    "fetch_pdb": ({"pdb_id": "1abc"}, REFUSED),
    "file_check": ({"path": T}, OK),
    "file_read": ({"path": T}, OK),
    "file_write": ({"path": "notes.txt", "content": "x"}, OK),
    "force_matching_dataset": ({"name": "reference", "sources": [{"stage": "nvt"}]}, REFUSED),
    "force_matching_evaluate": ({"dataset": "absent", "selected_fit": "fit_001.r0"},
                                "gate_refused"),
    "force_matching_fit": ({"dataset": "absent", "stage": "charges"}, "gate_refused"),
    "gmx_editconf": ({"structure": S, "box_type": "cubic", "distance_nm": 1.0}, REFUSED),
    "gmx_genion": ({"topology": T, "structure": S}, REFUSED),
    "gmx_genrestr": ({"structure": S, "group": "2", "force_constants": [1000, 1000, 1000],
                      "topology": T}, REFUSED),
    "gmx_make_ndx": ({"structure": S, "commands": ["r LIG"]}, OK),
    "gmx_pdb2gmx": ({"structure": S, "forcefield": "amber03", "water": "spc"}, REFUSED),
    "gmx_solvate": ({"structure": S, "topology": T}, REFUSED),
    "inputset_apply": ({"stage": "nvt", "structure": S, "topology": T}, OK),
    "job_cancel": ({"job_id": "absent"}, REFUSED),
    "job_status": ({"job_id": "absent"}, REFUSED),
    "knowledge_search": ({"query": "thermostat"}, OK),
    "ligand_parametrize": ({"structure": S, "net_charge": 0, "atom_types": "gaff2",
                            "charge_method": "bcc"}, REFUSED),
    "lookup": ({"source": "pubchem", "query": "acetone"}, REFUSED),
    "mandate_show": ({}, OK),
    "mandate_write": ({}, REFUSED),
    "observable_measure": ({}, REFUSED),
    "protocol_preview": ({"protocol": "absent"}, REFUSED),
    "protocol_write": ({}, OK),
    "qm_region": ({"topology": T, "coords": S, "padding_nm": 0.3, "components": ["ligand"]},
                 REFUSED),
    "script_run": ({"code": "print(1)"}, REFUSED),
    "session_summary": ({}, OK),
    "skill_lookup": ({}, OK),
    "snapshot_select": ({}, REFUSED),
    "stage_inspect": ({}, REFUSED),
    "stage_prepare": ({"stage": "nvt"}, OK),
    "stage_run": ({"stage": "nvt", "through": "nvt"}, OK),
    "structure_select": ({"structure": S, "chains": ["A"]}, REFUSED),
    "study_attention": ({}, OK),
    "study_ledger": ({"what": "findings"}, OK),
    "study_list": ({"all": True}, OK),
    "study_status": ({}, OK),
    "study_create": ({"name": "other", "description": "x"}, OK),
    "study_open": ({}, OK),
    "study_report": ({}, OK),
    "system_build": ({"structure": S, "forcefield": "amber03", "water": "spc",
                      "box_type": "cubic", "distance_nm": 1.0}, REFUSED),
    "trajectory_join": ({"stage": "nvt"}, REFUSED),
    "viz_command": ({"commands": ["view"]}, REFUSED),
    "viz_open": ({"structure": S}, REFUSED),
}


def ended(obs) -> str:
    if obs.ok:
        return OK
    if obs.failure is None:
        return REFUSED
    crashed = obs.failure == "raised" and obs.error.code == "RAISED"
    return f"crashed: {obs.error.message}" if crashed else obs.failure


@pytest.mark.parametrize("name", sorted(s.name for s in REGISTRY.specs()))
def test_a_tool_call_reaches_its_step(ws_ctx, engine, nvt_system, name):
    call, how = DISPATCH[name]
    engine.answer("gromacs", **FAILS)
    engine.answer("script", **FAILS)
    engine.answer("gromacs", "make_ndx", writes={"-o": GMX / "build_make_ndx.ndx"})
    obs = REGISTRY.call(name, ws_ctx, call)
    step = next(s.name for s in STEPS.values() if s.fn is REGISTRY.function(name))
    recorded = [ev.tool for ev in ws_ctx.workspace.ledger.events()
                if ev.event_id == obs.provenance_id]
    # a call that leaves nothing to record (a reading of the ledger, a walk whose stages
    # are each their own call) is on the ledger under no name
    assert (ended(obs), recorded) == (how, [step] if obs.record else [])
