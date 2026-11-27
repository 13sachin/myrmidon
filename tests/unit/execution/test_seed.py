"""A stage compiled on the researcher's own deck: the seed between the template and the
stage."""

import pytest

from myrmidon.execution.seed import seeded
from myrmidon.knowledge.catalog import load
from myrmidon.knowledge.inputsets import Resolution

SEED = "seed:run.mdp@0123456789ab"


# (a compiled key, its value and origin; the seed's value for it; the value written, its
# origin, whether the seed is said to be superseded). What ships gives way to the seed; the
# stage's terms, the system's facts, the mandate's settled choices, the step the stage's
# length is counted in and the caller's overrides hold over it.
@pytest.mark.parametrize("key, value, origin, deck, written, by, said", [
    ("dt", 0.002, "method:amber@v1", 0.001, 0.002, "method:amber@v1", True),
    ("dt", 0.002, "mandate:1 fs", 0.001, 0.002, "mandate:1 fs", True),
    ("nstxout-compressed", 5000, "default:sampling", 100, 100, SEED, False),
    ("nstcalcenergy", 100, "template:gromacs.dynamics@v3", 10, 10, SEED, False),
    ("rcoulomb", 1.0, "method:amber@v1", 1.2, 1.2, SEED, False),
    ("ref-t", 300, "stage:nvt.temperature_k", 310, 300, "stage:nvt.temperature_k", True),
    ("tc-grps", "Protein SOL", "system:coupling_groups", "System", "Protein SOL",
     "system:coupling_groups", True),
    ("nsteps", 500, "user", 1000, 500, "user", True),
], ids=["step", "settled_step", "method_default", "template", "method", "stage_term",
        "system_fact", "override"])
def test_a_seed_sits_between_the_template_and_the_stage(key, value, origin, deck, written,
                                                        by, said):
    resolution = Resolution(inputset="gromacs.dynamics", version=3,
                            values={key: value}, origin={key: origin})
    found = seeded(resolution, {key.replace("-", "_"): deck, "integrator": "nm"}, SEED,
                   load("gromacs"), frozenset({"dt"}))
    held = next(k for k in resolution.values if k.replace("-", "_") == key.replace("-", "_"))
    assert (resolution.values[held], resolution.origin[held], resolution.values["integrator"],
            [f.id for f in found]) == (written, by, "nm",
                                       ["SEED_VALUE_SUPERSEDED"] if said else [])


def _stage(regime, files):
    from myrmidon.core.mandate import Stage

    return Stage.model_validate({"name": "s", "kind": "task", "regime": regime,
                                 "qm_region": {"components": ["ligand"]} if regime != "mm"
                                 else None, "seed": {"files": files}})


# (the stage's regime, its seed's deck; the refusal). A deck of an engine the stage's regime
# does not run is read by nothing.
@pytest.mark.parametrize("regime, role, codes", [
    ("mm", "cpmd_input", ["SEED_DECK_UNREAD"]),
    ("qmmm", "cpmd_input", []),
], ids=["qm_deck_on_classical_stage", "qm_deck_on_coupled_stage"])
def test_a_seed_deck_no_template_renders_stops_the_stage(regime, role, codes):
    from myrmidon.engines.registry import rendered_files
    from myrmidon.execution.seed import seed_deck_findings
    from myrmidon.knowledge.methods import TemplateStore, templates_for

    stage = _stage(regime, [{"source": "a", "destination": "a", "role": role}])
    rendered = {rendered_files()[t.renders][0] for t in templates_for(
        stage.model_dump(mode="json"), TemplateStore.default())}
    assert [f.id for f in seed_deck_findings(stage, rendered)] == codes


#: the bytes a companion was approved with
APPROVED = b"DISTANCE ATOMS=1,2 LABEL=d\n"


# (what is beside the stage under the companion's role, the call's own inputs; the refusals)
@pytest.mark.parametrize("held, given, codes", [
    (APPROVED, {}, []),
    (b"DISTANCE ATOMS=1,3 LABEL=d\n", {}, ["SEED_COMPANION_CHANGED"]),
    (None, {}, ["SEED_COMPANION_CHANGED"]),
    (APPROVED, {"companion:plumed.dat": "other.dat"}, ["SEED_COMPANION_GIVEN"]),
], ids=["as_approved", "edited_after_preparation", "absent", "named_by_the_call"])
def test_a_companion_runs_only_as_approved(ws_ctx, held, given, codes):
    from myrmidon.core.mandate import pin_file
    from myrmidon.execution.seed import companion_findings

    ws = ws_ctx.workspace
    pin = pin_file(ws, "plumed.dat", APPROVED)
    stage = _stage("mm", [{"source": "x.mdp", "destination": "x.mdp", "role": "mdp"},
                          {"source": "plumed.dat", "destination": "plumed.dat",
                           "role": "companion", "pin": pin.model_dump()}])
    beside = ws.root / "plumed.dat"
    inputs = {"companion:plumed.dat": beside} if held is not None else {}
    beside.write_bytes(held or b"")
    assert [f.id for f in companion_findings(ws, stage, inputs, given)] == codes
