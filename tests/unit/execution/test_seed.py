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
    ("nstcalcenergy", 100, "template:gromacs.molecular_dynamics@v3", 10, 10, SEED, False),
    ("rcoulomb", 1.0, "method:amber@v1", 1.2, 1.2, SEED, False),
    ("ref-t", 300, "stage:nvt.temperature_k", 310, 300, "stage:nvt.temperature_k", True),
    ("tc-grps", "Protein SOL", "system:coupling_groups", "System", "Protein SOL",
     "system:coupling_groups", True),
    ("nsteps", 500, "user", 1000, 500, "user", True),
], ids=["step", "settled_step", "method_default", "template", "method", "stage_term",
        "system_fact", "override"])
def test_a_seed_sits_between_the_template_and_the_stage(key, value, origin, deck, written,
                                                        by, said):
    resolution = Resolution(inputset="gromacs.molecular_dynamics", version=3,
                            values={key: value}, origin={key: origin})
    found = seeded(resolution, {key.replace("-", "_"): deck, "integrator": "nm"}, SEED,
                   load("gromacs"), frozenset({"dt"}))
    held = next(k for k in resolution.values if k.replace("-", "_") == key.replace("-", "_"))
    assert (resolution.values[held], resolution.origin[held], resolution.values["integrator"],
            [f.id for f in found]) == (written, by, "nm",
                                       ["SEED_VALUE_SUPERSEDED"] if said else [])


def _stage(regime, files):
    from myrmidon.core.simulation import Stage

    return Stage.model_validate({"name": "s", "kind": "task", "regime": regime,
                                 "qm_region": {"components": ["ligand"]} if regime != "mm"
                                 else None, "seed": {"files": files}})


# (the stage's regime, its seed's deck; the refusal). A deck of an engine the stage's regime
# does not run is read by nothing.
@pytest.mark.parametrize("regime, role, codes", [
    ("mm", "cpmd_input", ["SEED_DECK_UNREAD"]),
    ("qmmm", "cpmd_input", []),
    ("qmmm", "qm_input", []),
], ids=["qm_deck_on_classical_stage", "qm_deck_on_coupled_stage", "qm_input_on_coupled_stage"])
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


# (what is beside the stage under the companion's role, the call's own inputs, the run's other
# files by role; the refusals). A companion named as a file of the run would overwrite it
@pytest.mark.parametrize("held, given, runs, codes", [
    (APPROVED, {}, {}, []),
    (b"DISTANCE ATOMS=1,3 LABEL=d\n", {}, {}, ["SEED_COMPANION_CHANGED"]),
    (None, {}, {}, ["SEED_COMPANION_CHANGED"]),
    (APPROVED, {"companion:plumed.dat": "other.dat"}, {}, ["SEED_COMPANION_GIVEN"]),
    (APPROVED, {}, {"mdp": "run/plumed.dat"}, ["SEED_COMPANION_COLLIDES"]),
], ids=["as_approved", "edited_after_preparation", "absent", "named_by_the_call",
        "named_as_a_run_file"])
def test_a_companion_runs_only_as_approved(ws_ctx, held, given, runs, codes):
    from myrmidon.core.simulation import pin_file
    from myrmidon.execution.seed import companion_findings

    ws = ws_ctx.workspace
    pin = pin_file(ws, "plumed.dat", APPROVED)
    stage = _stage("mm", [{"source": "x.mdp", "destination": "x.mdp", "role": "mdp"},
                          {"source": "plumed.dat", "destination": "plumed.dat",
                           "role": "companion", "pin": pin.model_dump()}])
    beside = ws.root / "plumed.dat"
    inputs = {"companion:plumed.dat": beside} if held is not None else {}
    inputs |= {role: ws.root / path for role, path in runs.items()}
    beside.write_bytes(held or b"")
    assert [f.id for f in companion_findings(ws, stage, inputs, given)] == codes


# (the bytes at the seed deck's pinned path; the refusal). A deck renders only at the bytes
# the researcher approved.
@pytest.mark.parametrize("held, codes", [
    (b"integrator = nm\n", []),
    (b"integrator = md\n", ["SEED_CHANGED"]),
    (None, ["SEED_CHANGED"]),
], ids=["as_approved", "edited_after_approval", "absent"])
def test_a_seed_deck_renders_only_as_approved(ws_ctx, held, codes):
    from myrmidon.core.simulation import pin_file
    from myrmidon.execution.seed import deck_findings

    ws = ws_ctx.workspace
    pin = pin_file(ws, "run.mdp", b"integrator = nm\n")
    stage = _stage("mm", [{"source": "run.mdp", "destination": "run.mdp", "role": "mdp",
                           "pin": pin.model_dump()}])
    pinned = ws.resolve(pin.path)
    pinned.unlink()
    if held is not None:
        pinned.write_bytes(held)
    resolution = Resolution(inputset="gromacs.molecular_dynamics", version=3,
                            values={"integrator": "nm"}, origin={"integrator": "user"})
    found = deck_findings(ws, stage, "mdp", lambda path: {"integrator": "nm"}, load("gromacs"),
                          resolution, frozenset())
    assert [f.id for f in found] == codes


VDW_SECTION = (b"&VDW\n EMPIRICAL CORRECTION\n  VDW PARAMETERS\n  ALL DFT-D2\n"
               b" END EMPIRICAL CORRECTION\n&END\n")


def _compiled(ws_ctx, monkeypatch, overrides):
    from tests.unit.engines.mimic.test_supplied import supplied_stage

    from myrmidon.execution.seed import prepare_compiled

    monkeypatch.delenv("CPMD_PP_LIBRARY_PATH", raising=False)
    monkeypatch.delenv("PP_LIBRARY_PATH", raising=False)
    stage = supplied_stage(ws_ctx)
    return stage, prepare_compiled(ws_ctx, stage, overrides, [])


def _supplied():
    from tests.unit.engines.mimic.test_supplied import SUPPLIED

    return SUPPLIED


# (the caller's overrides; the prepared CPMD input). Every byte the keys do not set is the
# supplied one: other sections, comments, indentation, the &MIMIC CUTOFF DISTANCE beside
# &SYSTEM's CUTOFF; removing what the input does not state changes nothing.
@pytest.mark.parametrize("overrides, prepared", [
    ({}, _supplied()),
    ({"&SYSTEM/CUTOFF": "90."}, _supplied().replace(b" CUTOFF\n  70\n", b" CUTOFF\n  90.\n")),
    ({"&CPMD/MAXSTEP": None}, _supplied().replace(b" MAXSTEP\n  20\n", b"")),
    ({"&CPMD/LSD": True}, _supplied().replace(b"  1\n&END\n\n&SYSTEM",
                                              b"  1\n LSD\n&END\n\n&SYSTEM")),
    ({"&VDW/EMPIRICAL CORRECTION": "VDW PARAMETERS\nALL DFT-D2"}, _supplied() + VDW_SECTION),
    ({"&CPMD/LSD": None, "&VDW/EMPIRICAL CORRECTION": False}, _supplied()),
], ids=["none", "cutoff", "removed", "added_keyword", "added_section", "absent_removed"])
def test_a_compiled_seed_takes_overrides_as_recorded_splices(ws_ctx, monkeypatch, overrides,
                                                              prepared):
    from myrmidon.core.artifacts import derived_from

    stage, obs = _compiled(ws_ctx, monkeypatch, overrides)
    ws = ws_ctx.workspace
    written = ws.resolve(obs.files["cpmd_input"])
    pin = stage.seed.deck("cpmd_input").pin
    copies = {role: ws.resolve(path).read_bytes() for role, path in obs.files.items()
              if role != "cpmd_input"}
    assert (written.read_bytes(), derived_from(written, ws.resolve(pin.path), pin.sha256),
            copies) == (prepared, True, {
                f.role if f.role != "companion" else f"companion:{f.destination}":
                ws.resolve(f.pin.path).read_bytes() for f in stage.seed.files
                if f.role != "cpmd_input"})


# (keys with no single place in a compiled seed; the refusal)
@pytest.mark.parametrize("overrides, code", [
    ({"&MIMIC/PATHS": "/elsewhere"}, "SEED_OVERRIDE_UNPLACED"),
    ({"&CPMD/NOSE IONS": "300. 3000.", "&CPMD/NOSE IONS MASSIVE": "300. 3000."},
     "SEED_OVERRIDE_UNPLACED"),
    ({"nsteps": 100}, "SEED_OVERRIDE_UNREAD"),
], ids=["execution_owned", "one_keyword_twice", "a_key_of_the_compiled_tpr"])
def test_a_key_with_no_single_place_in_a_compiled_seed_stops(ws_ctx, monkeypatch, overrides,
                                                             code):
    assert _compiled(ws_ctx, monkeypatch, overrides)[1].error.code == code


def test_a_spliced_input_is_staged_with_its_paths_and_holds_only_as_recorded(ws_ctx,
                                                                             monkeypatch):
    from myrmidon.core.artifacts import derived_from, sha256_file
    from myrmidon.engines.mimic.launch import align_mimic_paths

    ws = ws_ctx.workspace
    stage, obs = _compiled(ws_ctx, monkeypatch, {"&SYSTEM/CUTOFF": "90."})
    prepared = ws.resolve(obs.files["cpmd_input"])
    run_dir = ws.stage("supplied") / "run"
    run_dir.mkdir()
    staged, _ = align_mimic_paths(prepared, run_dir, supplied=True,
                                  expected_sha256=sha256_file(prepared))
    pin = stage.seed.deck("cpmd_input").pin
    pinned = ws.resolve(pin.path)
    held = derived_from(prepared, pinned, pin.sha256)
    prepared.chmod(0o644)
    prepared.write_bytes(prepared.read_bytes().replace(b"  90.\n", b"  95.\n"))
    assert (staged.read_bytes(), held, derived_from(prepared, pinned, pin.sha256)) == (
        _supplied().replace(b"  70\n", b"  90.\n").replace(
            b"PATHS\n        1\n.\n", f"PATHS\n        1\n{run_dir.resolve()}\n".encode()),
        True, False)
