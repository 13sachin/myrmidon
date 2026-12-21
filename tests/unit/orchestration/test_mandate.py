"""What an approval binds: a mandate changed only by a revision the researcher approves, never
written over when its schema is unsupported, and a protocol written again under it held to the
researcher's locks and the pinned system."""

import pytest
from tests.conftest import COMPLEX_STAGES as STAGES
from tests.conftest import MOVING, _approved, _spin_open, _unreadable

from myrmidon.core import mandate as mandates
from myrmidon.engines.mimic.pseudopotentials import XC_MISMATCH
from myrmidon.orchestration.mandate import (
    MandateStatement,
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
# is refused with): an approved mandate changes only by a revision that says why. An
# unsupported schema prevents mandate and protocol writes.
WRITTEN = [
    (4, "mandate", {**REVISION, "reason": "a longer production"}, None),
    (4, "mandate", {**REVISION, "watch": {"wake_no_step_share": 0.15}}, None),
    (4, "mandate", {**REVISION, "watch": None}, None),
    (4, "mandate", {"question": "Run 2 ns of production", "ceiling_core_h": 600.0,
                    "watch": {"cancel_no_step_share": 0.1}}, "MANDATE_CHANGE_NOT_A_REVISION"),
    (3, "mandate", REVISION, "MANDATE_SCHEMA_UNSUPPORTED"),
    (2, "mandate", REVISION, "MANDATE_SCHEMA_UNSUPPORTED"),
    (1, "mandate", REVISION, "MANDATE_SCHEMA_UNSUPPORTED"),
    (3, "protocol", {"stages": STAGES}, "MANDATE_SCHEMA_UNSUPPORTED"),
]


@pytest.mark.parametrize("schema,step,call,code", WRITTEN)
def test_an_approved_mandate_changes_only_by_a_revision(approved, schema, step, call, code):
    ws = approved.workspace
    if schema == 4:
        initial = mandates.read_mandate(ws)
        # An approval of a mandate stating no terms stands, watched under the defaults.
        assert mandates.approved_watch(ws, booking_digest=initial.digest) == (
            mandates.DEFAULT_WATCH)
        initial.recovery.watch = mandates.WatchTerms(cancel_no_step_share=0.25)
        initial = mandates.write_mandate(ws, initial)
        mandates.record_approval(ws, initial, approver="researcher", via="terminal")
    held = ws.root / mandates.MANDATE_FILE
    held.write_text(held.read_text().replace("schema: 4", f"schema: {schema}", 1))
    before = (held.read_bytes(), (ws.root / "protocol.yaml").read_bytes())
    write, statement = STEPS[step]
    written = write(approved, statement.model_validate(call))
    assert ((written.error.code if written.error else None),
            before == (held.read_bytes(), (ws.root / "protocol.yaml").read_bytes())) == (
        code, code is not None)
    if code is None:
        assert written.watch == (call.get("watch", {"cancel_no_step_share": 0.25}) or {})
        assert not written.watch_defaults
        assert written.digest != initial.digest
        assert mandates.approved_watch(ws, booking_digest=initial.digest) is None
        assert mandates.approved_watch(ws, booking_digest=written.digest) is None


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


@pytest.mark.parametrize("group", [None, "equilibration"])
def test_approved_parallel_groups_are_bound_to_the_design(ws_ctx, complex_system, group):
    siblings = [{**stage, "starts_from": "em"} for stage in STAGES[1:3]]
    if group is not None:
        siblings = [{**stage, "parallel_group": group} for stage in siblings]
    stages = [STAGES[0], *siblings, STAGES[3]]
    _approved(ws_ctx, complex_system, stages=stages)
    ws = ws_ctx.workspace
    protocol = ws.root / "protocol.yaml"
    approval = mandates.approvals(ws)[-1]
    assert approval.baseline == mandates.protocol_baseline(ws)
    assert (approval.baseline["design"] is None) == (group is None)
    assert ("parallel_group:" in protocol.read_text()) == (group is not None)

    unchanged = write_study_protocol(ws_ctx, ProtocolStatement(stages=stages))
    assert unchanged.ok, unchanged.summary
    assert mandates.holding(ws).digest == approval.digest
    assert mandates.approval_deviations(ws)["design_changed"] is False

    regrouped = [{**stage, "parallel_group": "diagnostics"} for stage in siblings]
    changed = ProtocolStatement(stages=[stages[0], *regrouped, stages[-1]])
    before = protocol.read_bytes()
    refused = write_study_protocol(ws_ctx, changed)
    assert refused.error and refused.error.code == "MANDATE_DECISION"
    assert protocol.read_bytes() == before
    assert mandates.holding(ws).digest == approval.digest

    revised = write_mandate(ws_ctx, MandateStatement(revise=True, reason="Review diagnostics"))
    assert revised.ok, revised.summary
    written = write_study_protocol(ws_ctx, changed)
    assert written.ok, written.summary
    assert mandates.holding(ws) is None


#: one classical stage a lock can name
NVT = [{"name": "nvt", "kind": "molecular_dynamics", "ensemble": "NVT", "temperature_k": 300,
        "duration_ps": 100}]

# (the lock's target and keys, the stages the protocol holds, the GROMACS version this machine
# runs, whether the mandate is written). A lock on a key its target reads is written; one
# nothing reads — on a tool, a set, a stage's render or anywhere — would hold nothing the
# researcher approved and is refused as MANDATE_TARGET_UNREAD. An mdp key the installed
# catalog lacks is left to grompp of the version that reads it
LOCK_TARGETS = [
    ("slurm", {"ntasks": {"max": 4}}, [], None, True),
    ("psij-slurm", {"ntasks": {"max": 4}}, [], None, True),
    ("psij-local", {"walltime_min": 20}, [], None, True),
    ("psij-local", {"nsteps": 500}, [], None, False),
    ("psij-other", {"ntasks": 4}, [], None, False),
    ("slurm@v1", {"ntasks": 4}, [], None, False),
    ("gromacs.production", {"nsteps": 500000, "dt": 0.002}, [], None, True),
    ("gromacs.nvt", {"define": "-DPOSRES -DPOSRES_LIG"}, [], None, True),
    ("*", {"ref_t": 300}, [], None, True),
    ("*", {"&SYSTEM/CHARGE": 0}, [], None, True),
    ("*", {}, [], None, True),  # a choice the system files or the ceiling hold: words, no keys
    ("gromacs.molecular_dynamics", {"nsteps": 500000}, [], None, True),  # a stage template
    # every section the CPMD catalog indexes, and one it has not read: CPMD validates that
    ("*", {"&VDW/EMPIRICAL CORRECTION": "VDW PARAMETERS\nALL DFT-D2"}, [], None, True),
    ("*", {"&PROP/CHARGES": True, "&TDDFT/STATES": "SINGLET\n2"}, [], None, True),
    ("*", {"&LINRES/CONVERGENCE": "1.0E-5", "&RESP/POLAK": True}, [], None, True),
    ("*", {"&PIMD/TROTTER DIMENSION": 8, "&EXTE/ANY KEYWORD": 1}, [], None, True),
    ("*", {"pull-coord2-k": 1000}, [], None, True),  # an indexed mdp key of a catalogued family
    ("*", {"rot-k1": 500, "density-guided-simulation-group": "Protein"}, [], None, True),
    # a finding a decision accepts, its keys the evidence it is bound to
    (XC_MISMATCH.id, {"functional": "GGA_XC_PBE", "C_MT_BLYP": "a" * 64}, [], None, True),
    ("nvt", {"dt": 0.001}, NVT, None, True),  # a key its stage renders
    ("*", {"qmmm-cp2k-active": "true"}, [], "2023.3", True),
    ("*", {"qmmm-cp2k-active": "true"}, [], "2021.6", False),
    ("nvt", {"&CPMD/TIMESTEP": 4}, NVT, None, False),  # no render of the stage reads it
    ("script_run", {"max_segments": 5}, [], None, False),
    ("*", {"production_ns": 1}, [], None, False),
    ("*", {"SYSTEM/CHARGE": 0}, [], None, False),  # a CPMD keyword is read by its & spelling
    ("gromacs.interactions", {"nsteps": 1}, [], None, False),  # only extended: no render cites it
    ("gromacs.genion", {"nstxout": 0}, [], None, False),  # genion's own run input, no job's
    ("forcefield.amber", {"rcoulomb": 1.0}, [], None, False),  # read through its purpose set
    ("box_qmmm_solute", {"distance_nm": 1.2}, [], None, False),  # renders no file
    ("*", {"&CPMD/TIMESTEPS IONS": 4}, [], None, False),  # its section's parser reads no such
]


@pytest.mark.parametrize("target,keys,stages,version,written", LOCK_TARGETS)
def test_a_lock_is_written_only_on_keys_its_target_reads(ws_ctx, engine, target, keys, stages,
                                                         version, written):
    from dataclasses import replace

    from myrmidon.engines.discovery import EngineInfo

    ctx = replace(ws_ctx, process=engine)
    if version is not None:
        ctx = replace(ctx, engines={**ctx.engines, "gromacs": EngineInfo(
            name="gromacs", path="gmx", version=version, available=True)})
    (ctx.workspace.stage("input") / "conf.gro").write_text("acetone in water\n")
    files = [{"path": "01_input/conf.gro", "kind": "structure"}]
    protocol = {"system_files": files, **({"hamiltonian": {"mm": "amber"}, "stages": stages}
                                          if stages else {})}
    assert write_study_protocol(ctx, ProtocolStatement.model_validate(protocol)).ok
    obs = write_mandate(ctx, MandateStatement.model_validate({
        "question": "Equilibrate the box", "ceiling_core_h": 10.0,
        "locks": [{"said": "x", "target": target, "keys": keys}]}))
    assert (obs.ok, obs.error.code if obs.error else None) == (
        written, None if written else "MANDATE_TARGET_UNREAD")


# (the chemistry record the selection left, what the stage's region states over the
# conftest's, the mandate's status, the record's sections said unread): a multiplicity the
# selected electrons do not decide is not the default's, so the mandate waits until a stage
# states it; a record that cannot be read is said with its file
SPIN_LEFT = [
    (_spin_open, {}, "needs_input", []),
    (_spin_open, {"multiplicity": 1}, "ready", []),
    (_unreadable, {"multiplicity": 1}, "ready", ["region chemistry"]),
]


@pytest.mark.parametrize("record,region,status,unread", SPIN_LEFT)
def test_a_selection_that_leaves_the_spin_open_waits_on_the_researcher(
        ws_ctx, record, region, status, unread):
    from tests.conftest import REGION, _select_on, _study_before_selecting

    call, _ = _study_before_selecting(ws_ctx, [{
        "name": "run", "kind": "molecular_dynamics", "regime": "qmmm", "ensemble": "NVE",
        "steps": 5, "qm_region": {**REGION, **region}}])
    selected = _select_on(ws_ctx, "01_input/acetone_equilibrated.gro")
    side = next(a.path for a in selected.artifacts if a.role == "provenance")
    held = ws_ctx.workspace.resolve(side)
    held.write_text(record(held.read_text()))
    assert write_study_protocol(ws_ctx, ProtocolStatement.model_validate({
        k: call[k] for k in ("system_files", "selections", "hamiltonian", "stages")})).ok
    written = write_mandate(ws_ctx, MandateStatement(question="q", ceiling_core_h=5000.0))
    assert (written.status, [(f.details["section"], f.details["file"]) for f in written.findings
                             if f.id == "READER_DATA_UNREAD"]) == (
        status, [(section, side) for section in unread])


# (the researcher's lock over a selection whose chemistry record leaves the charge open, the
# mandate's status): a lock on the spin settles no charge; one on the charge does
CHARGE_LOCKED = [({"run.qm_region.multiplicity": 1}, "needs_input"),
                 ({"run.qm_region.charge": 0}, "ready")]


@pytest.mark.parametrize("locks,status", CHARGE_LOCKED)
def test_a_lock_on_the_spin_does_not_settle_an_open_charge(ws_ctx, locks, status):
    import json

    from tests.conftest import REGION, _select_on, _study_before_selecting

    call, _ = _study_before_selecting(ws_ctx, [{
        "name": "run", "kind": "molecular_dynamics", "regime": "qmmm", "ensemble": "NVE",
        "steps": 5, "qm_region": {**REGION, "multiplicity": 1}}])
    selected = _select_on(ws_ctx, "01_input/acetone_equilibrated.gro")
    held = ws_ctx.workspace.resolve(next(a.path for a in selected.artifacts
                                         if a.role == "provenance"))
    held.write_text(json.dumps({**json.loads(held.read_text()), "charge": None}))
    assert write_study_protocol(ws_ctx, ProtocolStatement.model_validate({
        k: call[k] for k in ("system_files", "selections", "hamiltonian", "stages")})).ok
    written = write_mandate(ws_ctx, MandateStatement.model_validate({
        "question": "q", "ceiling_core_h": 5000.0, "locks": [{"said": "x", "locks": locks}]}))
    assert written.status == status


#: a coupled stage over the complex's ligand
COUPLED = {"hamiltonian": {"mm": "amber", "qm": {"method": "blyp_mt"},
                           "coupling": {"scheme": "mimic"}},
           "stages": [{"name": "hot", "kind": "molecular_dynamics", "regime": "qmmm",
                       "ensemble": "NVT", "temperature_k": 300, "steps": 100,
                       "qm_region": {"components": ["ligand"], "charge": 0,
                                     "padding_nm": 0.4}}]}

# (what the protocol states over the complex's stages, a lock, what is kept of it): a lock
# that binds no compiled key is dropped, its words kept and said: on a field of the mandate
# outside the stages, on one nothing compiled reads, on a mapping's item
DROPPED = [
    ({}, {"ceiling_core_h": 500}, {}),
    ({}, {"em.kind": "energy_minimization"}, {}),
    (COUPLED, {"hot.qm_region.padding_nm": 0.4}, {}),
    (COUPLED, {"*.qm_region": {"components": ["ligand"], "charge": 0}},
     {"*.qm_region": {"charge": 0}}),
]


@pytest.mark.parametrize("over,locks,kept", DROPPED)
def test_a_lock_that_binds_nothing_compiled_is_dropped_and_said(ws_ctx, engine, over, locks,
                                                                kept):
    from dataclasses import replace

    from tests.conftest import planted_complex

    ctx = replace(ws_ctx, process=engine)
    system = planted_complex(ctx)
    assert write_study_protocol(ctx, ProtocolStatement.model_validate({
        "system_files": [{"path": system["structure"], "kind": "structure"},
                         {"path": system["topology"], "kind": "topology"}],
        "stages": STAGES, **over})).ok
    written = write_mandate(ctx, MandateStatement.model_validate({
        "question": "q", "ceiling_core_h": 500.0,
        "locks": [{"said": "as stated", "locks": locks}]}))
    assert (mandates.read_mandate(ctx.workspace).locks[0].locks,
            "MANDATE_NOTE" in [f.id for f in written.findings]) == (kept, True)


# (a protocol file by the design it states, with the lines an approval showed of it recorded
# beside it): the design's lines are its workflow's, and the protocol reads to the same lines
@pytest.mark.parametrize("name", ["no_design", "single_state", "comparison",
                                  "force_matching", "placement"])
def test_a_mandate_renders_each_design_as_before(name):
    import json
    from pathlib import Path

    import yaml

    from myrmidon.core.simulation import SimulationSpec

    layouts = Path(__file__).parents[2] / "fixtures" / "protocol_layouts"
    spec = SimulationSpec.model_validate(yaml.safe_load((layouts / f"{name}.yaml").read_text()))

    assert mandates.protocol_lines(spec, detail=True) == json.loads(
        (layouts / "expected.json").read_text())[name]["lines"]


@pytest.mark.parametrize("answers,remaining", [
    ({}, ["Which interval?", "Which selection, exactly?"]),
    ({"ANSWER_1": "Last half"}, ["Which selection, exactly?"]),
    ({"ANSWER_1": "Last half", "ANSWER_2": "Backbone"}, []),
])
def test_revision_retains_open_questions(ws_ctx, answers, remaining):
    import json
    import subprocess

    from myrmidon.cli.cli_call import parse_assignments
    from myrmidon.core.mandate import read_mandate
    from myrmidon.orchestration.mandate import MandateStatement, answer_command, write_mandate

    ws = ws_ctx.workspace
    (ws.root / "system").write_text("coordinates")
    written = write_mandate(ws_ctx, MandateStatement(
        question="Measure motion", ceiling_core_h=1, system_files=["system"],
        questions=["Which interval?", "Which selection, exactly?"]))
    assert written.status == "needs_input"
    command = answer_command(ws, read_mandate(ws))
    capture = 'myrmidon() { printf "%s\\0" "$@"; }\n'
    argv = subprocess.check_output(["sh", "-c", capture + command], env=answers).decode()
    tool, name, *pairs = argv.rstrip("\0").split("\0")
    assert (tool, name) == ("call", "mandate_write")
    params = parse_assignments(pairs, MandateStatement)
    revised = write_mandate(ws_ctx, MandateStatement(**params))
    held = read_mandate(ws)
    assert held.questions == remaining
    assert revised.status == ("needs_input" if remaining else "ready")
    assert all(value in json.dumps(held.reason) for value in answers.values())
