"""The submission gate: where a call runs, what it costs, and whether the researcher's approved
mandate carries it, over the protocol as it stands and the files written for it."""

import re
import shutil
from dataclasses import replace

import pytest
from tests.conftest import NVT_STAGE, RENDERS, _approved, _prepared

from myrmidon.core import mandate as mandates
from myrmidon.core.tool import CALL_MANDATE, REGISTRY
from myrmidon.execution.fitting import EvaluationCall
from myrmidon.execution.gate import submission_gate
from myrmidon.execution.jobs import StageRunRequest
from myrmidon.execution.scripts import ScriptRequest
from myrmidon.execution.simulated import Completed, TimedOut


def test_a_real_booking_on_what_a_simulated_run_wrote_is_refused(ws_ctx, nvt_ran_once):
    """The study ran simulated; its continuation booked for real would run on placeholders."""
    from tests.unit.findings_catalog import blocking

    from myrmidon.execution.local import LocalBackend

    ws_ctx.backend = LocalBackend()
    obs = REGISTRY.call("stage_run", ws_ctx, {"stage": "nvt", "continue_run": True,
                                              "extend_ps": 1.0, "preview": True})
    assert "BOOKING_ON_SYNTHETIC_INPUT" in {f.id for f in blocking(obs)}


#: each engine's stage as the study states it: (its name, duration_ps, the run-length key and
#: the value its input compiles to, another spelling of that key the engine reads, the
#: template that renders the stage, the timestep key and its compiled value)
ENGINES = {"gromacs": ("nvt", 1.0, "nsteps", 500, " NSTEPS", "gromacs.molecular_dynamics",
                       "dt", 0.002),
           "mimic": ("a", 0.0024, "&CPMD/MAXSTEP", 10, "&cpmd/ maxstep", "cpmd.molecular_dynamics",
                     "&CPMD/TIMESTEP", 10)}


def _lengths(engine: str) -> list[tuple]:
    """(the engine, the length its stage states, the researcher's lock, how the stage's first
    run ends, what the call beside ``continue_run`` states, what stops it: None for a
    submission) for one engine's stage. A stage whose length carries a lock in any form (its
    duration_ps, every stage's steps where it states steps, a range a longer run still meets,
    the engine's run-length key in any spelling it reads on the stage, the template rendering
    it or every file) is not extended, directly or through a walk of the stage; every stage's
    steps on a stage that states its duration, a lock on anything else, or none, leaves an
    extension as it is; finishing an interrupted run is no extension, and a finished one has
    nothing to continue."""
    stage, ps, key, steps, spelled, template, step_key, step = ENGINES[engine]
    duration = {"locks": {f"{stage}.duration_ps": ps}}
    extend = {"extend_ps": ps}
    locked = "MANDATE_DECISION"
    lasts, counts = {"duration_ps": ps}, {"steps": steps}
    return [(engine, lasts, lock, first, call, stops) for lock, first, call, stops in [
        (duration, Completed(), extend, locked),
        ({"locks": {"steps": steps}}, Completed(), extend, None),
        ({"locks": {f"{stage}.duration_ps": {"min": ps, "max": 3 * ps}}}, Completed(), extend,
         locked),
        ({"target": stage, "keys": {key: steps}}, Completed(), extend, locked),
        ({"target": "*", "keys": {key: steps}}, Completed(), extend, locked),
        ({"target": template, "keys": {key: steps}}, Completed(), extend, locked),
        ({"target": stage, "keys": {spelled: steps}}, Completed(), extend, locked),
        (duration, Completed(), {**extend, "wait_seconds": 1}, locked),
        ({"locks": {"*.sampling_ps": 0.05}}, Completed(), extend, None),
        ({"target": stage, "keys": {step_key: step}}, Completed(), extend, None),
        (None, Completed(), extend, None),
        (duration, TimedOut(0.5), {}, None)]] + [
        (engine, counts, {"locks": {"steps": steps}}, Completed(), extend, locked)]


def _length_study(ctx, engine: str, states: dict, lock: dict | None) -> str:
    """The engine's stage, of the length it ``states``, under the researcher's approved
    mandate and ``lock``: its name."""
    from tests.conftest import (
        GROMACS_FIXTURES,
        REGION,
        approved_study,
        compiles,
        coupled_study,
        planted_complex,
    )

    stage = ENGINES[engine][0]
    locks = [{"said": "this length, as I chose it", **lock}] if lock else []
    if engine == "mimic":
        coupled_study(ctx, [{"name": stage, "kind": "molecular_dynamics", "regime": "qmmm",
                             "ensemble": "NVE", **states, "qm_region": REGION}],
                      locks=locks)
        return stage
    files = planted_complex(ctx)
    compiles(ctx.process, GROMACS_FIXTURES / "grompp_pp_complex_none.top")
    approved_study(ctx, files["structure"], files["topology"],
                   [{**{k: v for k, v in NVT_STAGE.items() if k != "steps"}, **states}],
                   locks=locks)
    return stage


@pytest.mark.parametrize("program,states,lock,first,call,stops", [
    *_lengths("gromacs"), *_lengths("mimic"),
    ("mimic", {"duration_ps": ENGINES["mimic"][1]},
     {"locks": {"a.duration_ps": ENGINES["mimic"][1]}}, Completed(), {},
     "STAGE_NOTHING_TO_CONTINUE")])
def test_a_stage_whose_length_is_locked_is_not_extended(ws_ctx, monkeypatch, program, states,
                                                         lock, first, call, stops):
    from tests.conftest import prepare_and_run, wait_for
    from tests.unit.findings_catalog import blocking

    stage = _length_study(ws_ctx, program, states, lock)
    with monkeypatch.context() as held:
        held.setattr(ws_ctx.backend, "outcomes", lambda spec: first)
        _, run = prepare_and_run(ws_ctx, stage)
        wait_for(ws_ctx, run.job_id)
    ws_ctx.process.answer("gromacs", "convert-tpr", writes={"-o": "extended\n"})
    obs = REGISTRY.call("stage_run", ws_ctx, {"stage": stage, "continue_run": True, **call})
    assert (obs.ok, {f.id for f in blocking(obs)}) == (stops is None, {stops} - {None}), \
        obs.summary


# (the engine, the length its stage states, the researcher's range lock with one end, the
# run-length key its file is edited to before the run, or None, whether the run is
# submitted): a range open on one side holds only on the side it states
ONE_SIDED = [
    (program, states, {"locks": {f"{ENGINES[program][0]}.{field}": bound}}, edit, ok)
    for program, field, states, bound, edits in [
        ("gromacs", "steps", {"steps": 500}, {"max": 1200}, [(None, True), (1300, False)]),
        ("gromacs", "duration_ps", {"duration_ps": 150.0}, {"min": 100},
         [(None, True), (25000, False)]),
        ("mimic", "steps", {"steps": 10}, {"max": 12}, [(None, True), (13, False)]),
        ("mimic", "duration_ps", {"duration_ps": 0.0036}, {"min": 0.0024},
         [(None, True), (5, False)])]
    for edit, ok in edits]


@pytest.mark.parametrize("program,states,lock,edit,ok", ONE_SIDED)
def test_a_range_lock_with_one_end_holds_on_that_side_only(ws_ctx, program, states, lock,
                                                           edit, ok):
    from tests.unit.findings_catalog import blocking

    from myrmidon.core.lineage import stage_files
    from myrmidon.execution.files import FileWriteRequest, write_file

    stage = _length_study(ws_ctx, program, states, lock)
    assert REGISTRY.call("stage_prepare", ws_ctx, {"stage": stage}).ok
    if edit is not None:
        kind, key = ("mdp", "nsteps") if program == "gromacs" else ("cpmd_input", "MAXSTEP")
        path = stage_files(ws_ctx.workspace, stage)[kind]
        text = ws_ctx.workspace.resolve(path).read_text()
        edited = (re.sub(r"(?m)^nsteps\s*=.*$", f"nsteps = {edit}", text) if kind == "mdp"
                  else re.sub(r"(?m)^(\s*MAXSTEP\s*\n\s*)\d+", rf"\g<1>{edit}", text))
        assert edited != text
        assert write_file(ws_ctx, FileWriteRequest(path=path, content=edited)).ok
    obs = REGISTRY.call("stage_run", ws_ctx, {"stage": stage})
    assert obs.ok == ok, (obs.summary, [f.id for f in blocking(obs)])


@pytest.fixture
def approved_complex(ws_ctx, complex_system):
    """The complex's rendered stages under the researcher's approved mandate and locks."""
    _approved(ws_ctx, complex_system)
    return ws_ctx


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _grant(ctx, ceiling=10, largest=1):
    grant = mandates.Allowance(project=ctx.workspace.origin, studies_root=ctx.workspace.root.parent,
                               ceiling_core_h=ceiling, max_job_core_h=largest)
    grant.approve(approver="researcher", origin="terminal", myrmidon_version="")
    return grant


def _outside_mandate(ctx):
    (ctx.workspace.root / mandates.MANDATE_FILE).unlink()


def _draft(ctx):
    mandate = mandates.read_mandate(ctx.workspace)
    assert mandate.status == "ready" and not mandates.approvals(ctx.workspace)
    return mandate


def _revised(ctx):
    mandates.record_approval(ctx.workspace, _draft(ctx), approver="researcher", via="terminal")
    _unapproved(ctx)


def _needs_input(ctx):
    mandates.write_mandate(ctx.workspace, _draft(ctx).model_copy(update={"status": "needs_input"}))


def _unlisted(ctx, name):
    from myrmidon.core.workspace import Workspace
    from myrmidon.orchestration.study import render_status

    grant = _grant(ctx)
    ctx.workspace = Workspace.create(grant.studies_root / name, name, origin=grant.project)
    assert render_status(ctx.workspace)


def _workflow(ctx):
    _grant(ctx)
    ctx.operator_events = lambda: []


def _unapproved(ctx):
    """A revision written over the approved mandate, which no one approved."""
    ws = ctx.workspace
    held = mandates.read_mandate(ws)
    mandates.write_mandate(ws, held.model_copy(update={"ceiling_core_h": held.ceiling_core_h + 1,
                                                       "revision": held.revision + 1}))


def _edited_by_hand(ctx):
    """The production stage's prepared mdp, its length edited after its compile and written
    back as a recorded file: no template rendered those bytes."""
    from myrmidon.core.lineage import stage_files
    from myrmidon.execution.files import FileWriteRequest, write_file

    path = stage_files(ctx.workspace, "production")["mdp"]
    short = re.sub(r"(?m)^nsteps\s*=.*$", "nsteps = 125000",
                   ctx.workspace.resolve(path).read_text())
    assert write_file(ctx, FileWriteRequest(path=path, content=short)).ok


def _foreign_structure(ctx):
    """A structure no recorded call made from the pinned system."""
    from tests.conftest import FIXTURES

    other = FIXTURES / "acetone" / "acetone_alone.gro"
    (ctx.workspace.root / "other.gro").write_text(other.read_text())


def _compiled_from_a_hand_written_mdp(ctx):
    """A run input whose recorded compile read an mdp no template rendered: the production
    mdp copied to a path of its own, its length edited, compiled over the pinned system."""
    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.lineage import stage_files
    from myrmidon.core.provenance import ProvenanceEvent

    ws = ctx.workspace
    rendered = stage_files(ws, "production")
    (ws.root / "hand.mdp").write_text(re.sub(r"(?m)^nsteps\s*=.*$", "nsteps = 125000",
                                             ws.resolve(rendered["mdp"]).read_text()))
    tpr = ws.resolve(rendered["tpr"])
    for made in tpr.parent.glob(tpr.name + "*"):  # the run input and what its compile recorded
        shutil.copy(made, ws.root / made.name.replace(tpr.name, "hand.tpr", 1))
    read = {"structure": "01_input/conf.gro", "topology": "01_input/topol.top",
            "mdp": "hand.mdp"}
    ws.ledger.append(ProvenanceEvent(
        tool="stage_prepare", params={"stage": "production"},
        inputs=[ArtifactRef.from_path(ws.resolve(path), role, root=ws.root)
                for role, path in read.items()],
        outputs=[ArtifactRef.from_path(ws.root / "hand.tpr", "tpr", root=ws.root)]))


def _foreign_run_input(ctx):
    """A run input no recorded call of this study built: the production one's bytes and more,
    which gmx dump reads."""
    from tests.conftest import GROMACS_FIXTURES

    from myrmidon.core.lineage import stage_files

    ws = ctx.workspace
    tpr = ws.resolve(stage_files(ws, "production")["tpr"])
    (ws.root / "foreign.tpr").write_text(tpr.read_text() + "   from another study\n")
    ctx.process.answer("gromacs", "dump", stdout=(
        GROMACS_FIXTURES / "dump_s_acetone.out").read_text())


#: what is done to the study before the call
EDITS = {"none": lambda ctx: None, "unapproved": _unapproved,
         "allowance": _grant, "workflow": _workflow,
         "deleted": lambda ctx: (_outside_mandate(ctx), _grant(ctx)),
         "hidden": lambda ctx: _unlisted(ctx, ".x"),
         "nested": lambda ctx: _unlisted(ctx, ctx.workspace.root.name + "/nested"),
         "both": lambda ctx: _grant(ctx, ceiling=0),
         "small_job": lambda ctx: _grant(ctx, largest=0.01),
         "small_project": lambda ctx: _grant(ctx, ceiling=0.01),
         "protocol_gone": lambda ctx: (ctx.workspace.root / "protocol.yaml").unlink(),
         "mdp_by_hand": _edited_by_hand, "foreign_structure": _foreign_structure,
         "hand_written_mdp": _compiled_from_a_hand_written_mdp,
         "foreign_run_input": _foreign_run_input}

SUPPLIED = {"stage": "supplied", "walltime_min": 1, "cores": 2}
IN_SESSION = {"walltime_min": 2, "cores": 1}
GLUE = {"script": "analysis/ok.py", "kind": "glue", "outputs": ["ok.txt"]}
EVALUATE = {"dataset": "d", "selected_fit": "fit_001.r0"}

# (the study, the stages prepared in it, what its approved mandate is revised with, what is
# done to the study, the call, the finding that decides, its severity). Under an approved
# mandate a job fits what the ceiling has left (MANDATE_WITHIN) or is the researcher's to
# raise (MANDATE_CEILING); outside one it is theirs to book (MANDATE_ABSENT: a person's call
# accepts it, a model's is refused); a call that fits the session books nothing. A job holds
# to the researcher's locks on the protocol and on the files written for it (a key the seed's
# deck holds otherwise, a field the stage states nothing of, a wildcard over every stage's
# temperature, a lock on a stage no protocol on disk states, a rendered file overridden or
# edited by hand, an input set's key on a file no template rendered, a key decided on a stage
# none of its files sets), and reads only what descends from the pinned system (no structure
# or run input no recorded call built from it). An evaluation on sealed final groups opens
# them only under an approved mandate, in the session too; freezing its candidate does not.
GATE = [
    *(("bare", [], {}, edit, ("script", {**GLUE, "walltime_min": 30}), code, severity)
      for edit, code, severity in [
          ("allowance", "ALLOWANCE_WITHIN", "info"),
          ("small_job", "ALLOWANCE_MAX_JOB", "warn"),
          ("small_project", "ALLOWANCE_CEILING", "warn"),
          ("workflow", "MANDATE_ABSENT", "warn"),
          ("hidden", "MANDATE_ABSENT", "warn"),
          ("nested", "MANDATE_ABSENT", "warn")]),
    ("supplied", [], {}, "deleted", ("stage", SUPPLIED), "MANDATE_ABSENT", "warn"),
    ("supplied", [], {}, "both", ("stage", SUPPLIED), "MANDATE_WITHIN", "info"),
    ("supplied", [], {"locks": [{"said": "one step", "target": "supplied",
                                 "keys": {"&CPMD/MAXSTEP": 1}}]}, "both",
     ("stage", SUPPLIED), "MANDATE_DECISION", "block"),
    ("supplied", [], {}, "none", ("stage", SUPPLIED), "MANDATE_WITHIN", "info"),
    ("supplied", [], {"ceiling_core_h": 0.0001}, "none", ("stage", SUPPLIED),
     "MANDATE_CEILING", "warn"),
    ("supplied", [], {}, "unapproved", ("stage", SUPPLIED), "MANDATE_ABSENT", "warn"),
    ("supplied", [], {}, "unapproved", ("script", {**GLUE, "walltime_min": 30}),
     "MANDATE_ABSENT", "warn"),
    ("supplied", [], {}, "none", ("script", {**GLUE, "walltime_min": 2}),
     "RUNS_IN_SESSION", "info"),
    ("supplied", [], {}, "unapproved", ("evaluate", EVALUATE), "MANDATE_ABSENT", "warn"),
    ("supplied", [], {}, "none", ("evaluate", EVALUATE), "RUNS_IN_SESSION", "info"),
    ("supplied", [], {}, "unapproved", ("evaluate", {**EVALUATE, "freeze_only": True}),
     "RUNS_IN_SESSION", "info"),
    ("supplied", [], {"locks": [{"said": "one step", "target": "supplied",
                                 "keys": {"&CPMD/MAXSTEP": 1}}]}, "none",
     ("stage", SUPPLIED), "MANDATE_DECISION", "block"),
    ("supplied", [], {"locks": [{"said": "chosen temperature",
                                 "locks": {"supplied.temperature_k": 300}}]}, "none",
     ("stage", SUPPLIED), "MANDATE_DECISION", "block"),
    ("supplied", [], {"locks": [{"said": "at 300 K throughout",
                                 "locks": {"*.temperature_k": 300}}]}, "none",
     ("stage", SUPPLIED), "MANDATE_DECISION", "block"),
    ("supplied", [], {"locks": [{"said": "one step", "target": "supplied",
                                 "locks": {"supplied.steps": 1}}]}, "protocol_gone",
     ("stage", SUPPLIED), "MANDATE_DECISION", "block"),
    *(("complex", [(stage, call, switches)], {}, "none", ("stage", {"stage": stage}),
       "MANDATE_DECISION" if breaks else "MANDATE_WITHIN", "block" if breaks else "info")
      for stage, call, switches, _, breaks in RENDERS[1:]),
    ("complex", [("production", {}, "none")], {}, "mdp_by_hand",
     ("stage", {"stage": "production"}), "MANDATE_DECISION", "block"),
    ("complex", [("production", {}, "none")],
     {"locks": [{"said": "1 ns", "target": "gromacs.molecular_dynamics",
                "keys": {"nsteps": 500000}}]},
     "hand_written_mdp", ("stage", {"stage": "production", "inputs": {"tpr": "hand.tpr"}}),
     "MANDATE_DECISION", "block"),
    ("complex", [("production", {}, "none")], {}, "foreign_structure",
     ("stage", {"stage": "production", "inputs": {"structure": "other.gro"}}),
     "MANDATE_SYSTEM", "block"),
    ("complex", [("production", {}, "none")], {}, "foreign_run_input",
     ("stage", {"stage": "production", "inputs": {"tpr": "foreign.tpr"}}),
     "MANDATE_SYSTEM", "block"),
    ("complex", [("production", {}, "none")],
     {"locks": [{"said": "1 ns", "target": "gromacs.molecular_dynamics",
                "keys": {"nsteps": 500000}}]},
     "mdp_by_hand", ("stage", {"stage": "production"}), "MANDATE_DECISION", "block"),
    ("complex", [("production", {}, "none")],
     {"locks": [{"said": "energies every 50 steps", "target": "production",
                "keys": {"nstcalcenergy": 50}}]},
     "none", ("stage", {"stage": "production"}), "MANDATE_DECISION", "block"),
    # a stage that fits the session needs no approval; under one it is held as a job is
    *(("complex", [("production", {}, "none")], revised, edit,
       ("stage", {"stage": "production", **IN_SESSION, **extra}), code, severity)
      for revised, edit, extra, code, severity in [
          ({}, "none", {}, "RUNS_IN_SESSION", "info"),
          ({}, "unapproved", {}, "RUNS_IN_SESSION", "info"),
          ({}, "foreign_structure", {"inputs": {"structure": "other.gro"}}, "MANDATE_SYSTEM",
           "block"),
          ({"locks": [{"said": "energies every 50 steps", "target": "production",
                       "keys": {"nstcalcenergy": 50}}]}, "none", {}, "MANDATE_DECISION",
           "block")]),
]
STUDIES = {"bare": "ws_ctx", "supplied": "supplied_study", "complex": "approved_complex"}
REQUESTS = {"stage": (StageRunRequest, "stage_run"), "script": (ScriptRequest, "script_run"),
            "evaluate": (EvaluationCall, "force_matching_evaluate")}


@pytest.mark.parametrize("study,prepared,revised,edit,call,code,severity", GATE)
def test_the_gate_books_only_what_the_approved_mandate_carries(
        request, project, study, prepared, revised, edit, call, code, severity):
    ctx = request.getfixturevalue(STUDIES[study])
    ws = ctx.workspace
    for stage, extra, switches in prepared:
        _prepared(ctx, request.getfixturevalue("complex_system"), switches, stage=stage,
                  **extra)
    if held := mandates.read_mandate(ws):
        held = mandates.write_mandate(ws, held.model_copy(update={
            **revised, "locks": [*held.locks, *(mandates.LockRule.model_validate(rule)
                                                for rule in revised.get("locks", []))]}))
        mandates.record_approval(ws, held, approver="researcher", via="terminal")
    EDITS[edit](ctx)
    ws = ctx.workspace
    model, tool = REQUESTS[call[0]]
    params = model.model_validate(call[1]).sized(ctx)
    # the registry binds the call to the mandate an approval holds, as it does
    token = CALL_MANDATE.set(getattr(mandates.holding(ws), "digest", ""))
    try:
        found, _ = submission_gate(ctx, params, tool)
    finally:
        CALL_MANDATE.reset(token)
    stops = {f.id for f in found if f.severity != "info"}
    assert ({f.id: f.severity for f in found}.get(code), stops - {code}) == (severity, set())
    assert not any(event.tool == tool and event.ok for event in ws.ledger.events())


def test_no_job_is_booked_under_an_older_schemas_mandate(supplied_study):
    ctx, ws = supplied_study, supplied_study.workspace
    mandate = mandates.read_mandate(ws)
    held = ws.root / mandates.MANDATE_FILE
    held.write_text(held.read_text().replace("schema: 4", "schema: 3", 1))
    params = StageRunRequest(stage="supplied", walltime_min=1, cores=2).sized(ctx)
    token = CALL_MANDATE.set(mandate.digest)
    try:
        found, checked = submission_gate(ctx, params, "stage_run")
    finally:
        CALL_MANDATE.reset(token)
    assert ("mandate_schema" in checked, [f.id for f in found if f.severity == "block"]) == (
        True, ["MANDATE_SCHEMA_UNSUPPORTED"])


# (the stages the partitions were made for, "qmmm" a selection's own folder and none of the
# protocol's stages; the stage asked about, its regime, the region it states; whether it
# reads the QM atoms): in a protocol where "cold" continues the coupled "hot", whose region
# is the solute, a stage's locks are compiled over its own partition, else that of the
# coupled stage it continues with the same region (which shares it), else the latest
# selection made for none of the protocol's stages, never another stage's whose region
# differs; a classical stage or one stating no region (a seed) reads none
@pytest.mark.parametrize("made_for,stage,regime,region,read", [
    (["hot"], "hot", "qmmm", ["solute"], True),
    (["qmmm"], "cold", "qmmm", ["solute"], True),
    (["hot"], "cold", "qmmm", ["solute"], True),
    (["hot"], "cold", "qmmm", ["ligand"], False),
    (["qmmm", "hot"], "cold", "qmmm", ["ligand"], True),
    (["hot"], "hot", "mm", ["solute"], False),
    (["hot"], "hot", "qmmm", None, False),
])
def test_a_stage_reads_the_qm_atoms_its_own_partition_wrote(ws_ctx, made_for, stage, regime,
                                                            region, read):
    from pathlib import Path
    from types import SimpleNamespace as NS

    from tests.conftest import FIXTURES

    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.provenance import ProvenanceEvent
    from myrmidon.core.simulation import QMRegion, SimulationSpec, write_protocol
    from myrmidon.engines.mimic.cpmd_input import parse_cpmd, qm_geometry
    from myrmidon.execution.gate import stage_facts

    ws = ws_ctx.workspace
    stated = QMRegion(components=region) if region else None
    write_protocol(ws, SimulationSpec.model_validate({"stages": [
        {"name": "hot", "kind": "energy_minimization", "regime": "qmmm",
         "qm_region": {"components": ["solute"]}},
        {"name": "cold", "kind": "molecular_dynamics", "regime": "qmmm", "ensemble": "NVE",
         "steps": 10, "starts_from": "hot", "qm_region": {"components": region or ["solute"]}}]}))
    deck = Path(FIXTURES) / "mimic_stages" / "system_from_prepqm.inp"
    for name in made_for:
        wrote = ws.stage(name) / "cpmd.inp"
        shutil.copy(deck, wrote)
        ws.ledger.append(ProvenanceEvent(
            tool="qm_region", params={"stage": name},
            outputs=[ArtifactRef.from_path(wrote, "cpmd_input", root=ws.root)]))
    found = stage_facts(ws_ctx, NS(name=stage, regime=regime, qm_region=stated),
                        {"hot", "cold"}).get("qm_atoms")
    counted = qm_geometry(parse_cpmd(deck.read_text())).value["n_atoms"]
    assert (str(found.value) if found else None) == (str(counted) if read else None)


@pytest.mark.parametrize("program,person,ceiling,edit,refusal", [
    ("gromacs", None, 100, _outside_mandate, None),
    ("mimic", None, 100, _outside_mandate, None),
    ("gromacs", "researcher", 0, _outside_mandate, None),
    ("gromacs", None, 100, _draft, "MANDATE_ABSENT"),
    ("gromacs", None, 100, _revised, "MANDATE_ABSENT"),
    ("gromacs", None, 100, _needs_input, "MANDATE_ABSENT"),
])
def test_project_jobs_share_spend_and_keep_their_approval(
        project, ws_ctx, monkeypatch, program, person, ceiling, edit, refusal):
    from myrmidon.core.workspace import Workspace
    from myrmidon.execution.jobs import approval_spend, existing_jobstore
    from myrmidon.orchestration.lab import study_board
    from myrmidon.orchestration.pipeline import watch_jobs
    from myrmidon.orchestration.position import position

    ctx, ws = ws_ctx, ws_ctx.workspace
    # Use the same prepared systems without the fixture's automatic approval.
    with monkeypatch.context() as draft:
        draft.setattr(mandates, "record_approval", lambda *args, **kwargs: None)
        stage = _length_study(ctx, program, {"steps": ENGINES[program][3]}, None)
    edit(ctx)
    grant = _grant(ctx, ceiling=ceiling, largest=100)
    ctx.person = person
    assert REGISTRY.call("stage_prepare", ctx, {"stage": stage}).ok
    run = REGISTRY.call("stage_run", ctx, {"stage": stage, "walltime_min": 1, "cores": 2})
    if refusal:
        assert not run.ok and run.error.code == refusal
        assert existing_jobstore(ws) is None
        assert all(subject.category != "allowance" for subject in position(ws).subjects)
        return
    assert run.ok, run.summary
    job, = existing_jobstore(ws).list()
    assert job.meta["mandate"] == ws.ledger.get(run.provenance_id).mandate == grant.digest
    assert watch_jobs(ctx) == (job.job_id,)
    assert not position(ws).stages[0].prior_mandate
    board = study_board(ctx, ws.root.parent)
    assert board.stages[0].allowance_digest == board.allowance_digest == grant.digest
    assert board.spend.ceiling == ceiling
    cost = job.meta["core_h_estimate"]
    assert cost > 0
    ctx.workspace = Workspace.create(ws.root.parent / "other", "other", origin=project)
    revised = _grant(ctx, ceiling=round(cost + 0.01, 3))
    assert approval_spend(ctx.workspace, revised, None, ctx.config.compute).in_flight == cost
    ctx.person = None
    refused = REGISTRY.call("script_run", ctx, {"code": "pass", "walltime_min": 30})
    assert not refused.ok and refused.error.code == "ALLOWANCE_CEILING"
    assert next(f.details["remaining_core_h"] for f in refused.findings
                if f.id == refused.error.code) == 0.01
    assert existing_jobstore(ctx.workspace) is None


def test_the_allowance_counts_the_studies_its_project_recorded_without_a_walk(
        project, ws_ctx, monkeypatch):
    """The project's studies are those it recorded as they were made: the studies root,
    shared with unrelated directories, is never listed, and a study the project never
    recorded does not book under its allowance."""
    from pathlib import Path

    from myrmidon.core import studies
    from myrmidon.core.workspace import META_FILENAME, Workspace
    from myrmidon.execution.backend import JobSpec, Resources
    from myrmidon.execution.jobs import approval_spend, submit_job

    ws = ws_ctx.workspace
    (ws.root / mandates.MANDATE_FILE).unlink(missing_ok=True)
    grant = _grant(ws_ctx, ceiling=5)
    root = ws.root.parent
    for n in range(50):
        (root / f"unrelated{n}" / "nested").mkdir(parents=True)
    other = Workspace.create(root / "other", "other", origin=project)
    unrecorded = root / "unrecorded"
    unrecorded.mkdir()
    shutil.copy(other.root / META_FILENAME, unrecorded / META_FILENAME)
    listed = Path.iterdir

    def iterdir(path):
        assert path != root and not path.name.startswith("unrelated"), path
        return listed(path)

    monkeypatch.setattr(studies, "iter_workspaces", lambda *_: pytest.fail("walked"))
    monkeypatch.setattr(Path, "iterdir", iterdir)
    spec = JobSpec(argv=["test"], cwd=other.root, resources=Resources(walltime_min=60))
    token = CALL_MANDATE.set(grant.digest)
    try:
        submit_job(replace(ws_ctx, workspace=other, person=None), spec, kind="script", label="t")
    finally:
        CALL_MANDATE.reset(token)
    assert [mandates.project_allowance(Workspace.open(p)) is not None
            for p in (ws.root, other.root, unrecorded)] == [True, True, False]
    assert approval_spend(ws, grant, None, ws_ctx.config.compute).in_flight == 1


def test_a_record_of_studies_the_approval_did_not_complete_carries_no_allowance(
        project, ws_ctx):
    """A record of the project's studies counts only once an approval has completed it from
    the studies root: a study that booked before the record was lost stays in the sum."""
    from myrmidon.core.workspace import STUDIES_FILE, Workspace
    from myrmidon.execution.backend import JobSpec, Resources
    from myrmidon.execution.jobs import approval_spend, submit_job

    ws = ws_ctx.workspace
    (ws.root / mandates.MANDATE_FILE).unlink(missing_ok=True)
    grant = _grant(ws_ctx, ceiling=5)
    spec = JobSpec(argv=["test"], cwd=ws.root, resources=Resources(walltime_min=60))
    token = CALL_MANDATE.set(grant.digest)
    try:
        submit_job(replace(ws_ctx, person=None), spec, kind="script", label="t")
    finally:
        CALL_MANDATE.reset(token)
    (project / STUDIES_FILE).unlink()
    later = Workspace.create(ws.root.parent / "later", "later", origin=project)
    assert mandates.project_allowance(later) is None
    regranted = _grant(ws_ctx, ceiling=6)
    assert approval_spend(later, regranted, None, ws_ctx.config.compute).in_flight == 1


def test_a_collected_job_is_held_at_what_it_was_billed(project, ws_ctx):
    """Collecting an ended job settles what it was billed, which the board then shows in
    place of its booking."""
    from myrmidon.execution.simulated import SimulatedBackend
    from myrmidon.orchestration.lab import study_board

    ctx, ws = ws_ctx, ws_ctx.workspace
    (ws.root / mandates.MANDATE_FILE).unlink(missing_ok=True)
    _grant(ctx, ceiling=5)
    ctx.person = None
    ctx.backend = SimulatedBackend(lambda spec: Completed(elapsed_s=360), writers=[lambda *_: 0])
    run = REGISTRY.call("script_run", ctx, {"code": "pass", "walltime_min": 60})
    assert run.ok, run.summary
    started = REGISTRY.call("job_status", ctx, {"job_id": run.job_id})
    done = REGISTRY.call("job_status", ctx, {"job_id": run.job_id})
    assert (started.state, done.state) == ("RUNNING", "COMPLETED")
    spend = study_board(ctx, ws.root.parent).spend
    assert (done.core_h_actual, spend.used, spend.in_flight) == (0.1, 0.1, 0)


def test_two_studies_cannot_reserve_the_same_remaining_core_hours(project, ws_ctx):
    from concurrent.futures import ThreadPoolExecutor
    from dataclasses import replace
    from threading import Barrier

    from myrmidon.core.tool import Refused
    from myrmidon.core.workspace import Workspace
    from myrmidon.execution.backend import JobSpec, Resources
    from myrmidon.execution.jobs import approval_spend, submit_job

    grant = _grant(ws_ctx, ceiling=1)
    other = Workspace.create(ws_ctx.workspace.root.parent / "other", "other", origin=project)
    ready = Barrier(2)

    def reserve(ws):
        ctx = replace(ws_ctx, workspace=ws, person=None)
        spec = JobSpec(argv=["test"], cwd=ws.root, resources=Resources(walltime_min=60))
        CALL_MANDATE.set(grant.digest)
        ready.wait(timeout=10)
        try:
            submit_job(ctx, spec, kind="script", label="test")
        except Refused as exc:
            return exc.findings[0].id
        return "submitted"

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(reserve, [ws_ctx.workspace, other])) == [
            "ALLOWANCE_CEILING", "submitted"]
    assert approval_spend(other, grant, None, ws_ctx.config.compute).in_flight == 1


@pytest.mark.parametrize("allowance,approval", [
    (False, "MANDATE_ABSENT"), (True, "ALLOWANCE_MAX_JOB"),
])
@pytest.mark.parametrize(("backend", "local"), [
    ("local", True),
    ("psij-local", True),
    ("slurm", False),
    ("psij-slurm", False),
])
def test_backend_families_share_compute_limits(
        project, ws_ctx, backend, local, allowance, approval):
    from myrmidon.config import ComputeDefaults, MyrmidonConfig, PartitionCompute, SlurmDefaults

    partitions = {} if local else {
        "batch": PartitionCompute(cores_per_node=32, billed_per_node_h=48,
                                  max_walltime_min=20),
    }
    ws_ctx.config = MyrmidonConfig(
        backend=backend,
        slurm=SlurmDefaults(partition=None if local else "batch"),
        compute=ComputeDefaults(cores_per_node=8, node_exclusive=False,
                                partitions=partitions, block_core_h=10),
    )
    if allowance:
        _grant(ws_ctx)
    token = CALL_MANDATE.set("")
    try:
        findings, checks = submission_gate(
            ws_ctx, ScriptRequest(ntasks=12, walltime_min=30), "script_run")
    finally:
        CALL_MANDATE.reset(token)
    assert ("machine_fit" in checks) is local
    assert {finding.id for finding in findings} == (
        {"LOCAL_OVERSUBSCRIBED", approval, *({"COMPUTE_ESTIMATE"} if allowance else set())}
        if local else {"COMPUTE_BUDGET_EXCEEDED", "WALLTIME_EXCEEDS_PARTITION_LIMIT", approval})


@pytest.mark.parametrize("backend", ["slurm", "psij-slurm"])
@pytest.mark.parametrize(("site", "request_route", "locked", "route", "refusals"), [
    (("other", "other", None), {}, True, None, ["MANDATE_DECISION"] * 2),
    ((None, "other", "other"), {}, True, None, ["MANDATE_DECISION"] * 2),
    (("batch", "project", None), {}, True, ("batch", "project"), []),
    (("other", "other", None), {"partition": "batch", "account": "project"}, True,
     ("batch", "project"), []),
    ((None, None, None), {}, True, None, ["MANDATE_DECISION"] * 2),
    ((None, None, None), {}, False, (None, None), []),
    ((None, None, None), {"gpus": 1}, False, ("accelerated", None), []),
    ((None, None, None), {"partition": "cheap,exclusive"}, False, None,
     ["SLURM_PARTITION_LIST"]),
    (("cheap,exclusive", None, None), {}, False, None, ["SLURM_PARTITION_LIST"]),
    ((None, None, "cheap,exclusive"), {}, False, None, ["SLURM_PARTITION_LIST"]),
    (("cheap,exclusive", None, None), {"partition": "cheap"}, False, ("cheap", None), []),
    ((None, None, None), {"partition": "exclusive"}, False, None, ["COMPUTE_BUDGET_EXCEEDED"]),
], ids=["conflicting-slurm-defaults", "conflicting-default-partition",
        "matching-defaults", "explicit-routing", "unknown-route-with-lock",
        "unknown-route-without-lock", "gpu-partition", "request-list", "slurm-default-list",
        "compute-default-list",
        "affordable-single-partition", "unaffordable-single-partition"])
def test_slurm_routing_is_checked_before_booking(
        ws_ctx, monkeypatch, tmp_path, backend, site, request_route, locked, route, refusals):
    from tests.conftest import sign, write_study

    from myrmidon.config import ComputeDefaults, MyrmidonConfig, PartitionCompute, SlurmDefaults
    from myrmidon.execution.jobs import existing_jobstore
    from myrmidon.execution.psij_backend import PsijBackend
    from myrmidon.execution.scripts import run_script
    from myrmidon.execution.slurm import SlurmBackend

    fake_bin = tmp_path / "fake-bin"
    fake_bin.mkdir()
    monkeypatch.setenv("PATH", str(fake_bin))
    monkeypatch.setenv("HOME", str(tmp_path))
    partition, account, default_partition = site
    ws_ctx.config = MyrmidonConfig(
        backend=backend,
        slurm=SlurmDefaults(partition=partition, account=account),
        compute=ComputeDefaults(
            default_partition=default_partition, gpu_partition="accelerated",
            block_core_h=10,
            partitions={
                "accelerated": PartitionCompute(cores_per_node=16, gpus_per_node=4,
                                                billed_per_node_h=48),
                "cheap": PartitionCompute(cores_per_node=8, billed_per_node_h=8),
                "exclusive": PartitionCompute(cores_per_node=128, billed_per_node_h=128,
                                              node_exclusive=True),
            },
        ),
    )
    submitted = []

    def submit(spec):
        submitted.append(spec)
        return "handle"

    if backend == "psij-slurm":
        pytest.importorskip("psij")
        ws_ctx.backend = PsijBackend(ws_ctx.config)
        monkeypatch.setattr(ws_ctx.backend, "_executor", lambda _: None)
    else:
        ws_ctx.backend = SlurmBackend(ws_ctx.config.slurm)
    monkeypatch.setattr(ws_ctx.backend, "submit", submit)
    ws = ws_ctx.workspace
    (ws.stage("input") / "conf.gro").write_text("structure\n")
    locks = [{"said": "Use the approved partition and account", "target": "slurm",
              "keys": {"partition": "batch", "account": "project"}}] if locked else []
    mandate = write_study(ws_ctx, {
        "question": "Analyse the starting structure",
        "system_files": [{"path": "01_input/conf.gro", "kind": "structure"}],
        "ceiling_core_h": 30, "locks": locks,
    })
    assert mandate.ok and mandate.status == "ready", mandate.summary
    sign(ws_ctx)

    obs = run_script(ws_ctx, ScriptRequest(
        code="pass", walltime_min=10, **request_route))
    assert obs.ok is (route is not None), obs.summary
    store = existing_jobstore(ws)
    if route is None:
        assert obs.failure == "gate_refused"
        assert [f.id for f in obs.findings if f.severity != "info"] == refusals
        assert not submitted and store is None
    else:
        (spec,) = submitted
        (record,) = store.list()
        assert record.backend == backend
        assert (spec.resources.partition, spec.resources.account) == route
        assert record.spec.resources == spec.resources
        assert record.meta["mandate"] == mandate.digest


@pytest.mark.parametrize("approval", ["mandate", "allowance", "none"])
def test_a_stage_run_in_the_session_is_charged_to_the_approval_that_holds(
        project, ws_ctx, monkeypatch, approval):
    """A model's stage that fits the session runs without an approval; the core-hours it ran
    for are charged to the study's mandate or the project's allowance when one holds, and
    held against nothing when none does."""
    from tests.conftest import GROMACS_FIXTURES, approved_study, compiles, planted_complex

    from myrmidon.execution.jobs import Spend, existing_jobstore, spent_under_mandates
    from myrmidon.execution.simulated import SimulatedBackend

    ctx, ws = ws_ctx, ws_ctx.workspace
    files = planted_complex(ctx)
    compiles(ctx.process, GROMACS_FIXTURES / "grompp_pp_complex_none.top")
    with monkeypatch.context() as draft:
        if approval != "mandate":  # an allowance holds only where nothing was approved
            draft.setattr(mandates, "record_approval", lambda *args, **kwargs: None)
        approved_study(ctx, files["structure"], files["topology"], [NVT_STAGE])
    held = {"mandate": lambda: mandates.read_mandate(ws).digest,
            "allowance": lambda: (_outside_mandate(ctx), _grant(ctx))[1].digest,
            "none": lambda: ""}[approval]()
    ctx.person = None
    ctx.backend = SimulatedBackend(outcomes=lambda spec: Completed(elapsed_s=360))
    assert REGISTRY.call("stage_prepare", ctx, {"stage": "nvt",
                                                 "structure": files["structure"]}).ok
    run = REGISTRY.call("stage_run", ctx, {"stage": "nvt", "cores": 1, "walltime_min": 2})
    job, = existing_jobstore(ws).list()
    assert (run.ok, run.placement, job.meta.get("mandate", ""),
            ws.ledger.get(run.provenance_id).mandate, job.meta["core_h_billed"]) == (
        True, "session", held, held, 0.1)
    assert spent_under_mandates(ws, {held}, ctx.backend, ctx.config.compute) == (
        Spend(used=0.1) if held else Spend())


@pytest.mark.parametrize("gpus,minutes,seconds,ceiling,charge", [
    (2, 30, 900, 9, None), (2, 30, 900, 10, (10, 5)),
    (1, 2, 120, 0.333, None), (1, 2, 120, 0.334, (0.334, 0.334)),
    (1, 2, 120, 0.3339, None),
])
def test_gpu_spend_is_reserved_before_submission_and_settled_at_the_saved_rate(
        ws_ctx, gpus, minutes, seconds, ceiling, charge):
    from tests.conftest import GROMACS_FIXTURES, approved_study, compiles, planted_complex, wait_for

    from myrmidon.config import ComputeDefaults
    from myrmidon.execution.jobs import submit_stage
    from myrmidon.execution.jobstore import open_jobstore
    from myrmidon.execution.prepare import StagePrepareRequest, prepare_stage

    ctx = ws_ctx
    ctx.config.compute = ComputeDefaults(gpu_partition="accelerated", partitions={
        "accelerated": {"cores_per_node": 16, "gpus_per_node": 2, "node_exclusive": False,
                        "billed_per_node_h": 32, "cpu_weight": 1, "gpu_weight": 8,
                        "billing_rule": "sum", "gpu": {"ranks_per_gpu": 1, "threads_per_rank": 2}}})
    files = planted_complex(ctx)
    compiles(ctx.process, GROMACS_FIXTURES / "grompp_pp_complex_none.top")
    approved_study(ctx, files["structure"], files["topology"], [{**NVT_STAGE, "gpus": gpus}],
                   ceiling_core_h=ceiling)
    assert prepare_stage(ctx, StagePrepareRequest(stage="nvt")).ok
    ctx.backend.outcomes = lambda spec: Completed(elapsed_s=seconds)
    store = open_jobstore(ctx.workspace)
    request = StageRunRequest(stage="nvt", walltime_min=minutes)
    accepted = charge is not None
    preview = submit_stage(ctx, request.model_copy(update={"preview": True}))
    assert (preview.ok, store.list()) == (accepted, []), preview.summary
    run = submit_stage(ctx, request)
    assert run.ok is accepted, run.summary
    if not accepted:
        assert (run.error.code, store.list()) == ("MANDATE_CEILING", [])
        return
    record = store.get(run.job_id)
    assert record.meta["booking"]["requested_gpus"] == gpus
    ctx.config.compute.partitions["accelerated"].gpu_weight = 80
    assert wait_for(ctx, run.job_id).ok
    assert (record.meta["core_h_estimate"], store.get(run.job_id).meta["core_h_billed"]) == charge


@pytest.mark.parametrize("grant,code", [
    (None, "MANDATE_ABSENT"), ((9, 20), "ALLOWANCE_CEILING"), ((20, 9), "ALLOWANCE_MAX_JOB"),
    ((10, 10), None),
])
def test_an_interactive_gpu_run_requires_room_in_its_project_approval(
        project, ws_ctx, monkeypatch, grant, code):
    from tests.conftest import GROMACS_FIXTURES, approved_study, compiles, planted_complex

    from myrmidon.config import ComputeDefaults
    from myrmidon.execution.jobstore import open_jobstore

    ctx = ws_ctx
    ctx.config.compute = ComputeDefaults(gpu_partition="accelerated", partitions={
        "accelerated": {"cores_per_node": 4, "gpus_per_node": 2, "billed_per_node_h": 20,
                        "gpu": {"ranks_per_gpu": 1, "threads_per_rank": 2}}})
    files = planted_complex(ctx)
    compiles(ctx.process, GROMACS_FIXTURES / "grompp_pp_complex_none.top")
    with monkeypatch.context() as draft:
        draft.setattr(mandates, "record_approval", lambda *args, **kwargs: None)
        approved_study(ctx, files["structure"], files["topology"], [{**NVT_STAGE, "gpus": 2}])
    _outside_mandate(ctx)
    if grant:
        _grant(ctx, *grant)
    ctx.person = "researcher"
    assert REGISTRY.call("stage_prepare", ctx, {"stage": "nvt"}).ok
    params = {"stage": "nvt", "walltime_min": 30}
    preview = REGISTRY.call("stage_run", ctx, {**params, "preview": True})
    run = REGISTRY.call("stage_run", ctx, params)
    assert (preview.ok, run.ok, len(open_jobstore(ctx.workspace).list())) == (
        code is None, code is None, int(code is None))
    if code:
        assert preview.error.code == run.error.code == code


@pytest.mark.parametrize("bill,left", [(None, 0.75), (1.017, 0.983)])
def test_bookable_hours_hold_unsettled_jobs_without_polling(project, ws_ctx, bill, left):
    from myrmidon.core.observation import JobState
    from myrmidon.execution.backend import JobSpec
    from myrmidon.execution.gate import bookable_core_h
    from myrmidon.execution.jobstore import open_jobstore

    ctx, ws = ws_ctx, ws_ctx.workspace
    grant = _grant(ctx, ceiling=2)
    ctx.person = None
    assert bookable_core_h(ctx) == 1
    store = open_jobstore(ws)
    token = CALL_MANDATE.set(grant.digest)
    try:
        job = store.add("local", "handle", JobSpec(argv=["test"], cwd=ws.root), "script:test",
                        {"core_h_estimate": 1.25, "core_h_billed": bill})
    finally:
        CALL_MANDATE.reset(token)
    store.update(job, JobState.COMPLETED)
    ctx.backend = None

    def files():
        return {p: p.read_bytes() for p in project.rglob("*") if p.is_file()}

    before = files()
    assert bookable_core_h(ctx) == left
    assert files() == before
    refused = REGISTRY.call("script_run", ctx, {"code": "pass", "walltime_min": 60})
    assert refused.error.code == "ALLOWANCE_CEILING"


def test_bookable_hours_withhold_a_sealed_pin_before_hashing(ws_ctx, monkeypatch):
    import json

    from myrmidon.core import simulation
    from myrmidon.core.workspace import META_FILENAME
    from myrmidon.execution.gate import bookable_core_h

    ws = ws_ctx.workspace
    path = ws.root / "held"
    path.write_text("data")
    held = mandates.write_mandate(ws, mandates.Mandate(
        question="Run", status="ready", ceiling_core_h=3,
        system_pins=[simulation.Pin(path=path.name, sha256="")]))
    mandates.record_approval(ws, held, approver="researcher", via="terminal")
    assert bookable_core_h(ws_ctx) == 3
    (ws.root / META_FILENAME).write_text(json.dumps({**ws.meta, "reserved_files": [str(path)]}))
    monkeypatch.setattr(simulation, "sha256_cached", lambda p: pytest.fail(str(p)))
    assert bookable_core_h(ws_ctx) is None
    path.unlink()
    assert bookable_core_h(ws_ctx) is None


def test_unreadable_charges_leave_the_compute_balance_unknown(project, ws_ctx):
    from myrmidon.execution.gate import bookable_core_h
    from myrmidon.execution.jobstore import JOBSTORE_FILENAME

    _grant(ws_ctx)
    store = ws_ctx.workspace.state_dir / JOBSTORE_FILENAME
    store.write_bytes(b"partial")
    assert bookable_core_h(ws_ctx) is None


def test_a_balance_does_not_follow_a_store_link_out_of_scope(project, ws_ctx):
    from myrmidon.execution.gate import bookable_core_h
    from myrmidon.execution.jobstore import JOBSTORE_FILENAME, JobStore

    _grant(ws_ctx)
    other = project / ".private"
    JobStore(other)
    (ws_ctx.workspace.state_dir / JOBSTORE_FILENAME).symlink_to(other)
    assert bookable_core_h(ws_ctx) is None


@pytest.mark.parametrize("record", [mandates.ALLOWANCE_FILE, mandates.STUDIES_FILE])
def test_a_sealed_project_record_cannot_supply_a_balance(project, ws_ctx, record):
    from myrmidon.execution.gate import bookable_core_h

    _grant(ws_ctx)
    ws_ctx.workspace.restrict_access((str(project / record),), blinded=False)
    assert bookable_core_h(ws_ctx) is None


def test_a_balance_does_not_follow_the_project_record_out_of_scope(project, ws_ctx):
    from myrmidon.execution.gate import bookable_core_h

    _grant(ws_ctx)
    record = project / mandates.ALLOWANCE_FILE
    other = record.rename(project / ".private")
    record.symlink_to(other)
    assert bookable_core_h(ws_ctx) is None
