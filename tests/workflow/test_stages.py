"""A study's stages through the tools, classical, coupled and supplied as a compiled seed:
prepared, run and collected, each run found again as its stage's, continued from its own
line, and measured over the stage a deliverable names."""

from pathlib import Path

import pytest
from tests.conftest import NVT_STAGE, REGION, coupled_study, prepare_and_run, wait_for

from myrmidon.core.simulation import read_protocol
from myrmidon.core.tool import REGISTRY


def _run_stage(ws_ctx, name, **call):
    """A stage's run through the one run tool, waited for and collected."""
    obs = REGISTRY.call("stage_run", ws_ctx, {"stage": name, **call})
    assert obs.ok, obs.summary
    collected = REGISTRY.call("job_status", ws_ctx, {"job_id": obs.job_id, "wait_seconds": 20})
    return obs, collected


@pytest.fixture
def shapes(ws_ctx):
    """A study approved for a classical run, a coupled minimisation and run, and a batch
    minimising the classical run's frames."""
    return coupled_study(ws_ctx, [
        {"name": "md", "kind": "molecular_dynamics", "ensemble": "NVT", "temperature_k": 300,
         "steps": 100, "sampling_ps": 0.05},
        {"name": "cool", "kind": "energy_minimization", "regime": "qmmm", "steps": 10,
         "temperature_k": 300,
         "qm_region": REGION},
        {"name": "hot", "kind": "molecular_dynamics", "regime": "qmmm", "ensemble": "NVE",
         "steps": 10,
         "qm_region": REGION},
        {"name": "frames", "kind": "energy_minimization", "starts_from": "md", "steps": 10,
         "scan": {"parameter": "frames", "values": [0]}}])


def _md(ws_ctx):
    """The classical stage prepared and run: its submission and its collection."""
    assert REGISTRY.call("stage_prepare", ws_ctx, {"stage": "md"}).ok
    md, done = _run_stage(ws_ctx, "md")
    assert done.ok, done.summary
    return md, done


def _system(ws_ctx) -> dict:
    return {"structure": next(f.path for f in read_protocol(ws_ctx.workspace).system.files
                              if f.kind == "structure")}


def test_a_classical_run_is_found_again_as_its_stages_one_run(ws_ctx, shapes):
    from myrmidon.core.lineage import stage_run as collected_run

    _md(ws_ctx)
    assert collected_run(ws_ctx.workspace, "md")[2] == 1
    event = next(e for e in ws_ctx.workspace.ledger.events() if e.tool == "stage_run" and e.ok)
    assert {i.role for i in event.inputs} >= {"inputs.tpr", "inputs.mdp"}
    # a scan over its frames reads the trajectory that run wrote, all in one batch
    assert REGISTRY.call("stage_prepare", ws_ctx, {"stage": "frames"}).ok
    frames, done = _run_stage(ws_ctx, "frames")
    assert frames.command[1:3] == ["-m", "myrmidon.engines.gromacs.batch"]
    assert done.ok, done.summary


def _steps_of(ws_ctx, submitted) -> int:
    """The steps the run input a submission runs states, as its compile or extension wrote."""
    from myrmidon.engines.gromacs.run import run_input_held

    tpr = ws_ctx.workspace.resolve(submitted.command[submitted.command.index("-s") + 1])
    return int(run_input_held(Path(tpr)).value["nsteps"])


def _extended(ws_ctx, n: int) -> int:
    """The steps the stage's ``n``-th extension reaches; convert-tpr writing it."""
    ws_ctx.process.answer("gromacs", "convert-tpr", writes={"-o": f"extended {n}\n"})
    extended = REGISTRY.call("stage_run", ws_ctx, {"stage": "nvt", "continue_run": True,
                                                   "extend_ps": 1.0})
    assert extended.ok, extended.summary
    assert wait_for(ws_ctx, extended.job_id).ok
    return _steps_of(ws_ctx, extended)


def test_a_classical_stage_extends_its_own_line_until_it_is_prepared_afresh(ws_ctx,
                                                                           nvt_ran_once):
    """Each extension goes further than the last; a stage prepared and run afresh continues
    its new line, not an older extension."""
    first, second = _extended(ws_ctx, 1), _extended(ws_ctx, 2)
    assert second > first > NVT_STAGE["steps"]
    _, again = prepare_and_run(ws_ctx, "nvt", {"structure": nvt_ran_once["structure"]})
    assert wait_for(ws_ctx, again.job_id).ok
    goes_on = REGISTRY.call("stage_run", ws_ctx, {"stage": "nvt", "continue_run": True})
    assert _steps_of(ws_ctx, goes_on) == NVT_STAGE["steps"]


def test_a_coupled_run_takes_the_restart_of_the_stage_it_starts_from(ws_ctx, shapes):
    _md(ws_ctx)
    system = _system(ws_ctx)
    assert REGISTRY.call("stage_prepare", ws_ctx, {"stage": "cool", **system}).ok
    cool, done = _run_stage(ws_ctx, "cool")
    assert done.ok, done.summary
    assert cool.command[0].endswith("cpmd.x")
    assert REGISTRY.call("stage_prepare", ws_ctx, {"stage": "hot", **system}).ok
    _, done = _run_stage(ws_ctx, "hot")
    assert done.ok, done.summary
    held = next(e for e in reversed(list(ws_ctx.workspace.ledger.events()))
                if e.tool == "stage_run" and e.ok)
    assert "inputs.restart" in {i.role for i in held.inputs}


def test_every_deliverable_is_measured_through_one_tool_on_either_regime(ws_ctx):
    """A property of a classical stage and of a coupled one is one call, named by deliverable:
    which extractor reads what is the harness's."""

    deliverable = [
        {"name": "T md", "property": "temperature", "over": "md"},
        {"name": "drift md", "property": "conserved_energy", "over": "md",
         "statistics": ["drift"]},
        {"name": "T hot", "property": "temperature", "over": "hot"},
        {"name": "drift hot", "property": "conserved_energy", "over": "hot",
         "statistics": ["drift"]},
        {"name": "dipole prod", "property": "dipole_moment", "over": "prod"},
    ]
    coupled_study(ws_ctx, [
        {"name": "md", "kind": "molecular_dynamics", "ensemble": "NVT", "temperature_k": 300,
         "steps": 100, "sampling_ps": 0.05},
        {"name": "hot", "kind": "molecular_dynamics", "regime": "qmmm", "ensemble": "NVE",
         "steps": 10,
         "qm_region": REGION},
        {"name": "prod", "kind": "molecular_dynamics", "regime": "qmmm", "ensemble": "NVT",
         "steps": 10,
         "temperature_k": 300, "qm_region": REGION}], deliverables=deliverable)
    assert [d.tool for d in read_protocol(ws_ctx.workspace).observables.values()] == [""] * 5
    assert read_protocol(ws_ctx.workspace).observables
    # nothing has run: measured as approved or not at all
    early = REGISTRY.call("observable_measure", ws_ctx, {"deliverable": "T md"})
    assert early.ok is False
    system = next(f.path for f in read_protocol(ws_ctx.workspace).system.files
                  if f.kind == "structure")
    for stage in ("md", "hot", "prod"):
        assert REGISTRY.call("stage_prepare", ws_ctx, {"stage": stage, "structure": system}).ok
        assert _run_stage(ws_ctx, stage)[1].ok
    measured = {d["name"]: REGISTRY.call("observable_measure", ws_ctx, {"deliverable": d["name"]})
                for d in deliverable}
    assert all(obs.ok for obs in measured.values()), {
        name: obs.summary[:150] for name, obs in measured.items() if not obs.ok}
    events = [e for e in ws_ctx.workspace.ledger.events()
              if e.tool == "observable_measure" and e.ok]
    assert {e.params["deliverable"] for e in events} == set(measured)
    assert all(e.params["property"] for e in events)
    # a stage and a property, without a mandate's deliverable
    by_stage = REGISTRY.call("observable_measure", ws_ctx,
                             {"stage": "prod", "property": "dipole_moment"})
    assert by_stage.ok, by_stage.summary
    diagnosed = {stage: REGISTRY.call("stage_inspect", ws_ctx, {"stage": stage})
                 for stage in ("md", "hot")}
    assert diagnosed["md"].finished_normally is True, diagnosed["md"].summary
    assert diagnosed["hot"].finished_normally is True, diagnosed["hot"].summary


def test_a_compiled_seed_workflow(supplied_study):
    """Supplied approval → preparation → booking → collected evidence, without grompp."""
    from myrmidon.core.mandate import read_mandate
    from myrmidon.execution.jobs import existing_jobstore

    ctx, ws = supplied_study, supplied_study.workspace
    job = REGISTRY.call("stage_run", ctx, {"stage": "supplied", "cores": 2, "walltime_min": 1})
    assert job.ok, job.summary
    record = existing_jobstore(ws).get(job.job_id)
    assert len(record.spec.receipt_inputs) == 3
    assert record.meta["seed_coverage"]["science"] == "unverified"
    done = REGISTRY.call("job_status", ctx, {"job_id": job.job_id, "wait_seconds": 30})
    assert done.ok, done.summary
    assert {a.role for a in done.artifacts} >= {"qm_log", "qm_trajectory"}
    inspected = REGISTRY.call("stage_inspect", ctx, {"stage": "supplied"})
    assert inspected.ok, inspected.summary
    submission = ws.ledger.get(job.provenance_id)
    assert submission.mandate == read_mandate(ws).digest
    assert len(submission.inputs) == 3
    assert not any(event.tool in {"grompp", "qm_region", "inputset_apply"}
                   for event in ws.ledger.events())
