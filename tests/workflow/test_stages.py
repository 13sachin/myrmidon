"""The mandate's stages in physical terms: compiled into what each engine reads, held at
submission to what the researcher locked, and measured over the stage a deliverable names."""

import json

import pytest
from tests.conftest import (
    COMPLEX_LOCKS,
    COMPLEX_STAGES,
    GROMACS_FIXTURES,
    REGION,
    approved_study,
    compiles,
    coupled_study,
    planted_complex,
)

from myrmidon.core.mandate import read_mandate
from myrmidon.core.tool import REGISTRY


@pytest.fixture
def complex_system(ws_ctx):
    """The protein and ligand in the study; grompp answering each compile with the -pp it
    wrote for a stage that turns no restraint on."""
    system = planted_complex(ws_ctx)
    compiles(ws_ctx.process, GROMACS_FIXTURES / "grompp_pp_complex_none.top")
    return system


def _approved(ws_ctx, system, **extra):
    return approved_study(ws_ctx, system["structure"], system["topology"], COMPLEX_STAGES,
                          decisions_yours=COMPLEX_LOCKS, **extra)


def _prepared(ws_ctx, stage, system):
    """The stage prepared on the system as planted, whatever stage it starts from."""
    prepared = REGISTRY.call("stage_prepare", ws_ctx, {"stage": stage, **system})
    assert prepared.ok, prepared.summary
    return prepared


DELIVERABLES = [
    {"name": "ligand pocket RMSD", "property": "rmsd", "target": "ligand", "atoms": "heavy",
     "align_to": {"subsystem": "protein", "atoms": "backbone"}, "over": "production",
     "statistics": ["mean", "max"]},
    {"name": "protein-ligand minimum distance", "property": "min_distance",
     "target": "ligand", "reference": "protein", "over": "production",
     "statistics": ["mean", "min"]},
]


def test_a_deliverable_is_measured_as_approved_over_its_stages_run(ws_ctx, complex_system):
    """Named, a deliverable takes the mandate's selections and the trajectory its stage's
    collected run wrote, found in the ledger; the call reports the statistics asked for, and
    the report states them from that event."""
    ws = ws_ctx.workspace
    _approved(ws_ctx, complex_system, deliverables=DELIVERABLES[1:])
    before = REGISTRY.call("observable_measure", ws_ctx, {
        "deliverable": DELIVERABLES[1]["name"], "structure": complex_system["structure"]})
    assert not before.ok  # no run of its stage is collected yet

    _prepared(ws_ctx, "production", complex_system)
    job = REGISTRY.call("stage_run", ws_ctx, {"stage": "production"})
    assert job.ok, job.summary
    done = REGISTRY.call("job_status", ws_ctx, {"job_id": job.job_id, "wait_seconds": 30})
    xtc = next(a.path for a in done.artifacts if a.path.endswith(".xtc"))

    obs = REGISTRY.call("observable_measure", ws_ctx, {
        "deliverable": DELIVERABLES[1]["name"], "structure": complex_system["structure"],
        "selection": "all"})
    assert obs.ok, obs.summary
    # the mandate's selection, not the call's
    assert obs.result.data["selection"] == "index 2:3 and not name H*"
    assert "DELIVERABLE_MEASURED_AS_APPROVED" in {f.id for f in obs.findings}
    event = ws.ledger.get(obs.provenance_id)
    [quantity] = event.measured["quantities"]  # the ledger keeps what was read
    assert set(quantity["statistics"]) == {"mean", "min"}
    assert event.mandate == read_mandate(ws).digest
    assert any(i.path == xtc for i in event.inputs)
    # the ledger records what was measured, not what the call left unset
    assert event.params["selection"] == "index 2:3 and not name H*"
    assert event.params["trajectory"] == xtc
    # each side by the atoms the mandate pinned for it, in the manifest it pins
    held = read_mandate(ws).system
    assert event.measured["selections"]["ligand"] == {
        "sha256": held.resolved["ligand"].sha256, "manifest": held.manifest.digest}

    # bytes changed since the run wrote them are not that run's
    written = (ws.root / xtc).read_bytes()
    (ws.root / xtc).write_bytes(written + b"\0")
    stale = REGISTRY.call("observable_measure", ws_ctx, {
        "deliverable": DELIVERABLES[1]["name"], "structure": complex_system["structure"]})
    assert not stale.ok
    (ws.root / xtc).write_bytes(written)
    report = REGISTRY.call("study_report", ws_ctx, {})
    measured = {v.label: v for v in report.values
                if v.step == f"deliverable:{DELIVERABLES[1]['name']}"}
    assert set(measured) == {"mean", "min"}
    assert measured["min"].event == obs.provenance_id
    stated = json.loads((ws.root / "report.json").read_text())["deliverables"][
        DELIVERABLES[1]["name"]]
    assert (stated["of"]["protein"], stated["manifest"]) == (
        held.resolved["protein"].sha256, held.manifest.digest)


def _run_stage(ws_ctx, name, **call):
    """A stage's run through the one run tool, waited for and collected."""
    obs = REGISTRY.call("stage_run", ws_ctx, {"stage": name, **call})
    assert obs.ok, obs.summary
    collected = REGISTRY.call("job_status", ws_ctx, {"job_id": obs.job_id, "wait_seconds": 20})
    return obs, collected


@pytest.fixture
def shapes(ws_ctx):
    """A study approved for every shape of stage: a classical run, a coupled minimisation and
    run, a rerun over frames, a batch minimising frames, and a fit."""
    return coupled_study(ws_ctx, [
        {"name": "md", "kind": "dynamics", "ensemble": "NVT", "temperature_k": 300,
         "steps": 100, "sampling_ps": 0.05},
        {"name": "cool", "kind": "minimize", "regime": "qmmm", "steps": 10, "temperature_k": 300,
         "qm_region": REGION},
        {"name": "hot", "kind": "dynamics", "regime": "qmmm", "ensemble": "NVE", "steps": 10,
         "qm_region": REGION},
        {"name": "again", "kind": "single_point", "starts_from": "md"},
        {"name": "frames", "kind": "minimize", "starts_from": "md", "steps": 10,
         "scan": {"parameter": "frames", "values": [0]}},
        {"name": "fit", "kind": "parameter_fit", "qm_region": REGION}])


def _md(ws_ctx):
    """The classical stage prepared and run: its submission and its collection."""
    assert REGISTRY.call("stage_prepare", ws_ctx, {"stage": "md"}).ok
    md, done = _run_stage(ws_ctx, "md")
    assert done.ok, done.summary
    return md, done


def _system(held) -> dict:
    return {"structure": next(f.path for f in held.system.files if f.kind == "structure")}


def test_a_stage_not_prepared_is_refused_by_its_code(ws_ctx, shapes):
    unprepared = REGISTRY.call("stage_run", ws_ctx, {"stage": "md"})
    assert unprepared.error.code == "STAGE_NOT_PREPARED"


def test_a_stage_the_mandate_does_not_hold_is_refused(ws_ctx, shapes):
    refused = REGISTRY.call("stage_run", ws_ctx, {"stage": "nothing"})
    assert refused.error.code == "MANDATE_STAGE_UNKNOWN", refused.summary


def test_a_classical_stage_runs_as_mdrun(ws_ctx, shapes):
    md, _ = _md(ws_ctx)
    assert md.command[1] == "mdrun"


def test_a_classical_run_is_found_again_as_its_stages_one_run(ws_ctx, shapes):
    from myrmidon.core.lineage import stage_run as collected_run

    _md(ws_ctx)
    assert collected_run(ws_ctx.workspace, "md")[2] == 1


def test_a_classical_run_leaves_its_trajectory(ws_ctx, shapes):
    _, done = _md(ws_ctx)
    assert "trajectory" in {a.role for a in done.artifacts}


def test_a_classical_submission_records_its_run_inputs(ws_ctx, shapes):
    _md(ws_ctx)
    event = next(e for e in ws_ctx.workspace.ledger.events() if e.tool == "stage_run" and e.ok)
    assert {i.role for i in event.inputs} >= {"inputs.tpr", "inputs.mdp"}


def test_a_classical_submission_records_the_layout_it_chose_and_why(ws_ctx, shapes):
    _md(ws_ctx)
    event = next(e for e in ws_ctx.workspace.ledger.events() if e.tool == "stage_run" and e.ok)
    layout = event.params["layout"]
    assert layout["ntasks"] >= 1 and layout["why"], layout


def test_a_coupled_stage_needs_its_region_selected_on_the_coordinates_it_starts_from(
        ws_ctx, shapes):
    """A coupled stage after a classical one starts from what it left, and the QM region
    selected on the system's own coordinates is refused there."""
    _md(ws_ctx)
    apart = REGISTRY.call("stage_prepare", ws_ctx, {"stage": "cool"})
    assert apart.error.code == "QM_REGION_ON_OTHER_COORDINATES", apart.summary


def test_a_coupled_run_takes_the_restart_of_the_stage_it_starts_from(ws_ctx, shapes):
    _md(ws_ctx)
    system = _system(shapes)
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


def test_a_single_point_over_existing_frames_runs_as_a_rerun(ws_ctx, shapes):
    import MDAnalysis as mda

    from myrmidon.core.lineage import stage_run as collected_run

    ws = ws_ctx.workspace
    _md(ws_ctx)
    assert REGISTRY.call("stage_prepare", ws_ctx, {"stage": "again"}).ok
    left = next(a.path for a in collected_run(ws, "md")[0] if a.role == "structure")
    system = mda.Universe(str(ws.resolve(left)))
    frames_file = ws.stage("frames_in") / "frames.trr"
    with mda.Writer(str(frames_file), n_atoms=system.atoms.n_atoms) as writer:
        writer.write(system.atoms)
    again, done = _run_stage(ws_ctx, "again", inputs={"trajectory": ws.relpath(frames_file)})
    assert "-rerun" in again.command
    assert collected_run(ws, "again") is not None, (done.summary, done.log_tail)


def test_a_scan_minimising_frames_runs_as_one_batch(ws_ctx, shapes):
    _md(ws_ctx)
    assert REGISTRY.call("stage_prepare", ws_ctx, {"stage": "frames"}).ok
    frames = REGISTRY.call("stage_run", ws_ctx, {"stage": "frames"})
    assert frames.ok, frames.summary
    assert frames.command[1:3] == ["-m", "myrmidon.engines.gromacs.batch"]


def test_a_fit_runs_nothing_before_its_dataset_is_collected(ws_ctx, shapes):
    assert REGISTRY.call("stage_prepare", ws_ctx, {
        "stage": "fit", "overrides": {"stride": "[0,10,1]"}}).ok
    refused = REGISTRY.call("stage_run", ws_ctx, {"stage": "fit"})
    assert refused.error.code == "STAGE_NOT_PREPARED"


def test_every_deliverable_is_measured_through_one_tool_on_either_regime(ws_ctx):
    """A property of a classical stage and of a coupled one is one call, named by deliverable:
    which extractor reads what is the harness's."""
    from myrmidon.core import mandate as mandates

    deliverable = [
        {"name": "T md", "property": "temperature", "over": "md"},
        {"name": "drift md", "property": "conserved_energy", "over": "md",
         "statistics": ["drift"]},
        {"name": "T hot", "property": "temperature", "over": "hot"},
        {"name": "drift hot", "property": "conserved_energy", "over": "hot",
         "statistics": ["drift"]},
        {"name": "dipole prod", "property": "dipole_moment", "over": "prod"},
    ]
    held = coupled_study(ws_ctx, [
        {"name": "md", "kind": "dynamics", "ensemble": "NVT", "temperature_k": 300,
         "steps": 100, "sampling_ps": 0.05},
        {"name": "hot", "kind": "dynamics", "regime": "qmmm", "ensemble": "NVE", "steps": 10,
         "qm_region": REGION},
        {"name": "prod", "kind": "dynamics", "regime": "qmmm", "ensemble": "NVT", "steps": 10,
         "temperature_k": 300, "qm_region": REGION}], deliverables=deliverable)
    assert [d.tool for d in mandates.read_mandate(ws_ctx.workspace).deliverables] == [""] * 5
    assert held.deliverables
    # nothing has run: measured as approved or not at all
    early = REGISTRY.call("observable_measure", ws_ctx, {"deliverable": "T md"})
    assert early.ok is False
    system = next(f.path for f in held.system.files if f.kind == "structure")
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




def test_collected_classical_coordinates_recover_the_prepared_topology(ws_ctx, complex_system):
    from myrmidon.core.stage_run import StageRun

    ws = ws_ctx.workspace
    _approved(ws_ctx, complex_system)
    _prepared(ws_ctx, "production", complex_system)
    job = REGISTRY.call("stage_run", ws_ctx, {"stage": "production"})
    assert job.ok, job.summary
    REGISTRY.call("job_status", ws_ctx, {"job_id": job.job_id, "wait_seconds": 30})
    coordinates = StageRun.of(ws, "production").artifact("structure")
    assert StageRun.input_for(ws, ws.resolve(coordinates.path), "topology").path == (
        complex_system["topology"])


def test_a_walk_includes_each_stages_inspected_summary(ws_ctx, complex_system):
    """A walk through the stages says, on each stage's line, what its run's inspection said
    of it: whether it finished, how far it got, any warnings."""
    approved_study(ws_ctx, complex_system["structure"], complex_system["topology"],
                   [COMPLEX_STAGES[0], COMPLEX_STAGES[-1]])
    walked = REGISTRY.call("stage_run", ws_ctx, {"stage": "em", "through": "production",
                                                 **complex_system})
    said = [REGISTRY.call("stage_inspect", ws_ctx, {"stage": s}).headline
            for s in ("em", "production")]
    assert [f"({headline})" in line for line, headline in zip(walked.walked, said,
                                                              strict=True)] == [True] * 2


def test_a_compiled_seed_workflow(supplied_study):
    """Supplied approval → preparation → booking → collected evidence, without grompp."""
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
