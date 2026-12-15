"""Force-matching datasets and revisions as recorded steps (execution/fitting.py): the stage
sources a dataset is read from, revisions' ids and what a fit books."""

import shutil
from pathlib import Path

import pytest

FM = Path(__file__).parents[2] / "fixtures" / "force_matching"


def _recorded(ws, *fits, frames=0, coords="c"):
    from myrmidon.core.fitting import DatasetSummary, FitSummary
    from myrmidon.core.provenance import ProvenanceEvent

    data = DatasetSummary(name="d", reference="r", trajectory="t", topology="p", coords=coords,
                          selection="s", index="i", parameters="m", frames=frames,
                          training_frames=list(range(frames)), held_out_frames=[])
    ws.ledger.append(ProvenanceEvent(tool="force_matching_dataset", result=data))
    for fit in fits:  # a revision named "<id>!" is one its call refused
        ws.ledger.append(ProvenanceEvent(
            tool="force_matching_fit", ok=not fit.endswith("!"), result=FitSummary(
                fit=fit.rstrip("!"), dataset="d", stage="charges", topology=f"{fit}.top")))


# (the revisions recorded, the parent named) -> the next revision's id
@pytest.mark.parametrize("fits,parent,expected", [
    ((), "", "fit_001.r0"),
    (("fit_001.r0",), "", "fit_002.r0"),
    (("fit_001.r0",), "fit_001.r0", "fit_001.r1"),
    (("fit_001.r0", "fit_001.r1", "fit_002.r0"), "fit_001.r0", "fit_001.r2"),
])
def test_a_revision_id_is_never_reused(ws_ctx, fits, parent, expected):
    from myrmidon.execution.fitting import next_fit_id

    _recorded(ws_ctx.workspace, *fits)
    assert next_fit_id(ws_ctx, parent) == expected


# (the dataset's frames, the stage) -> the minutes its reruns are booked for
@pytest.mark.parametrize("frames,stage,minutes,measured", [
    (3, "charges", 1, None), (3, "bonded", 1, None),
    (4000, "charges", 4, None), (4000, "bonded", 11, None), (4000, "lj", 45, None),
    (4000, "bonded", 30, 0.1),
])
def test_a_fit_is_booked_for_its_reruns_of_the_datasets_frames(ws_ctx, frames, stage, minutes,
                                                            measured):
    from myrmidon.engines.registry import force_matcher
    from myrmidon.execution.fitting import FitCall
    from myrmidon.execution.pace import Pace, record_pace

    coords = "acetone_equilibrated.gro"
    shutil.copy(FM / coords, ws_ctx.workspace.root / coords)
    _recorded(ws_ctx.workspace, frames=frames, coords=coords)
    if measured:
        record_pace(ws_ctx.config.pace_file, Pace(engine=force_matcher().method, cores=1,
                                                  atoms=1528, s_per_frame=measured))
    sized = FitCall(dataset="d", stage=stage, lj_atoms=[1] if stage == "lj" else []).sized(ws_ctx)
    assert sized.resources().walltime_min == minutes
    assert ("measured" if measured else "estimate") in sized.walltime_basis


def test_a_fit_above_the_session_envelope_is_a_job_its_collector_reads(ws_ctx):
    """A fit whose reruns exceed the session is booked as a job; when it ends, the
    observation the job wrote is what its collection records."""
    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.fitting import FitSummary
    from myrmidon.core.observation import Observation
    from myrmidon.core.tool import REGISTRY
    from myrmidon.execution.jobstore import open_jobstore
    from myrmidon.execution.simulated import SimulatedBackend
    from myrmidon.orchestration.spec import _reused

    fit = FitSummary(fit="fit_001.r0", dataset="d", stage="bonded", topology="t.top")

    def wrote_its_record(spec, outcome) -> int:  # what the fit job leaves when it ends
        path = ws_ctx.workspace.root / fit.topology
        path.write_text("fitted")
        written = ArtifactRef.from_path(path, "topology", root=ws_ctx.workspace.root)
        (Path(spec.cwd) / "fit.json").write_text(Observation(
            ok=True, summary="fitted", result=fit, artifacts=[written]).model_dump_json())
        return 0

    ws_ctx.backend = SimulatedBackend(writers=[wrote_its_record])
    _recorded(ws_ctx.workspace, frames=3)
    obs = REGISTRY.call("force_matching_fit", ws_ctx, {"dataset": "d", "stage": "bonded",
                                                       "walltime_min": 600})
    assert obs.ok and obs.job_id, obs.summary
    record = open_jobstore(ws_ctx.workspace).get(obs.job_id)
    assert (record.meta.get("kind"), record.spec.argv[1:3]) == (
        "force_matching_fit", ["-m", "myrmidon.engines.mimic.force_matching"])
    event = ws_ctx.workspace.ledger.get(obs.provenance_id)
    assert _reused(ws_ctx.workspace, event.tool, event.params) is None
    collected = REGISTRY.call("job_status", ws_ctx, {"job_id": obs.job_id, "wait_seconds": 5})
    assert collected.result == fit, collected.summary
    resumed = _reused(ws_ctx.workspace, event.tool, {**event.params, "walltime_min": 30},
                      auto_walltime=True)
    assert [a.path for a in resumed] == [fit.topology]


# (the revisions recorded, the dataset and parent a fit names) -> what stops it
@pytest.mark.parametrize("fits,dataset,parent,found", [
    ((), "d", "", []),
    ((), "other", "", ["FM_DATASET_UNKNOWN"]),
    (("fit_001.r0",), "d", "fit_009.r0", ["FM_PARENT_UNKNOWN"]),
    # a refused revision (its charges unconserved, its closure failed) starts nothing
    (("fit_001.r0!",), "d", "fit_001.r0", ["FM_PARENT_UNKNOWN"]),
])
def test_a_fit_starts_from_a_recorded_dataset_and_parent(ws_ctx, fits, dataset, parent, found):
    from myrmidon.engines.fitting import FitRequest
    from myrmidon.execution.fitting import fit_findings

    _recorded(ws_ctx.workspace, *fits)
    request = FitRequest(dataset=dataset, stage="charges", parent_fit=parent)
    assert [f.id for f in fit_findings(ws_ctx, request)] == found


# (the dataset's name, its source, the minutes its reruns take) -> the refusal before
# anything is assembled, or the kind of the job it is booked as
@pytest.mark.parametrize("name,source,minutes,found", [
    ("d", {"references": ["r.json"], "trajectories": ["r.trr"]}, 1, "FM_DATASET_EXISTS"),
    ("new", {"stage": "absent"}, 1, "FM_SOURCE_UNREAD"),
    ("new", {"stage": "hot", "study": "elsewhere"}, 1, "FM_SOURCE_UNREAD"),
    # reruns past the session's envelope are a job, as a fit's are: none runs on the login
    # node, and the frames pooled stay the ones the call states
    ("new", {"references": ["r.json"], "trajectories": ["r.trr"]}, 600,
     "force_matching_fit"),
])
def test_a_dataset_is_named_once_read_from_runs_and_held_to_the_session(ws_ctx, name, source,
                                                                       minutes, found):
    from myrmidon.execution.fitting import DatasetCall, assemble_dataset
    from myrmidon.execution.jobs import open_jobstore
    from myrmidon.execution.simulated import SimulatedBackend

    ws_ctx.backend = SimulatedBackend()
    _recorded(ws_ctx.workspace)
    files = dict(topology="t.top", coords="c.gro", selection="s.dat", index="i.ndx",
                 parameters="m.mdp")
    call = DatasetCall(name=name, sources=[source], walltime_min=minutes, **files)
    obs = assemble_dataset(ws_ctx, call)
    booked = open_jobstore(ws_ctx.workspace).get(obs.job_id) if obs.job_id else None
    assert (obs.error.code if obs.error else booked.meta.get("kind")) == found
    if booked is not None:  # the name is taken while its job assembles it
        assert (booked.label, assemble_dataset(ws_ctx, call).error.code) == (
            "dataset:new", "FM_DATASET_EXISTS")


#: what a run of stage ``hot`` is submitted on: kind -> the recorded acetone file
SUBMITTED = {"topology": "acetone_equilibrated.top", "structure": "acetone_equilibrated.gro",
             "qm_selection": "sele.dat", "cpmd_input": "reference.inp"}


def _ran(ws, written: dict[str, str], run: str = "01_run", **submitted) -> None:
    """A collected run of stage ``hot`` submitted on the recorded acetone system (``SUBMITTED``,
    a kind given here submitted on that file instead, or None on none), which wrote
    ``written`` (ledger role -> recorded file) in its run directory."""
    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.provenance import ProvenanceEvent

    where = ws.root / "hot" / run
    where.mkdir(parents=True)
    for name in SUBMITTED.values():
        shutil.copy(FM / name, ws.root / name)
    inputs = [ArtifactRef.from_path(ws.root / name, kind, root=ws.root)
              for kind, name in {**SUBMITTED, **submitted}.items() if name]
    outputs = []
    for role, name in written.items():
        shutil.copy(FM / name, where / name)
        outputs.append(ArtifactRef.from_path(where / name, role, root=ws.root))
    submission = ws.ledger.append(ProvenanceEvent(
        tool="stage_run", params={"stage": "hot"}, knowledge_refs=["stage:hot"], inputs=inputs))
    ws.ledger.append(ProvenanceEvent(tool="job_status", outputs=outputs,
                                     knowledge_refs=[f"collects:{submission}"]))


FORCES = {"fm_reference": "FMTRAJECTORY.json", "trajectory": "reference.trr"}
#: the dataset's system files, copies of the acetone run's at their bytes
KEPT = {"topology": "kept.top", "selection": "kept.dat"}


# (what the stage's run wrote, each run's submission otherwise than SUBMITTED, the files the
# dataset names, the files deleted since) -> the refusal, and the frames the single-point
# calculation it is offered would compute, priced as the protocol states the stage:
# positions alone are no reference to fit against,
# references computed on another topology are not the dataset's atoms, and a source's
# system is held by the SHA-256 its every submission recorded, its files deleted or not
@pytest.mark.parametrize("written,runs,named,deleted,code,frames", [
    ({"trajectory": "reference.trr"}, [{}], {}, (), "FM_REFERENCE_FORCES_ABSENT", [0, 1, 2]),
    (FORCES, [{}], {"topology": "other.top"}, (), "FM_SOURCE_SYSTEM_MISMATCH", None),
    (FORCES, [{}], KEPT, ("acetone_equilibrated.top", "sele.dat"), None, None),
    (FORCES, [{}], {"target": ["ACT"]}, (), None, None),
    (FORCES, [{}], {**KEPT, "topology": "other.top"}, ("acetone_equilibrated.top",),
     "FM_SOURCE_SYSTEM_MISMATCH", None),
    # a later run of the stage, on another topology
    (FORCES, [{}, {"topology": "other.top"}], {}, (), "FM_SOURCE_SYSTEM_MISMATCH", None),
    # two runs on one path whose bytes changed between them
    (FORCES, [{"topology": "same.top"}] * 2, {"topology": "same.top"}, (),
     "FM_SOURCE_SYSTEM_MISMATCH", None),
    (FORCES, [{"qm_selection": None}], KEPT, (), "FM_SOURCE_SYSTEM_UNVERIFIED", None),
    (FORCES, [{}], KEPT, ("reference.inp",), "FM_SOURCE_SYSTEM_UNVERIFIED", None),
])
def test_a_stage_source_is_held_to_its_references_and_the_datasets_system(
        ws_ctx, written, runs, named, deleted, code, frames):
    from tests.conftest import NVT_STAGE
    from tests.unit.workflows.test_force_matching import CALIBRATION, criteria

    from myrmidon.core.simulation import SimulationSpec, write_protocol
    from myrmidon.core.tool import Refused
    from myrmidon.execution.fitting import DatasetCall, resolved_dataset

    ws = ws_ctx.workspace
    (ws.root / "other.top").write_text((FM / "acetone_equilibrated.top").read_text() + "; ")
    shutil.copy(FM / "acetone_equilibrated.top", ws.root / "kept.top")
    shutil.copy(FM / "sele.dat", ws.root / "kept.dat")
    for n, submitted in enumerate(runs):
        (ws.root / "same.top").write_text((FM / "acetone_equilibrated.top").read_text()
                                          + "; " * n)
        _ran(ws, written, f"0{n + 1}_run", **submitted)
    design = {**CALIBRATION, "targets": ["ACT", "LIG"]}
    workflow = {"kind": "force_matching", "design": design} if "target" in named else None
    write_protocol(ws, SimulationSpec.model_validate({
        "workflow": workflow, "criteria": criteria(0.2) if workflow else None,
        "system": {"files": [{"path": SUBMITTED[k], "kind": k} for k in ("structure",
                                                                        "topology")]},
        "hamiltonian": {"mm": "amber"}, "stages": [{**NVT_STAGE, "name": "hot"}]}))
    for name in deleted:
        (ws.root / name).unlink()
    try:
        call = DatasetCall(name="d", sources=[{"stage": "hot"}], index="i.ndx",
                           parameters="m.mdp", **named)
        request = resolved_dataset(ws_ctx, call)
        if workflow:
            assert request.target == ["ACT"]
            assert request.charge_targets == design["targets"]
            assert request.state.net_charge == design["net_charge"]
            assert request.split.model_dump() == design["split"] | {"block_separation_frames": 0}
        found = (None, None, None, False)
    except Refused as exc:
        rerun = (exc.findings[0].details or {}).get("rerun", {})
        found = (exc.findings[0].id, rerun.get("frames"), rerun.get("kind"),
                 isinstance(rerun.get("core_h"), float))
    assert found == (code, frames, frames and "single_point_calculation", bool(frames))


def _sealed(name: str, final: str, frames=(3,)):
    """A dataset whose final group holds ``frames`` of reference files of the SHA-256s
    ``final`` names."""
    from myrmidon.core.fitting import DatasetSummary, ReferenceGroup

    return DatasetSummary(
        name=name, reference="r", trajectory="t", topology="p", coords="c", selection="s",
        index="i", parameters="m", frames=2, training_frames=[0], held_out_frames=[1],
        final_frames=1, sealed={"final_sealed.h5": "h"}, groups=[
            ReferenceGroup(group="c", role="final", source="s", frames=list(frames),
                           sha256=final.split())])


# (the evaluations recorded on final groups: dataset, their content, revision, bundle, ok,
# scored; dataset d recorded, its final groups read from reference x), the candidate asked
# for (and its final frames) -> the evaluation it answers with, or the refusal: the same
# candidate is scored or booked once; once final groups are opened, or a candidate frozen
# alone for them, no other candidate (another revision, bundle, or a dataset assembled anew
# on any of the same final references, whichever frames it holds) sees them
@pytest.mark.parametrize("recorded,asked,found", [
    ([], ("d", "x", "fit_001.r1", "b1"), None),
    ([("d", "x", "fit_001.r1", "b1", True, True)], ("d", "x", "fit_001.r1", "b1"), 0),
    # frozen and refused while scored: the same candidate may be scored again
    ([("d", "x", "fit_001.r1", "b1", False, False)], ("d", "x", "fit_001.r1", "b1"), None),
    # booked as a job and not yet collected: that booking stands; collected refused, it may
    ([("d", "x", "fit_001.r1", "b1", True, False)], ("d", "x", "fit_001.r1", "b1"), 0),
    ([("d", "x", "fit_001.r1", "b1", True, False), ("d", "x", "fit_001.r1", "b1", False, False)],
     ("d", "x", "fit_001.r1", "b1"), None),
    ([("d", "x", "fit_001.r1", "b1", True, True)], ("d", "x", "fit_002.r0", "b2"),
     "FM_FINAL_SPLIT_EXPOSED"),
    ([("d", "x", "fit_001.r1", "b1", True, True)], ("d", "x", "fit_001.r1", "b2"),
     "FM_FINAL_SPLIT_EXPOSED"),
    # booked as a job and not yet collected, or refused while scored
    ([("d", "x", "fit_001.r1", "b1", True, False)], ("d", "x", "fit_002.r0", "b2"),
     "FM_FINAL_SPLIT_EXPOSED"),
    ([("d", "x", "fit_001.r1", "b1", False, False)], ("d", "x", "fit_002.r0", "b2"),
     "FM_FINAL_SPLIT_EXPOSED"),
    ([("d", "x", "fit_001.r1", "b1", True, True)], ("e", "x", "fit_002.r0", "b2"),
     "FM_FINAL_SPLIT_EXPOSED"),
    ([("d", "x", "fit_001.r1", "b1", True, True)], ("e", "x", "fit_002.r0", "b2", [7, 8]),
     "FM_FINAL_SPLIT_EXPOSED"),
    ([("d", "x y", "fit_001.r1", "b1", True, True)], ("e", "y z", "fit_002.r0", "b2"),
     "FM_FINAL_SPLIT_EXPOSED"),
    ([("d", "x", "fit_001.r1", "b1", True, True)], ("e", "y", "fit_002.r0", "b2"), None),
    # frozen alone, before any evaluation: no final group was opened for it, and they score
    # it alone, on this dataset or one read from its final references
    ([("d", "", "fit_001.r1", "b1", True, False)], ("d", "x", "fit_001.r1", "b1"), None),
    ([("d", "", "fit_001.r1", "b1", True, False)], ("d", "x", "fit_002.r0", "b2"),
     "FM_CANDIDATE_ALREADY_FROZEN"),
    ([("d", "", "fit_001.r1", "b1", True, False)], ("d", "x", "fit_001.r1", "b2"),
     "FM_CANDIDATE_ALREADY_FROZEN"),
    ([("d", "", "fit_001.r1", "b1", True, False)], ("e", "x z", "fit_002.r0", "b2"),
     "FM_CANDIDATE_ALREADY_FROZEN"),
    ([("d", "", "fit_001.r1", "b1", True, False)], ("e", "y", "fit_002.r0", "b2"), None),
    # frozen alone, then scored: that evaluation stands
    ([("d", "", "fit_001.r1", "b1", True, False), ("d", "x", "fit_001.r1", "b1", True, True)],
     ("d", "x", "fit_001.r1", "b1"), 1),
])
def test_final_groups_score_one_frozen_candidate_once(ws_ctx, recorded, asked, found):
    from myrmidon.core.fitting import FinalComparison, ForceErrors, FrozenEvaluationSummary
    from myrmidon.core.provenance import ProvenanceEvent
    from myrmidon.core.tool import Refused
    from myrmidon.execution.fitting import recorded_evaluation

    errors = ForceErrors(frames=1, force_rmse=1.0, relative_force_rmse=0.1)
    ws_ctx.workspace.ledger.append(ProvenanceEvent(tool="force_matching_dataset",
                                                   result=_sealed("d", "x")))
    events = [ws_ctx.workspace.ledger.append(ProvenanceEvent(
        tool="force_matching_evaluate", ok=ok, result=FrozenEvaluationSummary(
            dataset=name, final_sha256=_sealed(name, final).final_sha256(), selected_fit=fit,
            parent_topology_sha256="p", topology="b/t.top", bundle="b", bundle_files={},
            bundle_manifest_sha256=bundle, final_frames=1,
            final=[FinalComparison(group="all", parent=errors, candidate=errors)] * scored)))
        for name, final, fit, bundle, ok, scored in recorded]
    name, final, fit, bundle, *frames = asked
    try:
        held = recorded_evaluation(ws_ctx, _sealed(name, final, *frames), fit, bundle)
    except Refused as exc:
        assert [f.id for f in exc.findings] == [found]
        return
    assert (held.event_id if held else None) == (events[found] if found is not None else None)


# (the dataset and revision an evaluation names; "d" assembled without a grouped split, "s"
# with its final groups sealed and fit_002.r0 kept on it, the file of that fit edited since)
# -> what stops it before anything is frozen
@pytest.mark.parametrize("dataset,fit,edited,found", [
    ("other", "fit_001.r0", "", ["FM_DATASET_UNKNOWN"]),
    ("d", "fit_001.r0", "", ["FM_SPLIT_INCOMPLETE"]),
    ("s", "fit_009.r0", "", ["FM_FIT_UNKNOWN"]),
    # a revision kept on another dataset
    ("s", "fit_001.r0", "", ["FM_FIT_UNKNOWN"]),
    ("s", "fit_002.r0", "", []),
    # an include the fit wrote, edited since: the topology reads otherwise than what was fitted
    ("s", "fit_002.r0", "opt_MOL.itp", ["FM_FIT_UNKNOWN"]),
])
def test_an_evaluation_scores_a_kept_revision_on_sealed_final_groups(ws_ctx, dataset, fit,
                                                                     edited, found):
    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.fitting import FitSummary
    from myrmidon.core.provenance import ProvenanceEvent
    from myrmidon.execution.fitting import EvaluationCall, evaluation_findings

    ws = ws_ctx.workspace
    _recorded(ws, "fit_001.r0")
    ws.ledger.append(ProvenanceEvent(tool="force_matching_dataset", result=_sealed("s", "x")))
    for name in ("fit.top", "opt_MOL.itp"):
        (ws.root / name).write_text(f"; {name}\n")
    ws.ledger.append(ProvenanceEvent(
        tool="force_matching_fit", outputs=[
            ArtifactRef.from_path(ws.root / name, role, root=ws.root)
            for name, role in (("fit.top", "topology"), ("opt_MOL.itp", "itp"))],
        result=FitSummary(fit="fit_002.r0", dataset="s", stage="bonded", topology="fit.top")))
    if edited:
        (ws.root / edited).write_text("; edited\n")
    request = EvaluationCall(dataset=dataset, selected_fit=fit)
    assert [f.id for f in evaluation_findings(ws_ctx, request)] == found


def test_an_evaluation_above_the_session_envelope_is_booked_and_a_lost_job_rebooked(ws_ctx):
    """An evaluation whose reruns exceed the session is booked as a job, its candidate frozen
    and unscored on the booking's record; a job that ends without its record is collected
    as a failed attempt carrying that candidate, after which the same candidate, its bundle
    as frozen, is booked again."""
    from tests.conftest import FOUR_ATOMS_TOP

    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.fitting import FitSummary
    from myrmidon.core.provenance import ProvenanceEvent
    from myrmidon.core.tool import REGISTRY
    from myrmidon.execution.fitting import EvaluationCall, evaluate_frozen
    from myrmidon.execution.simulated import SimulatedBackend

    ws = ws_ctx.workspace
    # the job fails without writing its record
    ws_ctx.backend = SimulatedBackend(writers=[lambda spec, outcome: 1])
    (ws.root / "p").write_text(FOUR_ATOMS_TOP)
    (ws.root / "fit.top").write_text(FOUR_ATOMS_TOP.replace("0.5", "0.4"))
    ws.ledger.append(ProvenanceEvent(tool="force_matching_dataset", result=_sealed("s", "x")))
    ws.ledger.append(ProvenanceEvent(
        tool="force_matching_fit", outputs=[ArtifactRef.from_path(ws.root / "fit.top",
                                                                  "topology", root=ws.root)],
        result=FitSummary(fit="fit_001.r0", dataset="s", stage="charges", topology="fit.top")))
    request = EvaluationCall(dataset="s", selected_fit="fit_001.r0", walltime_min=600)
    booked = evaluate_frozen(ws_ctx, request)
    collected = REGISTRY.call("job_status", ws_ctx, {"job_id": booked.job_id,
                                                     "wait_seconds": 5})
    again = evaluate_frozen(ws_ctx, request)
    assert (booked.ok, booked.result.final, booked.result.final_sha256) == (True, [], ["x"])
    assert (collected.ok, collected.result) == (False, booked.result), collected.summary
    assert (again.ok, bool(again.job_id), again.job_id != booked.job_id,
            again.result.bundle) == (True, True, True, booked.result.bundle)


def test_a_candidate_frozen_alone_holds_the_final_groups_for_itself(ws_ctx):
    """A candidate frozen alone records no final reference as read; another candidate's
    evaluation is refused without opening one; scored afterwards, it is the bundle as frozen
    that is booked."""
    from tests.conftest import FOUR_ATOMS_TOP

    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.fitting import FitSummary, FrozenEvaluationSummary
    from myrmidon.core.provenance import ProvenanceEvent
    from myrmidon.execution.fitting import EvaluationCall, evaluate_frozen
    from myrmidon.execution.simulated import SimulatedBackend

    ws = ws_ctx.workspace
    ws_ctx.backend = SimulatedBackend(writers=[lambda spec, outcome: 1])
    (ws.root / "p").write_text(FOUR_ATOMS_TOP)
    ws.ledger.append(ProvenanceEvent(tool="force_matching_dataset", result=_sealed("s", "x")))
    for fit, charge in (("fit_001.r0", "0.4"), ("fit_002.r0", "0.3")):
        (ws.root / f"{fit}.top").write_text(FOUR_ATOMS_TOP.replace("0.5", charge))
        ws.ledger.append(ProvenanceEvent(
            tool="force_matching_fit", outputs=[ArtifactRef.from_path(
                ws.root / f"{fit}.top", "topology", root=ws.root)],
            result=FitSummary(fit=fit, dataset="s", stage="charges", topology=f"{fit}.top")))
    frozen = evaluate_frozen(ws_ctx, EvaluationCall(dataset="s", selected_fit="fit_001.r0",
                                                    freeze_only=True))
    other = evaluate_frozen(ws_ctx, EvaluationCall(dataset="s", selected_fit="fit_002.r0",
                                                   walltime_min=600))
    opened = [ev for ev in ws.ledger.events()
              if isinstance(ev.result, FrozenEvaluationSummary) and ev.result.final_sha256]
    scored = evaluate_frozen(ws_ctx, EvaluationCall(dataset="s", selected_fit="fit_001.r0",
                                                    walltime_min=600))
    assert (frozen.ok, frozen.result.final_sha256) == (True, [])
    assert (other.ok, other.error.code, opened) == (False, "FM_CANDIDATE_ALREADY_FROZEN", [])
    assert (scored.ok, bool(scored.job_id), scored.result.final_sha256,
            scored.result.bundle) == (True, True, ["x"], frozen.result.bundle)


_NODE = "sacct: NODE_FAIL|1:0"


@pytest.mark.parametrize("reruns,ceiling,driver,detail,refused,attempts", [
    (1, 25, "advance", _NODE, False, 2), (0, 25, "advance", _NODE, False, 1),
    (1, 15, "advance", _NODE, False, 1), (1, 25, "tick", _NODE, False, 2),
    (1, 25, "changed", _NODE, False, 1),
    pytest.param(1, 25, "advance", "sacct: FAILED|1:0", True, 1, id="refused-fit"),
    pytest.param(1, 25, "tick", "sacct: FAILED|1:0", True, 1, id="refused-fit-tick"),
    pytest.param(1, 25, "advance", None, False, 1, id="timeout"),
])
def test_a_failed_fit_job_is_replaced_in_a_new_attempt_within_the_recovery_bounds(
        ws_ctx, reruns, ceiling, driver, detail, refused, attempts):
    import json

    from tests.conftest import sign, structure_mandate

    from myrmidon.execution.fitting import FitCall, fit_revision, next_fit_id
    from myrmidon.execution.jobstore import open_jobstore
    from myrmidon.execution.simulated import Failed, SimulatedBackend, TimedOut
    from myrmidon.orchestration.continuation import RECOVERY_FILE, State, tick
    from myrmidon.orchestration.pipeline import advance, watch_jobs

    ws = ws_ctx.workspace
    structure_mandate(ws_ctx, reruns=reruns, ceiling_core_h=ceiling)
    digest = ws.ledger.get(sign(ws_ctx)).mandate
    (ws.root / "c").write_text("original")
    _recorded(ws, frames=3)

    def stopped(spec, outcome):
        if refused:
            from myrmidon.core.observation import failed

            refusal = failed("FM_CLOSURE_FAILED", "the bonded fit failed closure")
            (spec.cwd / "fit.json").write_text(refusal.model_dump_json())
        return 1

    outcome = Failed(FM / "fit_bonded/fm.log", elapsed_s=600 * 60) if detail else TimedOut()
    ws_ctx.backend = SimulatedBackend(outcomes=lambda spec: outcome, writers=[stopped])
    poll = ws_ctx.backend.poll

    def observed(handle, spec, **kwargs):
        status = poll(handle, spec, **kwargs)
        if status.state == "FAILED":
            status.detail = detail
        return status

    ws_ctx.backend.poll = observed
    first = fit_revision(ws_ctx, FitCall(dataset="d", stage="bonded", walltime_min=600))
    assert first.ok and first.job_id, first.summary
    assert watch_jobs(ws_ctx) == (first.job_id,)
    store = open_jobstore(ws)
    plan = store.get(first.job_id).spec.cwd / "plan.json"
    original = plan.read_bytes()
    if driver == "changed":
        (ws.root / "c").write_text("edited")
    for _ in range(6):
        if driver == "tick":
            tick(ws_ctx)
        else:
            result = advance(ws_ctx)
    if driver != "tick":
        assert result.status == "needs_researcher"
    jobs = store.list()
    assert len(jobs) == attempts
    assert len({job.spec.cwd for job in jobs}) == attempts
    assert plan.read_bytes() == original
    assert all(json.loads((job.spec.cwd / "plan.json").read_text())["fit_id"] == "fit_001.r0"
               for job in jobs)
    assert next_fit_id(ws_ctx, "") == "fit_002.r0"
    expected = "FAILED" if detail else "TIMEOUT"
    assert all(job.meta["collected"] and job.state == expected for job in jobs)
    assert [job.meta["recovery_parent"] for job in jobs[1:]] == [first.provenance_id] * (
        attempts - 1)
    state = State(ws.state_dir / RECOVERY_FILE, digest)
    assert state.reruns.get(first.provenance_id, 0) == attempts - 1


@pytest.mark.parametrize("lead_collects,later_stage,kept,status", [
    pytest.param(True, None, (), "complete", id="lead-collected"),
    pytest.param(False, "charges", (), "running", id="superseded-revision"),
    pytest.param(False, None, ("fit_002.r0",), "complete", id="superseded-in-session"),
])
def test_the_walk_leaves_a_failure_the_lead_has_taken(
        ws_ctx, lead_collects, later_stage, kept, status):
    from tests.conftest import sign, structure_mandate, wait_for

    from myrmidon.execution.fitting import FitCall, fit_revision
    from myrmidon.execution.jobstore import open_jobstore
    from myrmidon.execution.simulated import SimulatedBackend
    from myrmidon.orchestration.pipeline import advance

    ws = ws_ctx.workspace
    structure_mandate(ws_ctx, reruns=0, ceiling_core_h=25)
    sign(ws_ctx)
    _recorded(ws, frames=3)
    ws_ctx.backend = SimulatedBackend(writers=[lambda spec, outcome: 1])
    first = fit_revision(ws_ctx, FitCall(dataset="d", stage="bonded", walltime_min=600))
    assert first.ok and first.job_id
    if lead_collects:
        assert not wait_for(ws_ctx, first.job_id).ok
    else:
        assert advance(ws_ctx).status == "running"
        assert advance(ws_ctx).status == "needs_researcher"
    if later_stage:
        later = fit_revision(ws_ctx, FitCall(dataset="d", stage=later_stage, walltime_min=600))
        assert later.ok and later.job_id != first.job_id
        assert open_jobstore(ws).get(later.job_id).meta["revision"] == "fit_002.r0"
    if kept:
        _recorded(ws, *kept, frames=3)
    assert advance(ws_ctx).status == status
