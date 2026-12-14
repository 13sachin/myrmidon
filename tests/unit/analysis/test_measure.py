import json
import shutil
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest
from tests.conftest import _qmmm, coupled_study, planted_segments

from myrmidon.analysis.measure import (
    MeasurementSpec,
    _held_to,
    execute_measurement,
    resolve_measurement,
)
from myrmidon.core.simulation import read_protocol


def _energy(ctx, rel, times, value):
    """A simulated run's energy file: its series stand in its sidecar."""
    from myrmidon.engines.synthetic import SYNTHETIC

    path = ctx.workspace.root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.with_name(path.name + ".myrmidon.json").write_text(json.dumps(
        {**SYNTHETIC, "time_ps": times, "terms": {"Density": [value] * len(times)}}))
    return {"energy": (rel, f"energy file {value}")}


def test_a_stage_measurement_reads_every_segment(ws_ctx):
    first, _ = planted_segments(ws_ctx, "md", [
        _energy(ws_ctx, "md/0/md.edr", [0.0, 1.0, 2.0], 1000.0),
        _energy(ws_ctx, "md/1/md.edr", [3.0, 4.0, 5.0], 1010.0)])
    planted_segments(ws_ctx, "md", [_energy(ws_ctx, "md/2/md.edr", [0.0, 1.0], 1020.0)])
    obs = execute_measurement(ws_ctx, MeasurementSpec(run=f"md@{first}", property="density"))
    assert obs.ok, obs.summary
    event = ws_ctx.workspace.ledger.get(obs.provenance_id)
    assert {i.path for i in event.inputs if i.path.endswith(".edr")} == {
        "md/0/md.edr", "md/1/md.edr"}
    assert event.measured["context"]["run_id"] == f"md@{first}"


FIXTURES = Path(__file__).parents[2] / "fixtures"


def _two_runs(ctx):
    planted_segments(ctx, "md", [_energy(ctx, "md/0/md.edr", [0.0, 1.0], 1000.0)])
    planted_segments(ctx, "md", [_energy(ctx, "md/1/md.edr", [0.0, 1.0], 1010.0)])


def _two_segments(ctx):
    planted_segments(ctx, "md", [_energy(ctx, "md/0/md.edr", [0.0, 1.0], 1000.0),
                                 _energy(ctx, "md/1/md.edr", [2.0, 3.0], 1010.0)])


def _two_qm_logs(ctx):
    log = (FIXTURES / "cpmd" / "mimic_nve_finished.out").read_text()
    planted_segments(ctx, "md", [{"qm_log": ("md/0/md.out", log)},
                                 {"qm_log": ("md/1/md.out", log)}])


def _another_trajectory(ctx):
    (ctx.workspace.root / "other.xtc").write_text("frames")


def _unreadable_run_input(ctx):
    """A run whose run input the reader cannot take (one newer than it knows), prepared on a
    structure; trjconv refusing that input as it does."""
    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.provenance import ProvenanceEvent

    ws = ctx.workspace
    (ws.root / "md").mkdir()
    for rel, text in (("md/start.gro", "one atom\n1\n    1ACT     C1    1   0.000   0.000"
                       "   0.000\n   1.0 1.0 1.0\n"), ("md/md.tpr", "newer"),
                      ("md/md.xtc", "frames")):
        (ws.root / rel).write_text(text)
    ws.ledger.append(ProvenanceEvent(tool="stage_prepare", knowledge_refs=["stage:md"], inputs=[
        ArtifactRef.from_path(ws.root / "md/start.gro", "structure", root=ws.root)]))
    submitted = ws.ledger.append(ProvenanceEvent(
        tool="stage_run", params={"stage": "md"}, knowledge_refs=["stage:md"],
        inputs=[ArtifactRef.from_path(ws.root / "md/md.tpr", "tpr", root=ws.root)]))
    ws.ledger.append(ProvenanceEvent(tool="job_status", knowledge_refs=[f"collects:{submitted}"],
                                     outputs=[ArtifactRef.from_path(ws.root / "md/md.xtc",
                                                                    "trajectory", root=ws.root)]))
    ctx.process.answer("gromacs", "trjconv", returncode=1, stderr=(
        FIXTURES / "gromacs" / "trjconv_unreadable_tpr.err").read_text())


def _density_deliverable(ctx):
    from tests.conftest import write_study

    (ctx.workspace.stage("input") / "conf.gro").write_text("acetone in water\n")
    assert write_study(ctx, {
        "system_files": [{"path": "01_input/conf.gro", "kind": "structure"}],
        "hamiltonian": {"mm": "amber"},
        "stages": [{"name": "md", "kind": "molecular_dynamics", "ensemble": "NVT",
                    "temperature_k": 300, "duration_ps": 100}],
        "observables": {"density": {"property": "density", "over": "md"}}}).ok
    planted_segments(ctx, "md", [_energy(ctx, "md/0/md.edr", [0.0, 1.0], 1000.0)])


PAIR = {"property": "pair_distance", "pairs": {"C1-C2": (1, 2)}}
# (what the study holds, the measuring call, what the call is told it measures): the latest
# of a stage's two runs; its two segments joined; a coupled run's drift from its last
# segment's log alone; a trajectory no run of the stage wrote; the atoms of the structure the
# stage was prepared on, its run input unreadable; a deliverable's own atoms, not the call's
OVER = [
    (_two_runs, {"stage": "md", "property": "density"}, "DELIVERABLE_LATEST_RUN"),
    (_two_segments, {"stage": "md", "property": "density"}, "DELIVERABLE_OVER_SEGMENTS"),
    (_two_qm_logs, {"stage": "md", "property": "conserved_energy"},
     "DELIVERABLE_LAST_SEGMENT"),
    (_another_trajectory, {"stage": "md", **PAIR, "structure": "other.xtc",
                           "trajectory": "other.xtc"}, "DELIVERABLE_STAGE_MISMATCH"),
    (_unreadable_run_input, {"stage": "md", **PAIR}, "DELIVERABLE_STRUCTURE_FOR_TPR"),
    (_density_deliverable, {"deliverable": "density", "selection": "all"},
     "DELIVERABLE_MEASURED_AS_APPROVED"),
    (_density_deliverable, {"deliverable": "density", "selection": "all", "blocks": 32},
     "DELIVERABLE_MEASURED_AS_APPROVED"),
]


@pytest.mark.parametrize("planted,call,said", OVER)
def test_a_measurement_says_what_of_the_stages_run_it_measures(ws_ctx, planted, call, said):
    planted(ws_ctx)
    params = resolve_measurement(ws_ctx, MeasurementSpec.model_validate(call))
    assert (params._refusal, said in {f.id for f in params._said}) == (None, True)
    # the blocks a series is told in are a view: what is measured is defined the same
    plain = resolve_measurement(ws_ctx, MeasurementSpec.model_validate(
        {k: v for k, v in call.items() if k != "blocks"}))
    assert (params.blocks, params._observable.digest()) == (
        call.get("blocks", 4), plain._observable.digest())


def test_an_unread_structure_count_is_no_mismatch(ws_ctx):
    path = ws_ctx.workspace.stage("input") / "broken.gro"
    path.write_text("structure\ninvalid\n")
    mismatch, findings = _held_to(ws_ctx, "01_input/broken.gro", SimpleNamespace(n_atoms=3))
    assert (mismatch, findings[0].details["file"]) == ("", str(path))


def test_measurement_context_distinguishes_resolved_references_and_transforms(ws_ctx):
    """One RMSD question measured against the minimised structure, against the
    trajectory's first frame, and against that frame without the unwrap: three resolved
    contexts, each with the reference bytes and frame it was superposed to."""
    from myrmidon.analysis.measure import measurement_context
    from myrmidon.analysis.trajectory import TrajectoryMetric, TrajectoryRequest

    root = ws_ctx.workspace.root
    for rel in ("05_em/em.gro", "08_prod/prod.xtc"):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(rel)
    fitted = ["unwrap: the molecules of the selection", "superposition: on the protein"]
    taken = [(TrajectoryRequest(metric="rmsd", structure="s.tpr", trajectory="08_prod/prod.xtc",
                                reference_structure=reference),
              TrajectoryMetric(reference=reference or "frame 0", reference_time_ps=time,
                               transformations=applied, frames=11,
                               time_window_ps=[0.0, 100.0]))
             for reference, time, applied in (("05_em/em.gro", None, fitted),
                                              (None, 0.0, fitted), (None, 0.0, fitted[1:]))]
    contexts = [measurement_context(ws_ctx, MeasurementSpec(), request, found)
                for request, found in taken]
    assert [(c.reference_artifact.path, c.reference_frame) for c in contexts] == [
        ("05_em/em.gro", None), ("08_prod/prod.xtc", 0), ("08_prod/prod.xtc", 0)]
    assert len({c.context_digest for c in contexts}) == 3


#: a coupled stage's run input, the topology its compile preprocessed, and its trajectory
MIMIC_STAGE = Path(__file__).parents[2] / "fixtures" / "mimic_stage"
PREPROCESSED = "11_production/production.pp.top"


def _ran_on_the_recorded_files(ws_ctx, stage, preprocessed=PREPROCESSED, renamed=("", "")):
    """The recorded stage's files as the collected run of ``stage``, its run input's record
    naming ``preprocessed`` and the layout it holds to the protocol's manifest as the compile
    writes them; one atom of the preprocessed topology renamed ``renamed``."""
    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.provenance import ProvenanceEvent
    from myrmidon.core.simulation import read_protocol
    from myrmidon.engines.gromacs.run import write_sidecar

    ws = ws_ctx.workspace
    shutil.copytree(MIMIC_STAGE, ws.root / "11_production",
                    ignore=shutil.ignore_patterns("README.md"))
    top = ws.root / PREPROCESSED
    top.write_text(top.read_text().replace(*renamed, 1))
    tpr, trr = "11_production/production.tpr", "11_production/01_production/production.trr"
    write_sidecar(ws.root / tpr, written_by="stage_prepare", preprocessed=preprocessed,
                  layout="verified", manifest=read_protocol(ws).system.manifest.digest)
    submitted = ws.ledger.append(ProvenanceEvent(
        tool="stage_run", params={"stage": stage}, knowledge_refs=[f"stage:{stage}"],
        inputs=[ArtifactRef.from_path(ws.root / tpr, "tpr", root=ws.root)]))
    ws.ledger.append(ProvenanceEvent(
        tool="job_status", knowledge_refs=[f"collects:{submitted}"],
        outputs=[ArtifactRef.from_path(ws.root / trr, "trajectory", root=ws.root)]))


def _pair_measured(ws_ctx, stage):
    """The distance of the QM region's first two atoms over ``stage``'s run, as resolved
    and as measured."""
    params = resolve_measurement(ws_ctx, MeasurementSpec(stage=stage, property="pair_distance",
                                                       pairs={"C1-C2": (1, 2)}))
    return params, execute_measurement(ws_ctx, params)


def test_a_coupled_stage_is_measured_with_the_classical_topology_and_says_so(ws_ctx):
    coupled_study(ws_ctx, [_qmmm("production")])
    _ran_on_the_recorded_files(ws_ctx, "production")
    params, obs = _pair_measured(ws_ctx, "production")
    assert (obs.ok, params.structure, "ANALYSIS_TOPOLOGY_CLASSICAL" in {
        f.id for f in obs.findings}, PREPROCESSED in {i.path for i in obs.inputs}) == (
        True, PREPROCESSED, True, True)


def test_a_classical_topology_whose_atoms_are_not_the_run_inputs_is_refused(ws_ctx):
    coupled_study(ws_ctx, [_qmmm("production")])
    _ran_on_the_recorded_files(ws_ctx, "production",
                               renamed=("BEN    C2    2 ", "BEN    CX    2 "))
    _, obs = _pair_measured(ws_ctx, "production")
    assert (obs.ok, obs.error.code) == (False, "ANALYSIS_TOPOLOGY_MISMATCH")


def test_a_classical_stage_is_measured_with_its_run_input_as_before(ws_ctx):
    coupled_study(ws_ctx, [{"name": "md", "kind": "molecular_dynamics", "ensemble": "NVT",
                            "temperature_k": 300, "duration_ps": 10},
                           _qmmm("production")])
    _ran_on_the_recorded_files(ws_ctx, "md")
    params, obs = _pair_measured(ws_ctx, "md")
    assert (obs.ok, params.structure, "ANALYSIS_TOPOLOGY_CLASSICAL" in {
        f.id for f in obs.findings}) == (True, "11_production/production.tpr", False)


def _no_protocol(ctx, files):
    return {"topology": files["topology"]}


def _a_protocol_naming_another_target(ctx, files):
    from tests.conftest import COMPLEX_STAGES, approved_study

    approved_study(ctx, files["structure"], files["topology"], COMPLEX_STAGES[-1:],
                   observables={"fold": {"property": "rmsd", "target": "protein",
                                         "over": "production"}})
    return {}


# a call's own target is read in the manifest the system files it names publish where no
# protocol stands, and in the protocol's manifest where the protocol pins no atoms for it
@pytest.mark.parametrize("planted", [_no_protocol, _a_protocol_naming_another_target])
def test_an_ad_hoc_target_is_read_in_the_manifest_of_the_system_measured(ws_ctx, planted):
    from tests.conftest import GROMACS_FIXTURES, compiles, planted_complex

    files = planted_complex(ws_ctx)
    compiles(ws_ctx.process, GROMACS_FIXTURES / "grompp_pp_complex_none.top")
    params = resolve_measurement(ws_ctx, MeasurementSpec(
        property="rmsd", target="ligand", structure=files["structure"],
        trajectory=files["structure"], **planted(ws_ctx, files)))
    assert params.selection == "index 2:3 and not name H*"


# (the pair named, the ordinals it resolves to, its distance in Å): named atoms are read in
# the system's manifest, a residue by its structure number, not as serials of the file
NAMED_PAIRS = [
    (["protein 1 CB", {"of": "ligand", "name": "C1"}], (2, 3), 4.0),
    (["protein CA", "ligand C2"], (1, 4), 6.0),
]


@pytest.mark.parametrize("pair,ordinals,distance", NAMED_PAIRS)
def test_adhoc_pair_distance_resolves_named_atoms_on_manifest(ws_ctx, pair, ordinals,
                                                              distance):
    from tests.conftest import GROMACS_FIXTURES, compiles, planted_complex

    files = planted_complex(ws_ctx)
    compiles(ws_ctx.process, GROMACS_FIXTURES / "grompp_pp_complex_none.top")
    params = resolve_measurement(ws_ctx, MeasurementSpec(
        property="pair_distance", pairs={"p": pair}, structure=files["structure"],
        trajectory=files["structure"], topology=files["topology"]))
    obs = execute_measurement(ws_ctx, params)
    assert (params.pairs, obs.result.quantities[0].statistics["mean"]) == (
        {"p": ordinals}, pytest.approx(distance, abs=1e-3))


def test_a_pair_distance_naming_no_pairs_is_told_how_to_name_one(ws_ctx):
    from tests.conftest import GROMACS_FIXTURES, compiles, planted_complex

    files = planted_complex(ws_ctx)
    compiles(ws_ctx.process, GROMACS_FIXTURES / "grompp_pp_complex_none.top")
    obs = execute_measurement(ws_ctx, resolve_measurement(ws_ctx, MeasurementSpec(
        property="pair_distance", structure=files["structure"],
        trajectory=files["structure"], topology=files["topology"])))
    assert (obs.ok, obs.error.code, "pairs=" in obs.error.hint) == (
        False, "MEASURE_TRAJECTORY_FAILED", True)


def _files_named(ctx):
    return {"structure": "other/md.tpr", "trajectory": "other/md.xtc"}


def _stage_ran(ctx):
    """The stage's run, submitted on the run input and collected."""
    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.provenance import ProvenanceEvent

    ws = ctx.workspace
    (ws.root / "other/md.xtc").write_text("frames")
    submitted = ws.ledger.append(ProvenanceEvent(
        tool="stage_run", params={"stage": "md"}, knowledge_refs=["stage:md"],
        inputs=[ArtifactRef.from_path(ws.root / "other/md.tpr", "tpr", root=ws.root)]))
    ws.ledger.append(ProvenanceEvent(
        tool="job_status", knowledge_refs=[f"collects:{submitted}"],
        outputs=[ArtifactRef.from_path(ws.root / "other/md.xtc", "trajectory", root=ws.root)]))
    return {"stage": "md"}


# (the manifests the study holds beside its protocol's, the layout the run input's
# compile verified, how the call names the run, the manifest the ligand is resolved in, why
# the call is refused): a run input compiled on another system the study recorded is
# measured in that system's own manifest, named as a file or as the stage that ran on it;
# one whose manifest the study does not hold, or whose atoms its compile did not verify, is
# none of the study's systems
OTHER_SYSTEM = [
    (["its own"], "verified", _files_named, "its own", None),
    (["its own"], "verified", _stage_ran, "its own", None),
    ([], "verified", _files_named, "the protocol's", "MEASURE_STRUCTURE_NOT_THE_SYSTEMS"),
    (["its own"], "differs", _files_named, "the protocol's",
     "MEASURE_STRUCTURE_NOT_THE_SYSTEMS"),
]


@pytest.mark.parametrize("held,layout,named,resolved_in,refused", OTHER_SYSTEM)
def test_a_run_input_is_measured_in_the_system_it_was_compiled_on(ws_ctx, held, layout, named,
                                                                  resolved_in, refused):
    """A study whose protocol pins the protein-ligand complex, and a run input compiled on a
    second system (the four atoms, all of them its ligand)."""
    from tests.conftest import four_atoms_manifest, planted_complex, write_study

    from myrmidon.core.simulation import pin_manifest, read_protocol

    files = planted_complex(ws_ctx)
    assert write_study(ws_ctx, {
        "system_files": [{"path": path, "kind": kind} for kind, path in files.items()],
        "hamiltonian": {"mm": "amber"}, "stages": [
            {"name": "md", "kind": "molecular_dynamics", "ensemble": "NVT",
             "temperature_k": 300, "duration_ps": 100}]}).ok
    other = four_atoms_manifest().sealed()
    run_input = ws_ctx.workspace.root / "other" / "md.tpr"
    run_input.parent.mkdir()
    run_input.write_text("run input")
    for name in held:
        pin_manifest(ws_ctx.workspace, {"its own": other}[name])
    run_input.with_name("md.tpr.myrmidon.json").write_text(json.dumps(
        {"layout": layout, "manifest": other.digest}))
    params = resolve_measurement(ws_ctx, MeasurementSpec(
        property="radius_of_gyration", target="ligand", atoms="all", **named(ws_ctx)))
    # the ligand: all four atoms of the second system, the last two of the protocol's
    resolved = {"its own": (other.digest, "index 0:3"),
                "the protocol's": (read_protocol(ws_ctx.workspace).system.manifest.digest,
                                   "index 2:3")}
    assert (params._refusal.code if params._refusal else None,
            (params._selections["ligand"]["manifest"], params.selection)) == (
        refused, resolved[resolved_in])


#: the quantities each collected run's energy file states, by the property that reads them
STATED = {"density": "Density", "temperature": "Temperature", "volume": "Volume"}
#: the six deliverables a batch measures, in the protocol's order: three over each stage
SIX = [f"{stage} {name}" for stage in ("warm", "hold") for name in STATED]


def _collected(ctx, stage, n=0, stated=STATED):
    """One more collected run of ``stage``, its energy file stating ``stated``."""
    from myrmidon.engines.synthetic import SYNTHETIC

    rel = f"{stage}/{n}/{stage}.edr"
    path = ctx.workspace.root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.with_name(path.name + ".myrmidon.json").write_text(json.dumps(
        {**SYNTHETIC, "time_ps": [0.0, 1.0, 2.0],
         "terms": {term: [1.0 + n, 2.0 + n, 3.0 + n] for term in stated.values()}}))
    planted_segments(ctx, stage, [{"energy": (rel, f"energy of {stage}, run {n}")}])


def _two_stages(ctx, approve=False, hold=STATED, **restated):
    """A study of three stages, two of them run and collected, whose protocol states three
    properties over each of those, one over the stage not run, and one a script measures;
    ``restated`` deliverables as given; the mandate approved before the runs with
    ``approve``."""
    from tests.conftest import sign, write_study

    (ctx.workspace.stage("input") / "conf.gro").write_text("a box of water\n")
    observables = {**{f"{stage} {name}": {"property": name, "over": stage}
                      for stage in ("warm", "hold") for name in STATED},
                   "shape": {"tool": "script_run", "over": "hold"},
                   "late density": {"property": "density", "over": "later"}, **restated}
    assert write_study(ctx, {
        "question": "Is the box at its density", "ceiling_core_h": 10.0,
        "system_files": [{"path": "01_input/conf.gro", "kind": "structure"}],
        "hamiltonian": {"mm": "amber"},
        "stages": [{"name": name, "kind": "molecular_dynamics", "ensemble": "NVT",
                    "temperature_k": 300, "duration_ps": 100}
                   for name in ("warm", "hold", "later")],
        "observables": observables}).ok
    if approve:
        sign(ctx)
    _collected(ctx, "warm")
    _collected(ctx, "hold", stated=hold)


def _measuring(ctx):
    """The study's measuring calls, oldest first."""
    return [ev for ev in ctx.workspace.ledger.events() if ev.tool == "observable_measure"]


def _named(rows):
    return [row["deliverable"] for row in rows]


def test_a_batch_records_each_deliverable_as_a_measurement_of_its_own(ws_ctx):
    """Six deliverables over two stages: six measuring events, each with its own resolved
    parameters, inputs and typed measurement, and one summary that measures nothing."""
    _two_stages(ws_ctx)
    obs = execute_measurement(ws_ctx, MeasurementSpec(deliverables=["*"]),
                              approved_digests=set())
    *children, summary = _measuring(ws_ctx)
    assert (obs.ok, _named(obs.measured), _named(obs.scripted), _named(obs.uncollected)) == (
        True, SIX, ["shape"], ["late density"])
    assert [(ev.event_id, ev.params["deliverable"], ev.measured["deliverable"],
             ev.result.observable.over, [i.path for i in ev.inputs],
             bool(ev.result.quantities)) for ev in children] == [
        (row["event"], name, name, row["stage"], [f"{row['stage']}/0/{row['stage']}.edr"], True)
        for name, row in zip(SIX, obs.measured, strict=True)]
    assert (summary.event_id, summary.params["deliverables"], summary.measured,
            summary.result) == (obs.provenance_id, ["*"], {}, None)
    assert not {"approved_digests", "approved_since"} & {
        key for ev in (*children, summary) for key in ev.params}


def _nothing(ctx):
    pass


def _warm_ran_again(ctx):
    _collected(ctx, "warm", n=1)


def _warm_continued(ctx):
    from myrmidon.engines.synthetic import SYNTHETIC

    path = ctx.workspace.root / "warm/0/warm.part0002.edr"
    path.with_name(path.name + ".myrmidon.json").write_text(json.dumps(
        {**SYNTHETIC, "time_ps": [3.0, 4.0, 5.0],
         "terms": {term: [4.0, 5.0, 6.0] for term in STATED.values()}}))
    planted_segments(ctx, "warm", [{"energy": ("warm/0/warm.part0002.edr", "continued")}],
                     [{"continue_run": True}])


def _warm_density_restated(ctx):
    from tests.conftest import write_study

    spec = read_protocol(ctx.workspace)
    assert write_study(ctx, {"observables": {
        **{name: d.model_dump(mode="json", exclude_defaults=True)
           for name, d in spec.observables.items()},
        "warm density": {"property": "density", "over": "warm",
                         "window": {"from_ps": 1.0}}}}).ok


FAR_FUTURE = datetime.max.replace(tzinfo=UTC)
# (whether the mandate is approved, what happens after the first batch, the approval scope
# the second is given, what the second measures again): a current result is kept; with no
# scope none is known to count; a result of an earlier run of its stage, of its run before
# that was continued, or of an earlier definition under the same name, is stale; one made
# under a mandate counts only under an approved revision, one made under none only from the
# first approval on
AGAIN = [
    (False, _nothing, {"approved_digests": set()}, []),
    (False, _nothing, {}, SIX),
    (False, _warm_ran_again, {"approved_digests": set()}, SIX[:3]),
    (False, _warm_continued, {"approved_digests": set()}, SIX[:3]),
    (False, _warm_density_restated, {"approved_digests": set()}, ["warm density"]),
    (True, _nothing, {"approved_digests": {"0" * 64}}, SIX),
    (False, _nothing, {"approved_digests": set(), "approved_since": FAR_FUTURE}, SIX),
]


@pytest.mark.parametrize("approve,then,scope,again", AGAIN)
def test_a_batch_measures_again_what_holds_no_current_result(ws_ctx, approve, then, scope,
                                                             again):
    _two_stages(ws_ctx, approve=approve)
    first = execute_measurement(ws_ctx, MeasurementSpec(deliverables=["*"]))
    then(ws_ctx)
    before = len(_measuring(ws_ctx))
    obs = execute_measurement(ws_ctx, MeasurementSpec(deliverables=["*"]), **scope)
    kept = {row["deliverable"]: row["event"] for row in first.measured
            if row["deliverable"] not in again}
    assert (_named(obs.measured), {row["deliverable"]: row["event"] for row in obs.current},
            len(_measuring(ws_ctx)) - before) == (again, kept, len(again) + 1)


def test_a_batch_with_a_failed_measurement_keeps_the_others_and_retries_it_alone(ws_ctx):
    _two_stages(ws_ctx, hold={k: v for k, v in STATED.items() if k != "volume"})
    first = execute_measurement(ws_ctx, MeasurementSpec(deliverables=["*"]),
                                approved_digests=set())
    recorded = {ev.event_id: ev for ev in _measuring(ws_ctx)}
    assert (first.ok, first.error.code, _named(first.measured),
            [(row["deliverable"], row["code"], recorded[row["event"]].ok)
             for row in first.failed]) == (
        False, "MEASURE_BATCH_INCOMPLETE", SIX[:5],
        [("hold volume", recorded[first.failed[0]["event"]].error.code, False)])
    again = execute_measurement(ws_ctx, MeasurementSpec(deliverables=["*"]),
                                approved_digests=set())
    assert (_named(again.current), _named(again.measured), _named(again.failed),
            len(_measuring(ws_ctx)) - len(recorded)) == (SIX[:5], [], ["hold volume"], 2)


# (the call, why it is refused): a batch beside a single deliverable, beside a call's own
# property, files, or a wildcard beside names; a name the protocol does not state; a
# selection none of which is a property over a collected run
NO_BATCH = [
    ({"deliverables": ["warm density"], "deliverable": "warm density"}, "MEASURE_BATCH_MIXED"),
    ({"deliverables": ["*"], "stage": "warm", "property": "density"}, "MEASURE_BATCH_MIXED"),
    ({"deliverables": ["warm density"], "energy_file": "warm/0/warm.edr"},
     "MEASURE_BATCH_MIXED"),
    ({"deliverables": ["*", "warm density"]}, "MEASURE_BATCH_MIXED"),
    ({"deliverables": ["warm density", "cold density"]}, "MEASURE_DELIVERABLE_UNKNOWN"),
    ({"deliverables": ["shape", "late density"]}, "MEASURE_BATCH_EMPTY"),
]


@pytest.mark.parametrize("call,code", NO_BATCH)
def test_a_batch_that_cannot_be_made_measures_nothing(ws_ctx, call, code):
    _two_stages(ws_ctx)
    obs = execute_measurement(ws_ctx, MeasurementSpec.model_validate(call))
    assert (obs.ok, obs.error.code, [ev.event_id for ev in _measuring(ws_ctx)]) == (
        False, code, [obs.provenance_id])


def test_the_tool_hands_a_batch_the_studys_approvals(ws_ctx):
    """Results recorded under the approved mandate, which a call stating no approvals
    measures again, are current to the tool's call; each is the event the report reads."""
    from myrmidon.core.mandate import approvals
    from myrmidon.core.tool import REGISTRY
    from myrmidon.orchestration.position import deliverable_measurement

    _two_stages(ws_ctx, approve=True)
    first = execute_measurement(ws_ctx, MeasurementSpec(deliverables=["*"]))
    obs = REGISTRY.call("observable_measure", ws_ctx, {"deliverables": ["*"]})
    signed = approvals(ws_ctx.workspace)
    events = list(ws_ctx.workspace.ledger.events())
    observables = read_protocol(ws_ctx.workspace).observables
    reported = [deliverable_measurement(name, observables[name], events,
                                        {a.digest for a in signed}, signed[0].timestamp)
                for name in SIX]
    assert (_named(obs.measured), [row["event"] for row in obs.current],
            [ev.event_id for ev in reported], {ev.mandate for ev in reported},
            "approved_digests" in events[-1].params) == (
        [], [row["event"] for row in first.measured],
        [row["event"] for row in first.measured], {signed[0].digest}, False)


def test_a_live_measurement_uses_only_complete_frames_of_its_attempt_and_stays_provisional(ws_ctx):
    from MDAnalysis.lib.formats.libmdaxdr import TRRFile
    from tests.unit.analysis.test_inspection import plant_live_attempt

    from myrmidon.analysis.trajectory import TrajectoryRequest, measure_trajectory
    from myrmidon.core.artifacts import sha256_file
    from myrmidon.core.tool import REGISTRY
    from myrmidon.orchestration.report import (
        StudyReportRequest,
        unmeasured_deliverables,
        write_study_report,
    )

    coupled_study(ws_ctx, [_qmmm("production")], observables={
        "live_temperature": {"property": "qm_temperature", "over": "production"},
        "recorded_inspection": {"tool": "stage_inspect", "over": "production",
                                "params": {"stage": "production"}},
    })
    fixture = plant_live_attempt(ws_ctx)
    job = {"job_id": fixture.job_id}
    fixture.log.write_text(fixture.fixture + "\n"
                           "        SUBSYSTEM TEMPERATURES:\n"
                           "        T(QM) =                                            301.25\n"
                           "       201   301.2     -44.61965     -44.61750   0.577E-04   70.59")
    source = FIXTURES / "mimic_stage/01_production/production.trr"
    with TRRFile(str(source)) as frames:
        _, second, third = frames.offsets
    real = source.read_bytes()
    split = int(second) + 32
    fixture.frames.write_bytes(real[:split])
    engine_files = set(fixture.frames.parent.iterdir())
    args = job | {"property": "pair_distance", "pairs": {"C1-C2": [1, 2]},
                  "window": {"last_ps": 1.0}}
    start = REGISTRY.call("observable_measure", ws_ctx, args)
    assert start.ok and start.result.available, start.model_dump()
    first = start.result.evidence
    assert first["pending"] and first["steps"] == [0] and first["unit"] == "Å"
    assert first["manifest_digest"] == fixture.manifest.digest
    assert [a["ordinal"] for a in first["pairs"]["C1-C2"]] == [1, 2]
    unfinished = REGISTRY.call("observable_measure", ws_ctx, job | {"property": "qm_temperature"})
    assert unfinished.result.evidence["values"] == [2.81]
    with fixture.frames.open("ab") as stream:
        stream.write(real[split:third])
    with fixture.log.open("a") as stream:
        stream.write("\n")
    done = REGISTRY.call("observable_measure", ws_ctx, args)
    assert done.ok and done.result.available, done.model_dump()
    complete = done.result.evidence
    assert not complete["pending"] and complete["steps"] == [0, 100]
    assert complete["times_ps"][1] > 0
    assert complete["coverage"]["sample_count"] == 2
    assert complete["source"]["bound_bytes"] == 16 * 1024 * 1024
    assert complete["source"]["bound_frames"] == 256
    inspection = REGISTRY.call("stage_inspect", ws_ctx, job | {"detail": "recent"}).result
    assert (inspection.evidence["last_completed_step"],
            inspection.evidence["last_complete_frame_step"]) == (201, 100)
    assert inspection.evidence["series"]["qm_temperature"]["values"] == [2.81, 301.25]
    selected = REGISTRY.call("observable_measure", ws_ctx, args | {
        "window": {"from_ps": complete["times_ps"][1]}}).result
    assert selected.evidence["steps"] == [100]
    page = REGISTRY.call("observable_measure", ws_ctx, args | {
        "before_byte": selected.evidence["older_before_byte"]}).result
    assert page.evidence["steps"] == [0]
    assert set(fixture.frames.parent.iterdir()) == engine_files
    copied = ws_ctx.workspace.root / "comparison.trr"
    copied.write_bytes(real[:third])
    standard = measure_trajectory(ws_ctx, TrajectoryRequest(
        structure=str(fixture.topology), trajectory=str(copied),
        metric="pair_distance", pairs={"C1-C2": (1, 2)}))
    assert standard.ok
    assert complete["values"]["C1-C2"] == pytest.approx(standard.series["C1-C2"].values)
    for conflict in ({"deliverable": "live_temperature"}, {"deliverables": ["*"]},
                     {"structure": str(fixture.topology)}, {"reference_state": "stage_start"}):
        refused = REGISTRY.call("observable_measure", ws_ctx, args | conflict)
        assert refused.error.code == "INVALID_PARAMS"
    # A rejected live inspection after A's collection cannot stand for a failed
    # attempt to produce the protocol's tool-only deliverable.
    refused = REGISTRY.call("stage_inspect", ws_ctx, job | {"stage": "other"})
    assert refused.error.code == "LIVE_SELECTOR_CONFLICT"
    owed = unmeasured_deliverables(ws_ctx.workspace)
    assert [f.id for f in owed] == ["DELIVERABLE_UNMEASURED"] * 2
    report = write_study_report(ws_ctx, StudyReportRequest(), drafted=True)
    data = json.loads((ws_ctx.workspace.root / report.data_path).read_text())
    live = next(row for row in data["provisional_observations"]
                if row["event"] == done.provenance_id)
    assert live["provisional"] and live["evidence"]["steps"] == [0, 100]
    prior = next(row for row in data["provisional_observations"]
                 if row["event"] == start.provenance_id)
    assert prior["evidence"]["steps"] == [0] and prior["evidence"]["pending"]
    assert not data["deliverables"]["recorded_inspection"]["quantities"]
    event = ws_ctx.workspace.ledger.get(done.provenance_id)
    assert event.kind == "observe" and event.result == done.result and not event.measured
    assert not event.outputs and fixture.store.get(fixture.job_id).state.value == "RUNNING"
    assert [ev.tool for ev in ws_ctx.workspace.ledger.events() if ev.kind == "call"].count(
        "stage_run") == 2
    assert all(sha256_file(Path(path)) == digest for path, digest in fixture.submitted.items())
