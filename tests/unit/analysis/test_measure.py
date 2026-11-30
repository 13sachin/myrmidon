import json
import shutil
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


def _energy(ctx, rel, times, value):
    """A simulated run's energy file: its series stand in its sidecar."""
    from myrmidon.engines.synthetic import SYNTHETIC

    path = ctx.workspace.root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.with_name(path.name + ".myrmidon.json").write_text(json.dumps(
        {**SYNTHETIC, "time_ps": times, "terms": {"Density": [value] * len(times)}}))
    return {"energy": (rel, f"energy file {value}")}


def test_a_stage_measurement_reads_every_segment(ws_ctx):
    planted_segments(ws_ctx, "md", [_energy(ws_ctx, "md/0/md.edr", [0.0, 1.0, 2.0], 1000.0),
                                    _energy(ws_ctx, "md/1/md.edr", [3.0, 4.0, 5.0], 1010.0)])
    params = resolve_measurement(ws_ctx, MeasurementSpec(stage="md", property="density"))
    obs = execute_measurement(ws_ctx, params)
    assert {"md/0/md.edr", "md/1/md.edr"} <= {i.path for i in obs.inputs}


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
]


@pytest.mark.parametrize("planted,call,said", OVER)
def test_a_measurement_says_what_of_the_stages_run_it_measures(ws_ctx, planted, call, said):
    planted(ws_ctx)
    params = resolve_measurement(ws_ctx, MeasurementSpec.model_validate(call))
    assert (params._refusal, said in {f.id for f in params._said}) == (None, True)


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
