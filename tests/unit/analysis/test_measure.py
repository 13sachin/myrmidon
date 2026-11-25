import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest
from tests.conftest import _qmmm, coupled_study, planted_segments

from myrmidon.analysis.measure import _held_to, _refused, execute_measurement, resolve_measurement
from myrmidon.analysis.tools_measure import MeasureParams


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
    params = resolve_measurement(ws_ctx, MeasureParams(stage="md", property="density"))
    obs = execute_measurement(ws_ctx, params)
    assert {"md/0/md.edr", "md/1/md.edr"} <= {i.path for i in obs.inputs}


def test_an_unread_structure_count_is_exposed_on_the_refusal(ws_ctx):
    path = ws_ctx.workspace.stage("input") / "broken.gro"
    path.write_text("structure\ninvalid\n")
    _, findings = _held_to(ws_ctx, "01_input/broken.gro", SimpleNamespace(n_atoms=3))
    params = _refused(MeasureParams(), "MEASURE_STRUCTURE_UNREAD", "atom count not read")
    params._said = findings
    obs = execute_measurement(ws_ctx, params)
    assert (obs.ok, obs.model_dump()["findings"][0]["details"]["first_row"]) == (False, "invalid")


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
    contexts = [measurement_context(ws_ctx, MeasureParams(), request, found)
                for request, found in taken]
    assert [(c.reference_artifact.path, c.reference_frame) for c in contexts] == [
        ("05_em/em.gro", None), ("08_prod/prod.xtc", 0), ("08_prod/prod.xtc", 0)]
    assert len({c.context_digest for c in contexts}) == 3


#: a coupled stage's run input, the topology its compile preprocessed, and its trajectory
MIMIC_STAGE = Path(__file__).parents[2] / "fixtures" / "mimic_stage"
PREPROCESSED = "11_production/production.pp.top"


def _ran_on_the_recorded_files(ws_ctx, stage, preprocessed=PREPROCESSED, renamed=("", "")):
    """The recorded stage's files as the collected run of ``stage``, its run input's record
    naming ``preprocessed`` as the compile writes it; one atom of the preprocessed topology
    renamed ``renamed``."""
    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.provenance import ProvenanceEvent
    from myrmidon.engines.gromacs.run import write_sidecar

    ws = ws_ctx.workspace
    shutil.copytree(MIMIC_STAGE, ws.root / "11_production",
                    ignore=shutil.ignore_patterns("README.md"))
    top = ws.root / PREPROCESSED
    top.write_text(top.read_text().replace(*renamed, 1))
    tpr, trr = "11_production/production.tpr", "11_production/01_production/production.trr"
    write_sidecar(ws.root / tpr, written_by="stage_prepare", preprocessed=preprocessed)
    submitted = ws.ledger.append(ProvenanceEvent(
        tool="stage_run", params={"stage": stage}, knowledge_refs=[f"stage:{stage}"],
        inputs=[ArtifactRef.from_path(ws.root / tpr, "tpr", root=ws.root)]))
    ws.ledger.append(ProvenanceEvent(
        tool="job_status", knowledge_refs=[f"collects:{submitted}"],
        outputs=[ArtifactRef.from_path(ws.root / trr, "trajectory", root=ws.root)]))


def _pair_measured(ws_ctx, stage):
    """The distance of the QM region's first two atoms over ``stage``'s run, as resolved
    and as measured."""
    params = resolve_measurement(ws_ctx, MeasureParams(stage=stage, property="pair_distance",
                                                       pairs={"C1-C2": (1, 2)}))
    return params, execute_measurement(ws_ctx, params)


def test_a_coupled_stage_is_measured_with_the_classical_topology_and_says_so(ws_ctx):
    coupled_study(ws_ctx, [_qmmm("production")])
    _ran_on_the_recorded_files(ws_ctx, "production")
    params, obs = _pair_measured(ws_ctx, "production")
    assert (obs.ok, params.structure, "ANALYSIS_TOPOLOGY_CLASSICAL" in {
        f.id for f in obs.findings}, PREPROCESSED in {i.path for i in obs.inputs}) == (
        True, PREPROCESSED, True, True)


#: (what the run input's record names, an atom of the preprocessed topology renamed): a
#: topology of other atoms, none named, and one named that is not on disk
REFUSED = [
    (PREPROCESSED, ("BEN    C2    2 ", "BEN    CX    2 ")),
    (None, ("", "")),
    ("11_production/absent.pp.top", ("", "")),
]


@pytest.mark.parametrize(("preprocessed", "renamed"), REFUSED)
def test_a_classical_topology_whose_atoms_are_not_the_run_inputs_is_refused(
        ws_ctx, preprocessed, renamed):
    coupled_study(ws_ctx, [_qmmm("production")])
    _ran_on_the_recorded_files(ws_ctx, "production", preprocessed, renamed)
    _, obs = _pair_measured(ws_ctx, "production")
    assert (obs.ok, obs.error.code) == (False, "ANALYSIS_TOPOLOGY_MISMATCH")


def test_a_classical_stage_is_measured_with_its_run_input_as_before(ws_ctx):
    coupled_study(ws_ctx, [{"name": "md", "kind": "dynamics", "ensemble": "NVT",
                            "temperature_k": 300, "duration_ps": 10},
                           _qmmm("production")])
    _ran_on_the_recorded_files(ws_ctx, "md")
    params, obs = _pair_measured(ws_ctx, "md")
    assert (obs.ok, params.structure, "ANALYSIS_TOPOLOGY_CLASSICAL" in {
        f.id for f in obs.findings}) == (True, "11_production/production.tpr", False)
