import json
from pathlib import Path

import pytest
from tests.conftest import wait_for

import myrmidon_study
from myrmidon.core.provenance import ProvenanceEvent
from myrmidon.core.tool import REGISTRY
from myrmidon.execution.study_context import CONTEXT, write_study_context


@pytest.fixture
def nvt_ran(ws_ctx, nvt_system):
    """A simulated NVT stage, prepared, run and collected."""
    REGISTRY.call("stage_prepare", ws_ctx, {"stage": "nvt", "structure": nvt_system["structure"]})
    job = REGISTRY.call("stage_run", ws_ctx, {"stage": "nvt"}).job_id
    wait_for(ws_ctx, job)
    REGISTRY.call("job_status", ws_ctx, {"job_id": job})
    return ws_ctx


def _settled(ws):
    """A ligand parametrised as the cation the researcher named."""
    from myrmidon.core.evidence import PreparedForm

    ws.ledger.append(ProvenanceEvent(tool="ligand_parametrize", result=PreparedForm(
        molecule="LIG", hydrogens=13, net_charge=1, mode="smiles", by="researcher",
        said="protonated at pH 7")))


#: the SDK's source a script imports
SDK = Path(myrmidon_study.__file__)


@pytest.fixture
def context(nvt_ran, tmp_path):
    _settled(nvt_ran.workspace)
    cwd = nvt_ran.workspace.stage("scripts")
    refs = write_study_context(nvt_ran, cwd, SDK)
    return json.loads((cwd / CONTEXT).read_text()), refs


def test_the_context_names_the_studys_question_decisions_and_stage_sidecar_settings(
        context, nvt_ran):
    from myrmidon.core.mandate import read_mandate

    held, _ = context
    (decided,) = held["decisions"]["recorded"]
    assert (held["question"], (decided["subject"], decided["by"]),
            held["settings"]["nvt"]["integrator"]["owner"] != "") == (
        read_mandate(nvt_ran.workspace).question, ("LIG", "researcher"), True)


def test_every_file_the_context_names_is_returned_as_an_input(context):
    held, refs = context
    named = {p for stage in held["stages"].values() for paths in stage["files"].values()
             for p in paths}
    assert named <= {r.path for r in refs}


def test_a_simulated_energy_file_is_extracted_for_the_script(context, nvt_ran):
    import numpy as np

    held, _ = context
    series = nvt_ran.workspace.stage("scripts") / held["stages"]["nvt"]["series"]
    with np.load(series) as arrays:
        assert "energy:Density:values" in arrays.files


def test_a_continued_runs_energy_is_extracted_over_its_segments(nvt_ran):
    import numpy as np
    from tests.conftest import planted_segments

    from myrmidon.engines.synthetic import mark

    ws = nvt_ran.workspace
    spans = ([0.0, 1.0, 2.0], [2.0, 3.0, 4.0])  # the continuation starts where the first ended
    rels = [f"{ws.relpath(ws.stage('nvt'))}/{n}/nvt.edr" for n in range(len(spans))]
    planted_segments(nvt_ran, "nvt", [{"energy": (rel, f"energy file {rel}")} for rel in rels])
    for rel, times in zip(rels, spans, strict=True):
        mark(ws.root / rel, time_ps=times, terms={"Density": [1000.0] * len(times)})
    cwd = ws.stage("scripts")
    write_study_context(nvt_ran, cwd, SDK)
    held = json.loads((cwd / CONTEXT).read_text())
    with np.load(cwd / held["stages"]["nvt"]["series"]) as arrays:
        assert list(arrays["energy:Density:time_ps"]) == [0.0, 1.0, 2.0, 3.0, 4.0]


#: two recorded BO-MD logs, each counting its steps from 1, as two segments of one run
CPMD = Path(__file__).resolve().parents[2] / "fixtures" / "cpmd"
QM_LOGS = ("mimic_heating_berendsen.out", "mimic_nve_finished.out")


def test_qm_series_and_energy_report_coverage_across_all_segments(nvt_ran):
    """Every segment's series is read: a term one segment's energy file lacks is partial,
    and logs whose times do not continue are kept apart, each in full."""
    import numpy as np
    from tests.conftest import planted_segments

    from myrmidon.engines.synthetic import mark

    ws = nvt_ran.workspace
    base = ws.relpath(ws.stage("nvt"))
    planted_segments(nvt_ran, "nvt", [
        {"energy": (f"{base}/{n}/nvt.edr", f"energy {n}"),
         "qm_log": (f"{base}/{n}/cpmd.out", (CPMD / log).read_text())}
        for n, log in enumerate(QM_LOGS)])
    mark(ws.root / f"{base}/0/nvt.edr", time_ps=[0.0, 1.0], terms={"Density": [1.0, 1.0]})
    mark(ws.root / f"{base}/1/nvt.edr", time_ps=[1.0, 2.0],
         terms={"Density": [1.0, 1.0], "Temperature": [300.0, 300.0]})
    cwd = ws.stage("scripts")
    write_study_context(nvt_ran, cwd, SDK)
    held = json.loads((cwd / CONTEXT).read_text())["stages"]["nvt"]
    covered = {k: (v["state"], v["reason_code"]) for k, v in held["coverage"].items()}
    assert {k: covered[k] for k in ("energy:Density", "energy:Temperature",
                                    "log:temperature")} == {
        "energy:Density": ("available", ""),
        "energy:Temperature": ("partial", "TERM_MISSING_IN_SEGMENT"),
        "log:temperature": ("partial", "SEGMENT_TIME_OFFSET_UNKNOWN")}
    with np.load(cwd / held["series"]) as arrays:
        assert [len(arrays[f"log:temperature:{n}:values"]) for n in range(2)] == [30, 6]


def test_a_coupled_stage_hands_the_script_the_topology_it_is_analysed_with(ws_ctx):
    from tests.conftest import _qmmm, coupled_study
    from tests.unit.analysis.test_measure import PREPROCESSED, _ran_on_the_recorded_files

    coupled_study(ws_ctx, [_qmmm("production")])
    _ran_on_the_recorded_files(ws_ctx, "production")
    cwd = ws_ctx.workspace.stage("scripts")
    refs = write_study_context(ws_ctx, cwd, SDK)
    stage = json.loads((cwd / CONTEXT).read_text())["stages"]["production"]
    assert (stage["files"]["analysis_topology"], stage["topology_format"],
            PREPROCESSED in {r.path for r in refs}) == ([PREPROCESSED], "ITP", True)


def test_a_coupled_stage_whose_topology_is_refused_says_so_to_the_script(ws_ctx):
    from tests.conftest import _qmmm, coupled_study
    from tests.unit.analysis.test_measure import _ran_on_the_recorded_files

    coupled_study(ws_ctx, [_qmmm("production")])
    _ran_on_the_recorded_files(ws_ctx, "production", preprocessed=None)
    cwd = ws_ctx.workspace.stage("scripts")
    write_study_context(ws_ctx, cwd, SDK)
    stage = json.loads((cwd / CONTEXT).read_text())["stages"]["production"]
    assert ("analysis_topology" in stage["files"], bool(stage["analysis_topology_refused"])) == (
        False, True)


HALF_1, HALF_2 = ("maps/half_1.mrc", "density_map"), ("maps/half_2.mrc", "density_map")
BEFORE_B_OFF = [("A_on", True), ("A_off1", True), ("B_on", True)]


# (the runs collected, each a stage and whether it succeeded; the reserved half-map the
# screen names, whether it is sealed, the maps handed): the work map is handed throughout,
# the reserved half-map only once every candidate stage's latest run is collected and
# succeeded, not while one has no run or its latest failed
@pytest.mark.parametrize(("runs", "named", "sealed", "maps"), [
    (BEFORE_B_OFF, "", True, [HALF_1]),
    ([*BEFORE_B_OFF, ("B_off1", False)], "", True, [HALF_1]),
    ([*BEFORE_B_OFF, ("B_off1", True), ("B_off1", False)], "", True, [HALF_1]),
    ([*BEFORE_B_OFF, ("B_off1", False), ("B_off1", True)], "maps/half_2.mrc", False,
     [HALF_1, HALF_2])])
def test_a_script_is_handed_the_reserved_half_map_once_every_candidate_stage_is_collected(
        ws_ctx, runs, named, sealed, maps):
    from tests.unit.orchestration.test_report import _pose_spec, _ran, _screen

    from myrmidon.execution.study_context import workflow_context

    design, ws = _screen(releases=1), ws_ctx.workspace
    (ws.root / "maps").mkdir()
    for path in (design.work_map, design.reserved_map):
        (ws.root / path).write_bytes(path.encode())
    for stage, ok in runs:
        _ran(ws, stage, ok)
    stated, handed = workflow_context(ws, _pose_spec(design))
    assert (stated, sorted((a.path, a.role) for a in handed)) == (
        {"cryoem_pose": {**design.model_dump(mode="json"), "reserved_map": named,
                         "reserved_sealed": sealed}}, maps)


def test_a_runs_series_are_read_once_and_copied_to_each_script(nvt_ran, monkeypatch):
    """A second script on the same collected run reads no engine output again: it is handed a
    copy of what the first read, a file of its own, not a link into the study's state."""
    from myrmidon.execution import study_context

    reads = []
    real = study_context._series
    monkeypatch.setattr(study_context, "_series", lambda *a: reads.append(a) or real(*a))
    ws = nvt_ran.workspace
    copies = []
    for cwd in (ws.stage("scripts"), ws.stage("scripts_again")):
        write_study_context(nvt_ran, cwd, SDK)
        held = json.loads((cwd / CONTEXT).read_text())["stages"]["nvt"]
        copies.append(cwd / held["series"])
    assert (len(reads), copies[0].read_bytes() == copies[1].read_bytes(),
            copies[1].is_symlink()) == (1, True, False)
