import json
from pathlib import Path

import pytest
from tests.conftest import wait_for

import myrmidon_study
from myrmidon.analysis.study import CONTEXT, write_study_context
from myrmidon.core.provenance import ProvenanceEvent
from myrmidon.core.tool import REGISTRY
from myrmidon.core.validation import Candidate, ChoiceSettlement, ModelingChoice


@pytest.fixture
def nvt_ran(ws_ctx, nvt_system):
    """A simulated NVT stage, prepared, run and collected."""
    REGISTRY.call("stage_prepare", ws_ctx, {"stage": "nvt", "structure": nvt_system["structure"]})
    job = REGISTRY.call("stage_run", ws_ctx, {"stage": "nvt"}).job_id
    wait_for(ws_ctx, job)
    REGISTRY.call("job_status", ws_ctx, {"job_id": job})
    return ws_ctx


def _settled(ws):
    """A protonation choice stated and settled by the researcher."""
    choice = ModelingChoice(id="ligand_state", kind="ligand_state", subject="LIG",
                            candidates=(Candidate(key="neutral", label="net charge 0"),
                                        Candidate(key="cation", label="net charge +1")))
    stated = ws.ledger.append(ProvenanceEvent(tool="ligand_parametrize",
                                              choices_stated=[choice]))
    ws.ledger.append(ProvenanceEvent(tool="ligand_parametrize", choices_settled=[
        ChoiceSettlement(choice_id="ligand_state", event=stated, chosen="cation",
                         by="researcher", said="protonated at pH 7")]))


#: the SDK's source a script imports
SDK = Path(myrmidon_study.__file__)


@pytest.fixture
def context(nvt_ran, tmp_path):
    _settled(nvt_ran.workspace)
    cwd = nvt_ran.workspace.stage("scripts")
    refs = write_study_context(nvt_ran, cwd, SDK)
    return json.loads((cwd / CONTEXT).read_text()), refs


def test_the_context_names_settled_choices_and_stage_sidecar_settings(context):
    held, _ = context
    (choice,) = held["decisions"]["choices"]
    assert (choice["settled"]["chosen"], held["settings"]["nvt"]["integrator"]["owner"] != ""
            ) == ("cation", True)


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


# (the legends an energy file states, the menu labels asked, the names its series are kept
# under): a script asks for a term by the label the menu lists
LEGENDS = [
    (["Proper Dih.", "LJ (SR)", "Temperature"], ["Proper-Dih.", "LJ-(SR)", "Temperature"],
     ["Proper-Dih.", "LJ-(SR)", "Temperature"]),
    (["Bond", "Angle"], ["Bond", "Angle"], ["Bond", "Angle"]),
    (["a", "b"], ["first", "second"], ["first", "second"]),
    (["a"], ["first", "second"], ["a"]),
]


@pytest.mark.parametrize(("legends", "asked", "kept"), LEGENDS)
def test_energy_series_are_kept_under_the_labels_asked(legends, asked, kept):
    from myrmidon.analysis.study import as_asked

    assert list(as_asked({n: n for n in legends}, asked)) == kept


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
