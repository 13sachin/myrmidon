import json

import pytest
from tests.conftest import wait_for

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


@pytest.fixture
def context(nvt_ran, tmp_path):
    _settled(nvt_ran.workspace)
    cwd = nvt_ran.workspace.stage("scripts")
    refs = write_study_context(nvt_ran, cwd)
    return json.loads((cwd / CONTEXT).read_text()), refs


def test_write_study_context_copies_no_python_source_files(nvt_ran):
    cwd = nvt_ran.workspace.stage("scripts")
    write_study_context(nvt_ran, cwd)
    assert [p.name for p in cwd.rglob("*.py")] == []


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
    write_study_context(nvt_ran, cwd)
    held = json.loads((cwd / CONTEXT).read_text())
    with np.load(cwd / held["stages"]["nvt"]["series"]) as arrays:
        assert list(arrays["energy:Density:time_ps"]) == [0.0, 1.0, 2.0, 3.0, 4.0]
