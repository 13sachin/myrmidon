from pathlib import Path

import pytest
from tests.conftest import (
    NVT_STAGE,
    approved_study,
    compiles,
    planted_complex,
    prepare_and_run,
    wait_for,
)

from myrmidon.analysis import inspection
from myrmidon.core.tool import REGISTRY

GROMACS_PP = "grompp_pp_complex_none.top"


def test_brief_reports_coverage_warnings_predecessor_deltas_without_trajectory_scan(
        ws_ctx, monkeypatch):
    """A stage run after another: the brief names its run, the steps asked and run, the
    warning stream the run left no file for, and the settings that differ from the stage
    it continues; no trajectory is read for it."""
    from tests.conftest import GROMACS_FIXTURES

    files = planted_complex(ws_ctx)
    compiles(ws_ctx.process, GROMACS_FIXTURES / GROMACS_PP)
    approved_study(ws_ctx, files["structure"], files["topology"],
                   [NVT_STAGE, {**NVT_STAGE, "name": "hot", "temperature_k": 310,
                                "steps": 1000}])
    for stage in ("nvt", "hot"):
        _, run = prepare_and_run(ws_ctx, stage, {"structure": files["structure"]})
        wait_for(ws_ctx, run.job_id)
        REGISTRY.call("job_status", ws_ctx, {"job_id": run.job_id})

    def scanned(path):
        raise AssertionError(f"the brief read the trajectory {path}")

    monkeypatch.setattr(inspection, "trajectory_span", scanned)
    brief = inspection.inspect_run(ws_ctx, stage="hot")
    assert brief.next_call[0] == {"stage_inspect": {"stage": "hot", "detail": "full"}}
    assert (brief.run_id.startswith("hot@"), brief.md_steps_completed,
            brief.warnings_not_inspected, sorted(brief.settings_delta)) == (
        True, 1000, ["lincs_warnings: WARNING_STREAM_ABSENT"], ["gen_temp", "nsteps", "ref_t"])


def test_the_brief_of_a_stage_whose_latest_run_failed_is_that_runs(ws_ctx):
    """A rerun that crashed is inspected as itself: its log, its run, its files; the run
    before it, collected whole, is not mixed in."""
    from tests.conftest import GROMACS_FIXTURES

    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.provenance import ProvenanceEvent

    ws = ws_ctx.workspace
    roots = []
    for n, (log, ok) in enumerate((("mdrun_npt_completed.log", True),
                                   ("mdrun_settle_crash.log", False))):
        path = ws.root / f"md/{n}/md.log"
        path.parent.mkdir(parents=True)
        path.write_text((GROMACS_FIXTURES / log).read_text())
        roots.append(ws.ledger.append(ProvenanceEvent(
            tool="stage_run", params={"stage": "md"}, knowledge_refs=["stage:md"])))
        ws.ledger.append(ProvenanceEvent(
            tool="job_status", ok=ok, outputs=[ArtifactRef.from_path(path, "log", root=ws.root)],
            knowledge_refs=[f"collects:{roots[-1]}"]))
    brief = inspection.inspect_run(ws_ctx, stage="md")
    assert (brief.run_id, brief.stage_files) == (f"md@{roots[1]}", {"log": "md/1/md.log"})


# (the log a run left, the time step its run input records, the requested time the brief
# states): a coupled run's run input is the MM engine's, its log integrates with its own
# step, so the run input's steps are no requested time of it
REQUESTED = [
    ("gromacs/mdrun_npt_completed.log", "0.002", 2.0),
    ("cpmd/mimic_nve_finished.out", "0.001", None),
]


@pytest.mark.parametrize(("log", "dt", "asked"), REQUESTED)
def test_a_requested_time_is_stated_only_where_the_logs_step_is_the_run_inputs(
        ws_ctx, log, dt, asked):
    import json

    from tests.conftest import GROMACS_FIXTURES

    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.provenance import ProvenanceEvent

    ws = ws_ctx.workspace
    (ws.root / "md").mkdir()
    (ws.root / "md/md.tpr").write_text("run input")
    (ws.root / "md/md.tpr.myrmidon.json").write_text(json.dumps(
        {"run_input": {"nsteps": "1000", "dt": dt}}))
    written = ws.root / "md" / Path(log).name
    written.write_text((GROMACS_FIXTURES.parent / log).read_text())
    submitted = ws.ledger.append(ProvenanceEvent(
        tool="stage_run", params={"stage": "md"}, knowledge_refs=["stage:md"],
        inputs=[ArtifactRef.from_path(ws.root / "md/md.tpr", "tpr", root=ws.root)]))
    ws.ledger.append(ProvenanceEvent(
        tool="job_status", outputs=[ArtifactRef.from_path(written, "log", root=ws.root)],
        knowledge_refs=[f"collects:{submitted}"]))
    assert inspection.inspect_run(ws_ctx, stage="md").coverage.get("requested_ps") == asked


# (the stage before's settings, this stage's, what the brief states changed): a key one
# stage renders and the other does not is a change; a section only one renders (another
# engine's input), and rows of data read as keys, are not compared
CHANGED = [
    ({"define": "-DPOSRES", "nsteps": "50000"}, {"nsteps": "500000"},
     {"define": ["-DPOSRES", None], "nsteps": ["50000", "500000"]}),
    ({"&CPMD/BERENDSEN IONS": "True", "&CPMD/MAXSTEP": "400"},
     {"&CPMD/NOSE IONS": "True", "&CPMD/MAXSTEP": "200"},
     {"&CPMD/BERENDSEN IONS": ["True", None], "&CPMD/MAXSTEP": ["400", "200"],
      "&CPMD/NOSE IONS": [None, "True"]}),
    ({"nsteps": "10000", "tcoupl": "V-rescale"}, {"&CPMD/MAXSTEP": "100", "nsteps": "100"},
     {"nsteps": ["10000", "100"], "tcoupl": ["V-rescale", None]}),
    ({"&ATOMS/1.0 2.0 3.0": "True", "&MIMIC//scratch/run": "True"},
     {"&ATOMS/1.5 2.0 3.0": "True", "&MIMIC/PATHS": "1"}, {"&MIMIC/PATHS": [None, "1"]}),
]


@pytest.mark.parametrize(("before", "after", "changed"), CHANGED)
def test_the_settings_a_stage_changes_are_those_both_render_or_one_drops(before, after,
                                                                         changed):
    assert inspection.settings_changed(before, after) == changed
