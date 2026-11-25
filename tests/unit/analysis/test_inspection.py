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
    assert (brief.run_id.startswith("hot@"), brief.coverage["executed_steps"],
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
