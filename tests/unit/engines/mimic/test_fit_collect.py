"""collect_fit on what a real fit left (tests/fixtures/fm/README.md)."""

from pathlib import Path

FM = Path(__file__).parents[3] / "fixtures" / "fm"


def test_a_failed_fit_returns_why_it_stopped_from_its_stderr(ws_ctx):
    from myrmidon.engines.mimic.fit_collect import collect_fit

    stage = ws_ctx.workspace.stage("fit")
    (stage / "fm.log").write_text("Running Force matching in MiMiCPy\n")
    (stage / "fm.stderr").write_text((FM / "fm_production_mdp.stderr").read_text())
    failed = collect_fit(ws_ctx, stage, completed=False, stderr=stage / "fm.stderr")
    assert (failed.ok, "is a MiMiC production mdp" in failed.log_tail) == (False, True)
