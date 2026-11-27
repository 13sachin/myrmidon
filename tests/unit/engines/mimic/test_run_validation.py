
import pytest
from tests.unit.engines.mimic.test_native import _native_stage


def test_scan_prechecks_expose_unread_frame_count(ws_ctx):
    from types import SimpleNamespace

    from myrmidon.engines.mimic.run_validation import job_findings

    stage = SimpleNamespace(name="scan", kind="single_point",
                            scan=SimpleNamespace(parameter="frames", values=[0]))
    inputs = {kind: ws_ctx.workspace.root / kind for kind in (
        "cpmd_input", "mdp", "trajectory", "topology", "qm_selection", "structure")}
    findings = job_findings(ws_ctx, stage, inputs, 10)
    assert findings[0].details["file"] == "trajectory"
    assert findings[0].details["section"] == "trajectory frames"


@pytest.mark.parametrize("science", [b"ANNEALING IONS DUAL\n0.99 0.98", b"UNKNOWN SCIENCE",
                                     b"RESTART ALL GEOFILE\nPARRINELLO-RAHMAN NPT"])
def test_native_unvalidated_science_is_runnable(ws_ctx, science):
    from myrmidon.engines.mimic.native import native_key, prepare_native
    from myrmidon.engines.mimic.run_validation import job_findings

    text = b"&MIMIC\nPATHS\n1\n/old\n&END\n&CPMD\n" + science + b"\n&END\n"
    stage = _native_stage(ws_ctx, text)
    from myrmidon.engines.registry import NativePreparation

    obs = prepare_native(ws_ctx, NativePreparation(None, stage))
    assert obs.ok
    files = {native_key(file): ws_ctx.workspace.resolve(obs.files[native_key(file)])
             for file in stage.native.files}
    assert not [f for f in job_findings(ws_ctx, stage, files, 1) if f.severity == "block"]
