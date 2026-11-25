import json

import myrmidon.engines.registry  # noqa: F401 — the engines declare a run's roles
from myrmidon.analysis.system_view import NOT_RECORDED, system_view
from myrmidon.core.artifacts import ArtifactRef
from myrmidon.core.provenance import ProvenanceEvent
from myrmidon.core.stage_run import StageRun
from myrmidon.core.validation import ChoiceSettlement, Finding


def _file(ws, rel: str, text: str, role: str) -> ArtifactRef:
    path = ws.root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return ArtifactRef.from_path(path, role, root=ws.root)


def _prepared(ws, text: str, finding: str) -> ArtifactRef:
    """A ligand parametrised into ``text``, settling its state and reporting ``finding``."""
    itp = _file(ws, "lig/lig.itp", text, "itp")
    ws.ledger.append(ProvenanceEvent(
        tool="ligand_parametrize", outputs=[itp],
        findings=[Finding(id=finding, message="the graph was not compared")],
        choices_settled=[ChoiceSettlement(choice_id="ligand_state:LIG", chosen="neutral",
                                          by="protocol", protocol="dimorphite_dl")]))
    return itp


def test_system_view_binds_to_run_inputs_and_retains_historical_limitations(ws_ctx):
    """The view of a run reads the calls that made what it ran on, and what they reported
    then; a ligand parametrised again later is not this run's."""
    ws = ws_ctx.workspace
    itp = _prepared(ws, "[ moleculetype ]\nLIG 3\n", "LIGAND_GRAPH_NOT_CHECKED")
    tpr = _file(ws, "md/md.tpr", "run input", "tpr")
    (ws.root / "md/md.tpr.myrmidon.json").write_text(json.dumps({"manifest": "f" * 64}))
    ws.ledger.append(ProvenanceEvent(tool="stage_prepare", inputs=[itp], outputs=[tpr],
                                     knowledge_refs=["stage:md"]))
    submission = ws.ledger.append(ProvenanceEvent(
        tool="stage_run", params={"stage": "md"}, inputs=[tpr], knowledge_refs=["stage:md"]))
    ws.ledger.append(ProvenanceEvent(
        tool="job_status", outputs=[_file(ws, "md/md.xtc", "frames", "trajectory")],
        knowledge_refs=[f"collects:{submission}"]))
    _prepared(ws, "[ moleculetype ]\nLIG 3\n; again\n", "LIGAND_IDENTITY_CHECKED")

    view = system_view(ws, StageRun.resolve(ws, stage="md"))
    assert ([(p["tool"], p["unchecked_domains"]) for p in view.preparation],
            [(s["choice_id"], s["chosen"], s["by"]) for s in view.intended_states],
            view.run_id, view.manifest_digest) == (
        [("ligand_parametrize", ["LIGAND_GRAPH_NOT_CHECKED"])],
        [("ligand_state:LIG", "neutral", "protocol")], f"md@{submission}", "f" * 64)
    assert (view.availability["simulated"].state,
            view.availability["simulated"].reason_code) == ("unavailable", NOT_RECORDED)
