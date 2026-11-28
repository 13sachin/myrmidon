"""A temporary adapter and its data exercise the ordinary stage path."""

import importlib
import json
import sys

import yaml

from myrmidon.core.mandate import Mandate, record_approval, write_mandate
from myrmidon.core.simulation import SimulationSpec, write_protocol
from myrmidon.core.tool import REGISTRY
from myrmidon.engines import registry
from myrmidon.execution.pace import price_stage
from myrmidon.knowledge import catalog
from myrmidon.knowledge.methods import Methods, TemplateStore

ADAPTER_SOURCE = '''
from pathlib import Path
from myrmidon.core.artifacts import ArtifactRef
from myrmidon.core.observation import Observation
from myrmidon.engines.reading import Reading
from myrmidon.engines.registry import EngineAdapter, Layout, StageJob
from myrmidon.engines.synthetic import mark
from myrmidon.execution.backend import JobSpec
from myrmidon.execution.collect import collector


def build(ctx, stage, files, layout, request):
    return StageJob(JobSpec(argv=["new_engine", str(files["new_input"])],
                           cwd=ctx.workspace.stage(stage.name), resources=request.resources()),
                    kind="new_job", label=stage.name)


def simulate(spec, outcome):
    if spec.argv[0] != "new_engine":
        return None
    result = Path(spec.cwd) / "result.txt"
    result.write_text(Path(spec.argv[1]).read_text())
    mark(result)
    return 0


@collector("new_job")
def collect(ctx, record, state, exit_code):
    result = Path(record.spec.cwd) / "result.txt"
    return Observation(ok=True, summary="collected", artifacts=[
        ArtifactRef.from_path(result, "new_result", ctx.workspace.root)])


ADAPTER = EngineAdapter(
    name="new_engine", renders={"new_render": ("new_input", ".new")},
    render=lambda values, origin, header: "steps=" + str(values["steps"]) + "\\n",
    reads_key=lambda key: key == "steps", run_reads=("new_input",),
    stage_inputs=lambda ctx, mandate, stage, inputs, continuing: (inputs, []),
    layout_facts=lambda files, stage: Reading({}),
    resolve_layout=lambda cores, facts: Layout(1, cores),
    size_walltime=lambda *args: (5, "temporary engine"),
    job_findings=lambda *args, rules=(): [], build_job=build, simulate=simulate)
'''


def test_an_engine_added_as_an_adapter_and_data_takes_a_stage_to_a_collected_run(
        ws_ctx, tmp_path, monkeypatch):
    from tests.conftest import wait_for

    from myrmidon.core.lineage import COLLECTS
    from myrmidon.execution import collect
    from myrmidon.execution.simulated import SimulatedBackend

    module_dir = tmp_path / "engine"
    module_dir.mkdir()
    (module_dir / "temporary_adapter.py").write_text(ADAPTER_SOURCE)
    catalogs = module_dir / "catalog"
    catalogs.mkdir()
    (catalogs / "new_engine-1.yaml").write_text(yaml.safe_dump({
        "engine": "new_engine", "version": "1", "key_syntax": "flat", "sources": [],
        "keys": {"steps": {"name": "steps"}},
    }))
    templates = module_dir / "stages"
    templates.mkdir()
    (templates / "new.yaml").write_text(yaml.safe_dump({
        "id": "new_stage", "title": "A new engine's stage", "engine": "new_engine",
        "renders": "new_render", "kinds": ["single_point_calculation"], "regimes": ["mm"],
        "parameters": {"steps": {"from_stage": "steps"}}, "pricing": {"walltime_min": 5},
        "sources": [{"kind": "in_house", "text": "adapter contract", "evidence": ["test"]}],
    }))
    monkeypatch.syspath_prepend(str(module_dir))
    monkeypatch.setattr(collect, "_COLLECTORS", dict(collect._COLLECTORS))
    monkeypatch.setitem(registry._ADAPTERS, "new_engine", "temporary_adapter")
    monkeypatch.setattr(catalog, "CATALOG_DIR", catalogs)
    monkeypatch.setattr(TemplateStore, "builtin_dir", classmethod(lambda cls: templates))
    catalog.load.cache_clear()
    registry.adapters.cache_clear()
    try:
        importlib.import_module("temporary_adapter")
        spec = write_protocol(ws_ctx.workspace, SimulationSpec.model_validate({
            "stages": [{"name": "evaluate", "kind": "single_point_calculation", "steps": 7}]}))
        mandate = write_mandate(ws_ctx.workspace, Mandate(
            question="Run a stage through an added adapter", ceiling_core_h=10))
        record_approval(ws_ctx.workspace, mandate, approver="researcher", via="terminal")
        priced = price_stage(spec, spec.stages[0], templates=TemplateStore.builtin(),
                             methods=Methods(), atoms=None, paces=[], compute=ws_ctx.config.compute)
        assert priced.walltime_min == 5 and priced.core_h > 0
        prepared = REGISTRY.call("stage_prepare", ws_ctx, {"stage": "evaluate"})
        assert prepared.ok, prepared.summary
        rendered = ws_ctx.workspace.resolve(prepared.files["new_input"])
        assert rendered.read_text() == "steps=7\n"
        ws_ctx.backend = SimulatedBackend()
        submitted = REGISTRY.call("stage_run", ws_ctx, {"stage": "evaluate", "cores": 1})
        assert submitted.ok, submitted.summary
        completed = wait_for(ws_ctx, submitted.job_id)
        assert completed.ok, completed.summary
        result = next(a for a in completed.artifacts if a.role == "new_result")
        path = ws_ctx.workspace.resolve(result.path)
        assert path.read_text() == "steps=7\n"
        assert json.loads(path.with_name(path.name + ".myrmidon.json").read_text())["synthetic"]
        events = list(ws_ctx.workspace.ledger.events())
        assert any(COLLECTS + submitted.provenance_id in event.knowledge_refs
                   and any(a.sha256 == result.sha256 for a in event.outputs) for event in events)
    finally:
        catalog.load.cache_clear()
        registry.adapters.cache_clear()
        sys.modules.pop("temporary_adapter", None)
