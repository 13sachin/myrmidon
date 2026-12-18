"""One form from the registered spec to the proposal on the study's ledger."""

import pytest
import yaml
from tests.conftest import planted_system
from tests.unit.console.test_script import _contents
from tests.unit.workflows.test_qmmm import SITE, SOLUTE, _with

from myrmidon.console import THINGS
from myrmidon.core.study_spec import SPEC_FILE, workflow, workflow_entries


def prepared(ctx):
    data = _with("system.source", {"files": planted_system(ctx)}, SOLUTE)
    data["sampling"]["protocol"] = "qmmm_solvated_solute"
    text = yaml.safe_dump(data, sort_keys=False)
    (ctx.workspace.root / SPEC_FILE).write_text(text)
    return text


@pytest.mark.parametrize("kind", workflow_entries())
def test_form_keeps_every_schema_constraint_and_only_written_meanings(ws_ctx, kind):
    thing = THINGS["design"](ws_ctx)
    assert kind in thing.ask("describe").out.values["workflows"]
    expected = workflow(kind).spec.model_json_schema()
    for model in (expected, *expected["$defs"].values()):
        for field in model.get("properties", {}).values():
            field.setdefault("description", None)
    answer = thing.ask("describe", kind=kind)
    assert answer.out.values["sections"] == ["root", *expected["$defs"]]
    assert answer.out.values["schema"] == expected
    for name, section in expected["$defs"].items():
        assert thing.ask("describe", kind=kind, section=name).out.values["schema"] == section


@pytest.mark.parametrize("data,fields", [
    ({"schema": 1, "design": {"kind": "qmmm"}}, {"schema", "system", "design.primary"}),
    ({"design": {"kind": "absent"}}, {"design.kind"}),
    (_with("design.primary", "missing"), {"design.primary"}),
    ({**SITE, "method": None, "budget": None, "sampling": None},
     {"method", "budget.ceiling_core_h", "sampling.classical", "sampling.coupled"}),
    (_with("overrides", {"missing": {"nsteps": 2}}),
     {"overrides.missing", "overrides.missing.nsteps"}),
])
def test_every_verb_returns_the_same_field_problems_before_building(ws_ctx, data, fields):
    before = _contents(ws_ctx.workspace)
    thing = THINGS["design"](ws_ctx)
    for action in ("check", "preview", "do"):
        answer = thing.ask(action, spec=data)
        assert answer.next and all(f.means and f.suggestion for f in answer.out.findings)
        assert {field for f in answer.out.findings for field in f.needs} == fields
    assert _contents(ws_ctx.workspace) == before and not ws_ctx.process.calls


def test_preview_preserves_the_graph_and_build_pins_the_checked_bytes(ws_ctx):
    from myrmidon.core.mandate import holding
    from myrmidon.core.simulation import read_protocol
    from myrmidon.orchestration.spec import pinned_spec, spec_rows

    ws = ws_ctx.workspace
    text = prepared(ws_ctx)
    before = _contents(ws)
    thing = THINGS["design"](ws_ctx)
    checked = thing.ask("check")
    preview = thing.ask("preview")
    assert not checked.out.findings and not preview.out.findings
    assert _contents(ws) == before and not ws_ctx.process.calls
    assert checked.did.arguments["spec"] == SPEC_FILE
    assert checked.did.defaults["spec"]
    assert preview.cost.core_h_spent == 0
    built = thing.ask("do")
    assert built.out.values["step"] == "ready", built.out.findings
    assert built.out.values["defaults"] == checked.out.values["defaults"]
    path, spec = pinned_spec(ws)
    assert ws.resolve(path).read_text() == text and holding(ws) is None
    assert built.state["spec"] == path and built.state["mandate"] == built.out.values["status"]
    assert checked.out.values["defaults"] == {
        r["field"]: r["value"] for r in spec_rows(ws_ctx, spec) if r["origin"] == "default"}
    assert [r["stage"] for r in preview.out.values["stages"]] == [
        s.name for s in read_protocol(ws).stages]
    assert ws.ledger.get(built.out.values["provenance_id"]).tool == "mandate_write"


def test_an_undecided_value_can_wait_beyond_preparation(ws_ctx):
    from tests.unit.workflows.test_ligand_placement import _placement_spec

    from myrmidon.core.study_spec import undecided

    spec = _placement_spec(**{"design.regime": None})
    data = spec.model_dump(mode="json", by_alias=True, exclude_unset=True)
    before = _contents(ws_ctx.workspace)
    thing = THINGS["design"](ws_ctx)
    for action in ("describe", "check", "preview"):
        answer = thing.ask(action, spec=data)
        assert not answer.out.findings
        assert answer.out.values["undecided"] == undecided(spec)
    assert answer.out.values["stages"] == []
    assert _contents(ws_ctx.workspace) == before


@pytest.mark.parametrize("field", ["spec", "system.source.structure"])
def test_a_sealed_file_is_never_an_input_to_a_design(ws_ctx, field):
    ws = ws_ctx.workspace
    (ws.root / "sealed").write_text("withheld")
    ws.restrict_access(("sealed",), blinded=False)
    given = "sealed" if field == "spec" else _with("system.source", {"structure": "sealed"})
    before = _contents(ws)
    for verb in ("check", "preview", "do"):
        answer = THINGS["design"](ws_ctx).ask(verb, spec=given)
        assert answer.out.findings[0].id == "FILE_SEALED"
        assert "withheld" not in repr(answer)
    assert _contents(ws) == before


def test_a_protocol_refusal_keeps_the_recorded_failure(ws_ctx):
    prepared(ws_ctx)
    data = yaml.safe_load((ws_ctx.workspace.root / SPEC_FILE).read_text())
    del data["sampling"]["protocol"]
    answer = THINGS["design"](ws_ctx).ask("do", spec=data)
    event = ws_ctx.workspace.ledger.get(answer.out.values["provenance_id"])
    assert not event.ok and event.tool == "protocol_write"
    assert answer.out.findings[0].id == event.error.code
    assert answer.out.findings[0].kind == "block" and answer.next


def test_unrepresentable_stage_is_reported_before_preparation(ws_ctx):
    data = _with("sampling.coupled", {"production_ps": 1e-10, "reference_frames": 2})
    thing = THINGS["design"](ws_ctx)
    before = _contents(ws_ctx.workspace)
    for action in ("check", "preview", "do"):
        answer = thing.ask(action, spec=data)
        assert answer.out.findings and answer.out.findings[0].needs == ["sampling_ps"]
    assert _contents(ws_ctx.workspace) == before


def test_invalid_fields_retain_the_schema_and_the_nearest_spelling(ws_ctx):
    data = _with("system.conditions.temprature_k", 300)
    answer = THINGS["design"](ws_ctx).ask("check", spec=data)
    problem, = answer.out.findings
    assert problem.needs == ["system.conditions.temprature_k"]
    assert problem.details["nearest"] == "temperature_k"
    assert problem.details["expected"]["type"] == "number"


def test_design_does_not_prepare_a_study_with_a_sealed_mandate(ws_ctx):
    from myrmidon.core.workspace import MANDATE_FILE

    prepared(ws_ctx)
    ws = ws_ctx.workspace
    ws.restrict_access((MANDATE_FILE,), blinded=False)
    before = _contents(ws)
    for action in ("check", "preview", "do"):
        answer = THINGS["design"](ws_ctx).ask(action)
        assert answer.out.findings[0].id == "STUDY_VIEW_FAILED"
        assert _contents(ws) == before


def test_a_protocol_without_a_spec_is_never_replaced(ctx, tmp_path):
    from tests.conftest import planted_study

    ws = ctx.workspace = planted_study(ctx.config.studies_root, "motion", origin=tmp_path,
                                       stages=["sample"])
    before = _contents(ws)
    for action in ("check", "preview", "do"):
        answer = THINGS["design"](ctx).ask(action, spec=SITE)
        assert answer.state["protocol"] and answer.state["spec"] is None
        assert answer.out.findings[0].needs == ["protocol"]
    assert _contents(ws) == before


@pytest.mark.parametrize("size", [1, 100])
def test_scalar_credential(ws_ctx, size):
    value = "API_KEY=" + "FAKE_SENTINEL" * size
    (ws_ctx.workspace.root / SPEC_FILE).write_text(value)
    answer = THINGS["design"](ws_ctx).ask("check")
    finding, = answer.out.findings
    assert finding.details["received"] == {"type": "str", "length": len(value)}
    assert value not in repr(answer)


def test_pdb_example(ws_ctx):
    data = _with("system.source", {"pdb": "abc"})
    thing = THINGS["design"](ws_ctx)
    problem, = thing.ask("check", spec=data).out.findings
    assert problem.needs == ["system.source.pdb"]
    data["system"]["source"]["pdb"] = problem.details["example"]
    assert not thing.ask("describe", spec=data).out.findings


@pytest.mark.parametrize("path,value", [
    ("system.keep.waters", ["bad"]),
    ("system.states", {"LIG": {"form": "?"}}),
    ("method.region", {}),
    ("criteria.set", "bad"),
])
def test_field_examples(ws_ctx, path, value):
    from myrmidon.core.study_spec import parse_spec

    data = _with(path, value, {**SITE, "criteria": {}})
    problem, = THINGS["design"](ws_ctx).ask("check", spec=data).out.findings
    parts = problem.details["field"].split(".")
    node = data
    for part in parts[:-1]:
        node = node[part]
    last = parts[-1]
    node[int(last) if last.isdigit() else last] = problem.details["example"]
    parse_spec(data)


def test_fit_cost(ws_ctx):
    from tests.unit.workflows.test_force_matching import calibration_spec

    spec = calibration_spec()
    thing = THINGS["design"](ws_ctx)

    def estimate(stages):
        spec["design"]["stages"] = stages
        result = thing.ask("preview", spec=spec)
        assert not result.out.findings
        values = result.out.values
        assert values["estimate_core_h"] == sum(row["core_h"] for row in values["stages"])
        return values["estimate_core_h"]

    assert estimate(["charges", "bonded"]) > estimate(["charges"])


def test_retry(ws_ctx):
    data = yaml.safe_load(prepared(ws_ctx))
    thing = THINGS["design"](ws_ctx)
    assert thing.ask("do", spec={**data, "aim": " "}).out.findings
    assert thing.ask("do", spec=data).out.values["step"] == "ready"


def test_failed_revision(ws_ctx):
    from myrmidon.core.workspace import MANDATE_FILE, META_FILENAME, PROTOCOL_FILE

    data = yaml.safe_load(prepared(ws_ctx))
    thing = THINGS["design"](ws_ctx)
    assert thing.ask("do", spec=data).out.values["step"] == "ready"
    ws = ws_ctx.workspace
    records = [ws.root / name for name in (PROTOCOL_FILE, MANDATE_FILE, META_FILENAME)]
    def proposal():
        return {p: p.read_bytes() for p in [*records, *ws.root.rglob("*.yaml")]}

    before = proposal()
    revised = _with("budget.ceiling_core_h", 0.0001, data)
    answer = thing.ask("do", spec={**revised, "aim": "Another question"})
    assert answer.out.findings
    assert proposal() == before


def test_failed_setup(ws_ctx):
    from tests.unit.workflows.test_ligand_placement import _placement_spec

    ws = ws_ctx.workspace
    ws.restrict_access(("held",), blinded=False)
    before = ws.meta
    spec = _placement_spec()
    data = spec.model_dump(mode="json", by_alias=True, exclude_unset=True)
    answer = THINGS["design"](ws_ctx).ask("do", spec=data)
    assert answer.out.findings and ws.meta == before


def test_reserved_record(ws_ctx):
    from tests.unit.workflows.test_ligand_placement import _placement_spec

    from myrmidon.core.workspace import MANDATE_FILE

    spec = _placement_spec(**{"maps.reserved": MANDATE_FILE})
    data = spec.model_dump(mode="json", by_alias=True, exclude_unset=True)
    before = _contents(ws_ctx.workspace)
    thing = THINGS["design"](ws_ctx)
    answers = [thing.ask(action, spec=data) for action in ("check", "preview", "do")]
    assert not thing.ask("describe").out.findings
    assert all(any(f.needs == ["maps.reserved"] for f in a.out.findings) for a in answers)
    assert _contents(ws_ctx.workspace) == before


_BAD_FIELDS = {"aim": "  ", "system.model.force_field": "unknown",
               "measure.bond.over": "classical_equilibration"}


@pytest.mark.parametrize("changes", [
    *({k: v} for k, v in _BAD_FIELDS.items()), _BAD_FIELDS,
    {**_BAD_FIELDS, "sampling.coupled.timestep_fs": "fast", "misspelled": True},
], ids=[*_BAD_FIELDS, "together", "mixed"])
def test_form(ws_ctx, changes):
    data = yaml.safe_load(prepared(ws_ctx))
    for path, value in changes.items():
        data = _with(path, value, data)
    before = _contents(ws_ctx.workspace)
    thing = THINGS["design"](ws_ctx)
    answers = [thing.ask(action, spec=data) for action in ("check", "preview", "do")]
    assert [{k for f in a.out.findings for k in f.needs or ()} for a in answers] == [
        set(changes)] * 3
    assert _contents(ws_ctx.workspace) == before and not ws_ctx.process.calls


def test_unbound_pair(ws_ctx):
    data = _with("measure.bond.pairs.co", ["MOL:Z", "MOL:Q"], yaml.safe_load(prepared(ws_ctx)))
    thing = THINGS["design"](ws_ctx)
    answers = [thing.ask(action, spec=data) for action in ("check", "preview", "do")]
    assert [[f.needs for f in a.out.findings] for a in answers] == [
        [["measure.bond.pairs.co"]] * 2] * 3


def test_build_fields(ws_ctx):
    data = _with("system.source", {"structure": "local.pdb"})
    data = _with("system.model.water", "none", data)
    data["aim"] = " "
    data["overrides"] = {"absent": {"nsteps": 2}}
    answer = THINGS["design"](ws_ctx).ask("check", spec=data)
    assert {k for f in answer.out.findings for k in f.needs} == {
        "aim", "system.model.water", "overrides.absent", "overrides.absent.nsteps"}


def test_independent_stage_problem(ws_ctx):
    data = _with("sampling.coupled", {"production_ps": 1e-10, "reference_frames": 2})
    data["aim"] = " "
    for verb in ("check", "preview", "do"):
        answer = THINGS["design"](ws_ctx).ask(verb, spec=data)
        assert {k for f in answer.out.findings for k in f.needs} == {"aim", "sampling_ps"}


@pytest.mark.parametrize("stage,field", [("refine", "locks"), ("unknown", "overrides.unknown")])
def test_unread_locks(ws_ctx, stage, field):
    from tests.unit.workflows.test_ligand_placement import _placement_spec

    spec = _placement_spec(overrides={stage: {"absent_setting": 1}})
    data = spec.model_dump(mode="json", by_alias=True, exclude_unset=True)
    for verb in ("check", "preview", "do"):
        answer = THINGS["design"](ws_ctx).ask(verb, spec=data)
        assert any(f.needs == [field] for f in answer.out.findings)


def test_step_lock(ws_ctx):
    data = _with("sampling.coupled.timestep_fs", 1e-10, yaml.safe_load(prepared(ws_ctx)))
    answers = [THINGS["design"](ws_ctx).ask(verb, spec=data)
               for verb in ("check", "preview", "do")]
    assert all(any(f.needs == ["locks"] for f in a.out.findings) for a in answers)


@pytest.mark.parametrize("kind", workflow_entries())
def test_repair_examples_validate(kind):
    from pydantic import TypeAdapter

    from myrmidon.core.validation import _models_in, invalid_fields

    seen = set()
    pending = [workflow(kind).spec]
    while pending:
        model = pending.pop()
        if model in seen:
            continue
        seen.add(model)
        for name, field in model.model_fields.items():
            pending.extend(_models_in(field.annotation))
            missing = dict(loc=(field.alias or name,), type="missing", msg="Field required")
            example, = invalid_fields(model, [missing], action="design check",
                                      describe="design describe")
            TypeAdapter(field.rebuild_annotation()).validate_python(example.details["example"])


def test_project_design(ws_ctx):
    from myrmidon.server.console import session_tools

    ws_ctx.config.session.console = True
    files = planted_system(ws_ctx, project=True)
    data = _with("system.source", {"files": files}, SOLUTE)
    data["sampling"]["protocol"] = "qmmm_solvated_solute"
    registry, _ = session_tools(ws_ctx, counters={})
    answer = registry.call("command", ws_ctx, dict(
        thing="design", action="do", arguments={"spec": data}))
    records = [e for e in ws_ctx.workspace.ledger.events()
               if e.tool in ("protocol_write", "mandate_write")]
    assert [ev.ok for ev in records] == [True, True]
    assert answer.ok and answer.provenance_id == records[-1].event_id
    assert answer.state["mandate"] == answer.out["values"]["status"]
    assert answer.out["values"]["step"] == "ready"


@pytest.mark.parametrize("view", ["read_state", "read_cost"])
def test_committed_design_survives_view_failure(ws_ctx, view):
    def broken(*_):
        raise OSError

    prepared(ws_ctx)
    thing = THINGS["design"](ws_ctx)
    setattr(thing, view, broken)
    answer = thing.ask("do")
    assert answer.out.values["step"] == "ready"
    assert ws_ctx.workspace.ledger.get(answer.out.values["provenance_id"]).ok
    assert ("STUDY_VIEW_FAILED", "info") in {(f.id, f.kind) for f in answer.out.findings}
