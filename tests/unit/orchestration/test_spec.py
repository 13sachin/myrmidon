"""A study spec is checked before anything is built: what keeps it from an approval is named
by its field."""

import copy

import pytest
from tests.unit.workflows.test_qmmm import BASELINE, SITE, _with

# (template, scientific digest, approval section order)
QM_ORDER = ["measure", "budget", "method", "sampling"]


@pytest.mark.parametrize("template,digest,order", [
    ("qmmm", "7ca9c6a9946e0d57a497ad8ca4a1af40ce0048755896a2078be9c92179a2c0e1", QM_ORDER),
    ("qmmm_comparison", "13071c48d97424ee2f9daa54a43452e65a4e5a97ea8b5d6982b66e6620c2c7a7",
     QM_ORDER),
    ("ligand_placement", "9f759b5cb39e11708c9dc9799e284dcb80924082c5b3331fcf1e478e62d458a1",
     ["budget"])])
def test_a_spec_keeps_its_scientific_digest_and_approval_order(template, digest, order):
    from myrmidon.core.study_spec import read_spec, scientific_digest, workflow_data
    from myrmidon.orchestration.spec import spec_rows

    path, = workflow_data("specs", f"{template}.yaml")
    spec = read_spec(path)
    names = (row["field"].partition(".")[0] for row in spec_rows(None, spec))
    sections = [name for name in dict.fromkeys(names)
                if name in {"method", "sampling", "measure", "budget"}]
    assert (scientific_digest(spec), sections) == (digest, order)


SET = ("criteria.set", "qmmm-reporting@1")

# (the spec's criteria, the lab's preferred set, the criteria rows the approval shows as
# (field, value, origin)). The set is one row, the spec's own over the lab's over the
# template's; a criterion is listed only where the study values it or leaves it undecided
CRITERIA_ROWS = [
    (None, None, [(*SET, "default")]),
    ({"set": "qmmm-reporting@1"}, None, [(*SET, "researcher")]),
    (None, "nonesuch@1", []),
    ({"set": "qmmm-reporting@1"}, "nonesuch@1", [(*SET, "researcher")]),
    ({"overrides": {"min_effective_samples": 20}}, None,
     [(*SET, "default"), ("criteria.min_effective_samples", 20, "researcher")]),
    ({"overrides": {"window_match_fraction": None}}, None,
     [(*SET, "default"), ("criteria.window_match_fraction", None, "undecided")]),
]


@pytest.mark.parametrize("criteria,preferred,rows", CRITERIA_ROWS)
def test_the_approval_shows_the_criteria_set_in_one_row_and_each_criterion_the_study_decides(
        criteria, preferred, rows):
    from types import SimpleNamespace

    from myrmidon.core.study_spec import spec_model
    from myrmidon.orchestration.spec import spec_rows

    data = {**SITE, **({"criteria": criteria} if criteria else {})}
    spec = spec_model(data).model_validate(data)
    ctx = SimpleNamespace(workspace=None, config=SimpleNamespace(criteria_set=preferred))
    assert [(r["field"], r["value"], r["origin"]) for r in spec_rows(ctx, spec)
            if r["field"].startswith("criteria.")] == rows


def test_the_approval_shows_the_reason_beside_each_choice():
    from myrmidon.core.study_spec import spec_model
    from myrmidon.orchestration.spec import render_rows, spec_rows

    reasons = {"method.region": "the metal and its first shell",
               "sampling.coupled.production_ps": "the shell exchanges within it",
               "measure.shell.identity": "no row holds it",
               "method.nonesuch": "no field holds it",
               "sampling.protocol": "a field the spec leaves unset"}
    data = {**SITE, "reasons": reasons}
    rows = spec_rows(None, spec_model(data).model_validate(data))
    assert {r["field"]: (r["origin"], r["reason"]) for r in rows if r["reason"]} == {
        "method.region.residues": ("researcher", reasons["method.region"]),
        "sampling.coupled.production_ps": ("researcher",
                                           reasons["sampling.coupled.production_ps"]),
        "measure.shell.identity": ("researcher", reasons["measure.shell.identity"]),
        "method.nonesuch": ("no such field in the spec", reasons["method.nonesuch"]),
        "sampling.protocol": ("researcher", reasons["sampling.protocol"])}
    assert "reason: the shell exchanges within it" in render_rows(rows)
    # a reason covers every row within its field; a stated or default choice of the
    # system or the method with none is the detail view's to mark
    unreasoned = {r["field"] for r in rows if not r["reasoned"]
                  and r["field"].startswith(("system.", "method."))}
    assert unreasoned and not any(f.startswith("method.region.") for f in unreasoned)
    plain, detailed = (render_rows(rows, detail=detail).splitlines()
                       for detail in (False, True))
    assert {shown.split()[0] for shown, marked in zip(plain, detailed, strict=True)
            if shown != marked} == unreasoned


# (where a revision of the comparison differs; whether it decides anything else). The aim,
# the hypothesis, the competing explanation, the reasons and a lock's words are prose: a
# revision that changes them alone is not built again. A length, where it is measured, a
# lock's field is decided
REWORDED = [
    ("aim", "the same question, put another way", False),
    ("reasons", {"method.region": "the ligand and the residue it binds"}, False),
    ("design.hypothesis", "stated otherwise", False),
    ("design.competing_explanation", "stated otherwise", False),
    ("locks", [{"field": "budget", "said": "other words"}], False),
    ("sampling.coupled.production_ps", 4.0, True),
    ("measure.salt_bridge.over", "coupled_production", True),
    ("locks", [], True),
]


@pytest.mark.parametrize("path,value,decided", REWORDED)
def test_a_revision_is_built_again_only_where_it_decides_something_else(path, value, decided):
    from myrmidon.core.study_spec import scientific_digest, spec_model

    base = {**copy.deepcopy(BASELINE), "locks": [{"field": "budget", "said": "my words"}]}
    first, revised = (spec_model(d).model_validate(d) for d in (base, _with(path, value, base)))
    assert (scientific_digest(first) != scientific_digest(revised)) == decided


def test_the_approval_pins_every_arms_structure_and_index_beyond_the_first_system():
    from myrmidon.orchestration.spec import arm_files

    built = {arm: {"structure": f"prep/{arm}.gro", "topology": f"prep/{arm}.top",
                   "index": f"prep/{arm}.ndx"} for arm in ("a", "b")}
    assert arm_files(built) == ["prep/b.gro", "prep/b.top", "prep/b.ndx"]
    assert arm_files({"": built["a"]}) == []


# (a design kind a spec states, the kind whose workflow answers it, the starting specs its
# package ships; none of either where no workflow answers). "added" is registered by an
# installed distribution, which also registers "qmmm": a name the framework ships stays its own
ANSWERED = [("qmmm", "qmmm", ["qmmm.yaml", "qmmm_comparison.yaml"]),
            ("site", None, []),
            ("comparison", None, []),
            ("ligand_placement", "ligand_placement", ["ligand_placement.yaml"]),
            ("added", "ligand_placement", ["added.yaml"]),
            ("unanswered", None, [])]


@pytest.mark.parametrize("kind,answered_by,specs", ANSWERED)
def test_each_workflow_states_every_required_hook(kind, answered_by, specs, tmp_distribution):
    """A kind is answered by one record under every name it goes by, whether the framework
    ships its package or a distribution registers it; a spec stating the kind is validated
    by that record's model, each hook the framework calls without asking is there to call,
    and its package's data is found beside its code. A kind nothing answers is validated by
    the framework's model."""
    from myrmidon.core.study_spec import (
        StudySpec,
        spec_model,
        workflow,
        workflow_data,
        workflow_root,
    )

    tmp_distribution(
        {"myrmidon.workflows": {name: "added_workflow:WORKFLOW" for name in ("added", "qmmm")}},
        {"added_workflow/__init__.py":
             "from myrmidon.workflows.ligand_placement import WORKFLOW\n",
         "added_workflow/specs/added.yaml": "design: {kind: added}\n"})
    held, root = workflow(kind), workflow_root(kind)
    required = [getattr(held, name, None) for name in
                ("undecided", "problems", "build", "compile_spec")]
    shipped = sorted((root / "specs").glob("*.yaml")) if root else []
    assert (held is (workflow(answered_by) if answered_by else None),
            spec_model({"design": {"kind": kind}}) is (held.spec if held else StudySpec),
            [callable(hook) for hook in required], [path.name for path in shipped],
            set(shipped) <= set(workflow_data("specs", "*.yaml"))) == (
        True, True, [held is not None] * 4, specs, True)


def test_a_reserved_input_stays_sealed_through_setup_and_assessment(ws_ctx, monkeypatch):
    from pathlib import Path

    import yaml
    from tests.conftest import FIXTURES
    from tests.unit.analysis.test_poses import write_map
    from tests.unit.orchestration.test_report import _pose_spec, _screen
    from tests.unit.workflows.test_ligand_placement import (
        LIGAND,
        _fitted_as_given,
        _ligand_pdb,
        _placement_spec,
    )

    from myrmidon.core.access import sealed_files
    from myrmidon.core.observation import Observation
    from myrmidon.core.simulation import read_protocol, write_protocol
    from myrmidon.core.workspace import Workspace
    from myrmidon.execution import jobs
    from myrmidon.execution.files import FileReadRequest, read_file
    from myrmidon.orchestration.spec import build_spec

    ws = ws_ctx.workspace
    spec = _placement_spec()
    source = Path(ws.origin) / "inputs"
    source.mkdir()
    reserved = Path(ws.origin) / spec.maps.reserved

    def build():
        return build_spec(ws_ctx, spec, yaml.safe_dump(
            spec.model_dump(mode="json", by_alias=True, exclude_unset=True)))

    assert not sealed_files(ws.root)
    # A missing receptor interrupts the build before a protocol exists.
    failed = build()
    assert not failed.ok and read_protocol(ws) is None
    assert sealed_files(ws.root)
    reserved.write_bytes(b"reserved")
    request = FileReadRequest(path=spec.maps.reserved)
    missing = read_file(ws_ctx, request)
    ws_ctx.workspace = Workspace.open(ws.root)
    ws_ctx.process = _fitted_as_given([])
    (source / "receptor.pdb").write_bytes((FIXTURES / "1l2y_model1.pdb").read_bytes())
    for name in spec.design.candidates.values():
        (Path(ws.origin) / name).write_text(_ligand_pdb())
    write_map(source / "half_map_1.mrc", [xyz for _, xyz in LIGAND])

    def pending(ctx, request):
        return Observation(ok=True, job_id="pending", summary="computing charges")

    pending.step = jobs.parametrize_ligand.step
    monkeypatch.setattr(jobs, "parametrize_ligand", pending)
    assert build().step == "ligand_parametrize" and read_protocol(ws) is None
    paused = read_file(ws_ctx, request)
    spec.design.regime = "R3"
    built = build()
    assert built.ok, built.problems
    assert not read_protocol(ws).stages
    stopped = read_file(ws_ctx, request)
    write_protocol(ws, _pose_spec(_screen("full_map", releases=1)))
    replaced = read_file(ws_ctx, request)
    reads = [missing, paused, stopped, replaced]
    assert [r.error.code if r.error else None for r in reads] == ["FILE_SEALED"] * len(reads)
    assert not list(ws.root.rglob(reserved.name))


@pytest.mark.parametrize("sibling", [False, True])
def test_a_blinded_build_uses_local_structures_and_supplied_chemistry(
        ws_ctx, engine, monkeypatch, sibling):
    import httpx
    from tests.unit.engines.gromacs.test_ligand import ACPYPE_WROTE, LIGAND, _params
    from tests.unit.workflows.test_ligand_placement import _placement_spec

    from myrmidon.engines.structure.prepare import StructureSelectRequest, select_structure
    from myrmidon.execution.jobs import parametrize_ligand
    from myrmidon.orchestration.spec import build_spec

    requests = []

    def offline(url, *args, **kwargs):
        requests.append(url)
        raise httpx.ConnectError("offline")

    monkeypatch.setattr(httpx, "get", offline)
    monkeypatch.setattr(httpx, "post", offline)
    spec = _placement_spec(**{"system.source": {"pdb": "1abc"}, "design.blinded": True})
    built = build_spec(ws_ctx, spec, "")
    if sibling:
        from myrmidon.orchestration.study import StudyCreateRequest, create_study

        assert create_study(ws_ctx, StudyCreateRequest(name="other", description="local")).ok
    ws = ws_ctx.workspace
    receptor = ws.root / "receptor.pdb"
    receptor.write_bytes((LIGAND / "3htb_excerpt.pdb").read_bytes())
    selected = select_structure(ws_ctx, StructureSelectRequest(
        structure=receptor.name, chains=["A"], ligand="JZ4"))
    assert selected.ok, selected.summary
    ligand = ws.root / "placement.pdb"
    ligand.write_bytes((LIGAND / "jz4_deposit.pdb").read_bytes())
    engine.answer("obabel", writes={"-O": LIGAND / "jz4_dictionary_obabel.mol2"})
    engine.answer("acpype", stdout=(LIGAND / "jz4_dictionary_acpype.out").read_text(),
                  writes=ACPYPE_WROTE)
    made = parametrize_ligand(ws_ctx, _params(ws_ctx, ligand))
    assert made.ok, made.summary
    assert (built.ok, built.step, requests) == (False, "check", [])


@pytest.mark.parametrize("state", [
    {"smiles": "CCCc1ccccc1O", "net_charge": 0, "atom_types": "gaff2", "charge_method": "bcc"},
    {"itp": "inputs/ligand.itp"},
])
def test_a_blinded_assessment_builds_from_local_files(ws_ctx, state, monkeypatch):
    import httpx
    import yaml
    from tests.unit.analysis.test_poses import write_map
    from tests.unit.engines.gromacs.test_ligand import LIGAND
    from tests.unit.workflows.test_ligand_placement import _fitted_as_given, _placement_spec

    from myrmidon.orchestration.spec import build_spec
    from myrmidon.workflows.ligand_placement.assessment import ligand_atoms

    def unexpected(*args, **kwargs):
        pytest.fail("unexpected network request")

    monkeypatch.setattr(httpx, "get", unexpected)
    monkeypatch.setattr(httpx.Client, "send", unexpected)
    ws = ws_ctx.workspace
    ws_ctx.process = _fitted_as_given([])
    spec = _placement_spec(**{"design.blinded": True, "design.regime": "R3",
                              "system.states.LIG": state})
    text = yaml.safe_dump(spec.model_dump(mode="json", by_alias=True, exclude_unset=True))
    inputs = ws.root / "inputs"
    inputs.mkdir()
    (inputs / "receptor.pdb").write_bytes((LIGAND / "3htb_excerpt.pdb").read_bytes())
    missing = build_spec(ws_ctx, spec, text)
    assert not missing.ok and missing.step == "check"
    ligand = LIGAND / "jz4_deposit.pdb"
    for path in spec.design.candidates.values():
        ws.resolve(path).write_bytes(ligand.read_bytes())
    (inputs / "ligand.itp").write_bytes((LIGAND / "jz4_dictionary_GMX.itp").read_bytes())
    atoms = ligand_atoms(ligand)[2]
    write_map(ws.resolve(spec.maps.work), atoms, origin=(12, -36, -12))
    ws.resolve(spec.maps.reserved).write_bytes(b"reserved")
    built = build_spec(ws_ctx, spec, text)
    assert built.ok, built.problems


def test_a_late_project_input_stays_sealed_when_shadowed(ws_ctx):
    from pathlib import Path

    from tests.unit.workflows.test_ligand_placement import _placement_spec

    from myrmidon.execution.files import FileReadRequest, FileWriteRequest, read_file, write_file
    from myrmidon.orchestration.spec import build_spec

    ws, spec = ws_ctx.workspace, _placement_spec()
    assert not build_spec(ws_ctx, spec, "").ok
    held = Path(ws.origin) / spec.maps.reserved
    held.parent.mkdir()
    held.write_text("reserved")
    assert write_file(ws_ctx, FileWriteRequest(path=spec.maps.reserved, content="other")).ok
    read = read_file(ws_ctx, FileReadRequest(path=str(held)))
    assert not read.ok and read.error.code == "FILE_SEALED"


def test_check_reads_the_prospective_blind_without_sealing_inputs(ws_ctx):
    from tests.unit.workflows.test_ligand_placement import _placement_spec

    from myrmidon.orchestration.spec import build_problems, build_spec

    spec = _placement_spec(**{"system.source": {"pdb": "1abc"}, "design.blinded": True})
    before = ws_ctx.workspace.meta
    problems = build_problems(ws_ctx, spec)
    assert ws_ctx.workspace.meta == before
    assert {p.partition(":")[0] for p in problems} >= {"system.source.structure", "maps.work"}
    assert problems == build_spec(ws_ctx, spec, "").problems


def test_positional_report_hook():
    from myrmidon.core.study_spec import Workflow

    owner = Workflow(None, None, None, None, None, print)
    assert owner.report_rows is print
