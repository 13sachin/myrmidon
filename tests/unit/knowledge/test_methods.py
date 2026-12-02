import re
from pathlib import Path

import pytest
import yaml
from tests.conftest import (
    FIXTURES,
    GROMACS_FIXTURES,
    NVT_100PS,
    QMMM,
    _qmmm_stage,
    compiles,
    fixture_sets,
    prepqm_answers,
    write_study,
)

from myrmidon.core.mandate import LockRule, read_mandate, record_approval
from myrmidon.core.simulation import SimulationSpec, read_protocol
from myrmidon.core.tool import REGISTRY
from myrmidon.knowledge.methods import (
    PS_PER,
    MethodSpec,
    MethodStore,
    ProtocolStore,
    TemplateStore,
    knowledge_exists,
    method_context,
    methods_for,
    templates_for,
)


# decisions on one stage's step that cannot be applied: zero, a range, two values
@pytest.mark.parametrize("decisions", [
    [{"said": "a", "target": "nvt", "keys": {"dt": 0}}],
    [{"said": "a", "target": "nvt", "keys": {"dt": {"min": 0.0005, "max": 0.001}}}],
    [{"said": "a", "target": "*", "keys": {"dt": 0.002}},
     {"said": "b", "target": "nvt", "keys": {"dt": 0.001}}]])
def test_a_step_that_is_not_one_positive_number_is_said_before_anything_is_rendered(decisions):
    from myrmidon.knowledge.methods import step_problems

    spec = SimulationSpec.model_validate({"hamiltonian": {"mm": "amber"},
                                          "stages": [NVT_100PS]})
    rules = [LockRule.model_validate(d) for d in decisions]
    assert len(step_problems(spec, rules, TemplateStore.builtin())) == 1


# (a template, the key and unit it writes the integration step in)
@pytest.mark.parametrize("template,written", [("gromacs.molecular_dynamics", ("dt", "ps")),
                                              ("cpmd.molecular_dynamics", ("&CPMD/TIMESTEP", "au")),
                                              ("gromacs.energy_minimization", None)])
def test_a_template_writes_the_step_under_the_key_it_takes_from_the_method(template, written):
    from myrmidon.knowledge.methods import timestep_key

    templates = TemplateStore.builtin()
    assert timestep_key(templates.get(template), templates) == written


def test_a_settled_timestep_of_a_coupled_stage_is_read_in_its_engines_unit():
    """Four atomic units of time a step: 2 ps is the steps of that step."""
    from myrmidon.knowledge.methods import effective_step_ps

    stage = {**_qmmm_stage(), "steps": None, "duration_ps": 2.0}
    spec = SimulationSpec.model_validate({**QMMM, "stages": [stage]})
    rules = [LockRule(said="their step", target=stage["name"], keys={"&CPMD/TIMESTEP": 4})]
    templates = TemplateStore.builtin()
    (template,) = templates_for(spec.stages[0].model_dump(mode="json"), templates, "cpmd")
    step, origin = effective_step_ps(rules, spec.stages[0], template,
                                     methods_for(spec, MethodStore.builtin()), templates)
    assert (step, origin) == (4 * PS_PER["au"], "mandate:their step")


# (what the mandate names the MM Hamiltonian, the force field the topology includes, the
# method that computes it — or None, said as missing). A name must agree with the topology;
# one that resolves to nothing falls back to it; the longest prefix wins.
RESOLUTIONS = [
    ("amber", "amber99sb-ildn", "amber"),
    ("charmm36", "amber99sb-ildn", None),  # an id must agree too
    ("amber99sb-ildn", "amber99sb-ildn", "amber"),
    ("amber99sb-ildn", "charmm36-jul2022", None),
    ("ambr", "amber99sb-ildn", "amber"),
    ("", "oplsaa", None),
    ("amber14sb-foo", "", "amber14sb"),
]


@pytest.mark.parametrize("named,included,resolved", RESOLUTIONS)
def test_the_force_field_resolves_to_the_method_that_computes_it(tmp_path, named, included,
                                                                 resolved):
    site = tmp_path / "methods"
    site.mkdir()
    text = (MethodStore.builtin_dir() / "amber.yaml").read_text()
    (site / "amber14sb.yaml").write_text(text.replace("id: amber", "id: amber14sb").replace(
        "forcefields: [amber]", "forcefields: [amber14sb]"))
    spec = SimulationSpec.model_validate({"hamiltonian": {"mm": named}})
    methods = methods_for(spec, MethodStore(site_path=site), included or None)
    assert ((methods.specs["mm"].id if "mm" in methods.specs else None),
            bool(methods.missing)) == (resolved, resolved is None)


def test_the_templates_interval_multiple_is_the_energy_interval_grompp_computes_at():
    said = (FIXTURES / "gromacs" / "grompp_nstenergy_37.err").read_text()
    computed = int(re.search(r"Setting nstcalcenergy \((\d+)\)", said).group(1))
    assert TemplateStore.builtin().get("gromacs.molecular_dynamics").sampling_multiple == computed


@pytest.mark.parametrize("stated,expected", [(None, 1), (1, 1), (3, 3)])
def test_spin_multiplicity_defaults_only_when_unstated(stated, expected):
    from myrmidon.knowledge.methods import spin_multiplicity

    assert spin_multiplicity(stated) == expected


def _qm_method(**fields):
    return {"id": "qm", "title": "test method", "kind": "qm",
            "sources": [{"kind": "in_house", "text": "test", "evidence": ["ev-1"]}], **fields}


BLYP_MT = {"functional": "GGA_XC_BLYP",
           "pseudopotential_species": {"H": "H_MT_BLYP", "C": "C_MT_BLYP", "N": "N_MT_BLYP",
                                       "O": "O_MT_BLYP"},
           "pseudopotential_lmax": {"H": "S", "C": "P", "N": "P", "O": "P"},
           "pseudopotential_boundaries": {"C": "C_CAP_BLYP_KOMIN"}, "cutoff_ry": 70.0,
           "qm_cell_padding_nm": 0.4, "timestep_au": 10.0, "poisson_solver": "TUCKERMAN"}


# (the mandate's QM part; the values a stage is computed with): a preset fills only what the
# mandate leaves unset, a per-element entry merges by element, no preset needs none
@pytest.mark.parametrize("qm,values", [
    ({"method": "blyp_mt"}, BLYP_MT),
    ({"method": "blyp_mt", "pseudopotential_species": {"Mg": "Mg_MT_BLYP_SEMI.psp"},
      "pseudopotential_lmax": {"Mg": "P"}},
     {**BLYP_MT, "pseudopotential_species": {**BLYP_MT["pseudopotential_species"],
                                             "Mg": "Mg_MT_BLYP_SEMI.psp"},
      "pseudopotential_lmax": {"H": "S", "C": "P", "N": "P", "O": "P", "Mg": "P"}}),
    ({"functional": "GGA_XC_PBE", "pseudopotential_species": {"C": "C_MT_PBE"},
      "pseudopotential_lmax": {"C": "P"}, "cutoff_ry": 90},
     {"functional": "GGA_XC_PBE", "pseudopotential_species": {"C": "C_MT_PBE"},
      "pseudopotential_lmax": {"C": "P"}, "cutoff_ry": 90.0, "qm_cell_padding_nm": 0.4,
      "timestep_au": 10.0, "poisson_solver": "TUCKERMAN"}),
])
def test_a_qm_part_takes_the_preset_only_where_the_mandate_leaves_it_unset(qm, values):
    from myrmidon.knowledge.methods import methods_for

    spec = SimulationSpec.model_validate({"hamiltonian": {"qm": qm}})
    methods = methods_for(spec, MethodStore.builtin())
    assert not methods.missing
    assert {k: v for k, (v, _) in methods.values["qm"].items()} == values


def test_a_method_value_naming_a_source_out_of_range_fails_to_load():
    from pydantic import ValidationError

    from myrmidon.knowledge.methods import MethodSpec

    with pytest.raises(ValidationError, match="source"):
        MethodSpec.model_validate(_qm_method(parameters={"cutoff": {"value": 70, "source": 1}}))


def test_every_shipped_method_value_an_engine_key_reads_states_a_source():
    templates = TemplateStore.builtin().all()
    names = {form.from_method for template in templates for form in template.parameters.values()
             if form.from_method and (form.of or template.reads) == "qm"}
    qm = [m for m in MethodStore.builtin().all() if m.kind == "qm"]
    base = {k: v for m in qm if m.base for k, v in m.parameters.items()}
    for preset in (m for m in qm if not m.base):
        layered = {**base, **preset.parameters}
        assert all(layered[name].source is not None for name in names)


# Protocols: published pipelines, and the rule that they are never a rule.
#
# An input set says what a value should be. A protocol says what sequence a published pipeline
# runs. A mandate is one study's instance of a sequence, with its system, its decisions, its
# ceiling and its approval. Each object does one job: an input set carries no ordered `stages`
# list of its own, and a protocol states no values.
#
# The load-bearing test here is the one that proves a researcher may ignore a
# published pipeline entirely. "Classical equilibration before QM/MM" is one protocol, not a
# law, and the harness has no standing to hold it as one.

def _wf(tmp_path, **over):
    body = {
        "id": "toy",
        "title": "a toy pipeline",
        "applicability": "testing",
        "given": ["structure"],
        "stages": [{"name": "a", "kind": "energy_minimization"}],
        "sources": [{"kind": "in_house", "text": "this test", "evidence": ["ev-1"]}],
        **over,
    }
    directory = tmp_path / "protocols"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{body['id']}.yaml").write_text(yaml.safe_dump(body))
    return ProtocolStore(path=directory, builtin_path=tmp_path / "absent")


# --- the shipped store ------------------------------------------------------------


PROTOCOL = "mimic_qmmm_solvated_solute"


@pytest.fixture
def from_protocol(ws_ctx, solvated):
    """A mandate written from the protocol alone, over acetone in water."""
    written = write_study(ws_ctx, {
        "question": "acetone under QM/MM", "ceiling_core_h": 5000.0, "protocol": PROTOCOL,
        "system_files": [{"path": solvated["structure"], "kind": "structure"},
                         {"path": solvated["topology"], "kind": "topology"}]})
    assert written.ok, written.summary
    return read_mandate(ws_ctx.workspace)


@pytest.fixture
def complex_in_water(ws_ctx):
    """A protein and a ligand, the generic built complex, with grompp's reading of it."""
    from tests.conftest import planted_complex

    files = planted_complex(ws_ctx)
    compiles(ws_ctx.process, GROMACS_FIXTURES / "grompp_pp_complex_none.top")
    return files


# (the protocol, the system it is written over): a solute in water; a ligand in a protein,
# whose deliverables name the ligand and the protein as target, reference and fit
WRITTEN_FROM = [(PROTOCOL, "solvated"), ("qmmm_ligand_in_protein", "complex_in_water")]


@pytest.mark.parametrize("name, system", WRITTEN_FROM)
def test_a_mandate_written_from_a_protocol_holds_its_stages_deliverables_and_hamiltonian(
        ws_ctx, request, name, system):
    files = request.getfixturevalue(system)
    written = write_study(ws_ctx, {
        "question": "the protocol as written", "ceiling_core_h": 5000.0, "protocol": name,
        "system_files": [{"path": files["structure"], "kind": "structure"},
                         {"path": files["topology"], "kind": "topology"}]})
    protocol = ProtocolStore.builtin().get(name)
    held = read_protocol(ws_ctx.workspace)
    assert (written.ok, held.protocol, [s.name for s in held.stages],
            list(held.observables), held.hamiltonian.qm.method) == (
        True, protocol.ref, [s.name for s in protocol.stages],
        [d["name"] for d in protocol.deliverables], protocol.hamiltonian.qm.method), \
        written.summary


def test_an_unknown_protocol_is_refused(ws_ctx):
    unknown = write_study(ws_ctx, {"question": "q", "protocol": "no_such"})
    assert unknown.error.code == "PROTOCOL_UNKNOWN"


def test_a_protocols_region_charge_is_the_topologys_recorded_as_the_default_it_is(
        ws_ctx, from_protocol):
    """A protocol states no charge: the region's is the topology's, on the ledger as a
    default for the researcher to lock otherwise."""
    from myrmidon.core.evidence import study_decisions

    recorded = {d.subject: (d.choice, d.by) for _, d in study_decisions(
        ws_ctx.workspace.ledger.events())}
    assert (read_protocol(ws_ctx.workspace).stage("production").qm_region.charge,
            recorded["production.qm_region.charge"]) == (0, ("0", "default"))


@pytest.fixture
def recharged(ws_ctx, solvated, from_protocol):
    """The approved mandate's ligand charged anew in its topology: one atom's charge lowered
    by one; grompp preprocessing it as it then reads."""
    record_approval(ws_ctx.workspace, from_protocol, approver="researcher", via="terminal")
    itp = ws_ctx.workspace.resolve(solvated["topology"]).parent / "acetone.itp"
    rows = itp.read_text().splitlines()
    at = next(i for i, ln in enumerate(rows) if ln.strip().startswith("[ atoms ]")) + 1
    while rows[at].strip().startswith(";") or not rows[at].strip():
        at += 1
    cols = rows[at].split()
    cols[6] = f"{float(cols[6]) - 1:.4f}"
    rows[at] = " ".join(cols)
    itp.write_text("\n".join(rows) + "\n")
    compiles(ws_ctx.process, GROMACS_FIXTURES / "grompp_pp_acetone_anion.top")
    return ws_ctx


def test_a_protocol_written_again_reads_a_recharged_ligands_charge_again(recharged):
    """A default is no statement: written again over the recharged system, the protocol
    reads the charge anew."""
    written = REGISTRY.call("protocol_write", recharged, {})
    assert (written.ok, read_protocol(recharged.workspace).stage("production")
            .qm_region.charge) == (True, -1)


def test_a_charge_the_researcher_locks_stands_against_the_topologys(recharged):
    oxidised = {"said": "the radical cation", "locks": {"production.qm_region.charge": 0}}
    locked = write_study(recharged, {
        "question": "acetone under QM/MM", "revise": True, "reason": "the oxidised state",
        "locks": [oxidised]})
    written = REGISTRY.call("protocol_write", recharged, {})
    assert (locked.ok, written.ok, read_protocol(recharged.workspace).stage("production")
            .qm_region.charge) == (True, True, 0)

# --- what the schema refuses -------------------------------------------------------


def test_a_protocol_without_a_source_is_refused(tmp_path):
    """The input set store's rule, for the same reason: a sequence nobody published and
    nobody can follow back is one person's habit, not knowledge."""
    directory = tmp_path / "protocols"
    directory.mkdir(parents=True)
    (directory / "bare.yaml").write_text(yaml.safe_dump({
        "id": "bare", "title": "t", "applicability": "a",
        "stages": [{"name": "a", "kind": "energy_minimization"}],
    }))
    with pytest.raises(ValueError):
        ProtocolStore(path=directory, builtin_path=tmp_path / "absent").get("bare")


# --- a study's relation to a protocol -----------------------------------------------


# (what a protocol states beside its stage `a`, whether it holds together): free to depart,
# not free to be broken
SEQUENCES = [
    ({"stages": [{"name": "a", "kind": "energy_minimization"},
                 {"name": "b", "kind": "molecular_dynamics", "ensemble": "NVE", "steps": 10,
                  "starts_from": "a"}]}, True),
    ({"stages": [{"name": "a", "kind": "energy_minimization", "starts_from": "b"},
                 {"name": "b", "kind": "molecular_dynamics", "ensemble": "NVE",
                  "steps": 10}]}, False),
    ({"invariants": [{"id": "X", "equal": ["$a.dt", "$c.dt"], "message": "m"}]}, False),
    ({"deliverables": [{"name": "d", "property": "rmsd", "over": "c"}]}, False),
]


@pytest.mark.parametrize("over,holds", SEQUENCES)
def test_an_adapted_sequence_still_has_to_hold_together(tmp_path, over, holds):
    """A stage starts from an earlier one; a rule and a deliverable name its stages."""
    store = _wf(tmp_path, **over)
    if holds:
        assert store.get("toy").stages
    else:
        with pytest.raises(ValueError):
            store.get("toy")


def test_the_shipped_pack_says_which_systems_each_recipe_is_for():
    """A recipe distilled from one tutorial system must not be sent every system under
    that system's name. Each recipe states the class of system it holds for; a value that
    is one system's fact is derived, not shipped; an id a study cited under an alias still
    resolves, and its version says whether the values changed."""
    from myrmidon.knowledge.inputsets import resolve

    sets, protocols = fixture_sets(), ProtocolStore.builtin()
    unclassed = [i.id for i in [*sets.all(), *protocols.all()] if not i.system_class]
    assert not unclassed
    for item, store in [(i, sets) for i in sets.all()] + [(p, protocols)
                                                           for p in protocols.all()]:
        for old in item.aliases:
            assert store.get(old).id == item.id
    box = resolve(sets.get("box_qmmm_solute"))
    assert "distance_nm" in box.missing and "distance_nm" not in box.values


def test_every_test_a_shipped_protocol_cites_as_validating_it_exists():
    """A protocol's ``validated_by`` names the tests that hold it; one that was moved or
    deleted vouches for nothing."""
    import ast

    root = Path(__file__).parents[3]
    cited = [(p.id, m.groups()) for p in ProtocolStore.builtin().all() for line in p.validated_by
             if (m := re.match(r"(tests/\S+\.py)::(test_\w+)", line))]
    assert cited
    defined = {path: {n.name for n in ast.walk(ast.parse((root / path).read_text()))
                      if isinstance(n, ast.FunctionDef)}
               for path in {path for _, (path, _) in cited} if (root / path).is_file()}
    assert [(pid, path, name) for pid, (path, name) in cited
            if name not in defined.get(path, set())] == []


def test_a_protocol_is_priced_on_the_machine_that_looks_it_up(ctx):
    """A protocol holds no core-hour: its stages are priced on this machine's billing, so a
    node billed at twice the rate prices them at twice the core-hours, in a lookup as in a
    preview."""
    from myrmidon.config import PartitionCompute

    def priced(billed: float):
        ctx.config.compute.partitions = {"p": PartitionCompute(
            cores_per_node=128, billed_per_node_h=billed, node_exclusive=True)}
        ctx.config.compute.default_partition = "p"
        found = REGISTRY.call("catalog_lookup", ctx, {"kind": "protocol",
                                                 "query": "mimic_qmmm_solvated_solute"})
        preview = REGISTRY.call("protocol_preview", ctx,
                                {"protocol": "mimic_qmmm_solvated_solute"})
        assert preview.ok, preview.summary
        assert found.protocols[0].total_core_h == preview.estimate_core_h > 0
        # the classical stages' step is a force field's, which no system names here
        assert [u.split()[0] for u in found.protocols[0].unpriced] == ["equilibrate"]
        return preview.estimate_core_h

    assert priced(256.0) == pytest.approx(2 * priced(128.0), rel=1e-3)
    assert not REGISTRY.call("protocol_preview", ctx, {"protocol": "no_such"}).ok


def test_a_protocols_stages_are_built_on_the_system_and_priced_for_its_length(
        ws_ctx, solvated):
    """Given the built system, each prepared stage is rendered and built by the engine's
    preprocessor in a throwaway study — the study's ledger records none of it — and a run
    is priced for the length the study sets."""
    prepqm_answers(ws_ctx.process, "ids_table")  # the region each coupled stage partitions
    before = len(list(ws_ctx.workspace.ledger.events()))
    obs = REGISTRY.call("protocol_preview", ws_ctx, {
        "protocol": "mimic_qmmm_solvated_solute", **solvated,
        "overrides": {"equilibrate": {"nsteps": 25000}}})
    assert obs.ok, obs.text
    assert "minimise" in obs.text and "renders and builds" in obs.text
    heat = REGISTRY.call("protocol_preview", ws_ctx, {
        "protocol": "mimic_qmmm_solvated_solute", **solvated})
    assert obs.estimate_core_h < heat.estimate_core_h  # a shorter heating run costs less
    assert len(list(ws_ctx.workspace.ledger.events())) - before == 2  # the two previews
    assert not list((ws_ctx.workspace.state_dir / "preview").iterdir())


def test_a_stage_basis_naming_no_stage_fails_to_load(tmp_path):
    with pytest.raises(ValueError, match="stage"):
        _wf(tmp_path, stage_basis={"absent": {"rationale": "test"}}).get("toy")


def test_a_stage_basis_source_must_resolve_in_the_protocol(tmp_path):
    with pytest.raises(ValueError, match="source"):
        _wf(tmp_path, stage_basis={"a": {"rationale": "test", "source": 1}}).get("toy")


def test_every_protocol_deliverable_names_a_property_that_is_offered():
    from myrmidon.analysis.observables import offered

    named = {d["property"] for p in ProtocolStore.builtin().all() for d in p.deliverables
             if d.get("property")}
    assert named - set(offered()) == set()


# One method card supplies lookup and proposal evidence.

@pytest.fixture
def context_method():
    return MethodSpec(id="light", title="Light-element method", kind="qm",
                      parameters={"cutoff_ry": {"value": 70, "source": 0}},
                      sources=[{"kind": "in_house", "text": "recorded check",
                                "evidence": ["ev-1"]}])


@pytest.mark.parametrize("reference,expected", [
    ("method:light@v1", True), ("method:light@v2", False),
    ("method:light@v1#cutoff_ry", True), ("method:light@v1#absent", False),
    ("method:absent@v1", False), ("method:light", False),
])
def test_knowledge_references_name_loaded_versions_and_parameters(
        tmp_path, context_method, reference, expected):
    folder = tmp_path / "methods"
    folder.mkdir()
    (folder / "light.yaml").write_text(yaml.safe_dump(context_method.model_dump(mode="json")))
    store = MethodStore(path=folder, builtin_path=tmp_path / "empty")
    assert knowledge_exists(reference, methods=store,
                            templates=TemplateStore.builtin()) is expected


def test_region_elements_count_selected_atoms_once_and_preserve_unknowns():
    from tests.conftest import complex_manifest

    from myrmidon.core.manifest import ResolvedSelection
    from myrmidon.knowledge.methods import region_elements

    manifest = complex_manifest()
    atoms = manifest.templates[manifest.components[1].molecule]
    atoms[0].element, atoms[1].element = "C", "Cl"
    selected = ResolvedSelection(manifest="test", spans=[(3, 3)])
    assert region_elements(manifest, [selected, selected]) == {"C": 1}
    assert region_elements(manifest, [selected.model_copy(update={"spans": [(3, 4)]})]) == {
        "C": 1, "Cl": 1}
    atoms[1].element = None
    assert region_elements(manifest, [selected.model_copy(update={"spans": [(3, 4)]})]) is None


def test_approval_identifies_the_cutoff_source():
    from myrmidon.knowledge.methods import ProtocolStore

    method = MethodStore.builtin().get("blyp_mt")
    protocol = ProtocolStore.builtin().get("mimic_qmmm_solvated_solute")
    card = method_context([method], protocol)
    approval = "\n".join(card.approval_lines())
    source = method.sources[method.parameters["cutoff_ry"].source]
    assert source.locator in approval


def test_approval_exposes_the_protocol_stage_basis():
    from myrmidon.knowledge.methods import ProtocolStore

    protocol = ProtocolStore.builtin().get("mimic_qmmm_solvated_solute")
    approval = "\n".join(method_context([], protocol).approval_lines())
    assert protocol.stage_basis["production"].rationale in approval


# (a compiled seed's decks; the engine that runs it): the main program of a coupled seed
@pytest.mark.parametrize("roles, engine", [(["cpmd_input", "tpr"], "cpmd"),
                                           (["qm_input", "tpr"], "cpmd"), (["tpr"], "gromacs")])
def test_a_compiled_seed_runs_on_the_engine_its_files_are_read_by(roles, engine):
    from myrmidon.core.simulation import Stage
    from myrmidon.knowledge.methods import running_adapter

    stage = Stage(name="supplied", kind="task", regime="mm" if roles == ["tpr"] else "qmmm",
                  seed={"files": [{"source": r, "destination": r, "role": r} for r in roles]})
    assert running_adapter(stage).name == engine


# (the protocol's QM part; the programs whose templates tell its coupled stage): the
# Hamiltonian's QM program, stated or its preset's, and its coupling's driver stand beside
# the classical partner; a QM program no template tells leaves only the partner's
@pytest.mark.parametrize("qm, coupled, engines", [
    ({"method": "blyp_mt"}, True, ["cpmd", "gromacs"]),
    ({"method": "blyp_mt", "engine": "cp2k"}, False, ["gromacs"]),
    ({"functional": "GGA_XC_BLYP"}, False, ["cpmd", "gromacs"]),
])
def test_the_hamiltonians_qm_program_chooses_among_the_templates_that_tell_a_stage(
        qm, coupled, engines):
    from myrmidon.knowledge.methods import active_engines_for

    spec = SimulationSpec.model_validate({"hamiltonian": {
        **QMMM["hamiltonian"], "qm": qm, "coupling": QMMM["hamiltonian"]["coupling"]
        if coupled else None}, "stages": [_qmmm_stage()]})
    active = active_engines_for(spec, methods_for(spec, MethodStore.builtin()))
    assert sorted({t.engine for t in templates_for(
        spec.stages[0].model_dump(mode="json"), TemplateStore.builtin(),
        active_engines=active)}) == engines


# (a key a site template states; whether the template loads). A key the engine itself does
# not read refuses the template; one in a section the catalog has not read is CPMD's to read.
@pytest.mark.parametrize("key, loads", [
    ("&VDW/EMPIRICAL CORRECTION", True), ("&EXTE/ANY KEYWORD", True),
    ("&CPMD/TIMESTEPS IONS", False),
])
def test_a_template_states_any_key_its_engine_may_read(key, loads):
    from contextlib import nullcontext

    from pydantic import ValidationError

    from myrmidon.knowledge.methods import Template

    data = {"id": "site.probe", "title": "probe", "engine": "cpmd", "renders": "cpmd_inp",
            "parameters": {key: {"value": True}},
            "sources": [{"kind": "in_house", "text": "probe", "evidence": ["test"]}]}
    with nullcontext() if loads else pytest.raises(ValidationError):
        Template.model_validate(data)
