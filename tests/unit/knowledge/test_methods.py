import re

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
)

from myrmidon.core.mandate import Mandate, read_mandate, record_approval
from myrmidon.core.tool import REGISTRY
from myrmidon.knowledge.methods import (
    PS_PER,
    LibrarySpecies,
    MethodSpec,
    MethodStore,
    ProtocolStore,
    TemplateStore,
    knowledge_exists,
    method_context,
    method_fit,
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

    mandate = Mandate.model_validate({
        "question": "q", "system": {"hamiltonian": {"mm": "amber"}},
        "method": {"stages": [NVT_100PS]}, "decisions": {"yours": decisions}})
    assert len(step_problems(mandate, TemplateStore.builtin())) == 1


# (a template, the key and unit it writes the integration step in)
@pytest.mark.parametrize("template,written", [("gromacs.dynamics", ("dt", "ps")),
                                              ("cpmd.dynamics", ("&CPMD/TIMESTEP", "au")),
                                              ("gromacs.minimize", None)])
def test_a_template_writes_the_step_under_the_key_it_takes_from_the_method(template, written):
    from myrmidon.knowledge.methods import timestep_key

    templates = TemplateStore.builtin()
    assert timestep_key(templates.get(template), templates) == written


def test_a_settled_timestep_of_a_coupled_stage_is_read_in_its_engines_unit():
    """Four atomic units of time a step: 2 ps is the steps of that step."""
    from myrmidon.knowledge.methods import effective_step_ps

    stage = {**_qmmm_stage(), "steps": None, "duration_ps": 2.0}
    mandate = Mandate.model_validate({
        "question": "q", "system": QMMM, "method": {"stages": [stage]},
        "decisions": {"yours": [{"said": "their step", "target": stage["name"],
                                 "keys": {"&CPMD/TIMESTEP": 4}}]}})
    templates = TemplateStore.builtin()
    (template,) = templates_for(mandate.method.stages[0].model_dump(mode="json"), templates,
                                "cpmd")
    step, origin = effective_step_ps(mandate, mandate.method.stages[0], template,
                                     methods_for(mandate, MethodStore.builtin()), templates)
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
    mandate = Mandate.model_validate({"question": "q",
                                      "system": {"hamiltonian": {"mm": named}}})
    methods = methods_for(mandate, MethodStore(site_path=site), included or None)
    assert ((methods.specs["mm"].id if "mm" in methods.specs else None),
            bool(methods.missing)) == (resolved, resolved is None)


def test_the_templates_interval_multiple_is_the_energy_interval_grompp_computes_at():
    said = (FIXTURES / "gromacs" / "grompp_nstenergy_37.err").read_text()
    computed = int(re.search(r"Setting nstcalcenergy \((\d+)\)", said).group(1))
    assert TemplateStore.builtin().get("gromacs.dynamics").sampling_multiple == computed


def test_grompp_moves_an_interval_off_the_templates_multiple_to_the_next_one_up():
    multiple = TemplateStore.builtin().get("gromacs.dynamics").sampling_multiple
    said = (FIXTURES / "gromacs" / "grompp_nstenergy_150.err").read_text()
    kept = int(re.search(r"changing nstenergy to (\d+)", said).group(1))
    assert kept == -(-150 // multiple) * multiple  # grompp takes the next multiple up


@pytest.mark.parametrize("stated,expected", [(None, 1), (1, 1), (3, 3)])
def test_spin_multiplicity_defaults_only_when_unstated(stated, expected):
    from myrmidon.knowledge.methods import spin_multiplicity

    assert spin_multiplicity(stated) == expected


def _qm_method(**fields):
    return {"id": "qm", "title": "test method", "kind": "qm", "elements": ["H", "C"],
            "sources": [{"kind": "in_house", "text": "test", "evidence": ["ev-1"]}], **fields}


def test_a_qm_method_states_the_elements_it_covers():
    from myrmidon.knowledge.methods import MethodSpec

    assert MethodSpec.model_validate(_qm_method()).elements == ["H", "C"]


@pytest.mark.parametrize("elements", [None, []])
def test_a_qm_method_without_element_coverage_does_not_load(elements):
    from pydantic import ValidationError

    from myrmidon.knowledge.methods import MethodSpec

    with pytest.raises(ValidationError, match="elements"):
        MethodSpec.model_validate(_qm_method(elements=elements))


def test_a_method_value_naming_a_source_out_of_range_fails_to_load():
    from pydantic import ValidationError

    from myrmidon.knowledge.methods import MethodSpec

    with pytest.raises(ValidationError, match="source"):
        MethodSpec.model_validate(_qm_method(parameters={"cutoff": {"value": 70, "source": 1}}))


def test_every_shipped_method_value_an_engine_key_reads_states_a_source():
    templates = TemplateStore.builtin().all()
    names = {form.from_method for template in templates for form in template.parameters.values()
             if form.from_method and (form.of or template.reads) == "qm"}
    for method in MethodStore.builtin().all():
        if method.kind == "qm":
            assert all(method.parameters[name].source is not None for name in names)


def test_method_value_preserves_its_stated_validation():
    from myrmidon.knowledge.methods import MethodValue

    value = MethodValue(value=70, validated_on="Small closed-shell light-element regions.")
    assert value.validated_on == "Small closed-shell light-element regions."


def test_template_form_preserves_its_stated_validation():
    from myrmidon.knowledge.methods import Form

    form = Form(value=500, validated_on="A short heating ramp of a small QM region.")
    assert form.validated_on == "A short heating ramp of a small QM region."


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

SHIPPED = ("mimic_qmmm_solvated_solute", "fm_reference_singlepoint")


def test_solute_protocol_keeps_its_published_id_as_an_alias():
    store = ProtocolStore.builtin()
    assert store.get("mimic_qmmm_solvated_solute").id == "qmmm_solvated_solute"


@pytest.mark.parametrize("name", ["qmmm_solvated_solute", "qmmm_ligand_in_protein",
                                 "qmmm_covalent_region"])
def test_qmmm_protocols_have_coupled_stages_without_parameter_fitting(name):
    stages = ProtocolStore.builtin().get(name).stages
    assert any(s.regime == "qmmm" for s in stages)
    assert {s.kind for s in stages} <= {"minimize", "dynamics"}


def test_ligand_in_protein_lookup_returns_a_qmmm_protocol():
    assert ProtocolStore.builtin().search("QM/MM ligand in protein")[0].id == (
        "qmmm_ligand_in_protein")


def _wf(tmp_path, **over):
    body = {
        "id": "toy",
        "title": "a toy pipeline",
        "applicability": "testing",
        "given": ["structure"],
        "stages": [{"name": "a", "kind": "minimize"}],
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
    written = REGISTRY.call("mandate_write", ws_ctx, {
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
    written = REGISTRY.call("mandate_write", ws_ctx, {
        "question": "the protocol as written", "ceiling_core_h": 5000.0, "protocol": name,
        "system_files": [{"path": files["structure"], "kind": "structure"},
                         {"path": files["topology"], "kind": "topology"}]})
    protocol = ProtocolStore.builtin().get(name)
    held = read_mandate(ws_ctx.workspace)
    assert (written.ok, held.method.protocol, [s.name for s in held.method.stages],
            [d.name for d in held.deliverables], held.system.hamiltonian.qm.method) == (
        True, protocol.ref, [s.name for s in protocol.stages],
        [d.name for d in protocol.deliverables], protocol.hamiltonian.qm.method), written.summary


def test_an_unknown_protocol_is_refused(ws_ctx):
    unknown = REGISTRY.call("mandate_write", ws_ctx, {"question": "q", "protocol": "no_such"})
    assert unknown.error.code == "PROTOCOL_UNKNOWN"


def test_a_protocols_region_charge_is_the_topologys_proposed_with_its_source(from_protocol):
    """A protocol states no charge: the region's is the topology's, proposed for the
    researcher to lock."""
    held = from_protocol
    assert (held.method.stage("production").qm_region.charge,
            "production.qm_region.charge" in {k for p in held.decisions.proposed
                                               for k in p.locks}) == (0, True)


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


def test_a_revision_reads_a_recharged_ligands_charge_again(recharged):
    """A proposal is no statement: revised, the mandate reads the charge anew."""
    revised = REGISTRY.call("mandate_write", recharged, {
        "question": "acetone under QM/MM", "revise": True, "reason": "the ligand reprotonated"})
    assert (revised.ok, read_mandate(recharged.workspace).method.stage("production")
            .qm_region.charge) == (True, -1)


def test_a_charge_the_researcher_locks_stands_against_the_topologys(recharged):
    oxidised = {"said": "the radical cation", "locks": {"production.qm_region.charge": 0}}
    locked = REGISTRY.call("mandate_write", recharged, {
        "question": "acetone under QM/MM", "revise": True, "reason": "the oxidised state",
        "decisions_yours": [oxidised]})
    assert (locked.ok, read_mandate(recharged.workspace).method.stage("production")
            .qm_region.charge) == (True, 0)

# --- what the schema refuses -------------------------------------------------------


def test_a_protocol_without_a_source_is_refused(tmp_path):
    """The input set store's rule, for the same reason: a sequence nobody published and
    nobody can follow back is one person's habit, not knowledge."""
    directory = tmp_path / "protocols"
    directory.mkdir(parents=True)
    (directory / "bare.yaml").write_text(yaml.safe_dump({
        "id": "bare", "title": "t", "applicability": "a",
        "stages": [{"name": "a", "kind": "minimize"}],
    }))
    with pytest.raises(ValueError):
        ProtocolStore(path=directory, builtin_path=tmp_path / "absent").get("bare")


# --- a study's relation to a protocol -----------------------------------------------


# (what a protocol states beside its stage `a`, whether it holds together): free to depart,
# not free to be broken
SEQUENCES = [
    ({"stages": [{"name": "a", "kind": "minimize"},
                 {"name": "b", "kind": "dynamics", "ensemble": "NVE", "steps": 10,
                  "starts_from": "a"}]}, True),
    ({"stages": [{"name": "a", "kind": "minimize", "starts_from": "b"},
                 {"name": "b", "kind": "dynamics", "ensemble": "NVE", "steps": 10}]}, False),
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


def test_a_protocol_is_priced_on_the_machine_that_looks_it_up(ctx):
    """A protocol holds no core-hour: its stages are priced on this machine's billing, so a
    node billed at twice the rate prices them at twice the core-hours, in a lookup as in a
    preview."""
    from myrmidon.config import PartitionCompute

    def priced(billed: float):
        ctx.config.compute.partitions = {"p": PartitionCompute(
            cores_per_node=128, billed_per_node_h=billed, node_exclusive=True)}
        ctx.config.compute.default_partition = "p"
        found = REGISTRY.call("protocol_lookup", ctx, {"query": "mimic_qmmm_solvated_solute"})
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
    prepqm_answers(ws_ctx.process, "ids")  # the region each coupled stage partitions
    before = len(list(ws_ctx.workspace.ledger.events()))
    obs = REGISTRY.call("protocol_preview", ws_ctx, {
        "protocol": "mimic_qmmm_solvated_solute", **solvated,
        "overrides": {"equilibrate": {"nsteps": 25000}}})
    assert obs.ok, obs.text
    assert "minimise" in obs.text and "renders and builds" in obs.text
    assert "does NOT" not in obs.text
    heat = REGISTRY.call("protocol_preview", ws_ctx, {
        "protocol": "mimic_qmmm_solvated_solute", **solvated})
    assert obs.estimate_core_h < heat.estimate_core_h  # a shorter heating run costs less
    assert len(list(ws_ctx.workspace.ledger.events())) - before == 2  # the two previews
    assert not list((ws_ctx.workspace.state_dir / "preview").iterdir())


def test_a_stage_basis_naming_no_stage_fails_to_load(tmp_path):
    with pytest.raises(ValueError, match="stage"):
        _wf(tmp_path, stage_basis={"absent": {"rationale": "test"}}).get("toy")


def test_a_stage_basis_preserves_its_source_and_validation(tmp_path):
    protocol = _wf(tmp_path, stage_basis={"a": {
        "rationale": "relax the starting coordinates", "source": 0,
        "validated_on": "small solvated solutes"}}).get("toy")
    basis = protocol.stage_basis["a"]
    assert basis.model_dump() == {"rationale": "relax the starting coordinates", "source": 0,
                                  "validated_on": "small solvated solutes"}


def test_a_stage_basis_source_must_resolve_in_the_protocol(tmp_path):
    with pytest.raises(ValueError, match="source"):
        _wf(tmp_path, stage_basis={"a": {"rationale": "test", "source": 1}}).get("toy")


def test_every_protocol_deliverable_names_a_property_that_is_offered():
    from myrmidon.analysis.observables import offered

    named = {d.property for p in ProtocolStore.builtin().all() for d in p.deliverables
             if d.property}
    assert named - set(offered()) == set()


# One method card supplies lookup and proposal evidence.

@pytest.fixture
def context_method():
    return MethodSpec(id="light", title="Light-element method", kind="qm", elements=["H", "C"],
                      parameters={"cutoff_ry": {"value": 70, "source": 0}},
                      sources=[{"kind": "in_house", "text": "recorded check",
                                "evidence": ["ev-1"]}])


def test_a_method_in_a_project_layer_appears_in_the_context(tmp_path, context_method):
    folder = tmp_path / "methods"
    folder.mkdir()
    (folder / "light.yaml").write_text(yaml.safe_dump(context_method.model_dump(mode="json")))
    store = MethodStore(path=folder, builtin_path=tmp_path / "empty")
    card = method_context(store.all())
    assert [m.id for m in card.methods] == ["light"]


def test_a_value_with_no_validation_stated_is_shown_as_not_stated(context_method):
    card = method_context([context_method])
    assert card.methods[0].values["cutoff_ry"].validated_on == "not stated"


def test_an_incompatible_element_survives_the_compact_card(context_method):
    card = method_context([context_method], elements={"Cl": 1})
    assert card.methods[0].fit.elements == ["Cl"]
    assert "Cl" in card.compact()


def test_a_covered_reference_region_has_a_compact_card(context_method):
    card = method_context([context_method], elements={"H": 2, "C": 1},
                          libraries={"light": LibrarySpecies(elements={"H", "C"})})
    assert len(card.compact()) < 600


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


def test_shipped_qm_evidence_is_compact_and_keeps_the_validation_limit():
    method = MethodStore.builtin().get("blyp_mt")
    card = method_context([method], elements={"C": 2, "H": 6, "O": 1},
                          libraries={method.id: LibrarySpecies(elements={"H", "C", "N", "O"})})
    shown = card.compact()
    assert len(shown) < 600
    assert "broader validation is not stated" in shown
    assert "cutoff_ry" in shown and "timestep_au" in shown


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


def test_the_combined_shipped_context_fits_the_compact_budget():
    from myrmidon.knowledge.methods import ProtocolStore

    store = MethodStore.builtin()
    methods = [store.get(name) for name in ("amber", "blyp_mt", "mimic")]
    card = method_context(methods, ProtocolStore.builtin().get("mimic_qmmm_solvated_solute"),
                          elements={"C": 2, "H": 6, "O": 1},
                          libraries={"blyp_mt": LibrarySpecies(elements={"H", "C", "N", "O"})})
    assert len(card.compact()) < 600
    for method in methods:
        assert method.id in card.compact()
        for name in method.parameters:
            assert name in card.compact()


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


# Method coverage and installed species determine a three-valued fit.

@pytest.fixture
def applicability_method():
    return MethodSpec(id="light", title="light elements", kind="qm", elements=["H", "C", "N"],
                      sources=[{"text": "test", "kind": "in_house", "evidence": ["ev-1"]}])


def test_a_method_covering_every_element_is_compatible(applicability_method):
    fit = method_fit(applicability_method, {"H": 2, "C": 1},
                     LibrarySpecies(elements={"H", "C", "N"}))
    assert fit.verdict == "compatible"


def test_an_element_the_method_lacks_is_incompatible_and_named(applicability_method):
    fit = method_fit(applicability_method, {"C": 1, "Cl": 1}, LibrarySpecies(elements=None))
    assert (fit.verdict, fit.elements) == ("incompatible", ["Cl"])


def test_unknown_elements_give_an_unknown_fit(applicability_method):
    assert method_fit(applicability_method, None,
                      LibrarySpecies(elements={"H", "C"})).verdict == "unknown"


def test_no_configured_library_gives_an_unknown_fit(applicability_method):
    assert method_fit(applicability_method, {"H": 2},
                      LibrarySpecies(elements=None)).verdict == "unknown"


def test_a_missing_library_species_is_incompatible_and_named(applicability_method):
    fit = method_fit(applicability_method, {"H": 2, "N": 1}, LibrarySpecies(elements={"H", "C"}))
    assert (fit.verdict, fit.elements) == ("incompatible", ["N"])


def test_an_empty_region_has_unknown_coverage(applicability_method):
    assert method_fit(applicability_method, {},
                      LibrarySpecies(elements={"H", "C"})).verdict == "unknown"


# (a compiled seed's decks; the engine that runs it): the main program of a coupled seed
@pytest.mark.parametrize("roles, engine", [(["cpmd_input", "tpr"], "cpmd"), (["tpr"], "gromacs")])
def test_a_compiled_seed_runs_on_the_engine_its_files_are_read_by(roles, engine):
    from myrmidon.core.mandate import Stage
    from myrmidon.knowledge.methods import running_adapter

    stage = Stage(name="supplied", kind="task", regime="qmmm" if "cpmd_input" in roles
                  else "mm", seed={"files": [{"source": r, "destination": r, "role": r}
                                             for r in roles]})
    assert running_adapter(stage).name == engine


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
