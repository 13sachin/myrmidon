"""One method card supplies lookup and proposal evidence."""

import pytest
import yaml

from myrmidon.knowledge.applicability import LibrarySpecies
from myrmidon.knowledge.context import knowledge_exists, method_context
from myrmidon.knowledge.stage import MethodSpec, MethodStore, TemplateStore


@pytest.fixture
def method():
    return MethodSpec(id="light", title="Light-element method", kind="qm", elements=["H", "C"],
                      parameters={"cutoff_ry": {"value": 70, "source": 0}},
                      sources=[{"kind": "in_house", "text": "recorded check",
                                "evidence": ["ev-1"]}])


def test_a_method_in_a_project_layer_appears_in_the_context(tmp_path, method):
    folder = tmp_path / "methods"
    folder.mkdir()
    (folder / "light.yaml").write_text(yaml.safe_dump(method.model_dump(mode="json")))
    store = MethodStore(path=folder, builtin_path=tmp_path / "empty")
    card = method_context(store.all())
    assert [m.id for m in card.methods] == ["light"]


def test_a_value_with_no_validation_stated_is_shown_as_not_stated(method):
    card = method_context([method])
    assert card.methods[0].values["cutoff_ry"].validated_on == "not stated"


def test_an_incompatible_element_survives_the_compact_card(method):
    card = method_context([method], elements={"Cl": 1})
    assert card.methods[0].fit.elements == ["Cl"]
    assert "Cl" in card.compact()


def test_a_covered_reference_region_has_a_compact_card(method):
    card = method_context([method], elements={"H": 2, "C": 1},
                          libraries={"light": LibrarySpecies(elements={"H", "C"})})
    assert len(card.compact()) < 600


@pytest.mark.parametrize("reference,expected", [
    ("method:light@v1", True), ("method:light@v2", False),
    ("method:light@v1#cutoff_ry", True), ("method:light@v1#absent", False),
    ("method:absent@v1", False), ("method:light", False),
])
def test_knowledge_references_name_loaded_versions_and_parameters(
        tmp_path, method, reference, expected):
    folder = tmp_path / "methods"
    folder.mkdir()
    (folder / "light.yaml").write_text(yaml.safe_dump(method.model_dump(mode="json")))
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
    from myrmidon.knowledge.context import region_elements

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
    from myrmidon.knowledge.protocols import ProtocolStore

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
    from myrmidon.knowledge.protocols import ProtocolStore

    method = MethodStore.builtin().get("blyp_mt")
    protocol = ProtocolStore.builtin().get("mimic_qmmm_solvated_solute")
    card = method_context([method], protocol)
    approval = "\n".join(card.approval_lines())
    source = method.sources[method.parameters["cutoff_ry"].source]
    assert source.locator in approval


def test_approval_exposes_the_protocol_stage_basis():
    from myrmidon.knowledge.protocols import ProtocolStore

    protocol = ProtocolStore.builtin().get("mimic_qmmm_solvated_solute")
    approval = "\n".join(method_context([], protocol).approval_lines())
    assert protocol.stage_basis["production"].rationale in approval
