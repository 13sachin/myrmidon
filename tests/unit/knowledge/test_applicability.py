"""Method coverage and installed species determine a three-valued fit."""

import pytest

from myrmidon.knowledge.applicability import LibrarySpecies, method_fit
from myrmidon.knowledge.stage import MethodSpec


@pytest.fixture
def method():
    return MethodSpec(id="light", title="light elements", kind="qm", elements=["H", "C", "N"],
                      sources=[{"text": "test", "kind": "in_house", "evidence": ["ev-1"]}])


def test_a_method_covering_every_element_is_compatible(method):
    fit = method_fit(method, {"H": 2, "C": 1}, LibrarySpecies(elements={"H", "C", "N"}))
    assert fit.verdict == "compatible"


def test_an_element_the_method_lacks_is_incompatible_and_named(method):
    fit = method_fit(method, {"C": 1, "Cl": 1}, LibrarySpecies(elements=None))
    assert (fit.verdict, fit.elements) == ("incompatible", ["Cl"])


def test_unknown_elements_give_an_unknown_fit(method):
    assert method_fit(method, None, LibrarySpecies(elements={"H", "C"})).verdict == "unknown"


def test_no_configured_library_gives_an_unknown_fit(method):
    assert method_fit(method, {"H": 2}, LibrarySpecies(elements=None)).verdict == "unknown"


def test_a_missing_library_species_is_incompatible_and_named(method):
    fit = method_fit(method, {"H": 2, "N": 1}, LibrarySpecies(elements={"H", "C"}))
    assert (fit.verdict, fit.elements) == ("incompatible", ["N"])


def test_an_empty_region_has_unknown_coverage(method):
    assert method_fit(method, {}, LibrarySpecies(elements={"H", "C"})).verdict == "unknown"
