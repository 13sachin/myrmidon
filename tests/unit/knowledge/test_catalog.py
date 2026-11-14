"""Key spelling belongs to catalog syntax, independently of the engine name."""

import pytest
import yaml
from pydantic import TypeAdapter, ValidationError

from myrmidon.knowledge import catalog


@pytest.fixture
def sectioned():
    return catalog.Catalog(engine="unlisted", version="1", sources=[],
                           key_syntax="sectioned", keys={
        "CONTROL/TEMPERATURE": catalog.EngineKey(
            name="TEMPERATURE", section="CONTROL", aliases=["THERMAL TARGET"]),
        "CONTROL/TIMESTEP IONS": catalog.EngineKey(name="TIMESTEP IONS", section="CONTROL"),
    })


@pytest.mark.parametrize("spelling", ["&control/temperature ramp", "CONTROL/TARGET THERMAL"])
def test_sectioned_key_identity_is_canonical(sectioned, spelling):
    assert sectioned.identity(spelling) == "CONTROL/TEMPERATURE"


def test_sectioned_parser_recognises_keyword_word_order(sectioned):
    assert sectioned.parse("&control/ions timestep") is sectioned.keys["CONTROL/TIMESTEP IONS"]


@pytest.mark.parametrize("spelling", ["&OTHER/TEMPERATURE", "&CONTROL/UNKNOWN"])
def test_sectioned_parser_rejects_unknown_keys(sectioned, spelling):
    assert sectioned.parse(spelling) is None


@pytest.mark.parametrize("spelling,valid", [("CONTROL/TEMPERATURE", False),
                                            ("&CONTROL/TEMPERATURE", True)])
def test_written_sectioned_key_requires_section_marker(sectioned, spelling, valid):
    assert (sectioned.parse(spelling, written=True) is not None) is valid


@pytest.fixture
def flat():
    return catalog.Catalog(engine="unlisted", version="1", sources=[], key_syntax="flat",
                           keys={"time_step": catalog.EngineKey(name="time-step")})


@pytest.mark.parametrize("spelling,identity", [(" TIME-STEP ", "time_step"),
                                               (" Unknown-Key ", "unknown_key")])
def test_flat_key_identity_normalises_spelling(flat, spelling, identity):
    assert flat.identity(spelling) == identity


@pytest.mark.parametrize("spelling,written", [(" TIME-STEP ", False), ("time_step", True)])
def test_flat_parser_accepts_key_spellings(flat, spelling, written):
    assert flat.parse(spelling, written=written) is flat.keys["time_step"]


def test_flat_parser_rejects_an_unknown_key(flat):
    assert flat.parse("unknown") is None


@pytest.fixture
def added_catalog(tmp_path, monkeypatch):
    monkeypatch.setattr(catalog, "CATALOG_DIR", tmp_path)
    (tmp_path / "new-engine-1.2.yaml").write_text(yaml.safe_dump({
        "engine": "new-engine", "version": "1.2", "key_syntax": "flat", "sources": [],
        "keys": {"steps": {"name": "steps"}},
    }))
    catalog.load.cache_clear()
    yield
    catalog.load.cache_clear()


def test_a_catalog_for_an_engine_no_code_names_loads(added_catalog):
    loaded = catalog.load("new-engine")
    assert loaded.version == "1.2"
    assert loaded.parse("STEPS").name == "steps"


def test_engine_validation_accepts_an_added_catalog(added_catalog):
    assert TypeAdapter(catalog.Engine).validate_python("new-engine") == "new-engine"


def test_engine_validation_rejects_an_absent_catalog(added_catalog):
    with pytest.raises(ValidationError):
        TypeAdapter(catalog.Engine).validate_python("missing")
