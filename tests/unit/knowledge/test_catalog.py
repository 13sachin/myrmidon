"""Key spelling belongs to catalog syntax, independently of the engine name."""

import pytest
import yaml
from pydantic import TypeAdapter, ValidationError

from myrmidon.knowledge import catalog


def test_a_sectioned_catalog_names_a_key_by_section_and_keyword():
    keys = catalog.Catalog(engine="unlisted", version="1", sources=[],
                           key_syntax="sectioned", keys={
        "CONTROL/TEMPERATURE": catalog.EngineKey(
            name="TEMPERATURE", section="CONTROL", aliases=["THERMAL TARGET"]),
        "CONTROL/TIMESTEP IONS": catalog.EngineKey(name="TIMESTEP IONS", section="CONTROL"),
    })
    assert keys.identity("&control/temperature ramp") == "CONTROL/TEMPERATURE"
    assert keys.identity("CONTROL/TARGET THERMAL") == "CONTROL/TEMPERATURE"
    assert keys.parse("&control/ions timestep") is keys.keys["CONTROL/TIMESTEP IONS"]
    assert keys.parse("&OTHER/TEMPERATURE") is None
    assert keys.parse("&CONTROL/UNKNOWN") is None
    assert keys.parse("CONTROL/TEMPERATURE", written=True) is None
    assert keys.parse("&CONTROL/TEMPERATURE", written=True) is not None


def test_a_flat_catalog_names_a_key_in_its_canonical_spelling():
    keys = catalog.Catalog(engine="unlisted", version="1", sources=[], key_syntax="flat",
                           keys={"time_step": catalog.EngineKey(name="time-step")})
    assert keys.identity(" TIME-STEP ") == "time_step"
    assert keys.parse(" TIME-STEP ") is keys.keys["time_step"]
    assert keys.parse("time_step", written=True) is keys.keys["time_step"]
    assert keys.parse("unknown") is None
    assert keys.identity(" Unknown-Key ") == "unknown_key"


def test_a_catalog_for_an_engine_no_code_names_loads(tmp_path, monkeypatch):
    monkeypatch.setattr(catalog, "CATALOG_DIR", tmp_path)
    (tmp_path / "new-engine-1.2.yaml").write_text(yaml.safe_dump({
        "engine": "new-engine", "version": "1.2", "key_syntax": "flat", "sources": [],
        "keys": {"steps": {"name": "steps"}},
    }))
    catalog.load.cache_clear()
    try:
        loaded = catalog.load("new-engine")
        assert loaded.version == "1.2"
        assert loaded.parse("STEPS").name == "steps"
        assert TypeAdapter(catalog.Engine).validate_python("new-engine") == "new-engine"
        with pytest.raises(ValidationError):
            TypeAdapter(catalog.Engine).validate_python("missing")
    finally:
        catalog.load.cache_clear()
