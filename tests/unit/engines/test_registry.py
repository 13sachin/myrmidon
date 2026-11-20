"""Adapter declarations describe renderers."""

from pathlib import Path

import pytest


def test_rendered_files_follow_the_registered_adapters(monkeypatch):
    from myrmidon.engines import registry

    extra = registry.EngineAdapter(name="extra", renders={"extra_input": ("extra_kind", ".ext")})
    monkeypatch.setattr(registry, "adapters", lambda: (extra,))
    assert registry.rendered_files() == {"extra_input": ("extra_kind", ".ext")}



def test_a_renderer_resolves_to_its_declaring_adapter(monkeypatch):
    from myrmidon.engines import registry

    extra = registry.EngineAdapter(name="extra", renders={"extra_input": ("extra_kind", ".ext")})
    monkeypatch.setattr(registry, "adapters", lambda: (extra,))
    assert registry.adapter_rendering("extra_input") is extra


# (a renderer, two values it renders, keyed as an input set keys them)
RENDERED = [("mdp", {"nsteps": "5000", "Ref-T": "300"}),
            ("cpmd_inp", {"&CPMD/MAXSTEP": "100", "&SYSTEM/CUTOFF": "70."})]


@pytest.mark.parametrize("renders,values", RENDERED)
def test_a_rendered_file_reads_back_as_the_values_it_was_rendered_from(tmp_path, renders,
                                                                       values):
    from myrmidon.engines.registry import adapter_rendering

    engine = adapter_rendering(renders)
    path = tmp_path / "input"
    path.write_text(engine.render(values, {}, []))
    assert ({engine.key_form(k): v for k, v in engine.read_values(path).items()}
            == {engine.key_form(k): v for k, v in values.items()})


def test_a_renderer_is_found_by_its_files_suffix():
    from myrmidon.engines.registry import renderer_of

    assert (renderer_of(Path("x.mdp")), renderer_of(Path("x.inp"))) == ("mdp", "cpmd_inp")


def test_a_suffix_no_engine_renders_has_no_renderer():
    from myrmidon.engines.registry import renderer_of

    assert renderer_of(Path("x.txt")) is None
