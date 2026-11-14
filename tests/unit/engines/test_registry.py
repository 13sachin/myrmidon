"""Adapter declarations describe renderers."""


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
