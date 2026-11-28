"""Adapter declarations describe renderers."""


import pytest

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
