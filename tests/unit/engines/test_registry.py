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


def test_every_engine_check_carries_a_source():
    """A check of what an engine does silently is knowledge a reviewer audits: one id each,
    each says where it was learned, and one learned from a run names a fixture that exists
    with the hash it states."""
    import hashlib
    from pathlib import Path

    from myrmidon.engines.registry import adapters

    checks = [c for a in adapters() for c in a.checks]
    ids = [c.id for c in checks]
    root = Path(__file__).parents[3]
    assert (bool(checks), len(ids) == len(set(ids)), [c.id for c in checks if not c.sources],
            [c.id for c in checks if c.sha256 and hashlib.sha256(
                (root / c.sources[0]).read_bytes()).hexdigest() != c.sha256]) == (
        True, True, [], [])


# (a layout's ranks: its main program's, one partner's, several coupled programs'; threads
# per rank; the cores it books, or None when it states both a partner and several)
@pytest.mark.parametrize("ntasks, partner, coupled, threads, cores", [
    (4, 0, (), 2, 8),
    (4, 2, (), 2, 12),
    (4, 0, (2, 1), 2, 14),
    (4, 2, (1,), 1, None),
])
def test_a_layout_books_every_coupled_programs_ranks(ntasks, partner, coupled, threads,
                                                     cores):
    from contextlib import nullcontext

    from myrmidon.engines.registry import Layout

    with nullcontext() if cores else pytest.raises(ValueError):
        assert Layout(ntasks, threads, partner, coupled_ntasks=coupled).cores == cores
