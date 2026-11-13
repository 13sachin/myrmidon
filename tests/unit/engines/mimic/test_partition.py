"""prepqm's output read as what stopped it (tests/fixtures/mimicpy/README.md)."""

from pathlib import Path

from myrmidon.engines.mimic.partition import mimicpy_error

MIMICPY = Path(__file__).parents[3] / "fixtures" / "mimicpy"


def test_mimicpys_error_is_the_last_line_it_printed_without_its_prompt():
    said = mimicpy_error((MIMICPY / "prepqm_sel_bad_comparison.out").read_text(),
                         (MIMICPY / "prepqm_sel_bad_comparison.err").read_text(), "exit 1")
    assert said == "'=>' is not a valid logical operator"
