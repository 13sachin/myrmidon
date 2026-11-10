import pytest

from myrmidon.engines.mimic.cpmd_input import keyword_value

SECTIONS = {"CPMD": [" TEMPERATURE RAMP", "  500. 300. 30.", " MAXSTEP", "  1000"]}


# (a keyword, the value its line carries): a keyword is read by its whole words
@pytest.mark.parametrize("keyword,value", [("&CPMD/TEMPERATURE RAMP", "500. 300. 30."),
                                           ("&CPMD/TEMPERATURE", None),
                                           ("&CPMD/MAXSTEP", "1000")])
def test_a_cpmd_keyword_is_read_by_its_whole_words(keyword, value):
    assert keyword_value(SECTIONS, keyword) == value
