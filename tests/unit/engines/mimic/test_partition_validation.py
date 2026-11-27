from pathlib import Path

import pytest

from myrmidon.engines.mimic.partition_validation import mimicpy_error

MIMICPY = Path(__file__).parents[3] / "fixtures" / "mimicpy"


def test_mimicpys_error_is_the_last_line_it_printed_without_its_prompt():
    said = mimicpy_error((MIMICPY / "prepqm_sel_bad_comparison.out").read_text(),
                         (MIMICPY / "prepqm_sel_bad_comparison.err").read_text(), "exit 1")
    assert said == "'=>' is not a valid logical operator"


# (what the view prepqm reads changed of the system, the commands; the refusal, None when the
# commands read as written)
@pytest.mark.parametrize("changed, selections, code", [
    (("resnr",), ["add resid is 195"], "QM_SELECTION_RESIDUE_RENUMBERED"),
    (("resnr",), ["add resname is SER and RESID is 195"], "QM_SELECTION_RESIDUE_RENUMBERED"),
    (("resnr",), ["add id >= 2970 and id <= 2980", "add resname is ACT"], None),
    ((), ["add resid is 195"], None),
], ids=["renumbered_resid", "renumbered_any_case", "renumbered_ids_and_names", "as_given"])
def test_residue_numbers_are_refused_only_on_a_renumbered_view(changed, selections, code):
    from myrmidon.engines.mimic.partition_validation import renumbered_findings
    from myrmidon.engines.mimic.view import MimicView
    from myrmidon.engines.qm import PartitionRequest

    view = MimicView(Path("system.top"), Path("view/system.top"), Path("view/view.json"),
                     changed=changed)
    found = renumbered_findings(PartitionRequest("system.top", "conf.gro", .4,
                                                 selections=selections), view)
    assert [f.id for f in found] == ([code] if code else [])
