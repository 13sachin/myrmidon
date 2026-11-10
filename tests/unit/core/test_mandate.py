from myrmidon.core.mandate import Mandate

#: a mandate of schema 1, as the harness wrote it
SCHEMA_1 = {"schema": 1, "question": "q",
            "system": {"description": "", "files": [
                {"path": "01_input/topol.top", "kind": "topology", "sha256": "a" * 64}]},
            "method": {"protocol": "", "stages": ["minimise", "NPT 200 ps"]},
            "decisions": {"yours": [{"said": "300 K", "target": "gromacs.npt",
                                     "keys": {"ref_t": 300}}], "proposed": []},
            "deliverables": [{"name": "density", "tool": "observable_measure", "over": "npt"}],
            "cost": {"estimate_core_h": 1.0, "ceiling_core_h": 10.0},
            "recovery": {"reruns": 1, "model_fixes": 2, "deadline_h": None},
            "status": "ready", "questions": [], "revision": 1, "reason": ""}


def test_a_schema_1_mandates_stages_are_read_as_its_words():
    mandate = Mandate.model_validate({**SCHEMA_1, "digest": "d"})
    assert mandate.method.described == ["minimise", "NPT 200 ps"]


def test_a_schema_1_mandate_hashes_as_it_was_written():
    assert Mandate.model_validate({**SCHEMA_1, "digest": "d"}).body() == SCHEMA_1
