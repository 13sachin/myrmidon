from myrmidon.engines.mimic.layout import resolve_layout


def test_a_compiled_seeds_layout_retains_optional_facts_and_reports_unverified_mesh(tmp_path):
    from myrmidon.core.simulation import Stage
    from myrmidon.engines.mimic.layout import layout_facts

    path = tmp_path / "input.inp"
    path.write_text("&SYSTEM\nCUTOFF\n70\nCELL\nunknown cell semantics\n&END\n")
    stage = Stage(name="supplied", kind="task", regime="qmmm", seed={"files": [
        {"source": "a", "destination": "a", "role": "cpmd_input"},
        {"source": "b", "destination": "b", "role": "tpr"}]})
    facts = layout_facts({"cpmd_input": path}, stage)
    assert facts.value == {"cutoff_ry": 70}
    assert {row.section for row in facts.unread} == {"supplied layout coverage"}
    assert all(f.severity == "info" for f in facts.findings(str(path)))
    assert resolve_layout(2, facts.value).cores == 2
