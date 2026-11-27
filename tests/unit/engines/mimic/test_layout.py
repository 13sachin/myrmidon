from myrmidon.engines.mimic.layout import resolve_layout


def test_coupled_layout_keeps_unread_cell_and_cutoff():
    result = resolve_layout(8, {"cell_bohr": "invalid", "cutoff_ry": "invalid"})
    assert {f.details["section"] for f in result.findings} == {"cell_bohr", "cutoff_ry"}



def test_native_layout_retains_optional_facts_and_reports_unverified_mesh(tmp_path):
    from myrmidon.core.mandate import Stage
    from myrmidon.engines.mimic.layout import layout_facts

    path = tmp_path / "input.inp"
    path.write_text("&SYSTEM\nCUTOFF\n70\nCELL\nunknown cell semantics\n&END\n")
    stage = Stage(name="native", kind="native", native={"engine": "cpmd", "files": [
        {"source": "a", "destination": "a", "role": "companion"}]})
    facts = layout_facts({"cpmd_input": path}, stage)
    assert facts.value == {"cutoff_ry": 70}
    assert {row.section for row in facts.unread} == {"native layout coverage"}
    assert all(f.severity == "info" for f in facts.findings(str(path)))
    assert resolve_layout(2, facts.value).cores == 2
