import json
from pathlib import Path

import pytest

from myrmidon.engines.mimic.cpmd_input import parse_cpmd
from myrmidon.engines.mimic.partition_record import pp_facts
from myrmidon.engines.mimic.pp_runtime import (
    check_dependencies,
    launch_lookup,
    prepared_potentials,
)

FIXTURES = Path(__file__).parents[3] / "fixtures"


def record_potentials(ctx, inp):
    """Prepare recorded engine species against the test's exact header library."""
    pp = prepared_potentials(ctx, parse_cpmd(inp.read_text()), inp.parent)
    assert not pp.unread
    record = {"written_by": "inputset_apply", "inputset": "cpmd_qmmm",
              **pp_facts(pp.value, 0)}
    inp.with_name(inp.name + ".myrmidon.json").write_text(json.dumps(record))
    return record


@pytest.fixture
def prepared(ws_ctx, pp_potentials, monkeypatch):
    directory = ws_ctx.workspace.stage("qm")
    library = directory / "library"
    library.mkdir()
    for path in pp_potentials.iterdir():
        if path.is_file():
            (library / path.name).write_bytes(path.read_bytes())
    monkeypatch.setenv("PP_LIBRARY_PATH", str(library))
    inp = directory / "run.inp"
    inp.write_bytes((FIXTURES / "mimicpy/prepqm_acetone.inp").read_bytes())
    record = record_potentials(ws_ctx, inp)
    return inp, library, record


def _mutate_prepared(case, inp, library, record, monkeypatch):
    name = record["pseudopotentials"][0]["name"]
    if case == "missing":
        (library / name).unlink()
    elif case == "changed":
        with (library / name).open("ab") as stream:
            stream.write(b"\n")
    elif case == "shadowed":
        shadow = library.parent / "shadow"
        shadow.mkdir()
        for path in library.iterdir():
            (shadow / path.name).write_bytes(path.read_bytes())
        monkeypatch.setenv("CPMD_PP_LIBRARY_PATH", str(shadow))
    elif case == "count":
        record["pseudopotentials"][0]["count"] += 1
    elif case == "header":
        record["pseudopotentials"][0]["metadata"]["valence"] += 1
    elif case == "absent_record":
        record.clear()
    inp.with_name(inp.name + ".myrmidon.json").write_text(json.dumps(record))


@pytest.mark.parametrize("case", ["missing", "changed", "shadowed", "count", "header",
                                 "absent_record"])
def test_generated_submission_rechecks_pseudopotential_identity(
        ws_ctx, prepared, monkeypatch, case):
    inp, library, record = prepared
    assert not check_dependencies(ws_ctx, inp).findings
    _mutate_prepared(case, inp, library, record, monkeypatch)
    checked = check_dependencies(ws_ctx, inp)
    assert "PP_DEPENDENCY_REPREPARE" in {f.id for f in checked.findings}
    assert checked.findings[-1].details["library"]


def test_preparation_local_file_is_not_a_dependency_in_the_new_run(ws_ctx, prepared):
    inp, library, record = prepared
    name = record["pseudopotentials"][0]["name"]
    (inp.parent / name).write_bytes((library / name).read_bytes())
    (library / name).unlink()
    record_potentials(ws_ctx, inp)
    run = ws_ctx.workspace.run_dir(inp.parent, "launch")
    checked = check_dependencies(ws_ctx, inp, run)
    assert "PP_DEPENDENCY_REPREPARE" in {f.id for f in checked.findings}
    assert any(u.details.get("section") == "pseudopotential" for u in checked.findings)


def test_selected_library_does_not_fall_through_to_lower_priority(ws_ctx, prepared, monkeypatch):
    inp, library, _ = prepared
    chosen = library.parent / "empty"
    chosen.mkdir()
    monkeypatch.setenv("CPMD_PP_LIBRARY_PATH", str(chosen))
    checked = check_dependencies(ws_ctx, inp)
    assert checked.lookup.library == chosen
    assert all(row["metadata"] is None for row in checked.counts["species"])
    assert "PP_DEPENDENCY_REPREPARE" in {f.id for f in checked.findings}


def test_configured_script_unsets_stale_interactive_library(ws_ctx, prepared, monkeypatch):
    inp, library, _ = prepared
    script = inp.parent / "engines.sh"
    script.write_text('unset CPMD_PP_LIBRARY_PATH\nexport PP_LIBRARY_PATH="' + str(library) + '"\n')
    ws_ctx.config.env_script = script
    monkeypatch.setenv("CPMD_PP_LIBRARY_PATH", str(library.parent / "stale"))
    assert not check_dependencies(ws_ctx, inp).findings
    ws_ctx.config.env_script = inp.parent / "missing.sh"
    assert launch_lookup(ws_ctx, inp.parent, argv_library="/explicit").value.library == Path(
        "/explicit")


def _construction_refusal(ws_ctx, inp):
    from types import SimpleNamespace

    from myrmidon.core.tool import CALL_CHECKS, Refused
    from myrmidon.engines.mimic.job import build_job
    from myrmidon.engines.registry import Layout
    from myrmidon.execution.backend import Resources

    token = CALL_CHECKS.set("judged")
    try:
        with pytest.raises(Refused) as error:
            build_job(ws_ctx, SimpleNamespace(name="run", kind="single_point_calculation",
                                              scan=None),
                      {"cpmd_input": inp, "tpr": inp.parent / "run.tpr"}, Layout(1, 1, 1),
                      SimpleNamespace(continue_run=False, snapshot=None, resources=Resources))
    finally:
        CALL_CHECKS.reset(token)
    assert error.value.findings[0].id == "PP_DEPENDENCY_REPREPARE"
    assert any(f.id == "READER_DATA_UNREAD" for f in error.value.findings)


def test_construction_refuses_changed_pp_even_after_the_gate_is_judged(ws_ctx, prepared):
    inp, library, record = prepared
    assert not check_dependencies(ws_ctx, inp).findings
    (library / record["pseudopotentials"][0]["name"]).unlink()
    _construction_refusal(ws_ctx, inp)


def test_construction_refuses_malformed_sidecar_before_alignment(ws_ctx, prepared):
    inp, _, _ = prepared
    assert not check_dependencies(ws_ctx, inp).findings
    inp.with_name(inp.name + ".myrmidon.json").write_text("{")
    _construction_refusal(ws_ctx, inp)


@pytest.mark.parametrize("script_body,code", [
    ("exit 1\n", "PP_RUNTIME_CONTEXT_UNREAD"),
    ("unset CPMD_PP_LIBRARY_PATH PP_LIBRARY_PATH\n", "PP_RUNTIME_LIBRARY_REQUIRED"),
    ("unset CPMD_PP_LIBRARY_PATH\nexport PP_LIBRARY_PATH=relative\n",
     "PP_RUNTIME_LIBRARY_REQUIRED"),
])
def test_unavailable_launch_context_has_a_blocking_primary_cause(ws_ctx, prepared,
                                                               script_body, code):
    from myrmidon.core.tool import Refused
    from myrmidon.engines.mimic.pp_runtime import checked_launch

    inp, _, _ = prepared
    script = inp.parent / "engines.sh"
    script.write_text(script_body)
    ws_ctx.config.env_script = script
    with pytest.raises(Refused) as error:
        checked_launch(ws_ctx, inp, inp.parent)
    assert error.value.findings[0].id == code


@pytest.mark.parametrize("text", ["{", "[]"])
def test_unread_dependency_record_retains_its_sidecar_source(ws_ctx, prepared, text):
    inp, _, _ = prepared
    sidecar = inp.with_name(inp.name + ".myrmidon.json")
    sidecar.write_text(text)
    findings = check_dependencies(ws_ctx, inp).findings
    unread = next(f for f in findings if f.id == "READER_DATA_UNREAD")
    assert (unread.details["file"], unread.details["first_row"]) == (str(sidecar), text)
    assert "PP_DEPENDENCY_REPREPARE" in {f.id for f in findings}


def test_missing_species_findings_use_exact_unread_evidence_only(ws_ctx, prepared):
    from myrmidon.engines.mimic.partition_validation import missing_pp_findings

    inp, library, record = prepared
    missing, invalid = [row["name"] for row in record["pseudopotentials"][:2]]
    (library / missing).unlink()
    (library / invalid).write_text("invalid header")
    reading = prepared_potentials(ws_ctx, parse_cpmd(inp.read_text()), inp.parent)
    findings = missing_pp_findings(reading)
    assert len(reading.unread) == 2
    assert len(findings) == 1
    assert findings[0].id == "QM_ELEMENT_NOT_COVERED"
    assert findings[0].details["species"] == missing
    assert str(library / missing) in findings[0].details["searched"]
