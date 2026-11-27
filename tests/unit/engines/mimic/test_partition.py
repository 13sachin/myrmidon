"""prepqm's output read as what stopped it (tests/fixtures/mimicpy/README.md)."""

from pathlib import Path

import pytest

from myrmidon.engines.mimic.partition import mimicpy_error

MIMICPY = Path(__file__).parents[3] / "fixtures" / "mimicpy"


def test_mimicpys_error_is_the_last_line_it_printed_without_its_prompt():
    said = mimicpy_error((MIMICPY / "prepqm_sel_bad_comparison.out").read_text(),
                         (MIMICPY / "prepqm_sel_bad_comparison.err").read_text(), "exit 1")
    assert said == "'=>' is not a valid logical operator"


def test_partition_chemistry_reader_retains_invalid_json_and_root(tmp_path):
    from myrmidon.engines.mimic.partition import _read_chemistry

    path = tmp_path / "region.json"
    for text in ("{", "[]"):
        path.write_text(text)
        reading = _read_chemistry(path)
        assert reading.value == {}
        assert reading.unread[0].section == "region chemistry"
        assert reading.unread[0].first_row == text
    path.unlink()
    assert _read_chemistry(path).unread


def test_partition_chemistry_empty_record_is_readable(tmp_path):
    from myrmidon.engines.mimic.partition import _read_chemistry

    path = tmp_path / "region.json"
    path.write_text("{}")
    reading = _read_chemistry(path)
    assert reading.value == {} and not reading.unread


def test_partition_surfaces_the_manifest_element_comparison(ws_ctx, engine, monkeypatch):
    from dataclasses import replace

    from tests.conftest import prepqm_answers

    from myrmidon.analysis.tools_qm_region import QMRegionParams
    from myrmidon.core.manifest import Component, Manifest, TemplateAtom
    from myrmidon.engines.mimic import partition

    manifest = Manifest(templates={"M": [
        TemplateAtom(name="A", resname="M", resnr=1, atom_type="c", element="N")]},
        components=[Component(id="M#1", molecule="M", kind="ligand", index=1,
                              start=1, atoms_per_copy=1)], n_atoms=1)
    monkeypatch.setattr(partition, "system_manifest", lambda *args, **kwargs: manifest)
    prepqm_answers(engine, "act")
    (ws_ctx.workspace.root / "topol.top").write_text("topology input")
    (ws_ctx.workspace.root / "conf.gro").write_text("structure input")
    params = QMRegionParams(topology="topol.top", coords="conf.gro",
                            selections=["add id is 1"], padding_nm=0.4)
    result = partition.partition_qm(replace(ws_ctx, process=engine), params)
    assert "QM_ELEMENT_GUESS_DIFFERS" in {f.id for f in result.findings}


@pytest.mark.parametrize("native_only", [False, True])
def test_native_selection_does_not_suppress_generated_partition(ws_ctx, native_only):
    from myrmidon.core.mandate import Mandate
    from myrmidon.engines.mimic.partition import prepare_partition

    ws = ws_ctx.workspace
    (ws.root / "coords.gro").write_text("partition-request coordinate input")
    mandate = Mandate(question="q", system={"files": [{"path": "selection.json",
        "kind": "qm_selection", "native_only": native_only}]}, method={"stages": [{
            "name": "generated", "kind": "minimize", "regime": "qmmm", "steps": 10,
            "qm_region": {"components": ["solute"], "charge": 0}}]})
    planned = prepare_partition(ws_ctx, mandate, mandate.method.stages[0], "coords.gro",
                                "topology.top", lambda names: ["add id is 1"])
    assert (planned is not None) is native_only
