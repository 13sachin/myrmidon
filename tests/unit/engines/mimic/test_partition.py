"""prepqm's output read as what stopped it (tests/fixtures/mimicpy/README.md)."""

from itertools import groupby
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


FIXTURES = Path(__file__).parents[3] / "fixtures"
INSERTION_CODED = [("183", "1"), ("184A", "2"), ("184", "3")]


# (the topology; each renumbered residue's number before and after, in atom order: none
# when every residue number is an integer and the topology is read as given)
@pytest.mark.parametrize("source, numbered", [
    ("mimic_topology/processed_Protein_chain_A.itp", INSERTION_CODED),
    ("mimic_topology/two_chains.top", INSERTION_CODED * 2),
    ("mimic_topology/waters.top", INSERTION_CODED),
    ("acetone/acetone.itp", []),
], ids=["insertion_code_beside_its_neighbour", "one_number_in_two_chains", "repeated_waters",
        "all_integer"])
def test_prepqm_reads_a_topology_numbered_by_residue_in_atom_order(source, numbered):
    from myrmidon.engines.mimic.partition import changed_beyond_residues, residue_numbered

    text = (FIXTURES / source).read_text()
    derived = residue_numbered(text)
    assert (derived is None) == (not numbered)
    rows = [(was.partition(";"), now.partition(";")) for was, now in
            zip(text.split("\n"), (derived or text).split("\n"), strict=True) if was != now]
    fields = [(was[0].split(), now[0].split()) for was, now in rows]
    assert [was[2] for was, now in rows] == [now[2] for was, now in rows]
    assert [a[:2] + a[3:] for a, _ in fields] == [b[:2] + b[3:] for _, b in fields]
    assert [key for key, _ in groupby((a[2], b[2]) for a, b in fields)] == numbered
    assert changed_beyond_residues(text, derived or text) == []
