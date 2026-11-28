"""prepqm's output read as what stopped it (tests/fixtures/mimicpy/README.md)."""

import pytest


def test_partition_surfaces_the_manifest_element_comparison(ws_ctx, engine, monkeypatch):
    from dataclasses import replace

    from tests.conftest import prepqm_answers

    from myrmidon.core.manifest import Component, Manifest, TemplateAtom
    from myrmidon.engines.mimic import partition
    from myrmidon.execution.tools_qm_region import QMRegionParams

    manifest = Manifest(templates={"M": [
        TemplateAtom(name="A", resname="M", resnr=1, atom_type="c", element="N")]},
        components=[Component(id="M#1", molecule="M", kind="ligand", index=1,
                              start=1, atoms_per_copy=1)], n_atoms=1)
    from myrmidon.engines.mimic import partition_record

    monkeypatch.setattr(partition_record, "system_manifest", lambda *args, **kwargs: manifest)
    prepqm_answers(engine, "act")
    (ws_ctx.workspace.root / "topol.top").write_text("topology input")
    (ws_ctx.workspace.root / "conf.gro").write_text("structure input")
    params = QMRegionParams(topology="topol.top", coords="conf.gro",
                            selections=["add id is 1"], padding_nm=0.4)
    from myrmidon.engines.qm import QMSelection

    result = partition.partition_qm(replace(ws_ctx, process=engine), params.request(QMSelection()))
    assert "QM_ELEMENT_GUESS_DIFFERS" in {f.id for f in result.findings}


@pytest.fixture(params=[("missing", "act_bound", 3), ("no_library", "act_bound", 3),
                       ("unread", "act", 0)])
def unavailable_potentials(request, monkeypatch, tmp_path, pp_potentials):
    import shutil

    case, recorded, missing_count = request.param
    if case == "no_library":
        monkeypatch.delenv("PP_LIBRARY_PATH")
    if case == "unread":
        library = tmp_path / "potentials"
        shutil.copytree(pp_potentials, library)
        (library / "C_MT_BLYP.psp").write_text("unsupported header")
        monkeypatch.setenv("PP_LIBRARY_PATH", str(library))
    command = "add-bound resname is ACT" if recorded == "act_bound" else "add resname is ACT"
    return recorded, missing_count, command


def test_recorded_output_refuses_unavailable_potentials(ws_ctx, unavailable_potentials):
    from tests.conftest import _study_before_selecting, prepqm_answers

    from myrmidon.engines.mimic.partition import partition_qm
    from myrmidon.execution.tools_qm_region import QMRegionParams

    recorded, missing_count, command = unavailable_potentials
    _study_before_selecting(ws_ctx, [])
    prepqm_answers(ws_ctx.process, recorded)
    from myrmidon.engines.qm import QMSelection

    result = partition_qm(ws_ctx, QMRegionParams(
        topology="01_input/acetone_equilibrated.top",
        coords="01_input/acetone_equilibrated.gro",
        selections=[command], padding_nm=0.4).request(QMSelection()))
    assert not result.ok
    missing = [f.message for f in result.findings if f.id == "QM_ELEMENT_NOT_COVERED"]
    assert "QM_PSEUDOPOTENTIAL_UNREAD" in {f.id for f in result.findings}
    unread = [f for f in result.findings if f.id == "READER_DATA_UNREAD"]
    assert unread
    assert len(missing) == missing_count
    assert any("C_MT_BLYP" in f.message for f in unread)
    assert {a.role for a in result.artifacts} >= {"cpmd_input", "index", "provenance"}


def test_unread_boundary_graph_refuses_even_in_judged_mode(ws_ctx, monkeypatch):
    from pathlib import Path
    from types import SimpleNamespace

    import pytest
    from tests.conftest import complex_manifest

    from myrmidon.core.mandate import QMBoundary
    from myrmidon.core.tool import CALL_CHECKS, Refused
    from myrmidon.engines.mimic import partition
    from myrmidon.engines.mimic.view import MimicView
    from myrmidon.engines.qm import PartitionRequest, QMSelection
    from myrmidon.engines.reading import Reading

    unread = Reading(None)
    unread.skip("bonds", "2 5 99", "unsupported connectivity function")
    partner = SimpleNamespace(topology_graph=lambda *args: unread)
    monkeypatch.setattr(partition, "adapter", lambda name: SimpleNamespace(partner=partner))
    request = PartitionRequest("top", "gro", .4, boundaries=[QMBoundary(
        core={"of": "protein", "name": "CB"}, cap={"of": "protein", "name": "CA"})],
        resolution=QMSelection(manifest=complex_manifest()))
    token = CALL_CHECKS.set("judged")
    try:
        with pytest.raises(Refused) as caught:
            partition._boundary_request(ws_ctx, request,
                MimicView(Path("top"), Path("top"), Path("view.json")), Path("gro"))
    finally:
        CALL_CHECKS.reset(token)
    assert [f.id for f in caught.value.findings] == ["QM_BOUNDARY_UNVERIFIED", "READER_DATA_UNREAD"]
    assert caught.value.findings[1].details == {
        "file": "top", "section": "bonds", "count": 1, "first_row": "2 5 99",
        "reason": "unsupported connectivity function"}


def test_raw_residue_numbers_are_refused_on_a_renumbered_view(ws_ctx, engine, monkeypatch):
    """A raw residue number on a view numbered anew stops before prepqm reads it."""
    from dataclasses import replace
    from pathlib import Path

    import pytest

    from myrmidon.core.tool import Refused
    from myrmidon.engines.mimic import partition
    from myrmidon.engines.mimic.view import MimicView
    from myrmidon.engines.qm import PartitionRequest

    monkeypatch.setattr(partition, "system_view", lambda ctx, files: MimicView(
        Path(files["topology"]), Path(files["topology"]), Path("view.json"),
        changed=("resnr",)))
    (ws_ctx.workspace.root / "topol.top").write_text("topology input")
    (ws_ctx.workspace.root / "conf.gro").write_text("structure input")
    with pytest.raises(Refused) as caught:
        partition.partition_qm(replace(ws_ctx, process=engine), PartitionRequest(
            "topol.top", "conf.gro", .4, selections=["add resid is 195"]))
    assert ([f.id for f in caught.value.findings], engine.argv("mimicpy", "prepqm")) == (
        ["QM_SELECTION_RESIDUE_RENUMBERED"], [])


def test_a_species_prepqm_wrote_that_the_table_names_nowhere_is_refused(ws_ctx):
    """prepqm writes its own {El}_MT_BLYP.psp at LMAX S for an element its table lacks: the
    recorded output without a table, given the preset's table, names files the table does not."""
    from tests.conftest import _study_before_selecting, prepqm_answers

    from myrmidon.core.mandate import Mandate
    from myrmidon.engines.mimic.partition import partition_qm
    from myrmidon.engines.mimic.pseudopotentials import pp_table, qm_values
    from myrmidon.engines.qm import QMSelection
    from myrmidon.execution.tools_qm_region import QMRegionParams

    _study_before_selecting(ws_ctx, [])
    table = ws_ctx.workspace.root / "pp_info.dat"
    table.write_text(pp_table(qm_values(Mandate.model_validate({
        "question": "q", "system": {"hamiltonian": {"qm": {"method": "blyp_mt"}}}}))))
    prepqm_answers(ws_ctx.process, "act")
    result = partition_qm(ws_ctx, QMRegionParams(
        topology="01_input/acetone_equilibrated.top", coords="01_input/acetone_equilibrated.gro",
        selections=["add resname is ACT"], padding_nm=0.4,
        pp_info=ws_ctx.workspace.relpath(table)).request(QMSelection()))
    assert sorted(f.details["species"] for f in result.findings
                  if f.id == "QM_PP_SPECIES_UNCHOSEN") == [
        "C_MT_BLYP.psp", "H_MT_BLYP.psp", "O_MT_BLYP.psp"]
