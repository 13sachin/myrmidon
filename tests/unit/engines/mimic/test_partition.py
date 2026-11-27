"""prepqm's output read as what stopped it (tests/fixtures/mimicpy/README.md)."""

import pytest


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


@pytest.fixture(params=[("missing", "act_bound", 3), ("no_library", "act_bound", 0),
                       ("unread", "act", 0)])
def unavailable_potentials(request, monkeypatch, tmp_path, pp_headers):
    import shutil

    case, recorded, missing_count = request.param
    if case == "no_library":
        monkeypatch.delenv("PP_LIBRARY_PATH")
    if case == "unread":
        library = tmp_path / "potentials"
        shutil.copytree(pp_headers, library)
        (library / "C_MT_BLYP.psp").write_text("unsupported header")
        monkeypatch.setenv("PP_LIBRARY_PATH", str(library))
    command = "add-bound resname is ACT" if recorded == "act_bound" else "add resname is ACT"
    return recorded, missing_count, command


def test_recorded_output_refuses_unavailable_potentials(ws_ctx, unavailable_potentials):
    from tests.conftest import _study_before_selecting, prepqm_answers

    from myrmidon.analysis.tools_qm_region import QMRegionParams
    from myrmidon.engines.mimic.partition import partition_qm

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
