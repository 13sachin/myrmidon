"""prepqm's output read as what stopped it (tests/fixtures/mimicpy/README.md)."""

import pytest


def test_partition_surfaces_the_manifest_element_comparison(ws_ctx, engine, monkeypatch):
    from dataclasses import replace

    from tests.conftest import prepqm_answers

    from myrmidon.core.manifest import Component, Manifest, TemplateAtom
    from myrmidon.engines.mimic import partition
    from myrmidon.tools.qmmm import QMRegionParams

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

    result = partition.partition_qm(replace(ws_ctx, process=engine), params)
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
    from myrmidon.tools.qmmm import QMRegionParams

    recorded, missing_count, command = unavailable_potentials
    _study_before_selecting(ws_ctx, [])
    prepqm_answers(ws_ctx.process, recorded)

    result = partition_qm(ws_ctx, QMRegionParams(
        topology="01_input/acetone_equilibrated.top",
        coords="01_input/acetone_equilibrated.gro",
        selections=[command], padding_nm=0.4))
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

    from myrmidon.core.simulation import QMBoundary
    from myrmidon.core.tool import CALL_CHECKS, Refused
    from myrmidon.engines.mimic import partition
    from myrmidon.engines.mimic.view import MimicView
    from myrmidon.engines.qm import PartitionRequest, QMSelection
    from myrmidon.engines.reading import Reading

    unread = Reading(None)
    unread.skip("bonds", "2 5 99", "unsupported connectivity function")
    partner = SimpleNamespace(topology_graph=lambda *args: unread)
    monkeypatch.setattr(partition, "adapter", lambda name: SimpleNamespace(partner=partner))
    request = PartitionRequest(topology="top", coords="gro", padding_nm=.4, boundaries=[
        QMBoundary(core={"of": "protein", "name": "CB"}, cap={"of": "protein", "name": "CA"})])
    request._resolution = QMSelection(manifest=complex_manifest())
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
            topology="topol.top", coords="conf.gro", padding_nm=.4,
            selections=["add resid is 195"]))
    assert ([f.id for f in caught.value.findings], engine.argv("mimicpy", "prepqm")) == (
        ["QM_SELECTION_RESIDUE_RENUMBERED"], [])


def test_a_species_prepqm_wrote_that_the_table_names_nowhere_is_refused(ws_ctx):
    """prepqm writes its own {El}_MT_BLYP.psp at LMAX S for an element its table lacks: the
    recorded output without a table, given the preset's table, names files the table does not."""
    from tests.conftest import _study_before_selecting, prepqm_answers

    from myrmidon.core.simulation import spec_of_mandate
    from myrmidon.engines.mimic.partition import partition_qm
    from myrmidon.engines.mimic.pseudopotentials import pp_table, qm_values
    from myrmidon.tools.qmmm import QMRegionParams

    _study_before_selecting(ws_ctx, [])
    table = ws_ctx.workspace.root / "pp_info.dat"
    table.write_text(pp_table(qm_values(spec_of_mandate({
        "question": "q", "system": {"hamiltonian": {"qm": {"method": "blyp_mt"}}}}))))
    prepqm_answers(ws_ctx.process, "act")
    result = partition_qm(ws_ctx, QMRegionParams(
        topology="01_input/acetone_equilibrated.top", coords="01_input/acetone_equilibrated.gro",
        selections=["add resname is ACT"], padding_nm=0.4,
        pp_info=ws_ctx.workspace.relpath(table)))
    assert sorted(f.details["species"] for f in result.findings
                  if f.id == "QM_PP_SPECIES_UNCHOSEN") == [
        "C_MT_BLYP.psp", "H_MT_BLYP.psp", "O_MT_BLYP.psp"]


# (the case prepqm answered, None when it does not run; its commands; the refusal). A command
# prepqm does not have it reads as invalid and carries on, so it is refused before prepqm
# runs; a command prepqm skipped, or a region it did not write, leaves another region's files
SELECTIONS = [
    (None, ["add resname is ACT", "rm name is H1"], "QM_SELECTION_COMMAND_UNKNOWN"),
    (None, ["add resname is ACT", "view"], "QM_SELECTION_COMMAND_UNKNOWN"),
    (None, ["clear resname is ACT"], "QM_SELECTION_COMMAND_UNKNOWN"),
    (None, ["add"], "QM_SELECTION_COMMAND_UNKNOWN"),
    ("act_and_lig", ["add resname is ACT", "add resname is LIG"], "QM_SELECTION_REJECTED"),
    ("no_is", ["add resname ACT"], "QM_SELECTION_REJECTED"),
    ("foo_then_act", ["add foo is 3", "add resname is ACT"], "QM_SELECTION_REJECTED"),
    ("within", ["add within 0.3 of resname ACT"], "QM_SELECTION_REJECTED"),
    ("lig", ["add resname is LIG"], "QM_SELECTION_REJECTED"),
    ("bad_comparison", ["add id => 3"], "QM_SELECTION_REJECTED"),
    ("open_bracket", ["add (id >= 1 and id <= 10"], "QM_SELECTION_REJECTED"),
]


@pytest.mark.parametrize("case,selections,code", SELECTIONS)
def test_a_selection_prepqm_would_not_apply_as_written_is_not_a_qm_region(
        ws_ctx, engine, case, selections, code):
    from dataclasses import replace
    from pathlib import Path

    from tests.conftest import prepqm_answers

    from myrmidon.core.tool import Refused
    from myrmidon.engines.mimic.partition import partition_qm
    from myrmidon.engines.qm import PartitionRequest

    acetone = Path(__file__).parents[3] / "fixtures" / "acetone"
    root = ws_ctx.workspace.root
    (root / "topol.top").write_text((acetone / "acetone_stageA_entry.top").read_text())
    (root / "acetone.itp").write_text((acetone / "acetone.itp").read_text())
    (root / "conf.gro").write_text((acetone / "acetone_stageA_entry.gro").read_text())
    if case is not None:  # prepqm runs only on commands it has
        prepqm_answers(engine, case)
    request = PartitionRequest(topology="topol.top", coords="conf.gro", padding_nm=0.4,
                               selections=selections)
    try:
        found = partition_qm(replace(ws_ctx, process=engine), request).findings
    except Refused as caught:
        found = caught.findings
    assert ([f.id for f in found if f.severity == "block"],
            bool(engine.argv("mimicpy", "prepqm"))) == ([code], case is not None)


# (the case recorded, its commands, the charge prepqm wrote, the MM charge sum it rounded): a
# whole neutral solute sums to an integer, however its atoms are named; with one atom deleted
# it does not, and the rounded charge is said with the atoms' sum
ROUNDED = [
    ("act", ["add resname is ACT"], 0, None),
    ("act_less_o1", ["add resname is ACT", "delete name is O1"], 1, 0.5864),
    ("ids", ["add id >= 1 and id <= 10"], 0, None),
    ("ids_less_4", ["add id >= 1 and id <= 3", "add id is 4", "add (id > 4 and id < 11)",
                    "delete id is 4"], 1, 0.5864),
]


@pytest.mark.parametrize("case,selections,charge,rounded_from", ROUNDED)
def test_the_charge_prepqm_rounded_is_said_with_the_atoms_sum(ws_ctx, engine, case, selections,
                                                              charge, rounded_from):
    from dataclasses import replace
    from pathlib import Path

    from tests.conftest import prepqm_answers

    from myrmidon.engines.mimic.partition import partition_qm
    from myrmidon.engines.qm import PartitionRequest

    acetone = Path(__file__).parents[3] / "fixtures" / "acetone"
    root = ws_ctx.workspace.root
    (root / "topol.top").write_text((acetone / "acetone_stageA_entry.top").read_text())
    (root / "acetone.itp").write_text((acetone / "acetone.itp").read_text())
    (root / "conf.gro").write_text((acetone / "acetone_stageA_entry.gro").read_text())
    prepqm_answers(engine, case)
    obs = partition_qm(replace(ws_ctx, process=engine), PartitionRequest(
        topology="topol.top", coords="conf.gro", padding_nm=0.4, selections=selections))
    assert (obs.ok, obs.declared_charge, obs.rounded_from,
            "QM_CHARGE_ROUNDED" in {f.id for f in obs.findings}) == (
        True, charge, rounded_from, rounded_from is not None)


def test_the_regions_sidecar_holds_its_chemistry(ws_ctx, engine):
    """The acetone molecule selected: the file later steps read the region from holds the
    charge, multiplicity and electrons its selection leaves and the elements prepqm guessed."""
    import json
    from dataclasses import replace
    from pathlib import Path

    from tests.conftest import prepqm_answers

    from myrmidon.engines.mimic.partition import partition_qm
    from myrmidon.engines.qm import PartitionRequest

    acetone = Path(__file__).parents[3] / "fixtures" / "acetone"
    root = ws_ctx.workspace.root
    (root / "topol.top").write_text((acetone / "acetone_stageA_entry.top").read_text())
    (root / "acetone.itp").write_text((acetone / "acetone.itp").read_text())
    (root / "conf.gro").write_text((acetone / "acetone_stageA_entry.gro").read_text())
    prepqm_answers(engine, "act")
    obs = partition_qm(replace(ws_ctx, process=engine), PartitionRequest(
        topology="topol.top", coords="conf.gro", padding_nm=0.4,
        selections=["add resname is ACT"]))
    sidecar = next(a.path for a in obs.artifacts if a.role == "provenance")
    written = json.loads((root / sidecar).read_text())
    assert (written["charge"], written["multiplicity"], written["electrons"],
            written["guessed_elements"], bool(obs.guessed_elements)) == (
        0, 1, 24, obs.guessed_elements, True)


REMAINDERS = [{"residue": "FRG#1 FRG", "atoms": [1, 2], "charge": -0.0301}]


# (the region's declared charge, what its boundary recorded; the coupled system's charge, the
# finding said): an info finding names a coupled charge off neutral, with the remainders
@pytest.mark.parametrize("declared,chemistry,total,said", [
    (1, {"mm_remaining_charge": -1.0, "mm_residue_remainders": REMAINDERS}, 0.0, None),
    (1, {"mm_remaining_charge": -0.0301, "mm_residue_remainders": REMAINDERS}, 0.9699,
     ("QM_MM_COUPLED_CHARGE_NONZERO", "info", 0.9699, REMAINDERS)),
    (0, {"mm_remaining_charge": 0.005}, 0.005, None),
    (1, {}, None, None),
    (None, {"mm_remaining_charge": -0.5}, None, None),
])
def test_a_nonzero_coupled_charge_is_said_with_the_remainders(declared, chemistry, total, said):
    from myrmidon.engines.mimic.partition import coupled_charge

    _, got, f = coupled_charge(declared, chemistry)
    assert (got, f and (f.id, f.severity, f.details["total_coupled_charge"],
                        f.details["mm_residue_remainders"])) == (total, said)
