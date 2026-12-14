"""A QM region torn across the periodic box made whole before prepqm reads it, and refused
where it stays split (engines/mimic/periodic.py, partition.py::region_image)."""

from dataclasses import replace
from pathlib import Path

import pytest

#: two chains of four bonded atoms; the QM region is atoms 2, 3 of the first and 6 of the
#: second, so 1, 4, 5 and 7 are MM atoms bonded to QM atoms
CHAINS_TOP = """\
[ moleculetype ]
CHN 3
[ atoms ]
1 CT 1 CHN C1 1 0.0 12.011
2 CT 1 CHN C2 2 0.0 12.011
3 CT 1 CHN C3 3 0.0 12.011
4 CT 1 CHN C4 4 0.0 12.011
[ bonds ]
1 2 {funct}
2 3 1
3 4 1
[ system ]
two chains
[ molecules ]
CHN 2
"""


def _gro(rows: list[tuple[float, float, float]], box: float = 3.0) -> str:
    atoms = "".join(f"{1 + i // 4:5d}CHN  {'C' + str(1 + i % 4):>5}{i + 1:5d}"
                    f"{x:8.3f}{y:8.3f}{z:8.3f}\n" for i, (x, y, z) in enumerate(rows))
    return f"two chains\n{len(rows):5d}\n{atoms}{box:10.5f}{box:10.5f}{box:10.5f}\n"


#: the first chain crosses the z face between atoms 2 and 3; the second chain is whole but
#: in the image a box length below the first chain's QM atoms
SPLIT = _gro([(1.0, 1.0, 2.80), (1.0, 1.0, 2.95), (1.0, 1.0, 0.10), (1.0, 1.0, 0.25),
              (1.3, 1.0, 0.35), (1.3, 1.0, 0.50), (1.3, 1.0, 0.65), (1.3, 1.0, 0.80)])
EDGES = {(1, 2), (2, 3), (3, 4), (5, 6), (6, 7), (7, 8)}
QM = [2, 3, 6]


def test_a_region_split_across_z_is_made_whole_in_one_image(tmp_path):
    from myrmidon.engines.mimic.periodic import (
        make_whole,
        qm_extent_nm,
        read_gro,
        region_bonds,
        write_gro,
    )

    (tmp_path / "split.gro").write_text(SPLIT)
    frame = read_gro(tmp_path / "split.gro")
    split, _ = region_bonds(frame.positions, EDGES, QM)
    assert [(r["atoms"], r["kind"]) for r in split] == [
        ([2, 3], "QM-QM")]
    made = make_whole(frame.positions, frame.box, EDGES, QM)
    write_gro(frame, made.positions, tmp_path / "whole.gro")
    whole = read_gro(tmp_path / "whole.gro")
    split, longest = region_bonds(whole.positions, EDGES, QM)
    assert not split and longest == pytest.approx((0.15, 2, 3))
    assert qm_extent_nm(whole.positions, QM)[2] == pytest.approx(0.55)
    # only periodic images change: each atom moved by whole box lengths, atoms 1 and 2 kept
    shift = (whole.positions - frame.positions) / 3.0
    assert shift == pytest.approx(shift.round()) and made.moved == [3, 4, 5, 6, 7, 8]
    given, written = SPLIT.splitlines(), (tmp_path / "whole.gro").read_text().splitlines()
    changed = [i - 1 for i, (a, b) in enumerate(zip(given, written, strict=True)) if a != b]
    assert changed == made.moved


def _partition(ws_ctx, engine, topology: str, frame: str = SPLIT):
    from tests.conftest import MIMICPY_FIXTURES

    from myrmidon.engines.mimic.partition import partition_qm
    from myrmidon.engines.qm import PartitionRequest

    root = ws_ctx.workspace.root
    (root / "chains.top").write_text(topology)
    (root / "chains.gro").write_text(frame)
    engine.answer("mimicpy", "prepqm",
                  stdout=(MIMICPY_FIXTURES / "prepqm_sel_act.out").read_text(),
                  writes={"cpmd.inp": MIMICPY_FIXTURES / "prepqm_sel_act.inp",
                          "-ndx": "[ QMatoms ]\n2 3 6\n"})
    return partition_qm(replace(ws_ctx, process=engine), PartitionRequest(
        topology="chains.top", coords="chains.gro", padding_nm=0.4,
        selections=["add id is 2 or id is 3 or id is 6"]))


@pytest.mark.parametrize(("bond_type", "moved", "longest"), [
    pytest.param(1, 6, {"distance_nm": 0.15,
                        "atoms": [{"serial": 2, "name": "C2"}, {"serial": 3, "name": "C3"}]},
                 id="internal-bond"),
    pytest.param(6, 4, {"unavailable_reason": "no_internal_bond"}, id="restraint-only"),
])
def test_prepqm_reads_the_whole_frame_and_the_record_states_it(
        ws_ctx, engine, bond_type, moved, longest):
    import json

    from myrmidon.engines.mimic.periodic import BOHR_PER_NM, qm_extent_nm, read_gro

    topology = CHAINS_TOP.format(funct=1).replace("2 3 1", f"2 3 {bond_type}")
    obs = _partition(ws_ctx, engine, topology)
    root = ws_ctx.workspace.root
    calls = engine.argv("mimicpy", "prepqm")
    read = [Path(argv[argv.index("-coords") + 1]) for argv in calls]
    assert obs.ok, obs.summary
    assert read[0] == root / "chains.gro" and read[1].name == "chains_whole.gro"
    whole = next(a.path for a in obs.artifacts if a.role == "whole_structure")
    assert root / whole == read[1]
    # the QM cell prepqm sizes from the frame it read: the extent plus the padding each side
    extent = qm_extent_nm(read_gro(read[1]).positions, [2, 3, 6])
    cell_bohr = [(e + 2 * 0.4) * BOHR_PER_NM for e in extent]
    assert max(cell_bohr) < 0.5 * 3.0 * BOHR_PER_NM
    sidecar = json.loads((root / next(a.path for a in obs.artifacts
                                      if a.role == "provenance")).read_text())
    held = sidecar["periodic"]
    assert (held["unwrapped"], held["structure"], held["moved_atoms"],
            held["qm_extent_given_nm"][2], held["qm_extent_nm"][2]) == (
        True, whole, moved, 2.85, 0.55)
    assert held["qm_cell_bohr"] and held["qm_extent_bohr"] and obs.periodic == held
    assert held["longest_internal_bond"] == longest


@pytest.mark.parametrize(("span", "funct", "prepqm_calls", "without_record"), [
    (0.6, 1, 1, []), (2.2, 1, 1, ["QM_REGION_SPLIT_ACROSS_BOX"]), (0.6, 99, 1, []),
], ids=["compact", "over-half-box", "compact-bonds-unread"])
def test_a_whole_region_is_prepared_from_the_frame_as_given(
        ws_ctx, engine, span, funct, prepqm_calls, without_record):
    from tests.conftest import QM_HAMILTONIAN, _qmmm, compiles

    from myrmidon.core.lineage import stage_files
    from myrmidon.core.simulation import SimulationSpec, write_protocol
    from myrmidon.core.tool import REGISTRY
    from myrmidon.engines.mimic.periodic import BOHR_PER_NM
    from myrmidon.engines.mimic.preparation import (
        compile_structure,
        stage_inputs,
        stage_partition,
    )

    # Each bonded chain spans 0.45 nm. Their centres are within half the box
    # of each other even when the combined region spans 2.2 nm.
    ws = ws_ctx.workspace
    rows = [(x, 1.0, z + 0.15 * i) for x, z in [(1.0, 1.0), (1.3, 1.0 + span - 0.45)]
            for i in range(4)]
    (ws.root / "chains.top").write_text(CHAINS_TOP.format(funct=funct))
    (ws.root / "chains.gro").write_text(_gro(rows, box=4.0))
    atoms = "\n".join(" ".join(str(v * BOHR_PER_NM) for v in row) for row in rows)
    box = " ".join([str(4 * BOHR_PER_NM)] * 3)
    overlaps = "\n".join(f"2 {i} 1 {i}" for i in range(1, 9))
    deck = (f"&MIMIC\nOVERLAPS\n8\n{overlaps}\nPATHS\n1\n/run\nBOX\n{box}\n&END\n"
            "&CPMD\nMIMIC\n&END\n&SYSTEM\nCELL ABSOLUTE\n21 16 57\nCHARGE\n0\n&END\n"
            f"&ATOMS\n*C_MT_BLYP KLEINMAN-BYLANDER\nLMAX=P\n8\n{atoms}\n&END\n")
    engine.answer("mimicpy", "prepqm", writes={"cpmd.inp": deck,
                                             "-ndx": "[ QMatoms ]\n1 2 3 4 5 6 7 8\n"})
    compiles(engine, ws.root / "chains.top")
    spec = write_protocol(ws, SimulationSpec.model_validate({
        "stages": [_qmmm("a", qm_region={"components": ["ligand"], "charge": 0})],
        "hamiltonian": QM_HAMILTONIAN, "system": {"files": [
            {"path": "chains.top", "kind": "topology"},
            {"path": "chains.gro", "kind": "structure"}]}}))
    prepared = REGISTRY.call("stage_prepare", ws_ctx, {"stage": "a"})
    assert prepared.ok, prepared.summary
    image = prepared.partition["periodic"]
    assert image["qm_extent_nm"][2] == span and image["unwrapped"] is False
    # A partition checked by its bonds, or by its extent where they are unread, is reused by
    # a second preparation of the same frame and inputs.
    again = REGISTRY.call("stage_prepare", ws_ctx, {"stage": "a"})
    assert again.ok, again.summary
    assert len(engine.argv("mimicpy", "prepqm")) == prepqm_calls
    assert ("checked_by" in image) == (funct == 99)
    partition = stage_partition(ws, spec, spec.stage("a"))
    assert not any(a.role == "whole_structure" for a in partition.outputs)
    ws.resolve(next(a.path for a in partition.outputs if a.role == "provenance")).unlink()
    _, stops = compile_structure(ws_ctx, spec, spec.stage("a"), "chains.gro")
    assert [stop.id for stop in stops] == without_record
    # a run of the inputs prepared before is held to the same check
    _, found = stage_inputs(ws_ctx, spec, spec.stage("a"), stage_files(ws, "a"), False)
    assert [f.id for f in found] == without_record
    # a continuation reads its coordinates from the restart, whatever the input's region
    _, found = stage_inputs(ws_ctx, spec, spec.stage("a"), stage_files(ws, "a"), True)
    assert not found


def test_a_region_that_stays_split_is_refused_with_its_atoms_and_distances(
        ws_ctx, engine, monkeypatch):
    from myrmidon.engines.mimic import partition
    from myrmidon.engines.mimic.periodic import Unwrapped

    monkeypatch.setattr(partition, "make_whole",
                        lambda positions, box, edges, qm: Unwrapped(positions.copy()))
    obs = _partition(ws_ctx, engine, CHAINS_TOP.format(funct=1))
    assert not obs.ok and obs.error.code == "QM_REGION_SPLIT_ACROSS_BOX"
    assert "split across the periodic box" in obs.error.message
    assert "C2 2 - C3 3 2.85 nm (QM-QM)" in obs.error.message
    assert obs.findings[0].severity == "block"


def test_a_split_region_whose_bonds_are_unread_is_refused_by_its_extent(ws_ctx, engine):
    obs = _partition(ws_ctx, engine, CHAINS_TOP.format(funct=99))
    assert not obs.ok and obs.error.code == "QM_REGION_SPLIT_ACROSS_BOX"
    assert "over half the box along z" in obs.error.message
    assert obs.periodic["longest_internal_bond"] == {"unavailable_reason":
                                                     "connectivity_unavailable"}
    assert len(engine.argv("mimicpy", "prepqm")) == 1



def test_a_triclinic_box_is_unwrapped_along_its_own_vectors(tmp_path):
    import numpy as np

    from myrmidon.engines.mimic.periodic import make_whole, nearest_image, read_gro

    box = (3.0, 2.8, 2.6, 0.0, 0.0, 0.9, 0.0, 0.7, 0.5)  # gro order: diagonal, then off
    bonded = [(1.0, 1.0, 2.40), (1.05, 1.0, 2.52), (1.1, 1.05, 2.64), (1.1, 1.1, 2.76)]
    c = (0.7, 0.5, 2.6)
    # atoms 3 and 4 wrapped back across the c face: moved by -c
    rows = bonded[:2] + [tuple(p - q for p, q in zip(r, c, strict=True)) for r in bonded[2:]]
    atoms = "".join(f"{1:5d}CHN  {'C' + str(i + 1):>5}{i + 1:5d}{x:8.3f}{y:8.3f}{z:8.3f}\n"
                    for i, (x, y, z) in enumerate(rows))
    (tmp_path / "tri.gro").write_text(
        f"triclinic\n{len(rows):5d}\n{atoms}" + "".join(f"{v:10.5f}" for v in box) + "\n")
    frame = read_gro(tmp_path / "tri.gro")
    assert frame.box[2] == pytest.approx(c) and frame.box[1] == pytest.approx((0.9, 2.8, 0.0))
    made = make_whole(frame.positions, frame.box, {(1, 2), (2, 3), (3, 4)}, [2, 3])
    assert made.positions.ravel() == pytest.approx(np.ravel(bonded), abs=1e-6)
    assert made.moved == [3, 4]
    assert nearest_image([0.7, 0.5, 2.5], frame.box) == pytest.approx([0.0, 0.0, -0.1])


def test_a_restraint_between_two_atoms_is_no_bond_the_molecule_is_built_from():
    from myrmidon.engines.gromacs.topology_graph import read_topology_graph

    text = CHAINS_TOP.format(funct=1).replace("3 4 1\n", "3 4 1\n1 4 6\n2 4 10\n1 3 5\n")
    graph = read_topology_graph(text).value
    assert {(1, 4), (2, 4), (1, 3)} <= graph.edges
    assert (1, 4) not in graph.chemical and (2, 4) not in graph.chemical
    assert {(1, 2), (2, 3), (3, 4), (1, 3)} <= graph.chemical


def test_a_selection_that_changes_on_the_whole_frame_is_refused(ws_ctx, engine):
    from tests.conftest import MIMICPY_FIXTURES

    out = (MIMICPY_FIXTURES / "prepqm_sel_act.out").read_text()
    inp = MIMICPY_FIXTURES / "prepqm_sel_act.inp"
    root = ws_ctx.workspace.root
    (root / "chains.top").write_text(CHAINS_TOP.format(funct=1))
    (root / "chains.gro").write_text(SPLIT)
    engine.answer("mimicpy", "prepqm", stdout=out,
                  writes={"cpmd.inp": inp, "-ndx": "[ QMatoms ]\n2 3 6\n"})
    engine.then("mimicpy", "prepqm", stdout=out,
                writes={"cpmd.inp": inp, "-ndx": "[ QMatoms ]\n2 3 6 7\n"})
    from myrmidon.engines.mimic.partition import partition_qm
    from myrmidon.engines.qm import PartitionRequest

    obs = partition_qm(replace(ws_ctx, process=engine), PartitionRequest(
        topology="chains.top", coords="chains.gro", padding_nm=0.4,
        selections=["add resname is CHN and z > 2"]))
    assert not obs.ok and obs.error.code == "QM_REGION_CHANGED_ON_WHOLE_FRAME"
    assert obs.findings[0].details == {"given": [2, 3, 6], "whole": [2, 3, 6, 7]}


def _acetone_split(tmp_path, monkeypatch):
    """The acetone fixtures with the molecule's first atom, a QM atom, one box length below
    the rest of it along z: the region split across the box face."""
    import shutil

    import tests.conftest as conftest

    shutil.copytree(conftest.ACETONE, tmp_path / "acetone")
    gro = tmp_path / "acetone" / "acetone_equilibrated.gro"
    lines = gro.read_text().splitlines()
    box = float(lines[-1].split()[2])
    lines[2] = lines[2][:36] + f"{float(lines[2][36:44]) - box:8.3f}" + lines[2][44:]
    gro.write_text("\n".join(lines) + "\n")
    monkeypatch.setattr(conftest, "ACETONE", tmp_path / "acetone")
    return box


def _fresh(ws_ctx):
    """A stage whose own preparation partitions its region on the split frame."""
    from tests.conftest import _qmmm, _study_before_selecting, prepqm_answers, write_study

    call, mandates = _study_before_selecting(ws_ctx, [_qmmm("a")])
    assert write_study(ws_ctx, call).ok
    mandates.record_approval(ws_ctx.workspace, mandates.read_mandate(ws_ctx.workspace),
                             approver="researcher", via="terminal")
    prepqm_answers(ws_ctx.process, "ids_table")


def _reused(ws_ctx):
    """A stage that reuses an expert selection recorded for another stage tag."""
    from tests.conftest import _qmmm, coupled_study

    from myrmidon.core.tool import REGISTRY

    coupled_study(ws_ctx, [_qmmm("a")])
    # Record the expert selection with the stage's approved potential table before reuse.
    assert REGISTRY.call("stage_prepare", ws_ctx, {"stage": "a"}).ok


@pytest.mark.parametrize(("study", "lost_role", "new_calls"), [
    pytest.param(_fresh, None, 2, id="fresh"),
    pytest.param(_reused, None, 0, id="verified-reuse"),
    pytest.param(_reused, "provenance", 2, id="missing-sidecar"),
    pytest.param(_reused, "whole_structure", 2, id="missing-whole-frame"),
    pytest.param(_reused, "cpmd_input", 2, id="missing-cpmd-input"),
])
def test_a_coupled_stage_compiles_and_partitions_on_the_region_made_whole(
        ws_ctx, monkeypatch, tmp_path, study, lost_role, new_calls):
    """The run input and the QM input of a fresh coupled start are written from the same
    frame, with the QM region whole, whichever stage the partition was tagged for."""
    import json
    from math import dist

    from myrmidon.core.artifacts import sha256_file
    from myrmidon.core.simulation import read_protocol
    from myrmidon.core.tool import REGISTRY
    from myrmidon.engines.mimic.periodic import qm_extent_nm, read_gro, split_axes
    from myrmidon.engines.mimic.preparation import stage_partition
    from myrmidon.engines.qm import WHOLE_STRUCTURE

    box = _acetone_split(tmp_path, monkeypatch)
    study(ws_ctx)
    ws, process = ws_ctx.workspace, ws_ctx.process
    spec = read_protocol(ws)
    stage = spec.stage("a")
    prior = stage_partition(ws, spec, stage)
    if lost_role:
        lost = next(ref for ref in prior.outputs if ref.role == lost_role)
        ws.resolve(lost.path).unlink()
    before = len(process.argv("mimicpy", "prepqm"))
    prepared = REGISTRY.call("stage_prepare", ws_ctx, {"stage": "a"})
    assert prepared.ok, prepared.summary

    partition = stage_partition(ws, spec, stage)
    assert len(process.argv("mimicpy", "prepqm")) - before == new_calls
    coords, top = "01_input/acetone_equilibrated.gro", "01_input/acetone_equilibrated.top"
    assert {r.role: (r.path, r.sha256) for r in partition.inputs if r.role in {
        "coords", "topology"}} == {
            "coords": (coords, sha256_file(ws.resolve(coords))),
            "topology": (top, sha256_file(ws.resolve(top))),
        }
    selection = next(r for r in partition.outputs if r.role == "qm_selection")
    commands = "add id >= 1 and id <= 10" if prior is None else "add resname is ACT"
    assert ws.resolve(selection.path).read_text().splitlines() == [commands]
    if lost_role:
        # A replacement leaves every surviving artifact from the old partition intact.
        for ref in prior.outputs:
            if ref.role == lost_role:
                assert not ws.resolve(ref.path).exists()
            else:
                assert sha256_file(ws.resolve(ref.path)) == ref.sha256
    whole = next(a.path for a in partition.outputs if a.role == WHOLE_STRUCTURE)
    compiled = [a[a.index("-c") + 1] for a in process.argv("gromacs", "grompp")
                if "-o" in a and a[a.index("-o") + 1].endswith(".tpr")]
    read = [a[a.index("-coords") + 1] for a in process.argv("mimicpy", "prepqm")]
    assert compiled[-1] == read[-1] == str(ws.resolve(whole))
    frame, given = read_gro(ws.resolve(whole)), read_gro(ws.resolve(
        "01_input/acetone_equilibrated.gro"))
    acetone = range(1, 11)
    assert split_axes(given.positions, given.box, acetone) == ["z"]
    assert split_axes(frame.positions, frame.box, acetone) == []
    assert max(qm_extent_nm(frame.positions, acetone)) < box / 2
    sidecar = ws.resolve(next(a.path for a in partition.outputs if a.role == "provenance"))
    periodic = json.loads(sidecar.read_text())["periodic"]
    assert periodic["unwrapped"]
    bond = periodic["longest_internal_bond"]
    a, b = [atom["serial"] for atom in bond["atoms"]]
    assert a in acetone and b in acetone
    assert bond["distance_nm"] == pytest.approx(dist(frame.positions[a - 1],
                                                     frame.positions[b - 1]), abs=5e-7)
    if new_calls:
        assert prepared.partition["periodic"] == periodic


def test_a_regenerated_partition_with_mismatched_geometry_stops_the_stage(
        ws_ctx, monkeypatch, tmp_path):
    from myrmidon.core.simulation import read_protocol
    from myrmidon.core.tool import REGISTRY
    from myrmidon.engines.mimic.preparation import stage_partition
    from myrmidon.engines.qm import WHOLE_STRUCTURE

    _acetone_split(tmp_path, monkeypatch)
    _reused(ws_ctx)
    ws = ws_ctx.workspace
    spec = read_protocol(ws)
    partition = stage_partition(ws, spec, spec.stage("a"))
    whole = next(a.path for a in partition.outputs if a.role == WHOLE_STRUCTURE)
    ws.resolve(whole).write_text("lost\n")
    process = ws_ctx.process
    done, writes = process.answers[("mimicpy", "prepqm")][-1]
    stale_input = writes["cpmd.inp"].read_text().replace("22.903480632369", "52.903480632369")
    process.answer("mimicpy", "prepqm", stdout=done.stdout, stderr=done.stderr,
                   writes={**writes, "cpmd.inp": stale_input})
    again = REGISTRY.call("stage_prepare", ws_ctx, {"stage": "a"})
    assert (again.ok, again.error.code) == (False, "QM_REGION_GEOMETRY_UNVERIFIED")
    assert stage_partition(ws, spec, spec.stage("a")).event_id == partition.event_id
