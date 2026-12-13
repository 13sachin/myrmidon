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
        split_bonds,
        write_gro,
    )

    (tmp_path / "split.gro").write_text(SPLIT)
    frame = read_gro(tmp_path / "split.gro")
    assert [(r["atoms"], r["kind"]) for r in split_bonds(frame.positions, EDGES, QM)] == [
        ([2, 3], "QM-QM")]
    made = make_whole(frame.positions, frame.box, EDGES, QM)
    write_gro(frame, made.positions, tmp_path / "whole.gro")
    whole = read_gro(tmp_path / "whole.gro")
    assert split_bonds(whole.positions, EDGES, QM) == []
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


def test_prepqm_reads_the_whole_frame_and_the_record_states_it(ws_ctx, engine):
    import json

    from myrmidon.engines.mimic.periodic import BOHR_PER_NM, qm_extent_nm, read_gro

    obs = _partition(ws_ctx, engine, CHAINS_TOP.format(funct=1))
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
        True, whole, 6, 2.85, 0.55)
    assert held["qm_cell_bohr"] and held["qm_extent_bohr"] and obs.periodic == held


def test_a_whole_region_is_prepared_from_the_frame_as_given(ws_ctx, engine):
    whole = _gro([(1.0, 1.0, 1.0 + 0.15 * i) for i in range(4)]
                 + [(1.3, 1.0, 1.15 + 0.15 * i) for i in range(4)])
    obs = _partition(ws_ctx, engine, CHAINS_TOP.format(funct=1), whole)
    assert obs.ok and len(engine.argv("mimicpy", "prepqm")) == 1
    assert obs.periodic["unwrapped"] is False
    assert not any(a.role == "whole_structure" for a in obs.artifacts)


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
    assert len(engine.argv("mimicpy", "prepqm")) == 1


def test_the_stage_compiles_on_the_frame_its_region_was_prepared_from(ws_ctx, engine):
    """A coupled stage's run input holds the QM atoms in the image its QM input was written
    in: the whole frame its latest partition made of the structure it starts from."""
    from tests.conftest import MIMICPY_FIXTURES

    from myrmidon.core.tool import REGISTRY
    from myrmidon.execution.prepare import _region_structure

    root = ws_ctx.workspace.root
    (root / "chains.top").write_text(CHAINS_TOP.format(funct=1))
    (root / "chains.gro").write_text(SPLIT)
    (root / "other.gro").write_text(SPLIT.replace("two chains", "another frame", 1))
    engine.answer("mimicpy", "prepqm",
                  stdout=(MIMICPY_FIXTURES / "prepqm_sel_act.out").read_text(),
                  writes={"cpmd.inp": MIMICPY_FIXTURES / "prepqm_sel_act.inp",
                          "-ndx": "[ QMatoms ]\n2 3 6\n"})
    ctx = replace(ws_ctx, process=engine)
    obs = REGISTRY.call("qm_region", ctx, {
        "topology": "chains.top", "coords": "chains.gro", "padding_nm": 0.4,
        "selections": ["add id is 2 or id is 3 or id is 6"], "stage": "qmmm"})
    whole = next(a.path for a in obs.artifacts if a.role == "whole_structure")
    assert (_region_structure(ctx, "qmmm", "chains.gro"),
            _region_structure(ctx, "qmmm", "other.gro"),
            _region_structure(ctx, "another", "chains.gro")) == (
        whole, "other.gro", "chains.gro")
