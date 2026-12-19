import pytest

from myrmidon.engines.mimic.trajectory import parse_energies


@pytest.fixture
def native_frames(ws_ctx, engine):
    from pathlib import Path
    from types import SimpleNamespace

    fixtures = Path(__file__).parents[3] / "fixtures"
    ws = ws_ctx.workspace
    for suffix in ("inp", "tpr", "TRAJECTORY"):
        (ws.root / f"native.{suffix}").write_bytes(
            (fixtures / f"cpmd/native_state.{suffix}").read_bytes())
    (ws.root / "clock.out").write_text("TIME STEP FOR IONS: 10.0\n")
    engine.answer("gromacs", "dump", stdout=(fixtures / "gromacs/dump_s_solvated.out").read_text())
    return SimpleNamespace(qm_trajectory="native.TRAJECTORY", energies=None,
        inputs={"tpr": "native.tpr", "cpmd_input": "native.inp"}, clock_file="clock.out",
        time_ps=None, target_temperature_k=None, frames=[0], n_frames=3,
        output_stage="frames", prefix="frame", output="structures")


@pytest.mark.parametrize("updates,files,error,unread", [
    ({}, {}, None, False),
    ({"time_ps": .0002418884326505, "frames": []}, {}, None, False),
    ({"energies": "ENERGIES"}, {"ENERGIES": "1 0 unread\n"}, None, False),
    ({"energies": "ENERGIES", "time_ps": .0002418884326505, "frames": []},
     {"ENERGIES": "1 0 unread\n"}, None, False),
    ({"clock_file": None}, {}, None, True),
    ({"clock_file": None, "time_ps": 0., "frames": []}, {},
     "SNAPSHOT_TIME_UNAVAILABLE", True),
    ({}, {"clock.out": "unread clock\n"}, None, True),
    ({"time_ps": 0., "frames": []}, {"clock.out": "unread clock\n"},
     "SNAPSHOT_TIME_UNAVAILABLE", True),
    ({"target_temperature_k": 300., "frames": []}, {}, "SNAPSHOT_NO_TEMPERATURES", False),
    ({"target_temperature_k": 300., "frames": [], "energies": "ENERGIES"},
     {"ENERGIES": "1 0 unread\n"}, "SNAPSHOT_NO_COMMON_STEP", True),
    ({}, {"native.TRAJECTORY": "1 0 0 0 0 0 0\n"}, "SNAPSHOT_GEOMETRY_UNREAD", False),
    ({}, {"native.TRAJECTORY": "1 unread 0 0 0 0 0\n"}, "SNAPSHOT_GEOMETRY_UNREAD", False),
    ({"inputs": {}}, {}, "SNAPSHOT_SOURCE_INCOMPLETE", False),
])
def test_a_native_snapshot_records_its_source_state(ws_ctx, native_frames, updates, files,
                                                    error, unread):
    from myrmidon.engines.mimic.trajectory import cut_snapshots

    for name, text in files.items():
        (ws_ctx.workspace.root / name).write_text(text)
    vars(native_frames).update(updates)
    result = cut_snapshots(ws_ctx, native_frames)
    assert (result.ok, getattr(result.error, "code", None),
            "READER_DATA_UNREAD" in {f.id for f in result.findings}) == (
        error is None, error, unread)


def test_snapshot_outputs_represent_one_native_physical_state(ws_ctx, native_frames):
    import MDAnalysis as mda
    import numpy as np

    from myrmidon.analysis.snapshots import SnapshotSelectRequest, select_snapshots
    from myrmidon.core.contracts import AtomMapping

    result = select_snapshots(ws_ctx, SnapshotSelectRequest(
        qm_trajectory=native_frames.qm_trajectory, inputs=native_frames.inputs,
        clock_file=native_frames.clock_file, time_ps=110 * 2.418884326505e-5))
    assert result.ok, result.summary
    frame, = result.frames
    assert (frame["step"], frame["native_index"], frame["time_ps"], frame["time_origin"]) == (
        11, 1, pytest.approx(110 * 2.418884326505e-5), "segment_local_reset_counter")
    raw = np.loadtxt(ws_ctx.workspace.root / "native.TRAJECTORY")
    rows = raw[raw[:, 0] == 11, 1:]
    # Recorded OVERLAPS and actual numeric types: QM C/H/O, then solvent O, then H.
    order = np.array([1, 2, 3, 5, 6, 7, 8, 9, 10, 4, *range(11, 1529, 3),
                      *(i for start in range(12, 1529, 3) for i in (start, start + 1))]) - 1
    ref, = (a for a in result.artifacts if a.role == "atom_mapping")
    mapping = AtomMapping.read(ws_ctx.workspace.resolve(ref.path), ref.sha256)
    for target in mapping.targets:
        source = order + 1 if target.target.role == "geometry" else range(1, len(order) + 1)
        for i, atom in enumerate(source, 1):
            assert target.sources(i) == [atom]
            assert target.permuted_ordinal(atom) == i
    expected = np.empty_like(rows)
    expected[order, :3] = (rows[:, :3] + np.array([
        (47.311750177902034 - 20.5) / 2,
        (47.311750177902034 - 22.55) / 2,
        (47.311750177902034 - 18.45) / 2])) * .0529177210859
    expected[order, 3:] = rows[:, 3:] * .0529177210859 / 2.418884326505e-5
    written = mda.Universe(str(ws_ctx.workspace.resolve(frame["structure"])))
    assert np.allclose(written.atoms.positions / 10, expected[:, :3], atol=.000501, rtol=0)
    assert np.allclose(written.atoms.velocities / 10, expected[:, 3:], atol=.000051, rtol=0)
    assert np.allclose(np.loadtxt(ws_ctx.workspace.resolve(frame["geometry"])), rows,
                       atol=5.1e-13, rtol=0)
    assert frame["state"]["structure"]["velocities"] == "available"
    assert frame["state"]["electronic_state"] == "not_included"


def test_energy_temperatures_keep_valid_rows_and_report_unread_rows():
    result = parse_energies("1 0 300\n2 0 broken\n3 0 broken\n4 0\n5 0 nan\n\n")
    assert result.value == {1: 300.0}
    assert sum(row.count for row in result.unread) == 4
    invalid = next(row for row in result.unread if row.count == 2)
    assert invalid.first_row == "2 0 broken"
    assert invalid.section == "ENERGIES"


_OVERLAPS = ["2 11 1 1", "2 12 1 2", "2 13 1 3"]


@pytest.mark.parametrize("overlaps,extra,valid", [
    (_OVERLAPS, [], True),
    (["2 13 1 3", "2 11 1 1", "2 12 1 2"], [], True),
    (["2 11 1 1", "2 12 1 1", "2 13 1 3"], [], False),
    (["2 11 1 1", "2 11 1 2", "2 13 1 3"], [], False),
    (["2 11 1 1", "2 12 1 2", "2 9999 1 3"], [], False),
    (["3 11 1 1", "2 12 1 2", "2 13 1 3"], [], False),
    (_OVERLAPS, ["PARRINELLO-RAHMAN NPT"], False),
    (_OVERLAPS, ["PARRINELLO RAHMAN"], False),
    (_OVERLAPS, ["TRAJECTORY SMALL"], False),
    (_OVERLAPS, ["RESTART COORDINATES VELOCITIES WAVEFUNCTION"], True),
    (_OVERLAPS, ["RESTART CELL"], False),
    (_OVERLAPS, ["RESTART ALL"], False),
    (_OVERLAPS, ["RANDOMIZE CELL", "0.01"], False),
])
def test_native_state_mapping_uses_compiled_atom_identity(overlaps, extra, valid):
    from pathlib import Path

    from myrmidon.engines.gromacs.parse import parse_tpr_atom_identity
    from myrmidon.engines.mimic.cpmd_input import parse_cpmd
    from myrmidon.engines.mimic.trajectory import native_atom_order

    fixtures = Path(__file__).parents[3] / "fixtures"
    identity = parse_tpr_atom_identity((fixtures / "gromacs/dump_s_solvated.out").read_text()).value
    sections = parse_cpmd((fixtures / "cpmd/native_state.inp").read_text())
    # Move the recorded three-atom species to a non-prefix selection; mapping is by IDs,
    # independent of the diagnostic molecule's chemistry or its coordinate values.
    sections["ATOMS"] = sections["ATOMS"][:6]
    start = next(i for i, row in enumerate(sections["MIMIC"]) if row.strip() == "OVERLAPS")
    sections["MIMIC"][start + 1:start + 12] = ["3", *overlaps]
    sections["CPMD"].extend(extra)
    found = native_atom_order(sections, identity)
    assert (found.value is not None, bool(found.unread)) == (valid, not valid)
    expected = ([11, 12, 13, *range(1, 11), *range(14, 1529, 3),
                 *(i for start in range(15, 1529, 3) for i in (start, start + 1))] * valid)
    assert ((found.value or {}).get("native_to_mm") or []) == expected


def test_native_stage_filename(ws_ctx, native_frames):
    from myrmidon.analysis.snapshots import SnapshotSelectRequest, select_snapshots

    ws = ws_ctx.workspace
    tpr = ws.stage("compiled") / native_frames.inputs["tpr"]
    (ws.root / tpr.name).rename(tpr)
    result = select_snapshots(ws_ctx, SnapshotSelectRequest(
        qm_trajectory=native_frames.qm_trajectory, inputs=native_frames.inputs,
        clock_file=native_frames.clock_file, frames=[0]))
    assert result.ok, result.summary
    assert ws.resolve(result.frames[0]["structure"]).is_file()
    event = ws.ledger.get(result.provenance_id)
    assert [a.path for a in event.inputs if a.role == "inputs.tpr"] == [ws.relpath(tpr)]
