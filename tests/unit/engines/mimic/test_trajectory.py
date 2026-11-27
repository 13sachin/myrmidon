import pytest

from myrmidon.engines.mimic.trajectory import parse_energies


@pytest.fixture
def matched_frames(ws_ctx):
    from pathlib import Path
    from types import SimpleNamespace

    import numpy as np
    from MDAnalysis.lib.formats.libmdaxdr import TRRFile, XTCFile

    ws = ws_ctx.workspace
    fixture = Path(__file__).parents[3] / "fixtures" / "cpmd"
    (ws.root / "TRAJECTORY").write_bytes(
        (fixture / "acetone_coupled.TRAJECTORY_4atoms").read_bytes())
    (ws.root / "clock.out").write_text("TIME STEP FOR IONS: 10.0\n")
    atoms = "".join(f"    1ACT     C{i}{i:5d}   0.100   0.100   0.100\n"
                    for i in range(1, 5))
    (ws.root / "atoms.gro").write_text(f"atoms\n4\n{atoms}   3.00000   3.00000   3.00000\n")
    with TRRFile(str(ws.root / "frames.trr"), "w") as out:
        for step in (0, 10):
            out.write(np.zeros((4, 3)), None, None, np.eye(3) * 3, step, float(step), 0., 4)
    with XTCFile(str(ws.root / "frames.xtc"), "w") as out:
        for step in (0, 10):
            out.write(np.zeros((4, 3)), np.eye(3) * 3, step, float(step))
    return SimpleNamespace(qm_trajectory="TRAJECTORY", energies=None,
        trajectory="frames.trr", structure="atoms.gro", clock_file="clock.out",
        time_ps=None, target_temperature_k=None, frames=[0], n_frames=3,
        output_stage="frames", prefix="frame", output="structures")


@pytest.mark.parametrize("updates,files,error,unread", [
    ({}, {}, None, False),
    ({"time_ps": 0., "frames": []}, {}, None, False),
    ({"trajectory": "frames.xtc", "time_ps": 0., "frames": []}, {}, None, False),
    ({"energies": "ENERGIES"}, {"ENERGIES": "1 0 unread\n"}, None, False),
    ({"energies": "ENERGIES", "time_ps": 0., "frames": []},
     {"ENERGIES": "1 0 unread\n"}, None, False),
    ({"clock_file": None}, {}, None, False),
    ({"clock_file": None, "time_ps": 0., "frames": []}, {},
     "SNAPSHOT_TIME_UNAVAILABLE", False),
    ({}, {"clock.out": "unread clock\n"}, None, True),
    ({"time_ps": 0., "frames": []}, {"clock.out": "unread clock\n"},
     "SNAPSHOT_TIME_UNAVAILABLE", True),
    ({"target_temperature_k": 300., "frames": []}, {}, "SNAPSHOT_NO_TEMPERATURES", False),
    ({"target_temperature_k": 300., "frames": [], "energies": "ENERGIES"},
     {"ENERGIES": "1 0 unread\n"}, "SNAPSHOT_NO_COMMON_STEP", True),
    ({}, {"TRAJECTORY": "2 0 0 0 0 0 0\n"}, "SNAPSHOT_NO_COMMON_STEP", False),
    ({}, {"TRAJECTORY": "1 0 0 0 0 0 0\n"}, "SNAPSHOT_GEOMETRY_UNREAD", False),
    ({}, {"TRAJECTORY": "1 unread 0 0 0 0 0\n"}, "SNAPSHOT_GEOMETRY_UNREAD", False),
    ({}, {"frames.trr": "not a trajectory\n"}, "SNAPSHOT_TRAJECTORY_UNREAD", True),
])
def test_a_matched_snapshot_records_its_source_state(ws_ctx, matched_frames, updates, files,
                                                    error, unread):
    from myrmidon.engines.mimic.trajectory import cut_snapshots

    for name, text in files.items():
        (ws_ctx.workspace.root / name).write_text(text)
    vars(matched_frames).update(updates)
    result = cut_snapshots(ws_ctx, matched_frames)
    assert (result.ok, getattr(result.error, "code", None),
            "READER_DATA_UNREAD" in {f.id for f in result.findings}) == (
        error is None, error, unread)


def test_a_matched_snapshot_keeps_the_native_step_and_written_state(ws_ctx, matched_frames):
    from myrmidon.engines.mimic.reader import AU_TIME_PS
    from myrmidon.engines.mimic.trajectory import cut_snapshots

    matched_frames.frames = []
    matched_frames.time_ps = 100 * AU_TIME_PS
    result = cut_snapshots(ws_ctx, matched_frames)
    frame, = result.frames
    assert (frame["step"], frame["native_index"], frame["time_ps"]) == (
        11, 1, pytest.approx(100 * AU_TIME_PS))
    assert frame["state"]["geometry"]["velocities"] == "available"
    assert frame["state"]["structure"]["velocities"] == "unavailable"
    assert frame["state"]["electronic_state"] == "not_included"


def test_energy_temperatures_keep_valid_rows_and_report_unread_rows():
    result = parse_energies("1 0 300\n2 0 broken\n3 0 broken\n4 0\n5 0 nan\n\n")
    assert result.value == {1: 300.0}
    assert sum(row.count for row in result.unread) == 4
    invalid = next(row for row in result.unread if row.count == 2)
    assert invalid.first_row == "2 0 broken"
    assert invalid.section == "ENERGIES"


def test_empty_energy_table_is_not_a_parse_failure():
    result = parse_energies("\n")
    assert result.value == {}
    assert result.unread == []


@pytest.mark.parametrize("overlaps,valid", [
    (["2 11 1 1", "2 12 1 2", "2 13 1 3"], True),
    (["2 13 1 3", "2 11 1 1", "2 12 1 2"], True),
    (["2 11 1 1", "2 12 1 1", "2 13 1 3"], False),
    (["2 11 1 1", "2 11 1 2", "2 13 1 3"], False),
    (["2 11 1 1", "2 12 1 2", "2 9999 1 3"], False),
    (["3 11 1 1", "2 12 1 2", "2 13 1 3"], False),
])
def test_native_state_mapping_uses_compiled_atom_identity(overlaps, valid):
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
    found = native_atom_order(sections, identity)
    assert (found.value is not None, bool(found.unread)) == (valid, not valid)
    expected = ([11, 12, 13, *range(1, 11), *range(14, 1529, 3),
                 *(i for start in range(15, 1529, 3) for i in (start, start + 1))] * valid)
    assert ((found.value or {}).get("native_to_mm") or []) == expected
