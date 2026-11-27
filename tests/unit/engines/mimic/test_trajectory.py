from myrmidon.engines.mimic.trajectory import parse_energies


def test_a_matched_snapshot_records_its_source_state(ws_ctx):
    from pathlib import Path
    from types import SimpleNamespace

    import numpy as np
    import pytest
    from MDAnalysis.lib.formats.libmdaxdr import TRRFile

    from myrmidon.engines.mimic.reader import AU_TIME_PS
    from myrmidon.engines.mimic.trajectory import cut_snapshots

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
    request = SimpleNamespace(qm_trajectory="TRAJECTORY", energies=None,
        trajectory="frames.trr", structure="atoms.gro", clock_file="clock.out",
        time_ps=100 * AU_TIME_PS, target_temperature_k=None, frames=[], n_frames=3,
        output_stage="frames", prefix="frame", output="structures")
    result = cut_snapshots(ws_ctx, request)
    assert result.ok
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
