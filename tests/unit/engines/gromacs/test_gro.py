from pathlib import Path

import pytest

from myrmidon.engines.gromacs import gro

FIXTURES = Path(__file__).resolve().parents[3] / "fixtures" / "gro"


def _rows(numbers, fmt="8.3f", xyz=(0.1, 0.2, 0.3)):
    return [f"{n:5d}SOL     OW{i + 1:5d}" + "".join(f"{v:{fmt}}" for v in xyz)
            for i, n in enumerate(numbers)]


def _write(path, rows, box=" 3 3 3", count=None):
    path.write_text("t\n" + f"{len(rows) if count is None else count}\n"
                    + "".join(r + "\n" for r in rows) + box + "\n")
    return path


def test_a_file_is_read_with_its_residue_numbers_velocities_and_nine_field_box():
    read = gro.read(FIXTURES / "brd4_cut.gro")
    assert (read.n_atoms, list(read.resids[[0, 10, 11, 16]]), list(read.resnames[[0, 11]]),
            list(read.names[[0, 16]]), read.box_fields, read.decimals) == (
        17, [42, 42, 170, 171], ["SER", "SOL"], ["N", "HW2"],
        (7.15456, 7.15456, 5.05904, 0.0, 0.0, 0.0, 0.0, 3.57727, 3.57727), 3)
    assert read.positions_nm[0] == pytest.approx([6.847, 3.458, 2.651], abs=1e-6)
    assert read.velocities_nm_ps[0] == pytest.approx([-0.1523, 0.4547, 0.1701], abs=1e-6)


def test_residue_numbers_continue_past_the_wrapped_column(tmp_path):
    read = gro.read(_write(tmp_path / "w.gro", _rows([99998, 99999, 0, 1])))
    assert (list(read.resids), read.velocities_nm_ps, read.box_fields) == (
        [99998, 99999, 100000, 100001], None, (3.0, 3.0, 3.0))


@pytest.mark.parametrize(("rows", "count", "box"), [
    (["    1SOL     OW    1   abc     0.200   0.300"], None, " 3 3 3"),
    (_rows([1, 2]), 3, " 3 3 3"),
    (_rows([1]), "1 extra", " 3 3 3"),
    (_rows([1]), None, "3 3"),
    ([], 0, " 3 3 3"),
])
def test_a_malformed_coordinate_and_a_short_file_are_unread_with_the_reason(
        tmp_path, rows, count, box):
    path = _write(tmp_path / "bad.gro", rows, box, count)
    read = gro.read(path)
    assert isinstance(read, gro.GroUnread)
    assert (read.path, bool(read.reason)) == (str(path.resolve()), True)


def test_the_decimals_of_a_five_decimal_file_are_stated(tmp_path):
    rows = _rows([1, 2], "10.5f", (6.84712, 3.45834, 2.65156))
    read = gro.read(_write(tmp_path / "f.gro", rows))
    assert read.decimals == 5
    assert read.positions_nm[0] == pytest.approx([6.84712, 3.45834, 2.65156], abs=1e-6)
