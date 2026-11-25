from pathlib import Path

import pytest

from myrmidon.engines.structure import gro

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


def _parts(tmp_path, velocities=True):
    """The fixture's protein residue as a host and its two waters as one component."""
    lines = (FIXTURES / "brd4_cut.gro").read_text().splitlines()
    host = _write(tmp_path / "host.gro", lines[2:13], lines[-1])
    water = [r if velocities else r[:44] for r in lines[13:19]]
    return lines, host, _write(tmp_path / "water.gro", water, lines[-1])


def test_combined_rows_equal_the_parts_apart_from_contiguous_serials(tmp_path):
    lines, host, water = _parts(tmp_path)
    out = tmp_path / "complex.gro"
    gro.combine(host, [water], out, "Protein in water + SOL")
    written = out.read_text().splitlines()
    assert (written[0], written[1].strip(), written[-1]) == (
        "Protein in water + SOL", "17", lines[-1])
    assert [r[:5].strip() for r in written[2:-1]] == ["42"] * 11 + ["43"] * 6
    assert [r[15:20].strip() for r in written[2:-1]] == [str(i) for i in range(1, 18)]
    assert [r[5:15] + r[20:] for r in written[2:-1]] == [r[5:15] + r[20:] for r in lines[2:19]]


@pytest.mark.parametrize(("component_moving", "moving"), [(True, True), (False, False)])
def test_velocities_are_carried_only_when_every_part_has_them(tmp_path, component_moving,
                                                              moving):
    _, host, water = _parts(tmp_path, component_moving)
    made = gro.combine(host, [water], tmp_path / "complex.gro", "t")
    assert (made.velocities_nm_ps is not None) == moving


def test_a_five_decimal_part_is_refused_not_rounded(tmp_path):
    _, host, _ = _parts(tmp_path)
    fine = _write(tmp_path / "fine.gro", _rows([1], "10.5f", (6.84712, 3.45834, 2.65156)))
    out = tmp_path / "complex.gro"
    with pytest.raises(gro.GroNotWritten) as refused:
        gro.combine(host, [fine], out, "t")
    assert (refused.value.code, out.exists()) == (gro.PRECISION_NOT_KEPT, False)


def test_a_subset_keeps_residue_numbers_velocities_and_positions(tmp_path):
    source = gro.read(FIXTURES / "brd4_cut.gro")
    made = gro.subset(FIXTURES / "brd4_cut.gro", [(12, 17), (1, 2)], tmp_path / "subset.gro")
    picked = [*range(11, 17), 0, 1]
    assert (list(made.resids), list(made.names), made.box_fields) == (
        list(source.resids[picked]), list(source.names[picked]), source.box_fields)
    assert made.positions_nm == pytest.approx(source.positions_nm[picked], abs=1e-6)
    assert made.velocities_nm_ps == pytest.approx(source.velocities_nm_ps[picked], abs=1e-6)


def test_atoms_are_given_another_files_box_unmoved(tmp_path):
    lines, host, _ = _parts(tmp_path)
    boxed = _write(tmp_path / "boxed.gro", lines[2:13], "   5.00000   6.00000   7.00000")
    made = gro.with_box(host, boxed, tmp_path / "out.gro")
    source = gro.read(host)
    assert (made.box_fields, list(made.names)) == ((5.0, 6.0, 7.0), list(source.names))
    assert made.positions_nm == pytest.approx(source.positions_nm, abs=1e-6)


@pytest.mark.parametrize(("text", "header"), [
    ("t\n0\n   3.00000   4.00000   5.00000\n",
     gro.GroHeader(0, 0, "   3.00000   4.00000   5.00000", (3.0, 4.0, 5.0))),
    ("t\n2\n" + "".join(r + "\n" for r in _rows([1])) + " 3 3 3\n",
     gro.GroHeader(2, 2, "", None)),
    ((FIXTURES / "brd4_cut.gro").read_text(),
     gro.GroHeader(17, 17, "   7.15456   7.15456   5.05904   0.00000   0.00000   0.00000"
                   "   0.00000   3.57727   3.57727",
                   (7.15456, 7.15456, 5.05904, 0.0, 0.0, 0.0, 0.0, 3.57727, 3.57727))),
])
def test_a_header_reads_the_count_and_box_of_a_file_with_no_atom_rows(tmp_path, text, header):
    path = tmp_path / "h.gro"
    path.write_text(text)
    assert gro.header(path) == header


@pytest.mark.parametrize("box", ["3 4", "nan 3 3", "inf 3 3", "bad", ""])
def test_a_header_keeps_an_unread_box_line_as_written(tmp_path, box):
    path = _write(tmp_path / "b.gro", _rows([1]), box)
    assert gro.header(path) == gro.GroHeader(1, 1, box, None)


@pytest.mark.parametrize("count", ["bad", "", "-1", "2 extra"])
def test_an_unread_count_line_is_returned_as_written(tmp_path, count):
    path = _write(tmp_path / "c.gro", _rows([1]), count=count)
    read = gro.header(path)
    assert isinstance(read, gro.GroUnread)
    assert (read.path, read.row, bool(read.reason)) == (str(path), count, True)


def test_displacing_changes_only_the_named_rows(tmp_path):
    source = FIXTURES / "brd4_cut.gro"
    out = tmp_path / "moved.gro"
    made = gro.displaced(source, {1: (0.1, 0.0, 0.0), 12: (0.0, -0.2, 0.05)}, out)
    given, rows = gro.read(source), source.read_text().splitlines()
    written = out.read_text().splitlines()
    unnamed = [i for i in range(17) if i not in (0, 11)]
    assert [written[2 + i][:15] + written[2 + i][20:] for i in unnamed] == [
        rows[2 + i][:15] + rows[2 + i][20:] for i in unnamed]
    assert made.positions_nm[[0, 11]] == pytest.approx(
        given.positions_nm[[0, 11]] + [[0.1, 0.0, 0.0], [0.0, -0.2, 0.05]], abs=1e-6)
    assert (made.velocities_nm_ps, made.box_fields, list(made.resids), list(made.names)) == (
        pytest.approx(given.velocities_nm_ps, abs=1e-6), given.box_fields,
        list(given.resids), list(given.names))


@pytest.mark.parametrize("serial", [0, 18])
def test_a_displacement_naming_an_atom_outside_the_file_is_refused(tmp_path, serial):
    out = tmp_path / "moved.gro"
    with pytest.raises(gro.GroNotWritten) as refused:
        gro.displaced(FIXTURES / "brd4_cut.gro", {serial: (0.1, 0.0, 0.0)}, out)
    assert (refused.value.code, out.exists()) == (gro.NOT_WRITTEN, False)
