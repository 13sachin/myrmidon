from pathlib import Path
from types import SimpleNamespace

import pytest

from myrmidon.engines.gromacs.system import (
    coupling_groups,
    forcefield,
    list_forcefields,
    restraint_defines,
    starting_state,
    subsystems_of,
)

FIXTURES = Path(__file__).parents[3] / "fixtures"
ACETONE_TOP = FIXTURES / "acetone" / "acetone_equilibrated.top"
TRPCAGE_TOP = FIXTURES / "gromacs" / "pdb2gmx_trpcage" / "topol.top"
TRPCAGE_ATOMS, TRPCAGE_ALL = 304, 334  # 304 protein atoms and 10 three-site waters
SPLIT_NDX = (f"[ System ]\n{' '.join(map(str, range(1, TRPCAGE_ALL + 1)))}\n"
             f"[ Protein_Other ]\n{' '.join(map(str, range(1, TRPCAGE_ATOMS + 1)))}\n"
             "[ Water_and_ions ]\n"
             f"{' '.join(map(str, range(TRPCAGE_ATOMS + 1, TRPCAGE_ALL + 1)))}\n")


def _written(tmp_path, text: str) -> Path:
    (tmp_path / "topol.top").write_text(text)
    return tmp_path / "topol.top"


# (topology, the force field it includes)
FORCEFIELDS = [
    (ACETONE_TOP, "amber03"),
    (TRPCAGE_TOP, "amber99sb-ildn"),
]


@pytest.mark.parametrize("top,family", FORCEFIELDS)
def test_a_systems_force_field_is_the_one_its_topology_includes(top, family):
    assert forcefield(top).value == family


@pytest.mark.parametrize("text,family", [
    ('#include "charmm36-jul2022.ff/forcefield.itp"\n', "charmm36-jul2022")])
def test_a_force_field_is_named_by_its_directory(tmp_path, text, family):
    assert forcefield(_written(tmp_path, text)).value == family


def test_a_topology_that_includes_no_force_field_names_none(tmp_path):
    assert forcefield(_written(tmp_path, "[ system ]\nno force field named\n")) is None


# pdb2gmx's own topology switches the protein's POSRES, never the water's POSRES_WATER
@pytest.mark.parametrize("top,define", [(ACETONE_TOP, ""), (TRPCAGE_TOP, "-DPOSRES")])
def test_the_restraints_a_topology_offers_are_its_solutes(top, define):
    assert restraint_defines(top, []).value == define


# (topology, index, tc-grps): an index that splits the system into solute and Water_and_ions
# couples those two
COUPLING = [
    (ACETONE_TOP, None, "System"),
    (TRPCAGE_TOP, None, "Protein Non-Protein"),
    (TRPCAGE_TOP, SPLIT_NDX, "Protein_Other Water_and_ions"),
]


@pytest.mark.parametrize("top,ndx,tc_grps", COUPLING)
def test_the_coupling_groups_are_read_from_the_systems_own_files(tmp_path, top, ndx, tc_grps):
    index = tmp_path / "index.ndx"
    index.write_text(ndx or "")
    groups = coupling_groups(top, [], index if ndx else None)
    assert (groups.value, groups.origin.startswith("system:coupling_groups")) == (tc_grps, True)


# a structure with velocities continues a run; one without starts from rest
@pytest.mark.parametrize("gro,state", [
    (FIXTURES / "gromacs" / "trpcage_water.gro", {"continuation": "no", "gen-vel": "yes"}),
    (FIXTURES / "acetone" / "acetone_equilibrated.gro", {"continuation": "yes", "gen-vel": "no"}),
])
def test_a_run_starts_from_rest_unless_its_structure_carries_velocities(gro, state):
    assert {f.key: f.value for f in starting_state(gro)} == state


_ROWS = ("    1ALA     CA    1   1.000   1.000   1.000",
         "    1ALA     CB    2   1.100   1.000   1.000")


@pytest.mark.parametrize("name,rows,continued", [
    ("moving.gro", [r + "  0.1000  0.1000  0.1000" for r in _ROWS], "yes"),
    ("at_rest.gro", list(_ROWS), "no"),
    ("short.gro", _ROWS[:1], "no"),
    ("moving.pdb", [r + "  0.1000  0.1000  0.1000" for r in _ROWS], "no"),
])
def test_a_structure_with_velocities_on_its_atom_rows_continues_a_run(tmp_path, name, rows,
                                                                       continued):
    structure = tmp_path / name
    structure.write_text("t\n    2\n" + "".join(r + "\n" for r in rows) + "   3.0   3.0   3.0\n")
    assert {f.key: f.value for f in starting_state(structure)}["continuation"] == continued


def test_the_parts_of_a_system_are_read_from_its_topology(tmp_path):
    parts = subsystems_of(_written(tmp_path, (
        "[ moleculetype ]\nProtein_chain_A 3\n[ atoms ]\n"
        "1 CT 1 ALA CA 1 0.1 12\n2 CT 1 ALA CB 2 0.0 12\n"
        "[ moleculetype ]\nLIG 3\n[ atoms ]\n1 c3 1 LIG C1 1 0.5 12\n2 c3 1 LIG C2 2 0.5 12\n"
        "[ moleculetype ]\nPOPC 3\n[ atoms ]\n1 c3 1 POPC C1 1 0 12\n2 c3 1 POPC C2 1 0 12\n"
        '#include "heme.itp"\n#include "ions.itp"\n'
        "[ system ]\nx\n[ molecules ]\n"
        "Protein_chain_A 1\nLIG 2\nPOPC 64\nHEM 1\nSOL 100\nNA 3\nCL 2\n")), []).value
    assert ({k: v["kind"] for k, v in parts.items()}, parts["ligand"]["charge"],
            parts["cofactor"]["charge"], parts["ions"]["molecules"]) == (
        {"protein": "protein", "ligand": "ligand", "membrane": "membrane",
         "cofactor": "cofactor", "solvent": "solvent", "ions": "ions"},
        2.0,  # both copies
        None,  # its definition was not read
        ["NA", "CL"])


def test_a_stage_index_keeps_classical_groups_and_replaces_the_quantum_group(tmp_path):
    from myrmidon.engines.gromacs.index import ndx_groups
    from myrmidon.engines.gromacs.system import stage_index

    system = tmp_path / "system.ndx"
    system.write_text("[ Solute ]\n1 2\n[ Water_and_ions ]\n3 4\n[ QM ]\n2\n")
    region = tmp_path / "region.ndx"
    region.write_text("[ QM ]\n1\n")
    output = stage_index(system, region, tmp_path / "stage.ndx")
    assert ndx_groups(output.read_text()) == [
        ("Solute", [1, 2]), ("Water_and_ions", [3, 4]), ("QM", [1])]


@pytest.mark.parametrize("has_system", [False, True])
def test_an_index_with_only_the_partition_preserves_its_bytes(tmp_path, has_system):
    from myrmidon.engines.gromacs.system import stage_index

    region = tmp_path / "region.ndx"
    original = "; selected atoms\n[ QMatoms ]\n   1  2\n"
    region.write_text(original)
    output = stage_index(region if has_system else None, region, tmp_path / "stage.ndx")
    assert output.read_text() == original


@pytest.mark.parametrize("line,shape,lengths", [
    ("3 3 3", "cubic", [3, 3, 3]),
    ("3 4 5", "rectangular", [3, 4, 5]),
    ("3 3 3 0 0 0 0 0 0", "cubic", [3, 3, 3]),
    ("2 2 1.41421356 0 0 0 0 1 1", "triclinic", [2, 2, 2]),
    ("3 4 5 0 0 1 0 0 2", "triclinic", [3, 17 ** .5, 29 ** .5]),
])
def test_box_geometry_reads_all_vectors(tmp_path, line, shape, lengths):
    from myrmidon.engines.gromacs.system import box_geometry

    structure = tmp_path / "system.gro"
    structure.write_text(f"system\n0\n{line}\n")
    box = box_geometry(structure).value
    assert (box.shape, box.lengths_nm) == (shape, pytest.approx(lengths))


@pytest.mark.parametrize("line", ["0 0 0", "3 4", "nan 3 3", "-3 3 3", "bad"])
def test_an_unreadable_box_has_unknown_geometry(tmp_path, line):
    from myrmidon.engines.gromacs.system import box_geometry

    structure = tmp_path / "system.gro"
    structure.write_text(f"system\n0\n{line}\n")
    read = box_geometry(structure)
    assert read.value.shape == "unknown"
    assert read.unread[0].first_row == line
    assert read.findings(str(structure))[0].details["file"] == str(structure)


@pytest.mark.parametrize("name,existing", [
    ("ActiveSite", "QM_analysis"), ("QMatoms", "QM_old"),
])
def test_a_derived_index_identifies_the_partition_group_without_guessing(tmp_path, name, existing):
    from myrmidon.engines.gromacs.system import qm_group, stage_index

    system = tmp_path / "system.ndx"
    system.write_text(f"[ {existing} ]\n2 3\n")
    region = tmp_path / "region.ndx"
    region.write_text(f"[ {name} ]\n1\n")
    made = stage_index(system, region, tmp_path / "stage.ndx")
    assert qm_group(made).value.value == name


def test_a_changed_stage_index_cannot_reuse_its_recorded_group_identity(tmp_path):
    from myrmidon.engines.gromacs.system import qm_group, stage_index

    region = tmp_path / "region.ndx"
    region.write_text("[ ActiveSite ]\n1\n")
    made = stage_index(None, region, tmp_path / "stage.ndx")
    made.write_text("[ QM_other ]\n2\n")
    read = qm_group(made)
    assert read.value is None
    assert read.unread


@pytest.mark.parametrize("count", ["bad", "", "-1", "2 extra"])
def test_invalid_atom_counts_remain_visible_in_layout(tmp_path, count):
    from myrmidon.engines.gromacs.layout import layout_facts
    from myrmidon.engines.gromacs.system import atom_count

    structure = tmp_path / "system.gro"
    structure.write_text(f"system\n{count}\n3 3 3\n")
    read = atom_count(structure)
    assert read.value is None
    assert read.unread[0].first_row == count
    layout = layout_facts({"structure": structure})
    assert "atoms" not in layout.value
    assert layout.unread == read.unread


@pytest.mark.parametrize("content", ["{", "[]", '{"qm_group": "QM"}'])
def test_unread_group_identity_reaches_system_facts(tmp_path, content):
    from myrmidon.engines.file_origin import sidecar_path
    from myrmidon.engines.gromacs.system import system_facts

    ndx = tmp_path / "system.ndx"
    ndx.write_text("[ QM ]\n1\n")
    side = sidecar_path(ndx.parent, ndx.name)
    side.write_text(content)
    read = system_facts(ndx=ndx)
    assert "QMMM-grps" not in read.value
    assert read.findings("system")[0].details["file"] == str(side)


def test_absent_group_identity_and_empty_structure_are_readable(tmp_path):
    from myrmidon.engines.gromacs.system import atom_count, qm_group

    ndx = tmp_path / "system.ndx"
    ndx.write_text("[ System ]\n1\n")
    assert qm_group(ndx).value is None
    assert not qm_group(ndx).unread
    structure = tmp_path / "system.gro"
    structure.write_text("empty\n0\n3 3 3\n")
    assert atom_count(structure).value.value == "0"
    assert not atom_count(structure).unread


def test_unread_box_does_not_publish_geometry_facts(tmp_path):
    from myrmidon.engines.gromacs.system import system_facts

    structure = tmp_path / "system.gro"
    structure.write_text("system\n0\nbad box\n")
    read = system_facts(structure=structure, rules={"box", "atoms"})
    assert set(read.value) == {"atoms"}
    assert read.unread[0].first_row == "bad box"
    assert not system_facts(structure=structure, rules={"atoms"}).unread


@pytest.mark.parametrize("reader", ["atom_count", "box_geometry", "qm_group"])
def test_missing_system_input_preserves_read_failure(tmp_path, reader):
    from myrmidon.engines.gromacs import system

    source = tmp_path / "missing"
    read = getattr(system, reader)(source)
    assert len(read.unread) == 1
    assert read.findings("inputs")[0].details["file"] == str(source)


@pytest.mark.parametrize("charge", ["bad", "nan", "inf", ""])
def test_subsystem_charge_is_unknown_if_any_atom_charge_is_unread(charge):
    from myrmidon.engines.gromacs.system import parts_of_text

    text = ("[ moleculetype ]\nMOL 3\n[ atoms ]\n"
            "1 CT 1 LIG C1 1 0.5 12\n"
            f"2 CT 1 LIG C2 2 {charge}\n"
            "[ molecules ]\nMOL 2\n")
    read = parts_of_text(text)
    assert read.value["ligand"]["charge"] is None
    assert read.unread[0].section == "atoms"
    assert "2 CT 1 LIG C2" in read.unread[0].first_row


def _forcefield_dir(tmp_path, *, c_tdb=True):
    ff = tmp_path / "top" / "amber99sb-ildn.ff"
    ff.mkdir(parents=True)
    (tmp_path / "top" / "charmm27.ff").mkdir()
    (ff / "aminoacids.rtp").write_text(
        "[ bondedtypes ]\n 1 1 9 4\n[ GLH ]\n [ atoms ]\n N N -0.4 1\n [ bonds ]\n N CA\n"
        "[ NGLH ] ; amino terminus\n [ atoms ]\n N N 0.1 1\n[ ALA ]\n [ impropers ]\n C CA\n")
    (ff / "aminoacids.n.tdb").write_text("[ NH3+ ]\n[ replace ]\n N N NH3\n[ add ]\n 3 4 H\n")
    if c_tdb:
        (ff / "aminoacids.c.tdb").write_text("[ COO- ]\n[ replace ]\n C C C\n[ delete ]\n O\n")
    return SimpleNamespace(engines={"gromacs": SimpleNamespace(data_dir=str(tmp_path / "top"))})


@pytest.mark.parametrize("query,c_tdb,expected", [
    ("", True, {"forcefields": ["amber99sb-ildn", "charmm27"], "forcefield": None,
                "residues": [], "n_termini": [], "c_termini": [], "unread": []}),
    ("amber99sb-ildn", True, {"forcefield": "amber99sb-ildn",
                              "residues": ["GLH", "NGLH", "ALA"], "n_termini": ["NH3+"],
                              "c_termini": ["COO-"], "unread": []}),
    ("amber99sb-ildn GLH", True, {"residues": ["GLH", "NGLH"], "n_termini": [],
                                  "c_termini": []}),
    ("amber99sb-ildn termini", True, {"residues": [], "n_termini": ["NH3+"],
                                      "c_termini": ["COO-"]}),
    ("amber99sb-ildn", False, {"c_termini": [], "unread": [
        {"file": "aminoacids.c.tdb", "reason": "not read: No such file or directory"}]}),
    ("a", True, {"forcefield": None, "residues": []}),
])
def test_the_residues_and_termini_of_a_force_field_are_read_from_its_database(
        tmp_path, query, c_tdb, expected):
    found = list_forcefields(_forcefield_dir(tmp_path, c_tdb=c_tdb), query)
    assert {k: found[k] for k in expected} == expected
