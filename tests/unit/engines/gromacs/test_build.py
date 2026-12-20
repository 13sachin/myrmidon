from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from myrmidon.engines.gromacs.build import (
    bulk_water,
    ion_charges,
    layout_groups,
    salt_of,
    solvation_findings,
    structure_findings,
    with_water_model,
)
from myrmidon.engines.gromacs.prep import SOLVATED_DENSITY, water_density

ACETONE = Path(__file__).parents[3] / "fixtures" / "acetone"
GMX = Path(__file__).parents[3] / "fixtures" / "gromacs"


def _moltype(name, n, charge=0.0):
    rows = "".join(f"{i} X 1 {name} A{i} {i} {charge if i == 1 else 0.0} 1.0\n"
                   for i in range(1, n + 1))
    return f"[ moleculetype ]\n{name} 3\n[ atoms ]\n{rows}\n"


#: a protein with three crystal waters kept before its ligand, then the bulk water and ions
HOLO = (_moltype("Protein_chain_A", 10) + _moltype("SOL", 3) + _moltype("LIG", 4)
        + _moltype("NA", 1, 1.0) + "[ system ]\nx\n[ molecules ]\n"
        "Protein_chain_A 1\nSOL 3\nLIG 1\nSOL 20\nNA 2\n")
HOLO_ATOMS = 10 + 9 + 4 + 60 + 2


@pytest.fixture
def holo(tmp_path):
    (tmp_path / "topol.top").write_text(HOLO)
    return tmp_path / "topol.top"


def test_the_bulk_water_is_the_last_water_row_apart_from_crystal_waters(holo):
    assert bulk_water(holo, HOLO_ATOMS, ()) == ("SOL", list(range(24, 84)))


def test_the_solute_and_its_water_and_ions_are_the_atoms_the_topology_lays_out_for_each(holo):
    """Crystal waters are water to the index; genion's bulk group keeps them apart."""
    solute, solvent = layout_groups(holo, HOLO_ATOMS, ())
    assert (solute, solvent) == ([*range(1, 11), *range(20, 24)],
                                 [*range(11, 20), *range(24, 84), 84, 85])


def test_a_layout_the_structure_does_not_match_is_not_followed(holo):
    assert (bulk_water(holo, HOLO_ATOMS + 1, ()), layout_groups(holo, HOLO_ATOMS + 1, ())) == (
        None, None)


def test_a_topology_that_defines_no_water_includes_the_models_before_its_system():
    text = with_water_model("[ moleculetype ]\nACT 3\n[ system ]\nx\n", "amber03", "spc")
    assert text.index('#include "amber03.ff/spc.itp"') < text.index("[ system ]")


# (the molecules a force field's ions.itp defines, with their charge; the salt a build adds)
SALTS = [
    ({"NA": 1, "CL": -1, "MG": 2}, ("NA", "CL")),
    ({"SOD": 1, "CLA": -1}, ("SOD", "CLA")),  # CHARMM's names
    ({"MG": 2, "ZN": 2}, (None, None)),
]


@pytest.mark.parametrize("ions,salt", SALTS)
def test_the_salt_added_is_named_as_the_force_fields_ions_name_it(ions, salt):
    assert salt_of(ions) == salt


def test_an_ions_charge_is_its_atoms_rounded(tmp_path):
    (tmp_path / "ions.itp").write_text(_moltype("NA", 1, 1.0) + _moltype("CL", 1, -0.9999))
    assert ion_charges(tmp_path / "ions.itp").value == {"NA": 1, "CL": -1}


@pytest.mark.parametrize("gro,solvated", [("acetone_equilibrated.gro", True),
                                          ("acetone_alone.gro", False)])
def test_a_box_is_solvated_when_its_water_is_as_dense_as_a_liquids(gro, solvated):
    density = water_density(ACETONE / gro).value[2]
    assert (density > SOLVATED_DENSITY) is solvated


def test_unread_density_is_not_reported_as_a_completed_solvation_check(ws_ctx):
    path = ws_ctx.workspace.stage("input") / "box.gro"
    path.write_text("empty\n0\ninvalid\n")
    findings, checked = solvation_findings(ws_ctx, ws_ctx.workspace.relpath(path))
    assert (checked, [(f.id, f.details.get("section")) for f in findings]) == (
        ["input_files"], [("READER_DATA_UNREAD", "box")])


def test_a_prepared_structure_that_is_not_gro_is_refused_by_the_engine():
    """A parametrised system's structure given beside its topology is read as a .gro."""
    p = NS(structure="system.pdb", topology="system.top")
    assert [f.id for f in structure_findings(p)] == ["BUILD_STRUCTURE_NOT_GRO"]


@pytest.fixture
def rebox_source(tmp_path):
    from myrmidon.core.manifest import Component, Manifest

    top = tmp_path / "source.top"
    top.write_text("[ system ]\nmixture\n[ molecules ]\nLIG 1\nSOL 1\nCAT 2\n")
    gro = tmp_path / "source.gro"
    lines = [f"{i:5d}{res:<5}{name:>5}{i:5d}{i * .1:8.3f}{.2:8.3f}{.3:8.3f}"
             for i, (res, name) in enumerate(
                 [("LIG", "C1"), ("LIG", "O1"), ("SOL", "OW"), ("CAT", "X"),
                  ("CAT", "X")], 1)]
    gro.write_text("mixture\n5\n" + "\n".join(lines) + "\n3 3 3\n")
    manifest = Manifest(n_atoms=5, components=[
        Component(id="LIG#1", molecule="LIG", kind="ligand", index=1, start=1,
                  atoms_per_copy=2, charge=-2),
        Component(id="SOL#1", molecule="SOL", kind="solvent", index=1, start=3,
                  atoms_per_copy=1, charge=0),
        Component(id="CAT#1-2", molecule="CAT", kind="ions", index=1, start=4,
                  atoms_per_copy=1, copies=2, charge=1)])
    target = tmp_path / "new"
    target.mkdir()
    return gro, top, manifest, target


def test_reboxing_keeps_the_solute_coordinates(rebox_source):
    from myrmidon.engines.gromacs.build import rebox_solute
    from myrmidon.engines.structure import gro as coordinates

    gro, top, manifest, target = rebox_source
    made, _, _ = rebox_solute(gro, top, manifest, target)
    kept, source = coordinates.read(made), coordinates.read(gro)
    assert (list(kept.resids), list(kept.names), kept.positions_nm.tolist()) == (
        list(source.resids[:2]), list(source.names[:2]), source.positions_nm[:2].tolist())


def test_reboxing_records_each_original_counterion_population(rebox_source):
    from myrmidon.engines.gromacs.build import rebox_solute

    _, _, ions = rebox_solute(*rebox_source)
    assert ions == {"CAT": (2, 1)}


def test_reboxing_removes_only_solvent_and_ion_molecule_rows(rebox_source):
    from myrmidon.engines.gromacs.build import rebox_solute
    from myrmidon.engines.gromacs.itp import molecule_layout

    _, top, _ = rebox_solute(*rebox_source)
    assert [(name, n) for name, n, _ in molecule_layout(top.read_text())] == [("LIG", 1)]


def _rebox(ws_ctx, solvated, engine, monkeypatch):
    """The solvated acetone reboxed; recorded quick-call outputs
    exercise command construction, not engine chemistry."""
    from myrmidon.core.manifest import Component, Manifest
    from myrmidon.engines.gromacs import build
    from myrmidon.tools.structure import BuildParams

    ws = ws_ctx.workspace
    ws.resolve(solvated["structure"]).write_bytes((GMX / "build_genion.gro").read_bytes())
    ws.resolve(solvated["topology"]).write_bytes((GMX / "build_genion.top").read_bytes())
    source = Manifest(n_atoms=993, components=[
        Component(id="solute", molecule="ACT", kind="ligand", index=1, start=1,
                  atoms_per_copy=10, charge=0),
        Component(id="water", molecule="SOL", kind="solvent", index=1, start=11,
                  atoms_per_copy=3, copies=327, charge=0),
        Component(id="cation", molecule="NA", kind="ions", index=1, start=992,
                  atoms_per_copy=1, charge=1),
        Component(id="anion", molecule="CL", kind="ions", index=1, start=993,
                  atoms_per_copy=1, charge=-1)])
    manifests = iter([source, None])
    monkeypatch.setattr(build, "system_manifest", lambda *a, **kw: next(manifests))
    engine.answer("gromacs", "editconf", writes={"-o": GMX / "build_editconf.gro"})
    engine.answer("gromacs", "solvate", writes={
        "-o": GMX / "build_solvate.gro", "-p": GMX / "build_solvate.top"})
    engine.answer("gromacs", "grompp", writes={"-o": "compiled input\n"})
    engine.answer("gromacs", "genion", writes={
        "-o": GMX / "build_genion.gro", "-p": GMX / "build_genion.top"})
    engine.answer("gromacs", "make_ndx", writes={"-o": GMX / "build_make_ndx.ndx"})
    return build.build_system(ws_ctx, BuildParams(
        rebox_from=solvated["structure"], topology=solvated["topology"],
        box_type="cubic", distance_nm=1.2, water="spc"))


@pytest.fixture
def restored_ion_commands(ws_ctx, solvated, engine, monkeypatch):
    result = _rebox(ws_ctx, solvated, engine, monkeypatch)
    assert result.ok, result.summary
    return engine


def test_restoration_names_each_species_with_its_signed_valence_and_exact_count(
        restored_ion_commands):
    calls = restored_ion_commands.argv("gromacs", "genion")
    assert [a[a.index("-p") + 2:a.index("-p") + 8] for a in calls] == [
        ["-pname", "NA", "-pq", "1", "-np", "1"],
        ["-nname", "CL", "-nq", "-1", "-nn", "1"]]


def test_each_ion_restoration_pass_reads_the_previous_pass_output(restored_ion_commands):
    ions = restored_ion_commands.argv("gromacs", "genion")
    compiles = restored_ion_commands.argv("gromacs", "grompp")
    assert (compiles[1][compiles[1].index("-c") + 1],
            compiles[1][compiles[1].index("-p") + 1]) == (
                ions[0][ions[0].index("-o") + 1], ions[0][ions[0].index("-p") + 1])


def test_unread_atom_charge_cannot_be_reported_as_a_partial_net_charge(tmp_path):
    from myrmidon.engines.gromacs.build import _net_charge

    top = tmp_path / "system.top"
    top.write_text("[ moleculetype ]\nIon 1\n[ atoms ]\n1 X 1 ION X 1 bad 1\n"
                   "[ system ]\nions\n[ molecules ]\nIon 1\n")
    result = _net_charge(top, ())
    assert (result.value, result.unread[0].section) == (None, "atoms")


def test_explicit_molecule_charges_do_not_require_forcefield_parameters(tmp_path):
    from myrmidon.engines.gromacs.build import _net_charge

    top = tmp_path / "system.top"
    top.write_text('#include "forcefield.itp"\n[ moleculetype ]\nPeptide 3\n'
                   '[ atoms ]\n1 N 1 GLY N 1 1.0 14\n[ molecules ]\nPeptide 2\n')
    result = _net_charge(top, ())
    assert (result.value, result.unread) == (2.0, [])


def test_missing_molecule_charges_retain_missing_include_evidence(tmp_path):
    from myrmidon.engines.gromacs.build import _net_charge

    top = tmp_path / "system.top"
    top.write_text('#include "peptide.itp"\n[ molecules ]\nPeptide 2\n')
    result = _net_charge(top, ())
    assert (result.value, [(u.section, u.first_row) for u in result.unread]) == (
        None, [("include", "peptide.itp")])


@pytest.fixture
def build_inputs(ws_ctx, engine):
    """One supplied solute, with recorded outputs for each subsequent engine step."""
    stage = ws_ctx.workspace.stage('input')
    for name in ('acetone_alone.gro', 'acetone_alone.top', 'acetone.itp'):
        (stage / name).write_bytes((ACETONE / name).read_bytes())
    engine.answer('gromacs', 'editconf', writes={'-o': GMX / 'build_editconf.gro'})
    engine.answer('gromacs', 'solvate', writes={
        '-o': GMX / 'build_solvate.gro', '-p': GMX / 'build_solvate.top'})
    engine.answer('gromacs', 'grompp', writes={'-o': 'recorded run-input placeholder',
                                                '-pp': GMX / 'build_grompp_pp.top'})
    engine.answer('gromacs', 'genion', writes={
        '-o': GMX / 'build_genion.gro', '-p': GMX / 'build_genion.top'})
    engine.answer('gromacs', 'make_ndx', writes={'-o': GMX / 'build_make_ndx.ndx'})
    return dict(structure=ws_ctx.workspace.relpath(stage / 'acetone_alone.gro'),
                topology=ws_ctx.workspace.relpath(stage / 'acetone_alone.top'),
                box_type='cubic', distance_nm=1.2, water='spc',
                positive_ion='NA', negative_ion='CL', concentration_mol_l=0.15)


@pytest.mark.parametrize('command,overrides,code', [
    ('pdb2gmx', {'topology': None, 'forcefield': 'amber03'}, 'GMX_PDB2GMX_FAILED'),
    ('editconf', {}, 'GMX_EDITCONF_FAILED'),
    ('solvate', {}, 'GMX_SOLVATE_FAILED'),
    ('grompp', {}, 'GROMPP_FAILED'),
    ('genion', {}, 'GMX_GENION_FAILED'),
    ('make_ndx', {}, 'GMX_MAKE_NDX_FAILED'),
])
def test_every_engine_step_failure_is_its_own_code(ws_ctx, engine, build_inputs,
                                                 command, overrides, code):
    from myrmidon.engines.gromacs.build import build_system
    from myrmidon.tools.structure import BuildParams

    engine.answer('gromacs', command, returncode=1, stderr='Fatal error:\ninput rejected\n')
    result = build_system(ws_ctx, BuildParams(**{**build_inputs, **overrides}))
    assert not result.ok and result.error.code == code


def _build_with_terminus(ws_ctx, engine, start):
    from dataclasses import replace

    from myrmidon.engines.gromacs.build import build_system
    from myrmidon.tools.structure import BuildParams

    recorded = GMX / 'pdb2gmx_choices'
    stage = ws_ctx.workspace.stage('input')
    structure = stage / 'protein.pdb'
    structure.write_bytes((recorded / 'two_chains.pdb').read_bytes())
    text = (recorded / 'session.txt').read_text().replace(
        'Start terminus LYS-1: NH2', 'Start terminus LYS-1: NH3+')
    engine.answer('gromacs', 'pdb2gmx', stdout=text, writes={
        '-o': recorded / 'processed.gro', '-p': recorded / 'processed.top',
        '-i': recorded / 'posre.itp'})
    # Stop after preparation so the test inspects its finding, independent of compilation.
    engine.answer('gromacs', 'make_ndx', returncode=1, stderr='index unavailable')
    replies = []

    def port(name, argv, cwd, stdin, env, timeout):
        if argv[1] == 'pdb2gmx':
            assert all(flag in argv for flag in ('-ter', '-ss', '-ignh'))
            assert argv[argv.index('-merge') + 1] == 'interactive'
            assert callable(stdin)
            replies.append(stdin(text))
            stdin = None
        return engine(name, argv, cwd, stdin, env, timeout)

    result = build_system(replace(ws_ctx, process=port), BuildParams(
        structure=ws_ctx.workspace.relpath(structure), forcefield='charmm27', water='tip3p',
        solvate=False, neutralize=False, ignore_hydrogens=True,
        termini={'A': {'start': 'NH3+', 'end': 'COO-'},
                  'B': {'start': start, 'end': 'COOH'}},
        disulfides=[('A:CYS6', 'B:CYS6')], merge_chains=[('A', 'B')]))
    return result, replies


def test_an_unavailable_terminus_stops_preparation(ws_ctx, engine):
    result, _ = _build_with_terminus(ws_ctx, engine, 'absent')
    assert not result.ok and result.failed_step == 'pdb2gmx'
    assert any(f.id == 'BUILD_CHOICE_UNANSWERED'
               and f.needs == ['termini', 'disulfides', 'merge_chains']
               for f in result.findings)
    assert not engine.calls


def test_a_terminus_the_engine_did_not_apply_is_stated(ws_ctx, engine):
    result, replies = _build_with_terminus(ws_ctx, engine, 'NH2')
    assert replies == [(GMX / 'pdb2gmx_choices' / 'answers.txt').read_text()]
    assert any(f.id == 'BUILD_CHOICE_NOT_APPLIED' and f.details == {
        'kind': 'terminus', 'chain': 'B', 'segment': 1, 'side': 'start',
        'requested': 'NH2', 'actual': 'NH3+'}
               for f in result.findings)
    assert result.failed_step == 'index'


def test_a_failed_step_names_the_call_that_continues_from_the_completed_files(
        ws_ctx, engine, build_inputs):
    from myrmidon.engines.gromacs.build import build_system
    from myrmidon.tools.structure import BuildParams

    engine.answer('gromacs', 'grompp', returncode=1, stderr='Fatal error:\ninput rejected\n')
    result = build_system(ws_ctx, BuildParams(**build_inputs))
    assert result.completed_steps == ['editconf', 'solvate']
    assert result.retry['tool'] == 'system_build'
    retry = BuildParams(**result.retry['parameters'])
    assert Path(retry.structure).name == 'solvated.gro'
    assert Path(retry.topology).name == 'solvated.top'
    assert (retry.box_type, retry.distance_nm, retry.solvate, retry.ligands) == (
        None, None, False, [])
    assert retry.concentration_mol_l == 0.15
    engine.answer('gromacs', 'grompp', writes={'-o': 'recorded run-input placeholder',
                                                '-pp': GMX / 'build_grompp_pp.top'})
    resumed = build_system(ws_ctx, retry)
    assert resumed.ok
    assert resumed.completed_steps == ['genion', 'index']


def test_a_concentration_of_zero_adds_no_salt(ws_ctx, engine, build_inputs):
    from myrmidon.engines.gromacs.build import build_system
    from myrmidon.tools.structure import BuildParams

    result = build_system(ws_ctx, BuildParams(**{**build_inputs, 'concentration_mol_l': 0}))
    assert result.ok
    assert result.completed_steps == ['editconf', 'solvate', 'index']
    assert engine.argv('gromacs', 'genion') == []


def test_solvation_without_a_water_definition_or_force_field_is_refused(
        ws_ctx, engine, build_inputs):
    from myrmidon.engines.gromacs.build import build_system
    from myrmidon.tools.structure import BuildParams

    top = ws_ctx.workspace.resolve(build_inputs['topology'])
    top.write_text(_moltype("LIG", 10) + "[ system ]\nx\n[ molecules ]\nLIG 1\n")
    result = build_system(ws_ctx, BuildParams(**build_inputs))
    assert result.error.code == "SOLVATE_WATER_UNDEFINED"


def test_a_solute_alone_is_built_in_the_force_field(ws_ctx, engine, build_inputs, monkeypatch):
    from myrmidon.engines.gromacs import build
    from myrmidon.engines.structure.prepare import ComponentFiles
    from myrmidon.tools.structure import BuildParams

    # Manifest compilation has its own reader tests; this claim is component-only assembly.
    monkeypatch.setattr(build, 'system_manifest', lambda *a, **kw: None)
    component = ComponentFiles(structure=build_inputs['structure'], itp='01_input/acetone.itp')
    result = build.build_system(ws_ctx, BuildParams(
        ligands=[component], forcefield='amber03', water=None, solvate=False, neutralize=False))
    assert result.ok and result.n_atoms == 10
    assert result.completed_steps == ['components', 'index']
    assert engine.argv('gromacs', 'pdb2gmx') == []
    assert result.components[0]['molecule'] == 'ACT'
    assert result.forcefield == 'amber03'


def test_component_build_reports_generated_includes(ws_ctx, engine, build_inputs, monkeypatch):
    from myrmidon.engines.gromacs import build
    from myrmidon.engines.structure.prepare import ComponentFiles
    from myrmidon.tools.structure import BuildParams

    monkeypatch.setattr(build, 'system_manifest', lambda *a, **kw: None)
    component = ComponentFiles(structure=build_inputs['structure'], itp='01_input/acetone.itp')
    result = build.build_system(ws_ctx, BuildParams(
        ligands=[component], forcefield='amber03', water=None, solvate=False, neutralize=False))
    assert {Path(a.path).name for a in result.artifacts if a.role == "itp"} == {"ACT.itp"}


def _another_systems():
    from myrmidon.core.manifest import Component, Manifest

    return Manifest(n_atoms=3, components=[Component(
        id="SOL#1", molecule="SOL", kind="solvent", index=1, start=1, atoms_per_copy=3)])


# (the manifest read of the system reboxed): a rebox derives the new box from the source's
# solute and its ions, so a source that has no manifest, or one not of its structure, stops
# the build before any engine runs
UNRESOLVED_SOURCES = [None, _another_systems()]


@pytest.mark.parametrize("manifest", UNRESOLVED_SOURCES)
def test_a_rebox_without_a_resolved_source_is_refused(ws_ctx, solvated, engine, monkeypatch,
                                                      manifest):
    from myrmidon.engines.gromacs import build
    from myrmidon.tools.structure import BuildParams

    engine.calls.clear()
    monkeypatch.setattr(build, "system_manifest", lambda *a, **kw: manifest)
    result = build.build_system(ws_ctx, BuildParams(
        rebox_from=solvated["structure"], topology=solvated["topology"],
        box_type="cubic", distance_nm=1.2, water="spc"))
    assert (result.ok, result.error.code, engine.calls) == (
        False, "REBOX_SOURCE_UNRESOLVED", [])


# (whether GROMACS left a backup of the staged topology, what the failure says beside its
# code): genion rewrites -p before it writes -o, so a backup beside a failed call means the
# topology a retry would read already holds its ions
GENION_BACKUPS = [(False, []), (True, ["GENION_TOPOLOGY_ALREADY_EDITED"])]


@pytest.mark.parametrize("backup,said", GENION_BACKUPS)
def test_a_failed_genion_says_whether_it_already_edited_the_topology(ws_ctx, solvated, engine,
                                                                   backup, said):
    from myrmidon.engines.gromacs.build import GenionRequest, genion

    stage = ws_ctx.workspace.stage("prep")
    (stage / "ions.tpr").write_bytes(b"compiled")
    if backup:
        (stage / "#topol.top.1#").write_text("[ molecules ]\n")
    engine.answer("gromacs", "genion", returncode=1, stderr="Fatal error:\ninput rejected\n")
    made = genion(ws_ctx, GenionRequest(tpr=ws_ctx.workspace.relpath(stage / "ions.tpr"),
                                        topology=solvated["topology"]))
    assert (made.ok, made.error.code, [f.id for f in made.findings]) == (
        False, "GMX_GENION_FAILED", said)


# (what the call states beyond the acetone build without salt, the structure it starts from,
# what is said, whether an engine ran): a box under 1.0 nm clear of the solute lets it see
# its periodic image under the usual cutoffs; a box already as dense in water as a liquid is
# not solvated a second time
BOX_AND_SOLVENT = [
    ({"distance_nm": 0.85}, "acetone_alone.gro", ["BOX_CLEARANCE_TIGHT"], True),
    ({"box_type": None, "distance_nm": None}, "acetone_equilibrated.gro",
     ["SOLVATE_ALREADY_SOLVATED"], False),
]
BOX_AND_SOLVENT_CODES = {"BOX_CLEARANCE_TIGHT", "SOLVATE_ALREADY_SOLVATED"}


@pytest.mark.parametrize("overrides,gro,said,ran", BOX_AND_SOLVENT)
def test_a_box_that_changes_the_physics_is_said(ws_ctx, engine, build_inputs, overrides, gro,
                                                said, ran):
    from myrmidon.engines.gromacs.build import build_system
    from myrmidon.tools.structure import BuildParams

    structure = ws_ctx.workspace.resolve(build_inputs["structure"])
    structure.write_text((ACETONE / gro).read_text())
    result = build_system(ws_ctx, BuildParams(**{**build_inputs, "concentration_mol_l": 0,
                                                 **overrides}))
    assert ([f.id for f in result.findings if f.id in BOX_AND_SOLVENT_CODES],
            bool(engine.calls)) == (said, ran)


# (what the call states beyond the acetone build with salt, the steps it takes): a neutral
# system takes no ions unless salt is asked, and then after the water; a system brought
# without water is boxed and indexed
STEPS = [
    ({}, ["editconf", "solvate", "genion", "index"]),
    ({"concentration_mol_l": None}, ["editconf", "solvate", "index"]),
    ({"concentration_mol_l": None, "solvate": False, "water": None}, ["editconf", "index"]),
]


@pytest.mark.parametrize("overrides,steps", STEPS)
def test_a_system_is_built_in_the_steps_its_call_asks(ws_ctx, engine, build_inputs, overrides,
                                                      steps):
    from myrmidon.engines.gromacs.build import build_system
    from myrmidon.tools.structure import BuildParams

    built = build_system(ws_ctx, BuildParams(**{**build_inputs, **overrides}))
    assert (built.ok, built.completed_steps) == (True, steps)


def test_the_water_and_salt_added_are_asked_of_the_engine_and_read_from_its_output(
        ws_ctx, engine, build_inputs):
    """genion is asked for the ions named at the concentration stated in the bulk water; the
    waters solvate added and the ions genion added are read from what each printed."""
    from myrmidon.engines.gromacs.build import build_system
    from myrmidon.tools.structure import BuildParams

    engine.answer("gromacs", "solvate", stderr=(GMX / "build_solvate.err").read_text(),
                  writes={"-o": GMX / "build_solvate.gro", "-p": GMX / "build_solvate.top"})
    engine.answer("gromacs", "genion", stdout=(GMX / "build_genion.out").read_text(),
                  stderr=(GMX / "build_genion.err").read_text(),
                  writes={"-o": GMX / "build_genion.gro", "-p": GMX / "build_genion.top"})
    built = build_system(ws_ctx, BuildParams(**build_inputs))
    ((genion, stdin),) = [(a, s) for e, a, s in engine.calls if a[1] == "genion"]
    assert ([genion[genion.index(flag) + 1] for flag in ("-pname", "-nname", "-conc")], stdin,
            built.n_solvent, built.n_ions_positive, built.n_ions_negative) == (
        ["NA", "CL", "0.15"], "SOL\n", 329, 1, 1)


def test_what_pdb2gmx_decided_of_the_chain_is_stated_with_the_system(ws_ctx, engine,
                                                                    build_inputs):
    from myrmidon.engines.gromacs.build import build_system
    from myrmidon.tools.structure import BuildParams

    structure = ws_ctx.workspace.stage("input") / "protein.pdb"
    structure.write_text("protein\n")
    engine.answer("gromacs", "pdb2gmx", stdout=(GMX / "pdb2gmx_3htb.out").read_text(),
                  stderr=(GMX / "pdb2gmx_3htb.err").read_text(),
                  writes={"-o": GMX / "pdb2gmx_3htb.gro", "-p": GMX / "pdb2gmx_3htb.top",
                          "-i": GMX / "pdb2gmx_3htb_posre.itp"})
    built = build_system(ws_ctx, BuildParams(
        structure=ws_ctx.workspace.relpath(structure), forcefield="amber99sb-ildn",
        water="tip3p", box_type="cubic", distance_nm=1.0))
    assert built.system_profile["termini"] == ["A:MET1: start", "A:THR21: end"]


@pytest.mark.parametrize("reported,expected", [
    ("65 (atom 205)", {992: (677, 679), 993: (206, 208)}),
    ("", {}),
    ("66 (atom 205)", {}),
    ("66 (atom 208)", {}),
])
def test_the_ions_genion_added_are_read_from_its_output(ws_ctx, engine, reported, expected):
    """The solvated acetone and its topology in the study; grompp writing genion's run input,
    genion replacing two waters by one NA and one CL (tests/fixtures/gromacs/README.md,
    ``build_*``)."""
    import shutil

    from myrmidon.core.contracts import AtomMapping
    from myrmidon.engines.gromacs.build import GenionRequest, genion

    stage = ws_ctx.workspace.stage("prep")
    shutil.copy(GMX / "build_solvate.gro", stage / "solvated.gro")
    shutil.copy(GMX / "build_solvate.top", stage / "topol.top")
    engine.answer("gromacs", "grompp", writes={"-o": "genion run input\n"})
    engine.answer("gromacs", "genion", stdout=(GMX / "build_genion.out").read_text(),
                  stderr=(GMX / "build_genion.err").read_text().replace("65 (atom 205)", reported),
                  writes={"-o": GMX / "build_genion.gro", "-p": GMX / "build_genion.top"})
    made = genion(ws_ctx, GenionRequest(structure=ws_ctx.workspace.relpath(
        stage / "solvated.gro"), topology=ws_ctx.workspace.relpath(stage / "topol.top")))
    assert (made.ok, made.n_ions_positive, made.n_ions_negative) == (True, 1, 1)
    ws = ws_ctx.workspace
    maps = [AtomMapping.read(ws.resolve(a.path), a.sha256)
            for a in made.artifacts if a.role == "atom_mapping"]
    assert [t.replacements for m in maps for t in m.targets] == ([expected] if expected else [])


def _boxed(turn: bool = False, scale: float = 1.0, box: float = 2.12756) -> str:
    """editconf's recorded output for the acetone, as another run could have left it: with x
    and y exchanged (the solute turned, as onto its principal axes), or every length
    multiplied (Å written where nm are read)."""
    rows = (GMX / "build_editconf.gro").read_text().splitlines()
    atoms = []
    for row in rows[2:-1]:
        x, y, z = (scale * float(row[i:i + 8]) for i in (20, 28, 36))
        x, y = (y, x) if turn else (x, y)
        atoms.append(f"{row[:20]}{x:8.3f}{y:8.3f}{z:8.3f}")
    return "\n".join([*rows[:2], *atoms, f"{scale * box:10.5f}" * 3, ""])


# (what editconf wrote, why the build stops, the translation of the solute into the box and
# its negative for a density map left in the input frame, whether solvate ran): editconf's
# recorded centring moves every atom by one vector, published; a solute turned as well has
# no single translation, and none is published; a box of ~100 nm around ten atoms, as
# coordinates in Å read as nm leave it, is refused before solvate fills it
BOXED = [
    (_boxed(), None, ([-0.196, -0.186, -0.173], [0.196, 0.186, 0.173]), True),
    (_boxed(turn=True), None, (None, None), True),
    (_boxed(scale=60.0), "SYSTEM_BOX_UNPHYSICAL", (None, None), False),
]


@pytest.mark.parametrize("boxed,refused,translation,solvated", BOXED)
def test_the_box_is_held_physical_and_its_translation_of_the_solute_published(
        ws_ctx, engine, build_inputs, boxed, refused, translation, solvated):
    from myrmidon.engines.gromacs.build import build_system
    from myrmidon.tools.structure import BuildParams

    engine.answer("gromacs", "editconf", writes={"-o": boxed})
    built = build_system(ws_ctx, BuildParams(**build_inputs))
    assert (built.error.code if built.error else None,
            (getattr(built, "box_translation_nm", None),
             getattr(built, "map_shift_vector_nm", None)),
            bool(engine.argv("gromacs", "solvate"))) == (refused, translation, solvated)


@pytest.mark.parametrize("include", ["inputs/held", "inputs/other.itp", "held"])
def test_staging_a_topology_cannot_copy_sealed_files(ws_ctx, build_inputs, include):
    from myrmidon.execution.jobs import BuildRequest, build_system

    ws = ws_ctx.workspace
    top = ws.resolve(build_inputs["topology"])
    (top.parent / "inputs").mkdir()
    (top.parent / "inputs/other.itp").write_text("; parameters")
    held = (top.parent / include).parent / "held"
    held.write_text("; withheld")
    ws.restrict_access((ws.relpath(held),), blinded=False)
    top.write_text(f'#include "{include}"\n' + top.read_text())
    obs = build_system(ws_ctx, BuildRequest(**build_inputs))
    assert list(ws.root.rglob("held")) == [held]
    assert obs.error.code == "FILE_SEALED"


@pytest.mark.parametrize("index,source,output,expected", [
    ("[ prot_sort ]\n1 2", "COO", "CHOO", None),
    ("[ prot_sort ]\n1 2 2", "COO", "CHOO", None),
    ("[ prot_sort ]\n1 2 4", "COO", "CHOO", None),
    ("[ prot_sort ]\n2 1 3", "COO", "CHOO", None),
    ("[ prot_sort ]\n1 2 x", "COO", "CHOO", None),
    ("[ prot_sort_source_1 ]\n1 2\n[ prot_sort_target_1 ]\n1", "COO", "CHOO", None),
    ("[ prot_sort_source_1 ]\n1 2\n[ prot_sort_target_1 ]\n1\n"
     "[ prot_sort_source_2 ]\n3\n[ prot_sort_target_2 ]\n2 3", "COO", "CHOO", None),
    ("[ prot_sort ]\n2 1", "HN", "NCH", {1: [2], 3: [1]}),
    ("[ prot_sort ]\n2 1", "HN", "NHH", None),
    ("[ prot_sort ]\n2 1", "HN", "NHN", {1: [2], 2: [1]}),
])
def test_converter_requires_a_complete_element_preserving_reorder(index, source, output, expected):
    from myrmidon.engines.gromacs.build import _converter_rows

    positions = list(range(1, len(output) + 1))
    assert _converter_rows(index, list(source), positions,
                           lambda row, i: source[row - 1] == output[i - 1]) == expected


def test_solvation_uses_compiled_templates_and_the_resolved_box_input(ws_ctx, build_inputs):
    """The force field is only available to the compiler. Both inputs use bare names."""
    from myrmidon.core.contracts import AtomMapping
    from myrmidon.engines.gromacs.build import EditconfRequest, editconf
    from myrmidon.execution.jobs import BuildRequest, build_system

    ws = ws_ctx.workspace
    boxed = editconf(ws_ctx, EditconfRequest(structure=Path(build_inputs["structure"]).name,
                                              box_type="cubic", distance_nm=1.2))
    layout, = ws.ledger.get(boxed.provenance_id).layouts
    assert layout["source"] == build_inputs["structure"]
    built = build_system(ws_ctx, BuildRequest(structure=Path(layout["output"]).name,
                                               topology=build_inputs["topology"], water="spc",
                                               neutralize=False))
    event = ws.ledger.get(built.provenance_id)
    ref = next(a for a in event.outputs if a.role == "atom_mapping")
    mapping = AtomMapping.read(ws.resolve(ref.path), ref.sha256)
    assert mapping.source in event.inputs and mapping.source_event == boxed.provenance_id
    solvent = mapping.targets[0].ranges[-1]
    assert (solvent.source_start, solvent.count, solvent.offsets) == (None, 329, (0, 1, 2))
