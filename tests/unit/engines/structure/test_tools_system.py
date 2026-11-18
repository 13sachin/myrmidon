from dataclasses import replace
from pathlib import Path

import pytest

from myrmidon.core.tool import REGISTRY
from myrmidon.engines.structure.tools_system import BuildParams, ComponentIn

FIXTURES = Path(__file__).parents[3] / "fixtures"
GMX = FIXTURES / "gromacs"
ACETONE = FIXTURES / "acetone"
#: a force field's ions as its ions.itp names them
IONS = ("[ moleculetype ]\nNA 1\n[ atoms ]\n1 NA 1 NA NA 1 1.0\n"
        "[ moleculetype ]\nCL 1\n[ atoms ]\n1 CL 1 CL CL 1 -1.0\n")


def _answers(engine):
    """What GROMACS answered each step of building one acetone molecule in water (build_* in
    tests/fixtures/gromacs/README.md)."""
    engine.answer("gromacs", "editconf", writes={"-o": GMX / "build_editconf.gro"})
    engine.answer("gromacs", "solvate", stderr=(GMX / "build_solvate.err").read_text(),
                  writes={"-o": GMX / "build_solvate.gro", "-p": GMX / "build_solvate.top"})
    engine.answer("gromacs", "grompp", writes={"-o": "run input genion reads\n",
                                               "-pp": GMX / "build_grompp_pp.top"})
    engine.answer("gromacs", "genion", stdout=(GMX / "build_genion.out").read_text(),
                  stderr=(GMX / "build_genion.err").read_text(),
                  writes={"-o": GMX / "build_genion.gro", "-p": GMX / "build_genion.top"})
    engine.answer("gromacs", "make_ndx", writes={"-o": GMX / "build_make_ndx.ndx"})
    engine.answer("gromacs", "pdb2gmx", stdout=(GMX / "pdb2gmx_3htb.out").read_text(),
                  stderr=(GMX / "pdb2gmx_3htb.err").read_text(),
                  writes={"-o": GMX / "pdb2gmx_3htb.gro", "-p": GMX / "pdb2gmx_3htb.top",
                          "-i": GMX / "pdb2gmx_3htb_posre.itp"})


def _forcefield(tmp_path: Path, ions: bool = True) -> Path:
    """The data directory of amber03's water model and, unless told otherwise, its ions."""
    ff = tmp_path / "top" / "amber03.ff"
    ff.mkdir(parents=True)
    (ff / "spc.itp").write_text((ACETONE / "amber03.ff" / "spc.itp").read_text())
    if ions:
        (ff / "ions.itp").write_text(IONS)
    return ff.parent


def _on(ctx, engine, data_dir):
    gromacs = ctx.engines["gromacs"].model_copy(update={"data_dir": str(data_dir)})
    return replace(ctx, engines={**ctx.engines, "gromacs": gromacs}, process=engine)


@pytest.fixture
def building(ws_ctx, engine, tmp_path):
    """A study holding one acetone molecule and its topology, its quick engine calls answered
    with what GROMACS answered building it in water."""
    stage = ws_ctx.workspace.stage("input")
    for name in ("acetone_alone.gro", "acetone_alone.top", "acetone.itp"):
        (stage / name).write_text((ACETONE / name).read_text())
    _answers(engine)
    return _on(ws_ctx, engine, _forcefield(tmp_path))


#: the acetone molecule in a cubic box 0.85 nm clear of it, in SPC water
SOLVATED = {"structure": "01_input/acetone_alone.gro", "topology": "01_input/acetone_alone.top",
            "water": "spc", "box_type": "cubic", "distance_nm": 0.85}


def _build(ctx, **params):
    return REGISTRY.call("system_build", ctx, {**SOLVATED, **params})


def _salted(ctx, engine, **params):
    """Built with salt: genion's run input compiles, and the system's manifest is refused, as
    the topology brought includes no ions (build_grompp_ions_undefined.err)."""
    engine.then("gromacs", "grompp", returncode=1,
                stderr=(GMX / "build_grompp_ions_undefined.err").read_text())
    return _build(ctx, concentration_mol_l=0.15, **params)


# (what is asked beyond the box and the water, the steps it takes): a neutral system takes no
# ions; a system brought without water is boxed and indexed
STEPS = [
    ({}, ["editconf", "solvate", "index"]),
    ({"solvate": False, "water": None}, ["editconf", "index"]),
]


@pytest.mark.parametrize("params,steps", STEPS)
def test_a_system_is_built_in_the_steps_its_call_asks(building, params, steps):
    built = _build(building, **params)
    assert (built.ok, built.completed_steps) == (True, steps)


def test_salt_asked_of_a_neutral_system_adds_ions_after_the_water(building, engine):
    assert _salted(building, engine).completed_steps == ["editconf", "solvate", "genion",
                                                          "index"]


def test_the_box_is_asked_of_editconf_centred_and_clear_of_the_solute(building, engine):
    _build(building)
    (editconf,) = engine.argv("gromacs", "editconf")
    assert editconf[editconf.index("-d"):] + ["-c" in editconf] == ["-d", "0.85", "-bt", "cubic",
                                                                     True]


def test_water_is_taken_from_the_template_of_the_water_models_geometry(building, engine):
    _build(building)
    (solvate,) = engine.argv("gromacs", "solvate")
    assert solvate[solvate.index("-cs") + 1] == "spc216.gro"


def test_the_waters_solvate_added_are_read_from_its_output(building):
    assert _build(building).n_solvent == 329


def test_salt_is_asked_of_genion_under_the_force_fields_ion_names_in_the_bulk_water(
        building, engine):
    _salted(building, engine)
    ((genion, stdin),) = [(a, s) for e, a, s in engine.calls if a[1] == "genion"]
    assert ([genion[genion.index(flag) + 1] for flag in ("-pname", "-nname", "-conc")],
            stdin) == (["NA", "CL", "0.15"], "SOL\n")


def test_the_ions_genion_added_are_read_from_its_output(building, engine):
    built = _salted(building, engine)
    assert (built.n_ions_positive, built.n_ions_negative) == (1, 1)


def test_a_failed_step_returns_the_files_of_the_steps_before_it(building, engine):
    engine.answer("gromacs", "genion", returncode=1)
    built = _build(building, concentration_mol_l=0.15)
    assert (built.ok, built.failed_step, built.completed_steps,
            [a.path.rsplit("/", 1)[-1] for a in built.artifacts if a.role == "structure"]) == (
        False, "genion", ["editconf", "solvate"], ["boxed.gro", "solvated.gro"])


def test_salt_under_a_force_field_whose_ions_are_not_here_is_refused(
        ws_ctx, engine, tmp_path):
    for name in ("acetone_alone.gro", "acetone_alone.top", "acetone.itp"):
        (ws_ctx.workspace.stage("input") / name).write_text((ACETONE / name).read_text())
    _answers(engine)
    built = _build(_on(ws_ctx, engine, _forcefield(tmp_path, ions=False)),
                   concentration_mol_l=0.15)
    assert (built.failed_step, "BUILD_IONS_UNRESOLVED" in {f.id for f in built.findings}) == (
        "genion", True)


def test_a_box_closer_to_the_solute_than_a_cutoff_is_said(building):
    """At 0.85 nm the solute may see its periodic image under a 1.0 nm cutoff."""
    assert [f.id for f in _build(building).findings] == ["BOX_CLEARANCE_TIGHT"]


def test_a_box_that_already_holds_its_water_is_not_solvated_again(building, engine):
    stage = building.workspace.stage("input")
    (stage / "solvated.gro").write_text((ACETONE / "acetone_equilibrated.gro").read_text())
    built = _build(building, structure="01_input/solvated.gro", box_type=None, distance_nm=None)
    assert ([f.id for f in built.findings], engine.calls) == (["SOLVATE_ALREADY_SOLVATED"], [])


def test_a_structure_is_given_its_topology_by_pdb2gmx_with_the_force_field_and_water_asked(
        building, engine):
    stage = building.workspace.stage("input")
    (stage / "protein.pdb").write_text("protein\n")
    REGISTRY.call("system_build", building, {
        "structure": "01_input/protein.pdb", "forcefield": "amber99sb-ildn", "water": "tip3p",
        "box_type": "cubic", "distance_nm": 1.0})
    (pdb2gmx,) = engine.argv("gromacs", "pdb2gmx")
    assert [pdb2gmx[pdb2gmx.index(flag) + 1] for flag in ("-ff", "-water")] == [
        "amber99sb-ildn", "tip3p"]


def test_what_pdb2gmx_decided_of_the_chain_is_stated_with_the_system(building):
    stage = building.workspace.stage("input")
    (stage / "protein.pdb").write_text("protein\n")
    built = REGISTRY.call("system_build", building, {
        "structure": "01_input/protein.pdb", "forcefield": "amber99sb-ildn", "water": "tip3p",
        "box_type": "cubic", "distance_nm": 1.0})
    assert built.system_profile["termini"] == ["A:MET1: start", "A:THR21: end"]


def test_a_build_with_no_choice_given_runs_the_command_unchanged(building, engine):
    stage = building.workspace.stage('input')
    (stage / 'protein.pdb').write_text('protein\n')
    REGISTRY.call('system_build', building, {
        'structure': '01_input/protein.pdb', 'forcefield': 'amber99sb-ildn', 'water': 'tip3p',
        'box_type': 'cubic', 'distance_nm': 1.0})
    _, argv, stdin = next(c for c in engine.calls if c[1][1] == 'pdb2gmx')
    assert argv[1::2] == ['pdb2gmx', str(building.workspace.resolve('01_input/protein.pdb')),
                          argv[5], argv[7], argv[9], 'amber99sb-ildn', 'tip3p']
    assert argv[2::2] == ['-f', '-o', '-p', '-i', '-ff', '-water']
    assert stdin is None


@pytest.mark.parametrize('choice', [
    {'termini': {'A': {'start': 'NH3+'}}}, {'disulfides': 'none'}, {'merge_chains': 'all'},
])
def test_preparation_choices_cannot_be_silently_ignored_with_a_supplied_topology(choice):
    with pytest.raises(ValueError, match='existing topology'):
        BuildParams(structure='system.gro', topology='system.top', solvate=False, **choice)


def test_a_step_that_stopped_returns_the_engines_fatal_error(building, engine):
    """pdb2gmx writes its progress on stdout and its fatal error on stderr: the tail handed
    back ends with the error, not with the progress."""
    stage = building.workspace.stage("input")
    (stage / "protein.pdb").write_text("protein\n")
    engine.answer("gromacs", "pdb2gmx", returncode=1,
                  stdout=(GMX / "pdb2gmx_hydrogen_not_in_rtp.out").read_text(),
                  stderr=(GMX / "pdb2gmx_hydrogen_not_in_rtp.err").read_text())
    built = REGISTRY.call("system_build", building, {
        "structure": "01_input/protein.pdb", "forcefield": "amber99sb-ildn", "water": "tip3p",
        "box_type": "cubic", "distance_nm": 1.0})
    assert (built.ok, "Atom HB3 in residue ASN 1 was not found" in built.log_tail) == (False, True)


@pytest.fixture
def stopped_pdb2gmx(building, engine):
    """A build whose pdb2gmx step stopped on a hydrogen its residue's entry does not name."""
    from myrmidon.engines.gromacs.build import build_system

    stage = building.workspace.stage("input")
    (stage / "protein.pdb").write_text("protein\n")
    engine.answer("gromacs", "pdb2gmx", returncode=1,
                  stdout=(GMX / "pdb2gmx_hydrogen_not_in_rtp.out").read_text(),
                  stderr=(GMX / "pdb2gmx_hydrogen_not_in_rtp.err").read_text())
    return build_system(building, BuildParams(
        structure="01_input/protein.pdb", forcefield="amber99sb-ildn", water="tip3p",
        box_type="cubic", distance_nm=1.0))


def test_a_pdb2gmx_step_that_stopped_fails_under_its_own_code(stopped_pdb2gmx):
    assert stopped_pdb2gmx.error.code == "GMX_PDB2GMX_FAILED"


def test_a_pdb2gmx_step_that_stopped_names_the_atom_the_engine_names(stopped_pdb2gmx):
    """The message is the engine's own first error, not its exit status."""
    assert stopped_pdb2gmx.error.message.startswith("Atom HB3 in residue ASN 1 was not found")


@pytest.mark.parametrize("key", ["itp", "parameters"])
def test_a_component_names_its_topology_as_parameters_or_itp(key):
    """A component's molecule is accepted under either name."""
    assert ComponentIn.model_validate({"structure": "lig.gro", key: "lig.itp"}).itp == "lig.itp"


def test_a_component_without_restraints_takes_those_its_parametrization_recorded(ws_ctx):
    """A component's restraints left unnamed are the ones the call that wrote its molecule's
    bytes recorded with them, filled before the ledger records the call."""
    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.provenance import ProvenanceEvent

    ws = ws_ctx.workspace
    run = ws.stage("ligand")
    for name, text in (("LIG.gro", "lig\n"), ("LIG_GMX.itp", "[ moleculetype ]\nLIG 3\n"),
                       ("posre_LIG.itp", "[ position_restraints ]\n1 1 1000 1000 1000\n")):
        (run / name).write_text(text)
    ws.ledger.append(ProvenanceEvent(tool="ligand_parametrize", outputs=[
        ArtifactRef.from_path(run / "LIG_GMX.itp", "itp", root=ws.root),
        ArtifactRef.from_path(run / "posre_LIG.itp", "position_restraints", root=ws.root)]))
    params = BuildParams(forcefield="amber99sb-ildn", solvate=False, ligands=[
        {"structure": ws.relpath(run / "LIG.gro"), "itp": ws.relpath(run / "LIG_GMX.itp")}])
    assert params.sized(ws_ctx).ligands[0].restraints == ws.relpath(run / "posre_LIG.itp")


def test_reboxing_names_its_structure_and_box_in_one_call():
    params = BuildParams(rebox_from="run.gro", topology="system.top", box_type="cubic",
                         distance_nm=1.2, water="spc")
    assert params.structure == "run.gro"


@pytest.fixture
def reboxed(ws_ctx, solvated, engine):
    _answers(engine)
    engine.answer("gromacs", "grompp", writes={
        "-pp": GMX / "grompp_pp_acetone_equilibrated.top", "-o": "run input\n"})
    engine.then("gromacs", "grompp", writes={
        "-pp": GMX / "build_grompp_pp.top", "-o": "run input\n"})
    obs = REGISTRY.call("system_build", ws_ctx, {
        "rebox_from": solvated["structure"], "topology": solvated["topology"],
        "box_type": "cubic", "distance_nm": 1.2, "water": "spc"})
    assert obs.ok, obs.summary
    return ws_ctx, solvated, obs


def test_a_rebuilt_system_records_that_its_solvent_needs_equilibration(reboxed):
    _, _, obs = reboxed
    assert obs.manifest["solvent_replacement"]["equilibrated"] is False


def test_a_rebuilt_system_records_the_source_structure_on_the_ledger(reboxed):
    ctx, source, _ = reboxed
    event = [ev for ev in ctx.workspace.ledger.events() if ev.tool == "system_build"][-1]
    assert source["structure"] in {i.path for i in event.inputs if i.role == "rebox_from"}


def test_reboxing_without_a_recorded_topology_requires_one_explicitly(ws_ctx):
    source = ws_ctx.workspace.stage("input") / "outside.gro"
    source.write_text("outside\n0\n3 3 3\n")
    obs = REGISTRY.call("system_build", ws_ctx, {
        "rebox_from": ws_ctx.workspace.relpath(source), "box_type": "cubic",
        "distance_nm": 1.2, "water": "spc"})
    assert obs.error.code == "REBOX_TOPOLOGY_UNRESOLVED"


def test_reboxing_uses_the_source_runs_parameters_instead_of_the_mandates_system(ws_ctx):
    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.mandate import Mandate, write_mandate
    from myrmidon.core.provenance import ProvenanceEvent

    ws = ws_ctx.workspace
    root = ws.stage("source")
    original, fitted, coordinates = root / "original.top", root / "fitted.top", root / "end.gro"
    original.write_text("system parameters\n")
    fitted.write_text("fitted parameters\n")
    coordinates.write_text("run output coordinates\n")
    write_mandate(ws, Mandate.model_validate({"question": "run", "system": {
        "files": [{"path": ws.relpath(original), "kind": "topology"}]}}))
    sub = ws.ledger.append(ProvenanceEvent(tool="stage_run", inputs=[
        ArtifactRef.from_path(fitted, "extra_files.topology", root=ws.root)]))
    ws.ledger.append(ProvenanceEvent(tool="job_status", knowledge_refs=[f"collects:{sub}"],
        outputs=[ArtifactRef.from_path(coordinates, "structure", root=ws.root)]))
    params = BuildParams(rebox_from=ws.relpath(coordinates), box_type="cubic", distance_nm=1.2,
                         water="spc").sized(ws_ctx)
    assert params.topology == ws.relpath(fitted)


def test_rebuilt_solute_atom_descent_is_recorded_by_the_contract(reboxed):
    from myrmidon.core.artifacts import sha256_file
    from myrmidon.core.lineage import atom_descent

    ctx, source, obs = reboxed
    ws = ctx.workspace
    assert atom_descent(ws, sha256_file(ws.resolve(obs.structure)),
                        sha256_file(ws.resolve(source["structure"]))) == "mapped"


def test_each_reboxed_structure_has_its_own_atom_correspondence(reboxed):
    from myrmidon.core.contracts import AtomMapping

    ctx, _, _ = reboxed
    ws = ctx.workspace
    event = [ev for ev in ws.ledger.events() if ev.tool == "system_build"][-1]
    record = next(i for i in event.inputs if i.role == "atom_mapping")
    mapping = AtomMapping.read(ws.resolve(record.path), record.sha256)
    assert {t.target.sha256: len(t.source_ordinals) for t in mapping.targets} == {
        a.sha256: int(ws.resolve(a.path).read_text().splitlines()[1])
        for a in event.outputs if a.role == "structure"}
