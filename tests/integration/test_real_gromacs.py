"""Integration test against a real GROMACS installation.

The full classical chain on Trp-cage (1L2Y, 20 residues) in water:
prep → ionize → minimize → gated grompp → async NVT → energy/RMSD → the ledger.

Auto-skipped when no real GROMACS is discovered. Runs in about a minute on a
laptop with the local backend; on a cluster whose machine config selects
``backend = "slurm"`` the mdrun steps go through real sbatch and the workspace
lives under the configured ``studies_root`` (compute nodes cannot see the
login node's /tmp).
"""

import json
import shutil
import time
import uuid
from pathlib import Path

import pytest

from myrmidon.config import MyrmidonConfig
from myrmidon.core.mandate import approval_deviations
from myrmidon.core.simulation import read_protocol
from myrmidon.core.tool import REGISTRY, ToolContext
from myrmidon.engines.discovery import discover
from myrmidon.server.mcp_server import build_backend

CONFIG = MyrmidonConfig.load()
FIXTURE = Path(__file__).parent.parent / "fixtures" / "1l2y_model1.pdb"

pytestmark = [
    pytest.mark.gromacs,
    pytest.mark.timeout(2400 if CONFIG.backend == "slurm" else 600),
    pytest.mark.skipif(
        shutil.which(CONFIG.gromacs_bin) is None,
        reason=f"real GROMACS ({CONFIG.gromacs_bin}) not on PATH",
    ),
]


@pytest.fixture
def real_ctx(tmp_path):
    import myrmidon.tools as basic

    basic.register_all()
    if CONFIG.backend == "slurm":
        root = Path(CONFIG.studies_root) / "_scratch" / "integration" / uuid.uuid4().hex[:8]
    else:
        root = tmp_path / "workspaces"
    config = CONFIG.model_copy(update={"studies_root": root})
    ctx = ToolContext(
        config=config,
        backend=build_backend(config),
        engines=discover(config),
    )
    if not ctx.engines["gromacs"].available:
        pytest.skip(ctx.engines["gromacs"].hint)
    return ctx


def call(ctx, tool_name, **kw):
    obs = REGISTRY.call(tool_name, ctx, kw)
    assert obs.ok, f"{tool_name}: {obs.summary}\n{obs.log_tail or ''}"
    return obs


def art(obs, role):
    return next(a.path for a in obs.artifacts if a.role == role)


def test_a_solute_alone_is_built_in_the_force_field(real_ctx):
    """Component-only assembly produces a resolved system on the installed force field."""
    from myrmidon.engines.gromacs.build import build_system
    from myrmidon.engines.gromacs.complex import split_atomtypes
    from myrmidon.engines.structure.prepare import ComponentFiles
    from myrmidon.tools.structure import BuildParams

    call(real_ctx, 'study_create', name='solute-only', description='integration test')
    ws = real_ctx.workspace
    inputs = ws.stage('input')
    source = FIXTURE.parent / 'acetone'
    structure = inputs / 'solute.gro'
    structure.write_bytes((source / 'acetone_alone.gro').read_bytes())
    atomtypes, _ = split_atomtypes((source / 'acetone_alone.top').read_text())
    itp = inputs / 'solute.itp'
    itp.write_text(atomtypes + '\n' + (source / 'acetone.itp').read_text())
    result = build_system(real_ctx, BuildParams(
        ligands=[ComponentFiles(structure=ws.relpath(structure), itp=ws.relpath(itp))],
        forcefield='amber03', water=None, solvate=False, neutralize=False))
    assert result.ok and result.n_atoms == 10
    assert result.completed_steps == ['components', 'index']
    assert result.manifest['status'] == 'resolved'


def wait_job(ctx, job_id, timeout=None):
    timeout = timeout or (900 if CONFIG.backend == "slurm" else 420)
    deadline = time.time() + timeout
    while time.time() < deadline:
        st = REGISTRY.call("job_status", ctx, {"job_id": job_id})
        if st.state in ("COMPLETED", "FAILED", "CANCELLED"):
            return st
        time.sleep(5 if CONFIG.backend == "slurm" else 2)
    raise AssertionError(f"{job_id} did not finish within {timeout}s")


def assert_the_manifest_is_the_run_inputs(ctx, structure, topology, tpr):
    """The system's manifest, read from grompp's own preprocessing, holds the atoms the
    compiled run input holds, ordinal by ordinal: name, molecule and partial charge."""
    import MDAnalysis as mda

    from myrmidon.engines.facts import system_manifest

    ws = ctx.workspace
    manifest = system_manifest(ctx, {"topology": ws.resolve(topology),
                                     "structure": ws.resolve(structure)})
    assert (manifest.status, manifest.closure_verified) == ("resolved", True), manifest.findings
    assert manifest.correspondence["structure"].status == "verified"
    u = mda.Universe(str(ws.resolve(tpr)))
    assert len(u.atoms) == manifest.n_atoms
    for atom in u.atoms:
        cid, held = manifest.atom(atom.index + 1)
        assert (held.name, cid.rsplit("#", 1)[0]) == (atom.name, atom.moltype)
        assert held.charge == pytest.approx(atom.charge, abs=1e-4)


def test_full_chain_on_trp_cage(real_ctx, approve_mandate):
    ctx = real_ctx
    call(ctx, "study_create", name="1l2y-nvt", description="integration test")
    ws = ctx.workspace

    fetch_stage = ws.stage("fetch")
    shutil.copy(FIXTURE, fetch_stage / "1l2y.pdb")

    # --- prep ---
    prep = call(
        ctx,
        "gmx_pdb2gmx",
        structure=ws.relpath(fetch_stage / "1l2y.pdb"),
        forcefield="amber99sb-ildn",
        water="tip3p",
        ignore_hydrogens=True,
    )
    assert prep.n_atoms > 300
    assert prep.net_charge == pytest.approx(1.0)  # Trp-cage is +1

    boxed = call(
        ctx, "gmx_editconf", structure=art(prep, "structure"),
        box_type="cubic", distance_nm=1.0,
    )
    solv = call(
        ctx, "gmx_solvate", structure=art(boxed, "structure"),
        topology=art(prep, "topology"),
    )
    assert solv.n_solvent and solv.n_solvent > 400

    # --- neutralize: genion builds its own run input ---
    ionized = call(
        ctx, "gmx_genion", structure=art(solv, "structure"),
        topology=art(prep, "topology"), neutralize=True,
    )
    assert ionized.n_ions_negative == 1  # one Cl- neutralizes the +1

    approve_mandate(
        ctx, "Minimize and run 10 ps of NVT on Trp-cage", 64.0,
        stages=[{"name": "em", "kind": "energy_minimization", "steps": 200},
                {"name": "nvt", "kind": "molecular_dynamics", "ensemble": "NVT",
                 "temperature_k": 300,
                 "duration_ps": 10, "sampling_ps": 1, "restraints": ["protein"]}],
        deliverables=[{"name": "backbone RMSD", "property": "rmsd", "target": "protein",
                       "atoms": "backbone", "over": "nvt", "statistics": ["mean", "max"]}],
        structure=art(ionized, "structure"), topology=art(ionized, "topology"))

    # --- energy minimization, then NVT from the structure it leaves ---
    em = call(ctx, "stage_prepare", stage="em")
    assert_the_manifest_is_the_run_inputs(ctx, art(ionized, "structure"),
                                          art(ionized, "topology"), em.files["tpr"])
    em_job = call(ctx, "stage_run", stage="em")
    em_done = wait_job(ctx, em_job.job_id)
    assert em_done.state == "COMPLETED", em_done.summary

    prepared = call(ctx, "stage_prepare", stage="nvt")
    assert "tpr" in prepared.files
    # the protein's heavy atoms held, by the switch pdb2gmx wrote, as grompp read them
    record = json.loads(ws.resolve(prepared.files["tpr"] + ".myrmidon.json").read_text())
    assert (record["layout"], record["restraints"]) == ("verified", "exact"), record
    nvt_job = call(ctx, "stage_run", stage="nvt")
    nvt_done = wait_job(ctx, nvt_job.job_id)
    assert nvt_done.state == "COMPLETED", nvt_done.summary
    results = call(ctx, "job_status", job_id=nvt_job.job_id)
    roles = {a.role for a in results.artifacts}
    assert {"log", "energy", "trajectory"} <= roles

    # --- analysis: numbers come from the harness, sanity-checked here ---
    def stated(made, statistic):
        return made.result.quantities[0].statistics[statistic]

    temp = call(ctx, "observable_measure", stage="nvt", property="temperature",
                statistics=["mean"])
    assert 250 < stated(temp, "mean") < 350, f"temperature off: {temp.summary}"
    pot = call(ctx, "observable_measure", stage="nvt", property="potential_energy",
               statistics=["mean"])
    assert stated(pot, "mean") < 0, "solvated system potential must be negative"

    # topology from .gro, not .tpr: MDAnalysis lags new GROMACS tpx versions
    rmsd = call(
        ctx, "observable_measure",
        structure=next(a.path for a in results.artifacts if a.role == "structure"),
        trajectory=next(a.path for a in results.artifacts if a.role == "trajectory"),
        property="rmsd", selection="protein", statistics=["max"],
    )
    assert rmsd.result.frames >= 2
    assert 0 <= stated(rmsd, "max") < 5.0, f"RMSD suspicious: {rmsd.summary}"
    # the deliverable as approved: the protein's pinned atoms on the real trajectory, its
    # backbone held in place, so it barely moves
    measured = call(ctx, "observable_measure", deliverable="backbone RMSD")
    assert measured.result.frames >= 2 and 0 <= stated(measured, "max") < 1.0, measured.summary
    # the approval was given over this protocol, so its pins are the approved ones
    assert approval_deviations(ws)["protocol_changed"] is False
    pinned = read_protocol(ws).system
    event = ws.ledger.get(measured.provenance_id)
    assert event.measured["selections"]["protein"] == {
        "sha256": pinned.resolved["protein"].sha256, "manifest": pinned.manifest.digest}

    # --- provenance: the ledger holds every engine command that ran ---
    events = list(ws.ledger.events())
    assert len(events) >= 12
    commands = " ".join(" ".join(ev.command) for ev in events if ev.command)
    for fragment in ("pdb2gmx", "solvate", "genion", "grompp", "mdrun"):
        assert fragment in commands


LIGAND = Path(__file__).parent.parent / "fixtures" / "ligand" / "3htb_excerpt.pdb"
MUTANT = Path(__file__).parent.parent / "fixtures" / "structure" / "1hel_excerpt.pdb"


@pytest.mark.parametrize("system", ["trp-cage", "complex", "mutant", "holo", "two chains"])
def test_a_system_built_in_one_call_compiles(real_ctx, approve_mandate, system):
    """One system_build on the real engines: pdb2gmx's decisions read back, the ligand's own
    restraints placed, water, counter-ions, the index's solute and solvent partitioning the
    system, and a run input grompp compiles from it."""
    ctx = real_ctx
    call(ctx, "study_create", name=f"build-{system}", description="integration test")
    ws = ctx.workspace
    fetched = ws.stage("fetch") / "deposit.pdb"
    shutil.copy({"trp-cage": FIXTURE, "mutant": MUTANT}.get(system, LIGAND), fetched)
    if system == "two chains":  # the neutral excerpt as chain A, a +2 fragment as chain B
        fetched.write_text("".join(ln + "\n" for ln in LIGAND.read_text().splitlines()
                                   if ln.startswith("ATOM")) + "TER\n" + "".join(
            ln[:21] + "B" + ln[22:] + "\n" for ln in MUTANT.read_text().splitlines()
            if ln.startswith("ATOM")) + "END\n")
    params = {"structure": ws.relpath(fetched), "forcefield": "amber99sb-ildn",
              "water": "tip3p", "box_type": "dodecahedron", "distance_nm": 1.0,
              "ignore_hydrogens": True}
    if system in ("complex", "holo"):
        if not ctx.engines.get("acpype") or not ctx.engines["acpype"].available:
            pytest.skip("acpype is not here")
        # holo: crystal waters kept beside the ligand, salt added to the bulk water only
        sel = call(ctx, "structure_select", structure=ws.relpath(fetched), chains=["A"],
                   ligand="JZ4", keep=["HOH"] if system == "holo" else [])
        if system == "holo":
            params["concentration_mol_l"] = 0.15
        par = call(ctx, "ligand_parametrize", structure=sel.artifacts[1].path, net_charge=0,
                   smiles="CCCc1ccccc1O", atom_types="gaff2", charge_method="bcc")
        assert par.restrained_atoms == 10
        made = {a.role: a.path for a in par.artifacts}
        params.update(structure=sel.artifacts[0].path, ligands=[{
            "structure": made["structure"], "itp": made["itp"],
            "restraints": made["position_restraints"]}])
    if system == "mutant":  # a histidine protonated by its name, a leucine cut to alanine
        sel = call(ctx, "structure_select", structure=ws.relpath(fetched), chains=["A"],
                   mutations=["A:HIS15->HIP", "A:LEU17->ALA"])
        params["structure"] = sel.artifacts[0].path
    built = call(ctx, "system_build", **params)
    assert built.net_charge == pytest.approx(0.0, abs=1e-3)
    if system == "mutant":  # pdb2gmx keeps the state named: no tautomer of its own, +3
        assert built.system_profile.get("tautomers", []) == []
        assert built.n_ions_negative == 3
    elif system == "two chains":  # the system's charge, not the first chain's
        assert built.n_ions_negative == 2
    elif system == "trp-cage":
        assert built.n_ions_negative == 1  # one Cl- neutralizes the +1
        assert built.system_profile["termini"] == ["A:ASN1: start", "A:SER20: end"]
    elif system in ("complex", "holo"):
        assert "-DPOSRES_JZ4" in built.system_profile["restraint_defines"]
    # coupled as the solute and its solvent: two groups that partition the system
    from myrmidon.engines.gromacs.index import ndx_groups

    groups = dict(ndx_groups(ws.resolve(built.index).read_text()))
    solute, solvent = built.system_profile["tc_grps"].split()
    assert solvent == "Water_and_ions"
    assert sorted(groups[solute] + groups[solvent]) == list(range(1, built.n_atoms + 1))

    # restrained: the solute's heavy atoms by the switches the build wrote, the protein's
    # backbone by rows generated for it; grompp's own preprocessing holds exactly those
    held = ["protein", *(["ligand"] if system in ("complex", "holo") else [])]
    hold = {"kind": "molecular_dynamics", "ensemble": "NVT", "temperature_k": 300, "steps": 10}
    approve_mandate(
        ctx, f"Minimize the built {system}", 16.0,
        stages=[{"name": "em", "kind": "energy_minimization", "steps": 100},
                {"name": "heavy", **hold, "restraints": held},
                {"name": "backbone", **hold, "starts_from": "em",
                 "restraints": [{"target": "protein", "atoms": "backbone"}]}],
        structure=built.structure, topology=built.topology)
    prepared = call(ctx, "stage_prepare", stage="em")
    assert "tpr" in prepared.files
    assert built.manifest["status"] == "resolved"
    assert_the_manifest_is_the_run_inputs(ctx, built.structure, built.topology,
                                          prepared.files["tpr"])
    for stage in ("heavy", "backbone"):
        restrained = call(ctx, "stage_prepare", stage=stage, structure=built.structure)
        record = json.loads(ws.resolve(restrained.files["tpr"] + ".myrmidon.json").read_text())
        assert (record["layout"], record["restraints"]) == ("verified", "exact"), record


def test_a_second_pose_is_built_on_the_first_poses_parameters(real_ctx):
    """Two poses of one ligand in one study: the second, given as its heavy atoms in a .pdb,
    is built on the .itp the first was parametrised to, lies where it was given up to the
    translation the build publishes, and a stage naming its topology compiles on it."""
    import MDAnalysis as mda
    import numpy as np

    from myrmidon.core.manifest import read_manifest
    from myrmidon.engines.gromacs.itp import parse_itp_atoms

    ctx = real_ctx
    if not ctx.engines.get("acpype") or not ctx.engines["acpype"].available:
        pytest.skip("acpype is not here")
    call(ctx, "study_create", name="two-poses", description="integration test")
    ws = ctx.workspace
    fetched = ws.stage("fetch") / "deposit.pdb"
    shutil.copy(LIGAND, fetched)
    sel = call(ctx, "structure_select", structure=ws.relpath(fetched), chains=["A"],
               ligand="JZ4")
    par = call(ctx, "ligand_parametrize", structure=sel.artifacts[1].path, net_charge=0,
               smiles="CCCc1ccccc1O", atom_types="gaff2", charge_method="bcc")
    made = {a.role: a.path for a in par.artifacts}

    # the second pose: the deposited heavy atoms turned 20° about z through their centroid
    # and moved 0.5 Å along x, written in Å without hydrogens
    rows = [ln for ln in LIGAND.read_text().splitlines()
            if ln.startswith("HETATM") and ln[17:20] == "JZ4"]
    deposited = np.array([[float(ln[30 + 8 * k:38 + 8 * k]) for k in range(3)] for ln in rows])
    turn = np.radians(20.0)
    about_z = np.array([[np.cos(turn), -np.sin(turn), 0.0],
                        [np.sin(turn), np.cos(turn), 0.0], [0.0, 0.0, 1.0]])
    centre = deposited.mean(axis=0)
    given = np.round((deposited - centre) @ about_z.T + centre + [0.5, 0.0, 0.0], 3)
    pose = ws.stage("fetch") / "pose_b.pdb"
    pose.write_text("".join(f"{ln[:30]}{x:8.3f}{y:8.3f}{z:8.3f}{ln[54:]}\n"
                            for ln, (x, y, z) in zip(rows, given, strict=True)) + "END\n")

    common = {"structure": sel.artifacts[0].path, "forcefield": "amber99sb-ildn",
              "water": "tip3p", "box_type": "dodecahedron", "distance_nm": 1.0,
              "ignore_hydrogens": True}
    first = call(ctx, "system_build", **common, ligands=[{
        "structure": made["structure"], "itp": made["itp"],
        "restraints": made["position_restraints"]}])
    second = call(ctx, "system_build", **common, ligands=[{
        "structure": ws.relpath(pose), "itp": made["itp"],
        "restraints": made["position_restraints"]}])
    placed = second.components[0]
    assert (placed["posed_from"], placed["hydrogens_placed"]) == ("pose_b.pdb", 12)

    # each build moved its solute by the vector it publishes: a protein atom, input to boxed
    ca = mda.Universe(str(ws.resolve(sel.artifacts[0].path))).select_atoms("name CA")[0]
    boxed = {}
    for name, built in (("first", first), ("second", second)):
        boxed[name] = mda.Universe(str(ws.resolve(built.structure)))
        there = boxed[name].select_atoms(f"name CA and resid {ca.resid}")[0]
        assert built.map_shift_vector_nm == [-x for x in built.box_translation_nm]
        assert (there.position - ca.position) / 10.0 == pytest.approx(
            built.box_translation_nm, abs=2e-3)

    # the second pose's atoms are the .itp's, in its order, where the pose put them
    itp = parse_itp_atoms(ws.resolve(made["itp"]).read_text()).value["JZ4"]
    heavy = {name: u.select_atoms("resname JZ4 and not name H*") for name, u in boxed.items()}
    assert list(boxed["second"].select_atoms("resname JZ4").names) == [a["name"] for a in itp]
    assert list(heavy["second"].names) == [ln[12:16].strip() for ln in rows]
    input_frame = {name: heavy[name].positions / 10.0 - built.box_translation_nm
                   for name, built in (("first", first), ("second", second))}
    assert input_frame["second"] == pytest.approx(given / 10.0, abs=2e-3)
    assert np.linalg.norm(input_frame["second"] - input_frame["first"], axis=1).min() > 0.01

    # one protocol over both systems: a stage on the second names that system's topology,
    # is compiled on its structure and held to its manifest, its restraints on its own atoms
    em = {"kind": "energy_minimization", "steps": 100}
    call(ctx, "protocol_write",
         system_files=[{"path": getattr(built, kind), "kind": kind}
                       for built in (first, second) for kind in ("structure", "topology")],
         stages=[{"name": "em", **em},
                 {"name": "em_second", "parameters_from": second.topology, **em},
                 {"name": "held_second", "parameters_from": second.topology,
                  "kind": "molecular_dynamics", "ensemble": "NVT", "temperature_k": 300,
                  "steps": 10, "restraints": ["protein", "ligand"]}])
    solute_heavy = len(boxed["second"].select_atoms("not resname SOL and not name H*"))
    for stage, built, restrained, on in (
            ("em", first, 0, {}), ("em_second", second, 0, {}),
            ("held_second", second, solute_heavy, {"structure": second.structure})):
        prepared = call(ctx, "stage_prepare", stage=stage, **on)
        tpr = prepared.files["tpr"]
        assert built.structure in {i.path for i in prepared.inputs}
        assert_the_manifest_is_the_run_inputs(ctx, built.structure, built.topology, tpr)
        record = json.loads(ws.resolve(tpr + ".myrmidon.json").read_text())
        held = read_manifest(ws.root / "system" / f"{record['manifest']}.system.json")
        assert (held.n_atoms, record["layout"], record["restraints"],
                record["restrained_atoms"]) == (built.n_atoms, "verified", "exact", restrained)
        ligand = mda.Universe(str(ws.resolve(tpr))).select_atoms("resname JZ4")
        assert list(ligand.names) == [a["name"] for a in itp]
        assert list(ligand.charges) == pytest.approx([a["charge"] for a in itp], abs=1e-4)
    assert first.n_atoms != second.n_atoms  # so each stage's manifest is its own system's
