"""Integration test against real MiMiC: CPMD + MiMiC-enabled GROMACS + mimicpy.

Acetone (10 QM atoms, BLYP, 70 Ry) in 506 SPC waters — the MiMiCPy tutorial
system. select QM region → gated grompp with index → reviewed CPMD input →
validate → coupled launch → diagnose. Auto-skipped unless all three engines are
discovered. On SLURM the workspace lives under the configured studies_root.
"""

import os
import shutil
import time
import uuid
from pathlib import Path

import pytest
from tests.unit.findings_catalog import blocking

from myrmidon.config import MyrmidonConfig
from myrmidon.core.tool import REGISTRY, ToolContext
from myrmidon.engines.discovery import discover
from myrmidon.server.mcp_server import build_backend

CONFIG = MyrmidonConfig.load()
ENGINES = discover(CONFIG)
FIXTURES = Path(__file__).parent.parent / "fixtures" / "acetone"
MAXSTEPS = 20
# a dynamics stage stopped by its walltime (minutes) after a restart point (STORE, steps), then
# taken a few femtoseconds further by its continuation (ps): two segments of one stage
KILL_MIN, STORE, EXTEND_PS = 3, 10, 0.01
# Unpatched CPMD 4.3 traps (propcal MOD(nfi, 0)) on every non-I/O rank after the first MD
# step; the st26_fm_gcc build carries the propin broadcast fix. Set to 1 on unpatched builds.
CPMD_RANKS = int(os.environ.get("MYRMIDON_TEST_CPMD_RANKS", "4"))

pytestmark = [
    pytest.mark.mimic,
    pytest.mark.timeout(3600),
    pytest.mark.skipif(
        not all(ENGINES[e].available for e in ("gromacs", "cpmd", "mimicpy")),
        reason="real CPMD + GROMACS + mimicpy not all available",
    ),
]


@pytest.fixture
def ctx(tmp_path):
    import myrmidon.tools as basic

    basic.register_all()
    if CONFIG.backend == "slurm":
        root = Path(CONFIG.studies_root) / "_scratch" / "integration" / uuid.uuid4().hex[:8]
    else:
        root = tmp_path / "workspaces"
    config = CONFIG.model_copy(update={"studies_root": root})
    return ToolContext(
        config=config,
        backend=build_backend(config),
        engines=ENGINES,
    )


def call(ctx, tool_name, **kw):
    obs = REGISTRY.call(tool_name, ctx, kw)
    assert obs.ok, f"{tool_name}: {obs.summary}\n{obs.log_tail or ''}"
    return obs


def art(obs, role):
    return next(a.path for a in obs.artifacts if a.role == role)


def wait_job(ctx, job_id, timeout=2400):
    deadline = time.time() + timeout
    while time.time() < deadline:
        st = REGISTRY.call("job_status", ctx, {"job_id": job_id, "wait_seconds": 30})
        if st.state in ("COMPLETED", "FAILED", "CANCELLED", "TIMEOUT"):
            return st
    raise AssertionError(f"{job_id} did not finish within {timeout}s")


def test_acetone_qmmm_chain(ctx, approve_mandate):
    call(ctx, "study_create", name="acetone-qmmm", description="real MiMiC integration")
    ws = ctx.workspace
    inputs = ws.stage("inputs")
    for f in FIXTURES.iterdir():
        if f.is_dir():
            shutil.copytree(f, inputs / f.name)
        else:
            shutil.copy(f, inputs / f.name)
    rel = lambda name: ws.relpath(inputs / name)  # noqa: E731

    # --- QM region via real prepqm: what the selection leaves of its chemistry ---
    sel = call(
        ctx, "qm_region",
        topology=rel("acetone_equilibrated.top"), coords=rel("acetone_equilibrated.gro"),
        selections=["add resname is ACT"], pp_info=rel("pp_info.dat"), padding_nm=0.4,
    )
    assert sel.qm_atoms == 10
    assert sel.min_vacuum_bohr is not None and sel.min_vacuum_bohr > 7  # 0.4 nm = 7.56 bohr
    assert sel.declared_charge == 0
    assert (sel.derived_multiplicity, sel.electrons) == (1, 24)
    assert sel.guessed_elements["c3"] == "C" and "PP_LMAX_ALL_S_ON_HEAVY_ATOMS" not in {
        f.id for f in sel.findings}
    assert {a.role for a in sel.artifacts} >= {"cpmd_input", "index", "qm_selection"}

    approve_mandate(
        ctx, "Run 20 coupled QM/MM steps of acetone in water", 128.0,
        stages=[{"name": "cool", "kind": "minimize", "regime": "qmmm", "steps": MAXSTEPS,
                 "temperature_k": 300, "qm_region": {"components": ["solute"], "charge": 0}},
                {"name": "hot", "kind": "dynamics", "regime": "qmmm", "ensemble": "NVT",
                 "temperature_k": 300, "steps": 5000, "starts_from": "cool",
                 "qm_region": {"components": ["solute"], "charge": 0}}],
        hamiltonian={"mm": "amber", "qm": {"method": "blyp_mt", "cutoff_ry": 70},
                     "coupling": {"scheme": "mimic"}},
        selections={"solute": {"of": "ligand"}},
        structure=rel("acetone_equilibrated.gro"), topology=rel("acetone_equilibrated.top"))

    # --- one call: the complete run input and its compiled MM half, through grompp ---
    prepared = call(ctx, "stage_prepare", stage="cool")
    assert {"cpmd_input", "mdp", "tpr"} <= set(prepared.files)
    report = call(ctx, "file_check", path=prepared.files["cpmd_input"],
                  tpr=prepared.files["tpr"])
    assert not blocking(report), report.summary

    # --- coupled launch ---
    job = call(ctx, "stage_run", stage="cool", cores=CPMD_RANKS + 1)
    done = wait_job(ctx, job.job_id)
    assert done.state == "COMPLETED", f"{done.summary}\n{done.log_tail or ''}"

    # --- diagnostics are parsed from CPMD output, never asserted by the LLM ---
    diag = call(ctx, "stage_inspect", stage="cool")
    assert diag.finished_normally
    assert diag.md_steps_completed == MAXSTEPS
    assert diag.energy_last is not None and diag.energy_last < -30  # acetone/BLYP ≈ -36 a.u.
    run_dir = next(ws.stage("cool").glob("*_cool"))
    assert (run_dir / "cool.log").exists() and (run_dir / "ENERGIES").exists()

    # --- a matched snapshot: both engines write at the stage's one stride ---
    snapshot = call(ctx, "snapshot_select", stage="cool", n_frames=1)
    assert {"geometry", "structure"} <= {a.role for a in snapshot.artifacts}

    _stopped_and_continued(ctx)

    events = list(ws.ledger.events())
    tools = {e.tool for e in events}
    assert tools >= {"qm_region", "stage_prepare", "stage_run"}


def _stopped_and_continued(ctx):
    """A coupled stage the scheduler stops at its walltime, continued from its last restart
    point, is one stage over two segments: the ledger attributes both to it, the trajectory a
    measurement reads joins them (a recorded call, each segment its input), the steps are
    summed over both logs, and the harness's rewrites of each run's input read as no edit."""
    from myrmidon.core.lineage import stage_segments
    from myrmidon.engines.file_origin import edit_findings

    ws = ctx.workspace
    call(ctx, "stage_prepare", stage="hot", overrides={"&CPMD/STORE": str(STORE)})
    killed = call(ctx, "stage_run", stage="hot", cores=CPMD_RANKS + 1, walltime_min=KILL_MIN)
    assert wait_job(ctx, killed.job_id).state == "TIMEOUT"
    goes_on = call(ctx, "stage_run", stage="hot", cores=CPMD_RANKS + 1, continue_run=True,
                   extend_ps=EXTEND_PS)
    done = wait_job(ctx, goes_on.job_id)
    assert done.state == "COMPLETED", f"{done.summary}\n{done.log_tail or ''}"

    segments = stage_segments(ws, "hot")
    assert len(segments) == 2
    for submission, _, _ in segments:
        run_input = next(a.path for a in submission.outputs if a.role == "cpmd_input")
        assert edit_findings(ctx, run_input) == [], run_input
    diagnosed = call(ctx, "stage_inspect", stage="hot")
    assert diagnosed.segments == 2 and diagnosed.stage_md_steps > diagnosed.md_steps_completed
    measured = call(ctx, "observable_measure", stage="hot", property="rmsd",
                    selection="resname ACT")
    # the measurement joins the segments itself: its own event reads both, names the stage
    # and each segment it joined, and writes the join; a later segment, whose steps start
    # again at 0, is counted on from the restart the one before it last wrote
    event = [e for e in ws.ledger.events() if e.tool == "observable_measure"][-1]
    written = next(o for o in event.outputs if o.role == "trajectory")
    read = [i for i in event.inputs if i.role == "trajectory" and i.path != written.path]
    assert (len(read), measured.result.frames > 1, "stage:hot" in event.knowledge_refs,
            len([r for r in event.knowledge_refs if r.startswith("joins:")]),
            [e for e in ws.ledger.events() if e.tool == "trajectory_join"]) == (
        2, True, True, 2, [])


def test_acetone_reference_over_frames(ctx, approve_mandate):
    """Reference forces over a classical run's frames, with no QM region selected by hand:
    the mandate's charge is the topology's, stage_prepare partitions the region from the
    stage's components, the first frame runs as a probe and the rest as one job, each frame
    partitioned by prepqm inside it, and the dataset is collected from every frame."""
    call(ctx, "study_create", name="acetone-reference", description="real MiMiC scan")
    ws = ctx.workspace
    inputs = ws.stage("inputs")
    for f in FIXTURES.iterdir():
        if f.is_dir():
            shutil.copytree(f, inputs / f.name)
        else:
            shutil.copy(f, inputs / f.name)
    rel = lambda name: ws.relpath(inputs / name)  # noqa: E731
    held = approve_mandate(
        ctx, "QM/MM reference forces over three frames of acetone in water", 200.0,
        stages=[{"name": "md", "kind": "dynamics", "ensemble": "NVT", "temperature_k": 300,
                 "steps": 200, "sampling_ps": 0.05},
                {"name": "reference", "kind": "single_point", "regime": "qmmm",
                 "starts_from": "md", "scan": {"parameter": "frames", "values": [0, 1, 2]},
                 "qm_region": {"components": ["solute"]}}],
        hamiltonian={"mm": "amber", "qm": {"method": "blyp_mt", "cutoff_ry": 70},
                     "coupling": {"scheme": "mimic"}},
        selections={"solute": {"of": "ligand"}},
        structure=rel("acetone_equilibrated.gro"), topology=rel("acetone_equilibrated.top"))
    assert held.method.stage("reference").qm_region.charge == 0  # read from the topology

    call(ctx, "stage_prepare", stage="md")
    md = call(ctx, "stage_run", stage="md", cores=8)
    assert wait_job(ctx, md.job_id).state == "COMPLETED"
    prepared = call(ctx, "stage_prepare", stage="reference")
    assert prepared.partition["qm_atoms"] == 10
    for frames in ([0], []):
        job = call(ctx, "stage_run", stage="reference", cores=CPMD_RANKS + 1, frames=frames)
        done = wait_job(ctx, job.job_id)
        assert done.state == "COMPLETED", f"{done.summary}\n{done.log_tail or ''}"
    collected = call(ctx, "dataset_collect", stage="reference")
    event = [e for e in ws.ledger.events() if e.tool == "dataset_collect"][-1]
    assert len([i for i in event.inputs if i.role.startswith("fmdata")]) == 3, collected.summary
    partitions = [e for e in ws.ledger.events() if e.tool == "qm_region"]
    assert len(partitions) == 1 and partitions[0].params["components"] == ["solute"]
    # the region by its atoms' ids, which the real prepqm read in every frame's job
    assert partitions[0].params["selections"] == ["add id >= 1 and id <= 10"]


AWKWARD = Path(__file__).parent.parent / "fixtures" / "awkward_system" / "1kli_excerpt.pdb"
COUPLED = Path(__file__).parent.parent / "fixtures" / "mimic_stage" / "coupled_excerpt"


def test_every_engine_takes_the_awkward_system_through_every_tool(ctx, approve_mandate):
    """The engines' conformance: two chains, insertion codes beside the plain number they
    follow (184A, 184), an ion and a ligand, through every tool from inputs to analysis with
    no dynamics. GROMACS: the build and a classical stage's grompp. MiMiC: the view
    mandate_write makes, the partition reading it, a coupled stage's prepqm and grompp, a
    scan's preparation of a frame; the view opened for analysis, where a residue named by
    its deposit label is the same atoms as on the classical run input and a raw residue
    number is refused; the reader on a recorded coupled run. The QM region is the ligand's
    atoms, elements and charge as the manifest holds them, and no file of the system is
    changed (tests/fixtures/awkward_system/README.md). A new tool or engine adds its call
    here."""
    import json

    from MDAnalysis.lib.formats.libmdaxdr import TRRFile

    from myrmidon.analysis.selection import resolve
    from myrmidon.analysis.trajectory import residue_numbers_refused, universe
    from myrmidon.core.artifacts import sha256_file
    from myrmidon.core.mandate import read_mandate
    from myrmidon.core.manifest import SelectionDefinition, manifest_location, read_manifest
    from myrmidon.engines.gromacs.index import ndx_groups
    from myrmidon.engines.mimic.batch import prepare
    from myrmidon.engines.mimic.cpmd_input import get_keyword, parse_cpmd
    from myrmidon.engines.mimic.reader import AU_TIME_PS, join_trajectories
    from myrmidon.engines.mimic.system import qm_elements
    from myrmidon.engines.mimic.view import system_view
    from myrmidon.engines.registry import Layout
    from myrmidon.knowledge.methods import running_adapter
    from myrmidon.orchestration.tools_stage_run import StageRunParams

    call(ctx, "study_create", name="awkward-system", description="integration test")
    ws = ctx.workspace
    fetched = ws.stage("fetch") / "deposit.pdb"
    shutil.copy(AWKWARD, fetched)
    sel = call(ctx, "structure_select", structure=ws.relpath(fetched), chains=["L", "H"],
               ligand="BEN", keep=["CA"])
    par = call(ctx, "ligand_parametrize", structure=sel.artifacts[1].path, net_charge=1,
               hydrogens="add_at_ph", ph=7.4, atom_types="gaff2", charge_method="bcc",
               name="BEN", state="C7H9N2 charge +1, H on N1", by="researcher",
               said="the benzamidinium cation")
    made = {a.role: a.path for a in par.artifacts}
    built = call(ctx, "system_build", structure=sel.artifacts[0].path, forcefield="amber99sb-ildn",
                 water="tip3p", box_type="cubic", distance_nm=1.0, ignore_hydrogens=True,
                 ligands=[{"structure": made["structure"], "itp": made["itp"],
                           "restraints": made["position_restraints"]}])
    system = ws.resolve(built.topology).parent
    held = {p: sha256_file(p) for p in sorted(system.iterdir())
            if p.suffix in (".top", ".itp", ".gro")}
    approve_mandate(
        ctx, "Prepare the classical and the coupled stage of the built system", 16.0,
        stages=[{"name": "em", "kind": "minimize", "steps": 10},
                {"name": "qm", "kind": "minimize", "regime": "qmmm", "steps": 10,
                 "temperature_k": 300, "qm_region": {"components": ["BEN#1"], "charge": 1}},
                {"name": "reference", "kind": "single_point", "regime": "qmmm", "starts_from": "em",
                 "scan": {"parameter": "frames", "values": [0]},
                 "qm_region": {"components": ["BEN#1"], "charge": 1}}],
        hamiltonian={"mm": "amber", "qm": {"method": "blyp_mt", "cutoff_ry": 70},
                     "coupling": {"scheme": "mimic"}},
        structure=built.structure, topology=built.topology)
    classical = call(ctx, "stage_prepare", stage="em").files["tpr"]
    coupled = call(ctx, "stage_prepare", stage="qm", structure=built.structure)
    assert {"cpmd_input", "tpr"} <= set(coupled.files)

    manifest = read_manifest(manifest_location(ws, ws.resolve(built.topology)))
    ligand = next(c for c in manifest.components if c.id == "BEN#1")
    sections = parse_cpmd(ws.resolve(coupled.files["cpmd_input"]).read_text())
    index = ws.resolve(coupled.files["cpmd_input"]).with_name("index.ndx")
    assert (dict(ndx_groups(index.read_text()))["QMatoms"], qm_elements(sections),
            get_keyword(sections["SYSTEM"], "CHARGE")) == (
        list(range(ligand.start, ligand.start + ligand.atoms_per_copy)), ligand.elements,
        str(round(ligand.charge)))

    # the MiMiC view: made by mandate_write before anything was priced, read by the partition
    view = system_view(ctx, {"topology": ws.resolve(built.topology),
                             "structure": ws.resolve(built.structure)})
    made = [o.path for e in ws.ledger.events() if e.tool == "mandate_write"
            for o in e.outputs if o.role == "system_view"]
    partition = [e for e in ws.ledger.events() if e.tool == "qm_region"][-1]
    assert (view.changed, view.written, ws.relpath(view.topology) in made,
            str(view.topology) in partition.command) == (("resnr",), (), True, True)

    # a scan's preparation of a frame, as its job's prelude does it on the batch host
    call(ctx, "stage_prepare", stage="reference", structure=built.structure)
    stage = read_mandate(ws).method.stage("reference")
    sized = StageRunParams(stage="reference", frames=[0], cores=2,
                           inputs={"trajectory": built.structure}).sized(ctx)
    job = running_adapter(stage).build_job(
        ctx, stage, {k: ws.resolve(v) for k, v in sized.inputs.items()}, Layout(1, 1, 1),
        sized)
    driver = json.loads(Path(job.spec.prelude[-1]).read_text())
    assert (driver["view"]["topology"], [f["prepared"] for f in prepare(driver)]) == (
        str(view.topology), [True])

    # the view opened for analysis: a residue named by its deposit label is the same atoms
    # on the classical run input and on the view; a raw residue number is refused
    named = resolve(manifest, SelectionDefinition(of="protein", residues=["H:GLY184A"],
                                                  numbering="deposit"))
    atoms = [a - 1 for lo, hi in named.spans for a in range(lo, hi + 1)]
    picked = [(u.atoms[atoms].names.tolist(), set(u.atoms[atoms].resnames))
              for u in (universe(ws.resolve(classical)), universe(view.topology))]
    assert (picked[0] == picked[1], picked[0][1], len(atoms) > 0,
            bool(residue_numbers_refused(view.topology, ["resid 184"]))) == (
        True, {"GLY"}, True, True)

    # the reader on a recorded coupled run: its frames on CPMD's clock
    out = ws.stage("analysis") / "excerpt.trr"
    joined = join_trajectories(ctx, [COUPLED / "qm_production.trr"], out)
    with TRRFile(str(out)) as frames:
        times = [round(f.time / (10 * AU_TIME_PS), 3) for f in frames]
    assert (joined.returncode, times) == (0, [0, 41, 82])
    assert {p: sha256_file(p) for p in held} == held


def test_native_dual_annealing_and_local_companion(ctx, approve_mandate):
    """A supplied mode and unchanged local PP, under ordinary approval and receipts."""
    import hashlib
    import json
    import re

    from myrmidon.engines.mimic.system import pp_library
    from myrmidon.execution.jobs import existing_jobstore

    call(ctx, "study_create", name="native-annealing", description="supplied MiMiC input")
    ws = ctx.workspace
    source = ws.stage("supplied")
    recorded = Path(__file__).parents[1] / "fixtures" / "cpmd"
    library = pp_library()
    assert library is not None, "the actual CPMD pseudopotential library must be known"
    potential = library / "C_MT_BLYP"
    assert potential.is_file(), "use the unchanged potential named by the recorded input"
    local_name = f"carbon_{uuid.uuid4().hex[:12]}.psp"
    assert len(local_name.encode()) <= 40  # CPMD stores the species filename in 40 bytes.
    assert not (library / local_name).exists()
    pp_bytes = potential.read_bytes()
    (source / local_name).write_bytes(pp_bytes)
    content = (recorded / "native_state.inp").read_bytes()
    assert content.count(b" ANNEALING IONS\n  0.95\n") == 1
    assert content.count(b"*C_MT_BLYP ") == 1
    content = content.replace(b" ANNEALING IONS\n  0.95\n",
                              b" ANNEALING IONS DUAL\n  0.99 0.98\n")
    content = content.replace(b"*C_MT_BLYP ", b"*" + local_name.encode() + b" ")
    (source / "supplied.inp").write_bytes(content)
    shutil.copyfile(recorded / "native_state.tpr", source / "supplied.tpr")
    inventory = [{"source": ws.relpath(source / name), "destination": destination, "role": role}
                 for name, destination, role in [("supplied.inp", "input.inp", "cpmd_input"),
                    ("supplied.tpr", "run.tpr", "tpr"), (local_name, local_name, "companion")]]
    held = approve_mandate(ctx, "Run supplied dual ionic annealing and local pseudopotential",
        32, stages=[{"name": "native", "kind": "native", "regime": "qmmm",
                     "native": {"engine": "cpmd", "files": inventory}}])
    prepared = call(ctx, "stage_prepare", stage="native")
    assert prepared.coverage["science"] == "unverified"
    job = call(ctx, "stage_run", stage="native", cores=CPMD_RANKS + 1, walltime_min=5)
    done = wait_job(ctx, job.job_id)
    assert done.state == "COMPLETED" and done.ok, f"{done.summary}\n{done.log_tail or ''}"
    record = existing_jobstore(ws).get(job.job_id)
    run = Path(record.spec.cwd)
    text = (run / "cpmd.out").read_text(errors="replace")
    assert "SIMULATED ANNEALING OF QM/MM WITH DUAL FACTORS" in text
    for subsystem, expected in [("QM", 0.99), ("MM", 0.98)]:
        match = re.search(rf"SCALING FACTOR FOR {subsystem} SUBSYSTEM:\s*([\d.]+)", text)
        assert match and float(match[1]) == expected
    assert not (library / local_name).exists()
    info = pp_bytes.decode().split("&INFO", 1)[1].split("&END", 1)[0]
    carbon_info = next(line[:66].strip() for line in info.splitlines() if "Atomic Symbol" in line)
    assert carbon_info in text
    assert content.count(b"\n.\n") == 1
    assert (run / "input.inp").read_bytes() == content.replace(
        b"\n.\n", b"\n" + str(run.resolve()).encode() + b"\n")
    before = Path(record.spec.receipt) / "input_hashes.before"
    receipts = {row.split("  ", 1)[1]: row.split("  ", 1)[0]
                for row in before.read_text().splitlines()}
    source_hashes, submitted_hashes = {}, {}
    for file in held.method.stages[0].native.files:
        original = ws.resolve(file.pin.path).read_bytes()
        actual = (run / file.destination).read_bytes()
        source_hashes[file.destination] = hashlib.sha256(original).hexdigest()
        submitted_hashes[file.destination] = hashlib.sha256(actual).hexdigest()
        assert source_hashes[file.destination] == file.pin.sha256
        assert receipts[str(run / file.destination)] == submitted_hashes[file.destination]
        if file.role != "cpmd_input":
            assert actual == original
    assert (run / local_name).read_bytes() == pp_bytes
    inspected = call(ctx, "stage_inspect", stage="native")
    assert inspected.finished_normally and inspected.md_steps_completed == MAXSTEPS
    call(ctx, "file_read", path=ws.relpath(run / "cpmd.out"))
    call(ctx, "file_read", path=ws.relpath(run / "cpmd.err"))
    (ws.root / "native-evidence.json").write_text(json.dumps({
        "job_id": job.job_id, "library": str(library), "local_name": local_name,
        "library_name_absent": True, "source_hashes": source_hashes,
        "submitted_hashes": submitted_hashes, "factors": {"QM": 0.99, "MM": 0.98},
        "companion_consumption": "source-backed inference: unique approved local reference, "
            "library absence, unchanged receipt bytes, PP INFO and successful execution",
    }, indent=2))
