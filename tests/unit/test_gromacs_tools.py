"""End-to-end GROMACS tool chain against the mock gmx binary."""

import time

import pytest

from myrmidon.core.tool import REGISTRY

GOOD_MDP = (
    "integrator = md\ndt = 0.002\nconstraints = h-bonds\nnsteps = 5000\n"
    "tcoupl = v-rescale\nref_t = 300\ntau_t = 0.1\ntc_grps = System\n"
    "coulombtype = PME\nrcoulomb = 1.0\nrvdw = 1.0\n"
)
# Same but no thermostat: plants exactly one advisory finding.
NVE_MDP = (
    "integrator = md\ndt = 0.002\nconstraints = h-bonds\nnsteps = 5000\n"
    "coulombtype = PME\nrcoulomb = 1.0\nrvdw = 1.0\n"
)


def _write_pdb(ws):
    stage = ws.stage("fetch")
    pdb = stage / "input.pdb"
    pdb.write_text(
        "ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00  0.00\n"
        "ATOM      2  CA  ALA A   1       1.458   0.000   0.000  1.00  0.00\n"
        "END\n"
    )
    return ws.relpath(pdb)


def _wait_for_job(ctx, job_id, timeout=15.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        obs = REGISTRY.call("job_status", ctx, {"job_id": job_id})
        if obs.state in ("COMPLETED", "FAILED", "CANCELLED"):
            return obs
        time.sleep(0.1)
    raise AssertionError("job never finished")


EM_MDP = (
    "integrator = steep\nemtol = 100.0\nemstep = 0.01\nnsteps = 50000\n"
    "cutoff-scheme = Verlet\nnstlist = 1\ncoulombtype = PME\nrcoulomb = 1.0\n"
    "rvdw = 1.0\npbc = xyz\n"
)


def test_energy_statistics_are_read_from_the_edr(ws_ctx):
    ws = ws_ctx.workspace
    run_stage = ws.stage("run")
    (run_stage / "md.edr").write_text("MOCKEDR\n")
    obs = REGISTRY.call(
        "observable_measure",
        ws_ctx,
        {"edr": ws.relpath(run_stage / "md.edr"), "terms": ["Potential", "Temperature"]},
    )
    assert obs.ok, obs.summary
    assert set(obs.terms) == {"Potential", "Temperature"}
    pot = obs.terms["Potential"]
    # mock writes -4200 + 0.5*t over 10 ps → drift 0.5/ps = 500/ns
    assert abs(pot.mean - (-4197.5)) < 1e-6
    assert abs(pot.drift_per_ns - 500.0) < 1e-6
    assert pot.n_points == 11
    assert obs.terms["Temperature"].unit == "K"
    assert obs.time_span_ps == 10.0


# (the mock's fault, what the scheduler's or engine's word on the end says, the engine's
# own line in the log tail): a crash is not classified, its words come back for the reader.
# A job the scheduler kills is told by the one fact that decides the next step: how far it
# got, and that it can continue.
CRASHES = [
    ("lincs", [], "LINCS WARNING"),
    ("walltime", ["killed at its walltime", "10995 of 50000", "continue_run"], None),
]


@pytest.mark.parametrize("mode,says,words", CRASHES)
def test_a_failed_run_returns_its_log_for_the_reader(ws_ctx, monkeypatch, mode, says, words):
    from tests.conftest import NVT_STAGE, approved_study

    ws = ws_ctx.workspace
    prep = REGISTRY.call("gmx_pdb2gmx", ws_ctx, {"structure": _write_pdb(ws),
                                                 "forcefield": "amber99sb-ildn",
                                                 "water": "tip3p"})
    approved_study(ws_ctx, next(a.path for a in prep.artifacts if a.role == "structure"),
                   next(a.path for a in prep.artifacts if a.role == "topology"), [NVT_STAGE])
    assert REGISTRY.call("stage_prepare", ws_ctx, {"stage": "nvt"}).ok
    monkeypatch.setenv("MOCK_GMX_FAIL", mode)
    submitted = REGISTRY.call("stage_run", ws_ctx, {"stage": "nvt"})
    results = _wait_for_job(ws_ctx, submitted.job_id)
    assert results.state == "FAILED" and not results.ok
    assert (results.diagnosis is None) is not bool(says)
    for phrase in says:
        assert phrase in results.diagnosis
    if words:
        assert words in results.log_tail


@pytest.mark.parametrize("grompp_fails", [False, True])
def test_a_restrained_run_input_holds_atoms_at_its_structure(ws_ctx, monkeypatch, grompp_fails):
    """`-DPOSRES*` with no reference given: grompp is given the structure as `-r`, the usual
    choice, and says so rather than refusing; when grompp fails, the note is never named among
    grompp's own warnings."""
    from myrmidon.engines.gromacs.run import grompp

    ws = ws_ctx.workspace
    run_stage = ws.stage("run")
    (run_stage / "nvt.mdp").write_text(GOOD_MDP + "define = -DPOSRES\n")
    prep = REGISTRY.call("gmx_pdb2gmx", ws_ctx, {"structure": _write_pdb(ws),
                                                 "forcefield": "amber99sb-ildn",
                                                 "water": "tip3p"})
    structure = next(a.path for a in prep.artifacts if a.role == "structure")
    topology = next(a.path for a in prep.artifacts if a.role == "topology")
    if grompp_fails:
        monkeypatch.setenv("MOCK_GMX_FAIL", "grompp")
    tpr = grompp(ws_ctx, run_stage / "nvt.mdp", ws.resolve(structure), ws.resolve(topology), None,
                 None, run_stage / "nvt.tpr", run_stage)
    assert tpr.ok is not grompp_fails, tpr.summary
    assert "REFERENCE" not in tpr.summary
    assert tpr.command[tpr.command.index("-r") + 1].endswith(structure)
    (note,) = [w for w in tpr.findings if w.id == "GROMPP_RESTRAINT_REFERENCE_DEFAULTED"]
    assert note.severity == "info"


GMX_FIXTURES = __import__("pathlib").Path(__file__).parents[1] / "fixtures" / "gromacs"


LIGAND_FIXTURES = GMX_FIXTURES.parent / "ligand"

def _ar1(phi, n, seed, transient=0.0, tau_ps=0.0, dt_ps=2.0):
    import numpy as np

    rng = np.random.default_rng(seed)
    x, e = np.zeros(n), rng.normal(size=n)
    for i in range(1, n):
        x[i] = phi * x[i - 1] + e[i]
    t = np.arange(n) * dt_ps
    return t, x + (transient * np.exp(-t / tau_ps) if tau_ps else 0.0)


@pytest.mark.parametrize(("name", "content", "ok"), [
    ("density.xvg", None, True),
    ("rmsd.npz", "time_ps", True),
    ("rmsf.npz", "atom_index", False),
])
def test_the_sensor_reads_time_series_and_only_those(ws_ctx, name, content, ok):
    import numpy as np

    ws = ws_ctx.workspace
    stage = ws.stage("analysis")
    t, y = _ar1(0.5, 400, seed=1)
    path = stage / name
    if content is None:
        rows = "".join(f"{a:.1f} {b + 1000:.4f}\n" for a, b in zip(t, y, strict=True))
        path.write_text('@    title "x"\n@ s0 legend "Density"\n' + rows)
    else:
        np.savez(path, **{content: t, name.split(".")[0]: y})
    obs = REGISTRY.call("observable_measure", ws_ctx, {"data": ws.relpath(path)})
    assert obs.ok is ok, obs.summary
    if ok:
        assert obs.series[0].criterion_met is None and obs.series[0].effective_samples > 10


FOUR_ATOMS_GRO = """\
four atoms
    4
    1MOL      C    1   1.000   1.000   1.000
    1MOL      O    2   1.150   1.000   1.000
    1MOL      H    3   1.000   1.120   1.000
    1MOL      N    4   1.000   1.000   1.090
   5.00000   5.00000   5.00000
"""
FOUR_ATOMS_TOP = """\
[ moleculetype ]
MOL 3
[ atoms ]
1 c 1 MOL C 1 0.5
2 o 1 MOL O 1 -0.5
3 h 1 MOL H 1 0.1
4 n 1 MOL N 1 -0.1
[ system ]
four atoms
[ molecules ]
MOL 1
"""


def _four_atoms(ws):
    mda = pytest.importorskip("MDAnalysis")
    stage = ws.stage("input")
    (stage / "mol.gro").write_text(FOUR_ATOMS_GRO)
    (stage / "mol.top").write_text(FOUR_ATOMS_TOP)
    (stage / "em.mdp").write_text(EM_MDP)
    (stage / "rerun.mdp").write_text(GOOD_MDP + "nstfout = 1\n")
    u = mda.Universe(str(stage / "mol.gro"))
    with mda.Writer(str(stage / "ref.trr"), n_atoms=4) as w:
        for i in range(4):
            u.atoms.positions = u.atoms.positions + 0.1
            u.trajectory.ts.time = float(i)
            w.write(u.atoms)
    return stage


def test_frames_are_minimised_and_reevaluated_under_one_topology(ws_ctx):
    """The two runs a force-field comparison is built from: frames of a reference minimised
    under a topology, measured against the reference; and the same frames re-evaluated for
    the topology's forces. Each is a stage, whichever job it comes to."""
    from tests.conftest import approved_study

    ws = ws_ctx.workspace
    _four_atoms(ws)
    approved_study(ws_ctx, "01_input/mol.gro", "01_input/mol.top", [
        {"name": "frames", "kind": "minimize", "steps": 10,
         "scan": {"parameter": "frames", "values": [0, 2, 3]}},
        {"name": "again", "kind": "single_point", "starts_from": "frames"}])
    frames = {"trajectory": "01_input/ref.trr"}
    assert REGISTRY.call("stage_prepare", ws_ctx, {"stage": "frames",
                                                   "structure": "01_input/mol.gro"}).ok
    job = REGISTRY.call("stage_run", ws_ctx, {"stage": "frames", "inputs": frames,
                                              "walltime_min": 5})
    assert job.ok, job.summary
    done = _wait_for_job(ws_ctx, job.job_id)
    assert done.ok, done.summary
    assert (done.n_requested, done.n_minimised, done.n_converged) == (3, 3, 3)
    minimised = next(a.path for a in done.artifacts if a.role == "trajectory")
    geometry = REGISTRY.call("observable_measure", ws_ctx, {
        "structure": "01_input/mol.gro", "trajectory": minimised, "metric": "pair_distance",
        "pairs": {"C-O": [1, 2]}, "reference": "01_input/ref.trr"})
    assert geometry.ok, geometry.summary
    assert geometry.n_frames == 3 and geometry.mae is not None

    assert REGISTRY.call("stage_prepare", ws_ctx, {"stage": "again",
                                                   "structure": "01_input/mol.gro"}).ok
    rerun = REGISTRY.call("stage_run", ws_ctx, {"stage": "again", "inputs": frames,
                                                "walltime_min": 5})
    assert rerun.ok, rerun.summary
    collected = _wait_for_job(ws_ctx, rerun.job_id)
    assert collected.ok, collected.summary
    assert {"trajectory", "energy", "log"} <= {a.role for a in collected.artifacts}


# (the make_ndx commands, a repeated group name is said): a rename is said with what the
# group holds, and a name two groups share is a finding; commands written as one quoted
# string, a line each, are the same commands
RENAMES = [
    (["name 1 Renamed"], False),
    (["name 1 water"], True),  # GROMACS matches a group's name whatever its case
    ("'name 1 Renamed'", False),
    ('"r SOL\nname 1 Renamed"', True),  # both ran: r SOL makes a second SOL
    (['"SOL"', "name 1 Renamed"], True),  # a quoted name copies that group: a second SOL
]


@pytest.mark.parametrize("commands,repeated", RENAMES)
def test_a_rename_is_said_with_what_the_group_holds(ws_ctx, solvated, commands, repeated):
    obs = REGISTRY.call("gmx_make_ndx", ws_ctx, {
        "structure": solvated["structure"], "commands": commands, "output": "index.ndx"})
    assert obs.ok, obs.summary
    assert obs.summary.count("renamed") == 1 and obs.summary.count(" to ") == 1
    assert "atoms)" in obs.summary.split("renamed")[1]
    assert ("NDX_GROUP_NAME_REPEATED" in {f.id for f in obs.findings}) is repeated


def test_a_continuation_extends_the_run_input_that_wrote_the_checkpoint(ws_ctx):
    """Each extension goes further than the last; preparing the stage afresh starts a new line,
    and what continues then is that one, never an older extension in the same directory."""
    import re

    from tests.conftest import NVT_STAGE, approved_study, prepare_and_run, wait_for

    ws = ws_ctx.workspace
    stage = ws.stage("input")
    (stage / "conf.gro").write_text(
        "mock\n 3\n" + "    1ALA     CA    1   0.1   0.2   0.3\n" * 3 + "   2.5 2.5 2.5\n")
    (stage / "topol.top").write_text("[ system ]\nMock\n[ molecules ]\nProtein 1\n")
    approved_study(ws_ctx, "01_input/conf.gro", "01_input/topol.top", [NVT_STAGE])

    def steps_of(submitted):
        dump = ws.resolve(submitted.command[submitted.command.index("-s") + 1]).read_text()
        return int(re.search(r"nsteps\s*=\s*(\S+)", dump).group(1))

    refused = REGISTRY.call("stage_run", ws_ctx, {"stage": "nvt", "extend_ps": 1.0})
    assert not refused.ok
    _, first = prepare_and_run(ws_ctx, "nvt", {"structure": "01_input/conf.gro"})
    assert wait_for(ws_ctx, first.job_id).ok
    miswritten = REGISTRY.call("stage_run", ws_ctx, {"stage": "nvt", "extend_ps": 1.0})
    assert miswritten.error.code == "STAGE_EXTEND_WITHOUT_CONTINUE"
    reach = []
    for _ in range(2):
        extended = REGISTRY.call("stage_run", ws_ctx, {"stage": "nvt", "continue_run": True,
                                                       "extend_ps": 1.0})
        assert extended.ok, extended.summary
        assert wait_for(ws_ctx, extended.job_id).ok
        reach.append(steps_of(extended))
    assert reach[1] > reach[0] > NVT_STAGE["steps"]
    _, again = prepare_and_run(ws_ctx, "nvt", {"structure": "01_input/conf.gro"})
    assert wait_for(ws_ctx, again.job_id).ok
    goes_on = REGISTRY.call("stage_run", ws_ctx, {"stage": "nvt", "continue_run": True})
    assert goes_on.ok, goes_on.summary
    assert steps_of(goes_on) == NVT_STAGE["steps"]


LIG_ITP = """[ moleculetype ]
LIG 3
[ atoms ]
#ifdef ALT
1 c3 1 LIG C1 1 -0.2 12
#else
1 c3 1 LIG C1 1 0.1 12
#endif
2 c3 1 LIG C2 2 0.0 12
3 c3 1 LIG C3 3 0.0 12
"""
MANIFEST_TOP = """#include "amber99sb-ildn.ff/forcefield.itp"
#include "lig.itp"
#ifdef POSRES_LIG
#include "posre_lig.itp"
#endif
#include "amber99sb-ildn.ff/tip3p.itp"
[ system ]
x
[ molecules ]
LIG 2
SOL 2
"""
_ROWS = [(1, "LIG", "C1"), (1, "LIG", "C2"), (1, "LIG", "C3"), (2, "LIG", "C1"),
         (2, "LIG", "C2"), (2, "LIG", "C3"), (3, "SOL", "OW"), (3, "SOL", "HW1"),
         (3, "SOL", "HW2"), (4, "SOL", "OW"), (4, "SOL", "HW1"), (4, "SOL", "HW2")]


def _manifest_system(stage, rows=_ROWS, top=MANIFEST_TOP):
    (stage / "lig.itp").write_text(LIG_ITP)
    (stage / "posre_lig.itp").write_text("[ position_restraints ]\n1 1 1000 1000 1000\n")
    (stage / "topol.top").write_text(top)
    (stage / "conf.gro").write_text("x\n" + f"{len(rows):5d}\n" + "".join(
        f"{r:5d}{rn:<5s}{an:>5s}{i + 1:5d}{0.1 * i:8.3f}{0.2:8.3f}{0.3:8.3f}\n"
        for i, (r, rn, an) in enumerate(rows)) + "   2.0 2.0 2.0\n")
    return {"topology": stage / "topol.top", "structure": stage / "conf.gro"}


# (what changes after the manifest is written, whether it is reused): it holds while every
# file it was read from hashes the same under the same context, inactive restraint includes
# and the deposit's residue map among them; a corrupt one, or one of another schema, is
# produced again, to the same digest when nothing it reads has changed
MANIFEST_REUSE = [
    (None, True),
    ("included itp", False),
    ("inactive restraint include", False),
    ("residue map", False),
    ("defines", False),
    ("include path resolves another source", False),
    ("corrupt", False),
    ("other schema", False),
]


@pytest.mark.parametrize("change,reused", MANIFEST_REUSE)
def test_a_systems_manifest_is_reused_only_while_what_it_was_read_from_holds(
        ws_ctx, change, reused):
    import json

    from myrmidon.core.manifest import Context
    from myrmidon.engines.facts import manifest_location, system_manifest
    from myrmidon.engines.structure import RESIDUE_MAP_FILE

    stage = ws_ctx.workspace.stage("input")
    files = _manifest_system(stage)
    first = system_manifest(ws_ctx, files)
    where = manifest_location(ws_ctx.workspace, files["topology"])
    assert where == stage / "topol.top.system.json" and where.is_file()
    assert first.status == "resolved" and first.closure_verified
    context = None
    if change == "included itp":
        (stage / "lig.itp").write_text(LIG_ITP.replace("0.0 12", "0.00 12", 1))
    elif change == "inactive restraint include":
        (stage / "posre_lig.itp").write_text("[ position_restraints ]\n2 1 1000 1000 1000\n")
    elif change == "residue map":
        (ws_ctx.workspace.root / RESIDUE_MAP_FILE).write_text(json.dumps({"1": "A:LIG1"}))
    elif change == "defines":
        context = Context(defines=["-DALT"])
    elif change == "include path resolves another source":
        other = stage / "other"
        other.mkdir()
        (other / "lig.itp").write_text(LIG_ITP)
        (stage / "lig.itp").unlink()
        context = Context(include_paths=[str(other)])
    elif change == "corrupt":
        where.write_text(where.read_text()[:-40])
    elif change == "other schema":
        where.write_text(where.read_text().replace('"schema_version": 1', '"schema_version": 0'))
    held = where.read_bytes()
    again = system_manifest(ws_ctx, files, context)
    assert (where.read_bytes() == held) is reused
    # the same inputs read the same way are the same manifest, whether reused or not
    assert (again.digest == first.digest) is (change in (None, "corrupt", "other schema"))
    if change == "defines":  # the supplied context and the parameters it selects
        assert again.context.defines == ["-DALT"] and again.n_atoms == first.n_atoms
        assert again.templates["LIG"][0].charge == -0.2
    assert system_manifest(ws_ctx, files, context).model_dump() == again.model_dump()


# (the system, what the manifest states): identical ligands are distinct components; a
# restraint switch covers each copy; an include grompp cannot find and a count the
# coordinates do not match are grompp's findings, with no ranges; atom names that differ
# leave the structure's correspondence unresolved even though grompp ran
MANIFEST_STATES = [
    ("two ligands", {"components": ["LIG#1", "LIG#2", "SOL#1-2"],
                     "posres": ["LIG#1", "LIG#2"], "structure": "verified"}),
    ("missing include", {"components": [], "finding": "GROMPP_FATAL"}),
    ("count mismatch", {"components": [], "finding": "GROMPP_FATAL"}),
    ("names differ", {"components": ["LIG#1", "LIG#2", "SOL#1-2"],
                      "structure": "unresolved"}),
    # a switch the context already has on is credited with its own atoms only, and so is
    # one scanned on top of it
    ("context switches one on", {"components": ["LIG#1", "LIG#2", "SOL#1-2"],
                                 "structure": "verified",
                                 "covers": {"POSRES_LIG": [1], "POSRES_ALL": [2, 3]}}),
]


@pytest.mark.parametrize("system,states", MANIFEST_STATES)
def test_what_a_systems_manifest_states(ws_ctx, system, states):
    from myrmidon.core.manifest import Context
    from myrmidon.engines.facts import system_manifest
    from myrmidon.engines.gromacs.run import grompp_errors

    stage = ws_ctx.workspace.stage("input")
    rows, top = _ROWS, MANIFEST_TOP
    if system == "missing include":
        top = top.replace('"lig.itp"', '"absent.itp"')
    elif system == "count mismatch":
        rows = _ROWS[:-3]
    elif system == "names differ":
        rows = [(1, "LIG", "CX"), *_ROWS[1:]]
    context = None
    if system == "context switches one on":
        (stage / "posre_all.itp").write_text("[ position_restraints ]\n2 1 500 500 500\n"
                                             "3 1 500 500 500\n")
        top = top.replace('#include "posre_lig.itp"\n#endif\n', '#include "posre_lig.itp"\n'
                          '#endif\n#ifdef POSRES_ALL\n#include "posre_all.itp"\n#endif\n')
        context = Context(defines=["-DPOSRES_LIG"])
    made = system_manifest(ws_ctx, _manifest_system(stage, rows, top), context)
    assert [c.id for c in made.components] == states["components"]
    if "finding" in states:
        assert made.status == "unresolved" and made.n_atoms == 0
        fixture = {"missing include": "grompp_include_missing.err",
                   "count mismatch": "grompp_coordinate_count.err"}[system]
        assert grompp_errors((GMX_FIXTURES / fixture).read_text())[0].id == states["finding"]
        return
    assert made.correspondence["structure"].status == states["structure"]
    assert (made.status == "resolved") is (states["structure"] == "verified")
    if "posres" in states:
        cover = made.capabilities["gromacs:define:POSRES_LIG"]
        assert cover.context.defines == ["-DPOSRES_LIG"]
        assert [(c.molecule, c.atoms, c.components) for c in cover.coverage] == [
            ("LIG", [1], states["posres"])]
        assert [made.atom(o)[0] for o in (1, 4, 7, 12)] == ["LIG#1", "LIG#2", "SOL#1",
                                                             "SOL#2"]
    for switch, atoms in states.get("covers", {}).items():
        assert [c.atoms for c in made.capabilities[f"gromacs:define:{switch}"].coverage] == [
            atoms]
