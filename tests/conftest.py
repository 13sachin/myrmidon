import copy
import itertools
import json
import shutil
from pathlib import Path

import pytest

from myrmidon.config import MyrmidonConfig
from myrmidon.core import mandate as mandates
from myrmidon.core.access import SessionPolicy
from myrmidon.core.tool import REGISTRY, ToolContext
from myrmidon.engines.discovery import EngineInfo
from myrmidon.engines.process import Completed
from myrmidon.execution import simulated
from myrmidon.execution.jobstore import JobStore
from myrmidon.execution.simulated import SimulatedBackend
from myrmidon.knowledge.inputsets import InputSetStore
from myrmidon.knowledge.methods import ProtocolStore

#: input sets the machinery tests resolve: a pack standing in for the package's, which ships
#: none (a stage's values are its templates')
FIXTURES = Path(__file__).parent / "fixtures"
FIXTURE_INPUTSETS = Path(__file__).parent / "fixtures" / "inputsets"


def fixture_sets() -> InputSetStore:
    return InputSetStore(builtin_path=FIXTURE_INPUTSETS)


@pytest.fixture(autouse=True, scope="session")
def no_disk_sync():
    """A test's job store does not wait for the disk: nothing here outlives a power cut."""
    connect = JobStore._conn

    def unsynced(store):
        conn = connect(store)
        conn.execute("PRAGMA synchronous=OFF")
        return conn

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(JobStore, "_conn", unsynced)
        yield


@pytest.fixture(autouse=True)
def no_network(request, monkeypatch):
    """A unit test reaches no network: a lookup a tool makes on its own (a residue code's
    dictionary facts) fails as it does offline, unless the test answers it."""
    if "/unit/" not in str(request.node.path):
        return
    import httpx

    def offline(url, *args, **kwargs):
        raise httpx.ConnectError(f"unit tests reach no network: {url}")

    monkeypatch.setattr(httpx, "get", offline)


#: the engines a test's context names: where each would be found, never run. A quick call
#: is answered by the test's ``engine`` stub, a booked run by SimulatedBackend.
ENGINES = {name: EngineInfo(name=name, path=path, version=version, available=True)
           for name, path, version in (("gromacs", "gmx", "2021.6"), ("cpmd", "cpmd.x", "4.3"),
                                       ("mimicpy", "mimicpy", "0.3"),
                                       ("acpype", "acpype", "2023.10.27"))}


@pytest.fixture
def pp_potentials(monkeypatch):
    """Recorded ATOM, INFO and POTENTIAL blocks of installed potentials for the readers, never
    an engine-run library."""
    library = Path(__file__).parent / "fixtures" / "mimic_topology" / "pp_potentials"
    monkeypatch.delenv("CPMD_PP_LIBRARY_PATH", raising=False)
    monkeypatch.setenv("PP_LIBRARY_PATH", str(library))
    return library


@pytest.fixture
def ctx(tmp_path, engine, pp_potentials):
    """A ToolContext wired for tests: engines named but never run (quick calls answered by
    ``engine``), study workspaces under tmp, and runs booked on SimulatedBackend."""
    from myrmidon.server.tool_session import register_tools

    register_tools()
    config = MyrmidonConfig(studies_root=tmp_path / "workspaces")
    # an attended context with a person at the keyboard, so a test may approve a plan;
    # `unattended` and `person` are the two axes a test sets to say otherwise
    return ToolContext(
        config=config,
        workspace=None,
        backend=SimulatedBackend(),
        engines=copy.deepcopy(ENGINES),
        inputsets=fixture_sets(),
        protocols=ProtocolStore.builtin(),
        person="researcher",
        process=engine,
    )


class EngineStub:
    """``ctx.process`` for a unit test: answers each quick engine call from what the test
    told it for that engine and subcommand, and keeps every call it was given for the test
    to assert. It holds no logic about the engine: the output it answers with is recorded
    real output from tests/fixtures/, and a file it writes is a fixture copied to the path
    the call names after a flag."""

    def __init__(self):
        self.answers: dict[tuple[str, str | None],
                           list[tuple[Completed, dict[str, Path | str]]]] = {}
        self.calls: list[tuple[str, list[str], str | None]] = []

    def answer(self, engine: str, subcommand: str | None = None, *, stdout: str = "",
               stderr: str = "", returncode: int = 0,
               writes: dict[str, Path | str] | None = None):
        """How ``engine subcommand`` answers (None: any subcommand), in place of what it was
        told before. ``writes`` maps a flag (``-o``) to what is written at the path that
        follows it, when the call names the flag, or a path relative to the call's directory
        (``JZ4.acpype/JZ4_GMX.itp``) to what is written there: a fixture copied, or a line of
        text for a file nothing reads back (a run input passed on)."""
        self.answers[(engine, subcommand)] = [
            (Completed([], returncode, stdout, stderr), writes or {})]

    def then(self, engine: str, subcommand: str | None = None, **answer):
        """How the call after the ones already answered answers: the calls take the answers
        in the order given, the last one standing."""
        queued = self.answers.setdefault((engine, subcommand), [])
        self.answer(engine, subcommand, **answer)
        self.answers[(engine, subcommand)] = [*queued, *self.answers[(engine, subcommand)]]

    def __call__(self, engine, argv, cwd, stdin, env, timeout):
        self.calls.append((engine, list(argv), stdin))
        sub = argv[1] if len(argv) > 1 else None
        queued = self.answers.get((engine, sub)) or self.answers.get((engine, None))
        if not queued:
            raise AssertionError(f"the test gave no answer for {engine} {sub}")
        done, writes = queued.pop(0) if len(queued) > 1 else queued[0]
        for where, fixture in writes.items():
            if where.startswith("-") and where not in argv:
                continue
            target = Path(argv[argv.index(where) + 1] if where.startswith("-") else where)
            target = target if target.is_absolute() else cwd / target
            target.parent.mkdir(parents=True, exist_ok=True)
            if isinstance(fixture, Path):
                shutil.copy(fixture, target)
            else:
                target.write_text(fixture)
        return Completed(list(argv), done.returncode, done.stdout, done.stderr)

    def argv(self, engine: str, subcommand: str) -> list[list[str]]:
        """The command lines the test's calls sent to ``engine subcommand``."""
        return [a for e, a, _ in self.calls if e == engine and a[1:2] == [subcommand]]


GROMACS_FIXTURES = Path(__file__).parent / "fixtures" / "gromacs"
MIMICPY_FIXTURES = Path(__file__).parent / "fixtures" / "mimicpy"


def compiles(engine, preprocessed: Path | None = None):
    """grompp answering every call as one that compiled: a run input written where ``-o``
    names, its record of the values the mdp leaves to the engine (GROMACS 2021.6's defaults)
    where ``-po`` names, and with ``preprocessed`` the system's recorded ``-pp``."""
    engine.answer("gromacs", "grompp", writes={
        "-o": "run input\n", "-po": GROMACS_FIXTURES / "mdout_2021.6_defaults.mdp", **(
        {"-pp": preprocessed} if preprocessed else {})})


def prepqm_answers(engine, case: str):
    """prepqm answering as it did for ``case`` (tests/fixtures/mimicpy/README.md): what it
    printed, and the CPMD input and index it wrote."""
    wrote = {name: MIMICPY_FIXTURES / f"prepqm_sel_{case}{suffix}"
             for name, suffix in (("cpmd.inp", ".inp"), ("index.ndx", ".ndx"))
             if (MIMICPY_FIXTURES / f"prepqm_sel_{case}{suffix}").is_file()}
    engine.answer("mimicpy", "prepqm",
                  stdout=(MIMICPY_FIXTURES / f"prepqm_sel_{case}.out").read_text(),
                  stderr=(MIMICPY_FIXTURES / f"prepqm_sel_{case}.err").read_text(), writes=wrote)


#: a script's own words when it stops on an error (tests/fixtures/scripts/README.md)
SCRIPT_ERROR = Path(__file__).parent / "fixtures" / "scripts" / "runtime_error.err"


def failing_first(n: int, log: Path = SCRIPT_ERROR):
    """SimulatedBackend's outcomes for a job that fails ``n`` times on ``log``, then
    completes: each landing is the next attempt."""
    landed = itertools.count()
    return lambda spec: simulated.Failed(log) if next(landed) < n else simulated.Completed()


def script_writer(outputs: list[str]):
    """A run writer for a test's script job: what it declares it writes, written when it
    completes, its own words on stderr when it fails."""
    def write(spec, outcome) -> int:
        cwd = Path(spec.cwd)
        if isinstance(outcome, simulated.Failed):
            shutil.copy(outcome.log, cwd / spec.stderr)
            return 1
        for name in outputs:
            (cwd / name).write_text("written by a simulated run\n")
        return 0
    return write


@pytest.fixture
def engine():
    """The answers a unit test's quick engine calls get (``EngineStub``)."""
    return EngineStub()


@pytest.fixture
def ws_ctx(ctx):
    """ctx with an active workspace."""
    from myrmidon.core.tool import REGISTRY

    obs = REGISTRY.call(
        "study_create", ctx, {"name": "test-study", "description": "unit test"}
    )
    assert obs.ok, obs.summary
    return ctx


ACETONE = Path(__file__).parent / "fixtures" / "acetone"

#: a molecule of four atoms, the smallest system a tool reads: its topology, its structure,
#: and the manifest system_manifest would read from them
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
FOUR_ATOMS_GRO = """\
four atoms
    4
    1MOL      C    1   1.000   1.000   1.000
    1MOL      O    2   1.150   1.000   1.000
    1MOL      H    3   1.000   1.120   1.000
    1MOL      N    4   1.000   1.000   1.090
   5.00000   5.00000   5.00000
"""


def four_atoms_manifest():
    from myrmidon.core.manifest import Component, Correspondence, Manifest, TemplateAtom

    return Manifest(
        n_atoms=4, closure_verified=True,
        templates={"MOL": [TemplateAtom(name=n, resname="MOL", resnr=1, charge=q)
                           for n, q in (("C", 0.5), ("O", -0.5), ("H", 0.1), ("N", -0.1))]},
        components=[Component(id="MOL#1", molecule="MOL", kind="ligand", index=1, start=1,
                              atoms_per_copy=4, charge=0.0)],
        groups={"ligand": ["MOL#1"]},
        correspondence={"structure": Correspondence(status="verified"),
                        "deposit": Correspondence(status="absent")})


#: a protein and a ligand in vacuum, each with the position restraints its own switch turns on
COMPLEX_TOP = """#include "amber03.ff/forcefield.itp"

[ moleculetype ]
Protein_chain_A  3
[ atoms ]
1  CT  1  ALA  CA  1  0.10  12.01
2  CT  1  ALA  CB  2 -0.10  12.01
#ifdef POSRES
[ position_restraints ]
1  1  1000  1000  1000
2  1  1000  1000  1000
#endif

[ moleculetype ]
JZ4  3
[ atoms ]
1  CT  1  JZ4  C1  1  0.05  12.01
2  CT  1  JZ4  C2  2 -0.05  12.01
#ifdef POSRES_LIG
[ position_restraints ]
1  1  1000  1000  1000
2  1  1000  1000  1000
#endif

[ system ]
complex in vacuum

[ molecules ]
Protein_chain_A  1
JZ4              1
"""
COMPLEX_GRO = ("complex\n    4\n"
               "    1ALA     CA    1   1.000   1.000   1.000\n"
               "    1ALA     CB    2   1.100   1.000   1.000\n"
               "    2JZ4     C1    3   1.500   1.000   1.000\n"
               "    2JZ4     C2    4   1.600   1.000   1.000\n"
               "   3.00000   3.00000   3.00000\n")


#: a protein and a halogenated ligand in vacuum, each bonded: the ligand's four distinct
#: heavy atoms lie off one line, as a rigid fit to a map needs, a chlorine among them
HALIDE_LIGAND = (("C1", 0.5), ("O1", -0.4), ("O2", -0.4), ("CL1", 0.3))
HALIDE_COMPLEX_TOP = """#include "amber03.ff/forcefield.itp"

[ moleculetype ]
Protein_chain_A  3
[ atoms ]
1  CT  1  ALA  CA  1  0.10  12.01
2  CT  1  ALA  CB  2 -0.10  12.01
[ bonds ]
1  2  1  0.1526  259408.0
#ifdef POSRES
[ position_restraints ]
1  1  1000  1000  1000
2  1  1000  1000  1000
#endif

[ moleculetype ]
LIG  3
[ atoms ]
1  CT  1  LIG  C1   1  0.50  12.01
2  O   1  LIG  O1   2 -0.40  16.00
3  O   1  LIG  O2   3 -0.40  16.00
4  Cl  1  LIG  CL1  4  0.30  35.45
[ bonds ]
1  2  1  0.1229  476976.0
1  3  1  0.1229  476976.0
1  4  1  0.1766  245000.0
#ifdef POSRES_LIG
[ position_restraints ]
1  1  1000  1000  1000
2  1  1000  1000  1000
3  1  1000  1000  1000
4  1  1000  1000  1000
#endif

[ system ]
complex in vacuum

[ molecules ]
Protein_chain_A  1
LIG              1
"""
HALIDE_COMPLEX_GRO = ("complex\n    6\n"
                      "    1ALA     CA    1   1.000   1.000   1.000\n"
                      "    1ALA     CB    2   1.100   1.000   1.000\n"
                      "    2LIG     C1    3   1.600   1.000   1.000\n"
                      "    2LIG     O1    4   1.700   1.070   1.000\n"
                      "    2LIG     O2    5   1.700   0.930   1.000\n"
                      "    2LIG    CL1    6   1.425   1.000   1.000\n"
                      "   3.00000   3.00000   3.00000\n")


def complex_manifest(ligand: str = "JZ4", atoms=(("C1", 0.05), ("C2", -0.05))):
    """The complex's manifest, as its preprocessing reads it: two components, and the atoms
    each restraint switch holds; ``ligand`` and its ``atoms`` (name, charge) for another
    ligand in place of JZ4."""
    from myrmidon.core.manifest import (
        Capability,
        Component,
        Correspondence,
        Coverage,
        Manifest,
        ResidueLabel,
        TemplateAtom,
    )

    def switch(define, molecule, component, size):
        return Capability(context={"defines": [define]}, coverage=[Coverage(
            molecule=molecule, atoms=list(range(1, size + 1)),
            parameters=[["1", "1000", "1000", "1000"]] * size,
            components=[component])])

    return Manifest(
        n_atoms=2 + len(atoms), closure_verified=True,
        templates={"Protein_chain_A": [TemplateAtom(name="CA", resname="ALA", resnr=1, charge=0.1),
                                       TemplateAtom(name="CB", resname="ALA", resnr=1,
                                                    charge=-0.1)],
                   ligand: [TemplateAtom(name=name, resname=ligand, resnr=1, charge=charge)
                            for name, charge in atoms]},
        components=[
            Component(id="Protein_chain_A#1", molecule="Protein_chain_A", kind="protein",
                      index=1, start=1, atoms_per_copy=2, charge=0.0,
                      residues=[ResidueLabel(offset=0, resname="ALA", number=1)]),
            Component(id=f"{ligand}#1", molecule=ligand, kind="ligand", index=1, start=3,
                      atoms_per_copy=len(atoms), charge=0.0,
                      residues=[ResidueLabel(offset=0, resname=ligand, number=2)])],
        groups={"protein": ["Protein_chain_A#1"], "ligand": [f"{ligand}#1"]},
        correspondence={"structure": Correspondence(status="verified"),
                        "deposit": Correspondence(status="absent")},
        capabilities={
            "gromacs:forcefield": Capability(context={}, value="amber03"),
            "gromacs:define:POSRES": switch("-DPOSRES", "Protein_chain_A", "Protein_chain_A#1",
                                            2),
            "gromacs:define:POSRES_LIG": switch("-DPOSRES_LIG", ligand, f"{ligand}#1",
                                                len(atoms))})


#: the complex's stages: minimised, equilibrated under its restraints, and run
COMPLEX_STAGES = [
    {"name": "em", "kind": "energy_minimization"},
    {"name": "nvt", "kind": "molecular_dynamics", "ensemble": "NVT", "temperature_k": 300,
     "duration_ps": 100, "restraints": ["protein", "ligand"]},
    {"name": "npt", "kind": "molecular_dynamics", "ensemble": "NPT", "temperature_k": 300,
     "pressure_bar": 1, "duration_ps": 100, "restraints": ["protein", "ligand"]},
    {"name": "production", "kind": "molecular_dynamics", "ensemble": "NPT", "temperature_k": 300,
     "pressure_bar": 1, "duration_ps": 1000, "sampling_ps": 2},
]
#: what the researcher locked of them
COMPLEX_LOCKS = [{"said": "over 1 ns", "locks": {"production.duration_ps": 1000}},
                 {"said": "300 K", "locks": {"*.temperature_k": 300}},
                 {"said": "restrained equilibration",
                  "locks": {"nvt.restraints": ["protein", "ligand"],
                            "npt.restraints": ["protein", "ligand"]}}]


def planted_complex(ctx) -> dict[str, str]:
    """The complex planted in the study with its manifest and the force field it includes."""
    shutil.copytree(ACETONE / "amber03.ff", ctx.workspace.stage("input") / "amber03.ff")
    files = planted_system(ctx, complex_manifest(), COMPLEX_TOP, COMPLEX_GRO)
    return {kind: files[kind] for kind in ("topology", "structure")}


def planted_system(ctx, manifest=None, topology: str = FOUR_ATOMS_TOP,
                   structure: str = FOUR_ATOMS_GRO, stage: str = "input",
                   run_input: dict[str, str] | None = None) -> dict[str, str]:
    """A system in the study with no engine behind it: ``topology`` and ``structure`` written
    into ``stage``, and ``manifest`` (the four atoms' by default) sealed beside the topology as
    system_manifest writes one it read from them, so a tool reads the system without calling
    grompp. With ``run_input`` (the fields of engines/gromacs/run.TPR_FIELDS), a run input
    ``run.tpr`` with the sidecar its compile writes. Returns the study-relative paths by kind."""
    from myrmidon.core.manifest import write_atomically
    from myrmidon.engines.facts import data_dir_of, manifest_location
    from myrmidon.engines.gromacs.manifest import stamped
    from myrmidon.engines.gromacs.run import sha256_cached, write_sidecar

    ws = ctx.workspace
    where = ws.stage(stage)
    files = {"topology": where / "topol.top", "structure": where / "conf.gro"}
    files["topology"].write_text(topology)
    files["structure"].write_text(structure)
    made = stamped(ctx, manifest or four_atoms_manifest(), files, data_dir_of(ctx.engines))
    write_atomically(manifest_location(ws, files["topology"]), made)
    if run_input is not None:
        files["tpr"] = where / "run.tpr"
        files["tpr"].write_bytes(b"run input")
        write_sidecar(files["tpr"], run_input={"sha256": sha256_cached(files["tpr"]),
                                                **run_input})
    return {kind: ws.relpath(path) for kind, path in files.items()}


@pytest.fixture
def solvated(ws_ctx):
    """The system files an engine input reads its facts from — acetone in SPC water
    (amber03, GAFF): its topology and its equilibrated structure, in the study."""
    stage = ws_ctx.workspace.stage("input")
    shutil.copy(ACETONE / "acetone_equilibrated.top", stage / "topol.top")
    shutil.copy(ACETONE / "acetone.itp", stage / "acetone.itp")
    shutil.copytree(ACETONE / "amber03.ff", stage / "amber03.ff")
    shutil.copy(ACETONE / "acetone_equilibrated.gro", stage / "conf.gro")
    compiles(ws_ctx.process, GROMACS_FIXTURES / "grompp_pp_acetone_equilibrated.top")
    rel = ws_ctx.workspace.relpath
    return {"topology": rel(stage / "topol.top"), "structure": rel(stage / "conf.gro")}


@pytest.fixture
def cli_env(tmp_path, monkeypatch):
    """What the `myrmidon` command sees in a test: a machine config of its own.

    The CLI builds its own ToolContext from MyrmidonConfig.load(), so without this a
    test on a cluster machine would read the real config and submit real jobs.
    """
    config = tmp_path / "config.toml"
    root = tmp_path / "workspaces"
    config.write_text(
        'backend = "local"\n'
        f'studies_root = "{root}"\n'
        # found nowhere: not on its PATH, and not beside this interpreter
        'acpype_bin = "acpype-absent"\n'
    )
    monkeypatch.setenv("MYRMIDON_CONFIG", str(config))
    # no engine on its PATH: what a command does is the registry's, not this machine's
    (tmp_path / "no-engines").mkdir()
    monkeypatch.setenv("PATH", str(tmp_path / "no-engines"))
    # the input sets the machinery tests resolve stand in for the package's pack here too
    monkeypatch.setattr(InputSetStore, "builtin_dir", classmethod(lambda cls: FIXTURE_INPUTSETS))
    return root


REPO_ROOT = Path(__file__).resolve().parent.parent
#: what a myrmidon project leaves in a directory. A release snapshot ships a generic
#: `.mcp.json` of its own, so the invariant is that a test changes none of this — not
#: that none of it exists.
PROJECT_MARKERS = (REPO_ROOT / ".mcp.json", REPO_ROOT / ".claude" / "skills")
_MARKERS_AT_START = {path: path.exists() for path in PROJECT_MARKERS}


@pytest.fixture(autouse=True)
def _run_in_a_project_of_its_own(tmp_path_factory, monkeypatch):
    """Each test starts in an empty directory of its own: a study a test makes from where it
    runs is recorded by that directory, never by the checkout. A test that needs another
    project directory changes to it."""
    monkeypatch.chdir(tmp_path_factory.mktemp("project"))


@pytest.fixture(autouse=True)
def _never_make_the_checkout_a_project():
    """No test may turn the directory it runs in into a myrmidon project.

    A launcher test that stubs `os.chdir` runs the launcher against the checkout and
    writes `.mcp.json`, `.claude/skills/` and the guidance block into `CLAUDE.md`. The
    product refuses that with the `CLAUDECODE` check, which these tests unset because
    they are testing the launcher; this is what is left to catch it.
    """
    yield
    for path, existed in _MARKERS_AT_START.items():
        assert path.exists() == existed, (
            f"a test changed {path}: a project marker it must not touch"
        )


@pytest.fixture(autouse=True)
def _model_retries_without_waiting(monkeypatch):
    """A failing scripted model is retried as a real one would be, without the waits."""
    monkeypatch.setattr("myrmidon.server.agent.loop.MODEL_RETRY_WAITS_S", (0.0, 0.0))


def _registry():
    from myrmidon.core.tool import REGISTRY

    return REGISTRY


#: what a call states of the protocol, as write_study_protocol takes it
PROTOCOL_FIELDS = ("system_description", "system_files", "selections", "hamiltonian",
                   "protocol", "stages", "observables")


def write_study(ctx, call: dict):
    """One call stating a study's protocol and its mandate, as the protocol and mandate steps
    take them: the system, the Hamiltonian, the stages and the observables to the protocol;
    the question, the ceiling, the researcher's locks and the rest to the mandate. The
    protocol's result where it is refused or the call states nothing of the mandate, else the
    mandate's."""
    from myrmidon.orchestration.mandate import MandateStatement, write_mandate
    from myrmidon.orchestration.protocol import ProtocolStatement, write_study_protocol

    protocol = {k: v for k, v in call.items() if k in PROTOCOL_FIELDS}
    mandate = {k: v for k, v in call.items() if k not in PROTOCOL_FIELDS}
    assert set(mandate) <= set(MandateStatement.model_fields), mandate
    if protocol:
        written = write_study_protocol(ctx, ProtocolStatement.model_validate(protocol))
        if not written.ok or not mandate:
            return written
    return write_mandate(ctx, MandateStatement.model_validate(mandate))


#: a classical stage any test can run
NVT_STAGE = {"name": "nvt", "kind": "molecular_dynamics", "ensemble": "NVT", "temperature_k": 300,
             "steps": 500}


def approved_study(ctx, structure, topology, stages, **extra):
    """A mandate of these stages over this system, written and approved by the researcher."""
    from myrmidon.core import mandate as mandates

    written = write_study(ctx, {
        "question": "Run the stages", "ceiling_core_h": 5000.0,
        "system_files": [{"path": structure, "kind": "structure"},
                         {"path": topology, "kind": "topology"}],
        "hamiltonian": {"mm": "amber"}, "stages": stages, **extra})
    assert written.ok and written.status == "ready", written.summary
    held = mandates.read_mandate(ctx.workspace)
    mandates.record_approval(ctx.workspace, held, approver="researcher", via="terminal")
    return held


def prepare_and_run(ctx, stage, prepare=None, **run):
    """A stage prepared, and its run submitted: (the preparation, the submission)."""
    prepared = _registry().call("stage_prepare", ctx, {"stage": stage, **(prepare or {})})
    assert prepared.ok, prepared.summary
    submitted = _registry().call("stage_run", ctx, {"stage": stage, **run})
    assert submitted.ok, submitted.summary
    return prepared, submitted


#: a coupled stage's region, on the solute of ``coupled_study``
REGION = {"components": ["solute"], "charge": 0}
#: what a coupled study is computed with
QM_HAMILTONIAN = {"mm": "amber", "qm": {"method": "blyp_mt", "cutoff_ry": 70},
                  "coupling": {"scheme": "mimic"}}


def coupled_study(ws_ctx, stages, project: Path | None = None, **extra):
    """Acetone in water, its QM region selected, under an approved mandate of these stages;
    its files in the study, or in ``project``, the directory the study was made from."""
    import json
    import shutil

    from myrmidon.core import mandate as mandates
    from myrmidon.core.workspace import META_FILENAME

    ws = ws_ctx.workspace
    stage = ws.stage("input") if project is None else project
    for name in ("acetone_equilibrated.top", "acetone.itp", "acetone_equilibrated.gro"):
        (stage / name).write_text((ACETONE / name).read_text())
    shutil.copytree(ACETONE / "amber03.ff", stage / "amber03.ff")
    prepqm_answers(ws_ctx.process, "act_table")
    compiles(ws_ctx.process, GROMACS_FIXTURES / "grompp_pp_acetone_equilibrated.top")
    rel = ws.relpath
    if project is not None:  # named as the researcher names them, from the project
        meta = json.loads((ws.root / META_FILENAME).read_text())
        (ws.root / META_FILENAME).write_text(json.dumps(meta | {"origin": str(project)}))
        rel = lambda path: str(path.relative_to(project))  # noqa: E731
    top, gro = rel(stage / "acetone_equilibrated.top"), rel(stage / "acetone_equilibrated.gro")
    selected = _registry().call("qm_region", ws_ctx, {
        "topology": top, "coords": gro, "selections": ["add resname is ACT"], "padding_nm": 0.4})
    assert selected.ok, selected.summary
    written = write_study(ws_ctx, {
        "question": "Run acetone in water under QM/MM", "ceiling_core_h": 5000.0,
        "system_files": [{"path": gro, "kind": "structure"}, {"path": top, "kind": "topology"}],
        "selections": {"solute": {"of": "ligand"}},
        "hamiltonian": QM_HAMILTONIAN, "stages": stages, **extra})
    assert written.ok and written.status == "ready", written.summary
    held = mandates.read_mandate(ws)
    mandates.record_approval(ws, held, approver="researcher", via="terminal")
    return held


def wait_for(ctx, job_id, seconds=15):
    """A job waited for and collected."""
    import time

    deadline = time.time() + seconds
    while time.time() < deadline:
        done = _registry().call("job_status", ctx, {"job_id": job_id})
        if done.state in ("COMPLETED", "FAILED", "CANCELLED", "TIMEOUT"):
            return done
        time.sleep(0.1)
    raise AssertionError(f"{job_id} never finished")


def planted_segments(ctx, stage: str, segments: list[dict[str, tuple[str, str]]],
                     params: list[dict] | None = None) -> list[str]:
    """A run of ``stage`` on the ledger as its segments' submissions and collections: each
    segment a map of role -> (the file it wrote, in the study; its text), the first started
    afresh and each later one a continuation with ``params`` of its own. The submissions'
    events, oldest first."""
    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.provenance import ProvenanceEvent

    ws = ctx.workspace
    submitted = []
    for n, written in enumerate(segments):
        outputs = []
        for role, (rel, text) in written.items():
            path = ws.root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
            outputs.append(ArtifactRef.from_path(path, role, root=ws.root))
        own = {"stage": stage, **({"continue_run": True} if n else {}),
               **((params or [{}] * len(segments))[n])}
        submission = ws.ledger.append(ProvenanceEvent(
            tool="stage_run", params=own, knowledge_refs=[f"stage:{stage}"]))
        ws.ledger.append(ProvenanceEvent(tool="job_status", outputs=outputs,
                                         knowledge_refs=[f"collects:{submission}"]))
        submitted.append(submission)
    return submitted


def structure_mandate(ws_ctx, **params):
    """A mandate over one system file, written through the tool."""
    stage = ws_ctx.workspace.stage("input")
    (stage / "conf.gro").write_text("acetone in water\n")
    call = {"question": "Equilibrate the box", "ceiling_core_h": 10.0,
            "system_files": [{"path": f"{stage.name}/conf.gro", "kind": "structure"}],
            **params}
    return write_study(ws_ctx, call), stage / "conf.gro"


def sign(ws_ctx) -> str:
    """The researcher's yes to the mandate on disk, as `myrmidon approve` records it."""
    from myrmidon.core import mandate as mandates

    ws = ws_ctx.workspace
    return mandates.record_approval(ws, mandates.read_mandate(ws), approver="researcher",
                                    via="terminal")


@pytest.fixture
def nvt_system(ws_ctx):
    """The protein and ligand in the study under an approved mandate of one NVT stage;
    grompp answering each compile with the -pp it wrote for a stage that restrains nothing."""
    files = planted_complex(ws_ctx)
    compiles(ws_ctx.process, GROMACS_FIXTURES / "grompp_pp_complex_none.top")
    approved_study(ws_ctx, files["structure"], files["topology"], [NVT_STAGE])
    return files


@pytest.fixture
def nvt_ran_once(ws_ctx, nvt_system):
    """That system with its NVT stage run once, to its end."""
    _, first = prepare_and_run(ws_ctx, "nvt", {"structure": nvt_system["structure"]})
    assert wait_for(ws_ctx, first.job_id).ok
    return nvt_system


SECRET = "API_KEY=never-shown\n"


@pytest.fixture
def session(tmp_path):
    """A study, the project directory it was made from (a home directory, with its hidden
    secrets), another directory the person listed to read, and one nobody listed."""
    project, study, shared, elsewhere = (tmp_path / n for n in ("home", "studies/s1",
                                                                 "shared", "elsewhere"))
    for d in (project / ".config", study, shared, elsewhere):
        d.mkdir(parents=True)
    (project / ".config" / "secrets.env").write_text(SECRET)
    for f in (project / "conf.gro", study / "topol.top", shared / "data.csv",
              elsewhere / "other.gro"):
        f.write_text("x\n")
    policy = SessionPolicy(study=study.resolve(), project=project.resolve(),
                           studies=study.parent.resolve(), read=(shared.resolve(),))
    return policy, tmp_path


# a study's stages and their runs, as the stage tests build them
#: the complex's structure as a run leaves it: moving
MOVING = "01_input/moving.gro"


@pytest.fixture
def complex_system(ws_ctx):
    """The protein and ligand in the study, at rest and moving."""
    system = planted_complex(ws_ctx)
    conf = ws_ctx.workspace.resolve(system["structure"])
    (conf.parent / "moving.gro").write_text("".join(
        line + ("  0.1000  0.1000  0.1000" if line.startswith("    ") and "." in line else "")
        + "\n" for line in conf.read_text().splitlines()))
    return system


def _approved(ws_ctx, nvt_system, stages=COMPLEX_STAGES, locks=COMPLEX_LOCKS):
    written = write_study(ws_ctx, {
        "question": "Equilibrate the complex and run 1 ns of production at 300 K",
        "ceiling_core_h": 500.0,
        "system_files": [{"path": nvt_system["structure"], "kind": "structure"},
                         {"path": nvt_system["topology"], "kind": "topology"}],
        "stages": stages, "locks": locks})
    assert written.ok and written.status == "ready", written.summary
    mandates.record_approval(ws_ctx.workspace, mandates.read_mandate(ws_ctx.workspace),
                             approver="researcher", via="terminal")


def _prepared(ws_ctx, nvt_system, switches: str, **call):
    """The stage prepared on the nvt_system, grompp answering with the -pp it wrote for the
    restraint ``switches`` that stage's mdp turns on."""
    compiles(ws_ctx.process, GROMACS_FIXTURES / f"grompp_pp_complex_{switches}.top")
    prepared = REGISTRY.call("stage_prepare", ws_ctx, {
        "structure": nvt_system["structure"], "topology": nvt_system["topology"], **call})
    assert prepared.ok, prepared.summary
    return prepared


# (the stage, what else the call says, the switches its mdp turns on, what its file holds,
# whether the call breaks what the researcher locked). A stage's file is compiled from the
# mandate; production continues a moving box under Parrinello-Rahman and from rest relaxes
# first; a temperature is written per group, under any spelling of its key.
RENDERS = [
    ("production", {"structure": MOVING}, "none",
     {"nsteps": 500000, "dt": 0.002, "pcoupl": "Parrinello-Rahman", "continuation": "yes"},
     False),
    ("production", {}, "none", {"pcoupl": "C-rescale", "gen-vel": "yes"}, False),
    ("production", {"overrides": {"nsteps": 125000}}, "none", {"nsteps": 125000}, True),
    ("nvt", {}, "posres_posres_lig", {"define": "-DPOSRES -DPOSRES_LIG", "nsteps": 50000},
     False),
    ("nvt", {"overrides": {"define": "-DPOSRES"}}, "posres", {"define": "-DPOSRES"}, True),
    ("npt", {"overrides": {"ref-t": 310}}, "posres_posres_lig", {"ref-t": "310 310"}, True),
    ("npt", {"overrides": {"ref_t": 310}}, "posres_posres_lig", {"ref-t": "310 310"}, True),
]


# (what the stage restrains, the switches grompp's -pp was written under, the define its file
# holds, how many atoms its run input restrains, whether rows were generated for it). The
# switches the manifest verified hold exactly what is asked; atoms none holds get rows of
# their own, in a topology derived beside the stage; the compile's own preprocessing is held
# to the request, atom by atom.
RESTRAINED = [
    (["protein", "ligand"], "posres_posres_lig", "-DPOSRES -DPOSRES_LIG", 4, False),
    ([{"target": "ligand", "atoms": "all"}], "posres_lig", "-DPOSRES_LIG", 2, False),
    ([{"target": "protein", "atoms": "backbone"}], "generated_backbone", "-DMYRMIDON_POSRES",
     1, True),
    ([{"target": "protein", "atoms": "backbone", "k_kj_mol_nm2": 400}, "ligand"],
     "posres_lig_generated_backbone_k400", "-DPOSRES_LIG -DMYRMIDON_POSRES", 3, True),
]


def _qmmm(name, **over):
    from tests.conftest import REGION

    return {"name": name, "kind": "molecular_dynamics", "regime": "qmmm", "ensemble": "NVE",
            "steps": 10,
            "qm_region": REGION, **over}


#: the recorded prepqm answer (tests/fixtures/mimicpy/) for each selection a test makes
RECORDED = {("add resname is ACT",): "act", ("add-bound resname is ACT",): "act_bound",
            ("add resname is ACT", "add resid is 2"): "act_and_water",
            ("add id >= 1 and id <= 10",): "ids"}


def _select_on(ctx, coords, selection="add resname is ACT", **over):
    from tests.conftest import prepqm_answers

    selections = over.get("selections") or [selection]
    case = RECORDED.get(tuple(selections), "ids")
    # prepqm given a table writes its files; without one, its own defaults
    table = over.get("pp_info") and (MIMICPY_FIXTURES / f"prepqm_sel_{case}_table.inp").is_file()
    prepqm_answers(ctx.process, f"{case}_table" if table else case)
    selected = REGISTRY.call("qm_region", ctx, {
        "topology": "01_input/acetone_equilibrated.top", "coords": coords,
        "selections": [selection], "padding_nm": 0.4, **over})
    assert selected.ok, selected.summary
    return selected


def _study_before_selecting(ws_ctx, stages, **extra):
    """Acetone in water under an approved mandate that was written before any selection."""
    import shutil

    from tests.conftest import ACETONE, GROMACS_FIXTURES, QM_HAMILTONIAN, compiles

    from myrmidon.core import mandate as mandates

    ws = ws_ctx.workspace
    stage = ws.stage("input")
    for name in ("acetone_equilibrated.top", "acetone.itp", "acetone_equilibrated.gro"):
        (stage / name).write_text((ACETONE / name).read_text())
    shutil.copytree(ACETONE / "amber03.ff", stage / "amber03.ff")
    compiles(ws_ctx.process, GROMACS_FIXTURES / "grompp_pp_acetone_equilibrated.top")
    return {"question": "q", "ceiling_core_h": 5000.0, "hamiltonian": QM_HAMILTONIAN,
            "system_files": [{"path": "01_input/acetone_equilibrated.gro", "kind": "structure"},
                             {"path": "01_input/acetone_equilibrated.top", "kind": "topology"}],
            "selections": {"solute": {"of": "ligand"}}, "stages": stages, **extra}, mandates


# the stages the compiler and the method tests price and compile
NVT_100PS = {"name": "nvt", "kind": "molecular_dynamics", "ensemble": "NVT", "temperature_k": 300,
             "duration_ps": 100}


QMMM = {"hamiltonian": {"mm": "amber", "qm": {"method": "blyp_mt"},
                        "coupling": {"scheme": "mimic"}}}


def _qmmm_stage(**over):
    return {"name": "prod", "kind": "molecular_dynamics", "regime": "qmmm", "ensemble": "NVT",
            "temperature_k": 300, "steps": 1000,
            "qm_region": {"components": ["solute"], "charge": 0}, **over}


@pytest.fixture
def supplied_study(ws_ctx):
    """Approved supplied bytes and prepared copies; no compiler or simulation is invoked."""
    from myrmidon.core.mandate import read_mandate, record_approval
    from myrmidon.core.tool import REGISTRY

    ws = ws_ctx.workspace
    recorded = Path(__file__).parent / "fixtures" / "cpmd"
    ws_ctx.process.answer("gromacs", "dump", stdout=(
        recorded.parent / "gromacs" / "dump_s_solvated.out").read_text())
    for suffix in ("inp", "tpr"):
        (ws.root / f"supplied.{suffix}").write_bytes((recorded / f"native_state.{suffix}")
                                                    .read_bytes())
    (ws.root / "companion").write_bytes(b"declared companion bytes\n")
    obs = write_study(ws_ctx, {
        "question": "execute supplied inputs", "ceiling_core_h": 10, "stages": [{
            "name": "supplied", "kind": "task", "regime": "qmmm", "seed": {"files": [
                {"source": "supplied.inp", "destination": "input.inp", "role": "cpmd_input"},
                {"source": "supplied.tpr", "destination": "run.tpr", "role": "tpr"},
                {"source": "companion", "destination": "extra/data", "role": "companion"}
            ]}}]})
    assert obs.ok, obs.summary
    record_approval(ws, read_mandate(ws), approver="researcher", via="terminal")
    obs = REGISTRY.call("stage_prepare", ws_ctx, {"stage": "supplied"})
    assert obs.ok, obs.summary
    return ws_ctx


def _spin_open(text: str) -> str:
    """A QM region's chemistry record that leaves the spin open: a multiplicity its
    electrons do not decide."""
    return json.dumps({**json.loads(text), "multiplicity": None,
                       "spin_why": "the supplied chemistry record leaves spin open"})


def _unreadable(text: str) -> str:
    """A QM region's chemistry record cut short."""
    return "{"


def planted_study(studies_root: Path, name: str, *, origin: Path, stages=(),
                  observables=None, mandate: str = "approved"):
    """A study made from its records alone: its manifest; a protocol of these NVT stages
    and observables; a mandate pinning one structure file, ``ready`` and, where
    ``approved``, approved by the researcher (``none``: no mandate). Nothing has run."""
    from myrmidon.core.mandate import Mandate, write_mandate
    from myrmidon.core.simulation import Observable, Pin, SimulationSpec, Stage, write_protocol
    from myrmidon.core.workspace import Workspace

    ws = Workspace.create(studies_root / name, name=Path(name).name,
                          description=f"what {Path(name).name} asks", origin=origin)
    if stages or observables:
        write_protocol(ws, SimulationSpec(
            stages=[Stage(name=s, kind="molecular_dynamics", ensemble="NVT", temperature_k=300,
                          steps=100) for s in stages],
            observables={n: Observable.model_validate(o) for n, o in (observables or {}).items()}))
    if mandate != "none":
        (ws.root / "conf.gro").write_text("planted structure\n")
        held = write_mandate(ws, Mandate(question=f"Does {Path(name).name} hold?", status="ready",
                                         ceiling_core_h=10.0,
                                         system_pins=[Pin(path="conf.gro", sha256="")]))
        if mandate == "approved":
            mandates.record_approval(ws, held, approver="researcher", via="terminal")
    return ws


def planted_run(ws, stage: str, *, job=None, collected: bool = True, ok: bool = True,
                findings=()) -> str:
    """One submission of ``stage`` on the ledger under the mandate on disk: collected
    (successfully unless ``ok`` is False, with these ``findings``) where ``collected``, and
    booked in the job store in ``job`` state (a JobState) where one is given. Returns the
    submission event id."""
    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.provenance import ProvenanceEvent
    from myrmidon.execution.backend import JobSpec
    from myrmidon.execution.jobstore import open_jobstore

    digest = mandates.read_mandate(ws).digest
    submission = ws.ledger.append(ProvenanceEvent(
        tool="stage_run", kind="call", ok=True, params={"stage": stage},
        knowledge_refs=[f"stage:{stage}"], mandate=digest))
    if job is not None:
        store = open_jobstore(ws)
        job_id = store.add("simulated", f"h-{stage}", JobSpec(argv=["engine"], cwd=str(ws.root)),
                           label=stage, meta={"event_id": submission, "mandate": digest,
                                              "core_h_estimate": 1.5, "kind": "stage"})
        store.update(job_id, job)
        if collected:
            store.set_meta(job_id, collected=True)
    if collected:
        ws.ledger.append(ProvenanceEvent(
            tool="job_status", kind="call", ok=ok, knowledge_refs=[f"collects:{submission}"],
            findings=list(findings), outputs=[ArtifactRef(
                path=f"{stage}/traj.xtc", sha256="a" * 64, role="trajectory", size_bytes=10)]))
    return submission


def planted_measurement(ws, deliverable: str, *, mean: float, unit: str,
                        start_ps: float, end_ps: float) -> str:
    """A measurement of the protocol's ``deliverable`` under the mandate on disk, of mean
    ``mean`` in ``unit`` over the observed window. Returns its event id."""
    from myrmidon.core.evidence import CoverageSpan
    from myrmidon.core.observable import Measurement, MeasurementContext, Quantity
    from myrmidon.core.provenance import ProvenanceEvent
    from myrmidon.core.simulation import read_protocol

    observable = read_protocol(ws).observables[deliverable]
    measurement = Measurement.of(
        observable, deliverable=deliverable,
        quantities=[Quantity(name=observable.property, unit=unit, statistics={"mean": mean})],
        context=MeasurementContext(coverage=CoverageSpan(observed_start_ps=start_ps,
                                                         observed_end_ps=end_ps)))
    return ws.ledger.append(ProvenanceEvent(
        tool="observable_measure", kind="call", ok=True, result=measurement,
        mandate=mandates.read_mandate(ws).digest))


@pytest.fixture
def tmp_distribution(tmp_path, monkeypatch):
    """Installs a distribution for the test: (its entry points as {group: {name: value}},
    its files as {path: text}) are written with the metadata an installer writes, on the
    import path, and what was read of the registered workflows and engines is read anew."""
    import sys

    import myrmidon
    from myrmidon.core.study_spec import workflow
    from myrmidon.engines.registry import adapters

    def reread():
        for cached in (myrmidon.installed, workflow, adapters):
            cached.cache_clear()

    before = set(sys.modules)

    def install(entry_points: dict[str, dict[str, str]], files: dict[str, str]) -> Path:
        site = tmp_path / "site"
        info = site / "added-1.dist-info"
        info.mkdir(parents=True)
        (info / "METADATA").write_text("Metadata-Version: 2.1\nName: added\nVersion: 1\n")
        (info / "entry_points.txt").write_text("".join(
            f"[{group}]\n" + "".join(f"{name} = {value}\n" for name, value in rows.items())
            for group, rows in entry_points.items()))
        for name, text in files.items():
            (site / name).parent.mkdir(parents=True, exist_ok=True)
            (site / name).write_text(text)
        monkeypatch.syspath_prepend(str(site))
        reread()
        return site

    yield install
    for name in set(sys.modules) - before:
        if str(tmp_path) in (getattr(sys.modules[name], "__file__", None) or ""):
            del sys.modules[name]
    reread()
