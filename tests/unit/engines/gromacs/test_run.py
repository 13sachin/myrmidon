import json
from dataclasses import replace
from pathlib import Path

import pytest

from myrmidon.core.artifacts import ArtifactRef
from myrmidon.core.evidence import StagePreparation
from myrmidon.core.provenance import ProvenanceEvent
from myrmidon.core.tool import ToolContext
from myrmidon.engines.discovery import EngineInfo
from myrmidon.engines.gromacs.mdp import parse_mdp
from myrmidon.engines.gromacs.run import (
    compiled_facts,
    gmx_error,
    grompp,
    grompp_errors,
    grompp_warnings,
    parameter_comparison,
    tpr_facts,
    write_sidecar,
)
from myrmidon.engines.process import Completed
from myrmidon.engines.reading import Reading

FIXTURES = Path(__file__).parents[3] / "fixtures"
GMX = FIXTURES / "gromacs"
ACETONE = FIXTURES / "acetone"

# (what grompp 2021.6 printed, what stopped it)
STOPPED = [
    ("grompp_error_mpi_footer.err",
     [("GROMPP_ERROR", "complex.top, line 24844: No such moleculetype SOL")]),
    ("grompp_include_missing.err",
     [("GROMPP_FATAL", 'Topology include file "NOPE.itp" not found')]),
    ("grompp_coordinate_count.err",
     [("GROMPP_FATAL", "number of coordinates in coordinate file (system.gro, 7771) does not "
                       "match topology (system.top, 7768)")]),
    ("grompp_netcharge_pme.err", []),
    ("grompp_pr_genvel.err", []),
]


@pytest.mark.parametrize(("output", "stopped"), STOPPED)
def test_what_stopped_grompp_is_read_from_its_output(output, stopped):
    assert [(f.id, f.message) for f in grompp_errors((GMX / output).read_text())] == stopped


# (what grompp printed, the findings it reads as). A fatal error that only counts the
# warnings before it adds nothing.
WARNED = [
    ((GMX / "grompp_netcharge_pme.err").read_text(), ["GROMPP_NET_CHARGE"]),
    ((GMX / "grompp_netcharge_cutoff.err").read_text(), ["GROMPP_NOTE", "GROMPP_NOTE"]),
    ((GMX / "grompp_pr_genvel.err").read_text(), ["GROMPP_WARNING"]),
    ("Fatal error:\nToo many warnings (1).\nIf you are sure, use -maxwarn.\n", []),
]


@pytest.mark.parametrize(("output", "ids"), WARNED)
def test_what_grompp_warned_of_is_read_from_its_output(output, ids):
    assert [f.id for f in grompp_warnings(output)] == ids


def _gmx(engine) -> ToolContext:
    return ToolContext(engines={"gromacs": EngineInfo(name="gromacs", path="gmx",
                                                      available=True)}, process=engine)


def _compiled(tmp_path: Path) -> Path:
    """A run input and the facts its compile wrote beside it."""
    tpr = tmp_path / "nvt.tpr"
    tpr.write_bytes(b"compiled")
    mdout = tmp_path / "mdout.mdp"
    mdout.write_text("integrator = md\nnsteps = 500\ndt = 0.002\ninit-step = 0\n")
    write_sidecar(tpr, run_input=compiled_facts(tpr, mdout, ACETONE / "acetone_equilibrated.gro"))
    return tpr


# (what grompp's record holds, what the mdp states, the run length the facts hold): the mdp's
# value stands, and grompp's record holds what the mdp leaves to the engine
STATED = [("nsteps = 500\n", "nsteps = 400\n", "400"), ("nsteps = 500\n", "dt = 0.002\n", "500")]


@pytest.mark.parametrize("processed,stated,nsteps", STATED)
def test_a_compiles_facts_are_the_mdp_then_grompps_record(tmp_path, processed, stated, nsteps):
    (tmp_path / "mdout.mdp").write_text(processed)
    (tmp_path / "run.mdp").write_text(stated)
    (tmp_path / "nvt.tpr").write_bytes(b"compiled")
    facts = compiled_facts(tmp_path / "nvt.tpr", tmp_path / "mdout.mdp",
                           ACETONE / "acetone_equilibrated.gro", tmp_path / "run.mdp")
    assert facts["nsteps"] == nsteps


def test_a_compiled_run_input_is_read_from_its_sidecar_without_the_engine(tmp_path, engine):
    facts = tpr_facts(_gmx(engine), _compiled(tmp_path))
    assert (facts.value, engine.calls) == ({"nsteps": "500", "dt": "0.002", "init-step": "0",
                                      "integrator": "md", "natoms": "1528"}, [])


def test_a_run_input_changed_since_its_compile_is_read_with_gmx_dump(tmp_path, engine):
    tpr = _compiled(tmp_path)
    tpr.write_bytes(b"compiled again elsewhere")
    engine.answer("gromacs", "dump", stdout=(GMX / "dump_s_acetone.out").read_text())
    assert tpr_facts(_gmx(engine), tpr).value == {
        "integrator": "md", "dt": "0.002", "nsteps": "500",
                                            "init-step": "0", "natoms": "10"}


@pytest.fixture
def restrained(ws_ctx, engine):
    """An mdp switching position restraints on, and no reference structure named."""
    stage = ws_ctx.workspace.stage("run")
    (stage / "nvt.mdp").write_text("integrator = md\ndefine = -DPOSRES\n")
    return replace(ws_ctx, process=engine), stage


def _compile(ctx, stage):
    return grompp(ctx, stage / "nvt.mdp", ACETONE / "acetone_equilibrated.gro",
                  ACETONE / "acetone_equilibrated.top", None, None, stage / "nvt.tpr", stage)


def test_restraints_with_no_reference_hold_atoms_where_the_run_starts(restrained, engine):
    ctx, stage = restrained
    engine.answer("gromacs", "grompp", writes={"-o": "run input\n"})
    made = _compile(ctx, stage)
    (sent,) = engine.argv("gromacs", "grompp")
    assert (sent[sent.index("-r") + 1], [(f.id, f.severity) for f in made.findings]) == (
        str(ACETONE / "acetone_equilibrated.gro"),
        [("GROMPP_RESTRAINT_REFERENCE_DEFAULTED", "info")])


def test_a_failed_compile_is_refused_on_grompps_error_not_on_the_reference_note(
        restrained, engine):
    ctx, stage = restrained
    engine.answer("gromacs", "grompp", returncode=1,
                  stderr=(GMX / "grompp_include_missing.err").read_text())
    made = _compile(ctx, stage)
    assert (made.ok, made.error.code) == (False, "GROMPP_FATAL")


def test_a_multi_model_structures_atoms_are_those_of_its_first_model(tmp_path):
    model = "ATOM      1  CA  ALA A   1       0.000   0.000   0.000\n"
    (tmp_path / "nmr.pdb").write_text(f"MODEL 1\n{model * 3}ENDMDL\nMODEL 2\n{model * 3}ENDMDL\n")
    (tmp_path / "nvt.tpr").write_bytes(b"compiled")
    facts = compiled_facts(tmp_path / "nvt.tpr", tmp_path / "mdout.mdp", tmp_path / "nmr.pdb")
    assert facts["natoms"] == "3"


def test_a_checkpoints_outputs_are_read_with_gmx_dump(tmp_path, engine):
    from myrmidon.engines.gromacs.run import checkpoint_output_names

    (tmp_path / "md.cpt").write_bytes(b"checkpoint")
    engine.answer("gromacs", "dump", stdout=(GMX / "dump_cp_md.out").read_text())
    assert checkpoint_output_names(_gmx(engine), tmp_path / "md.cpt") == [
        "md.log", "md.xtc", "md.edr"]


def _outside(tmp_path, name: str, text: str = "x\n") -> Path:
    """A file in a directory beside the study: the researcher's, read where it is."""
    where = tmp_path / "researcher"
    where.mkdir(exist_ok=True)
    (where / name).write_text(text)
    return where / name


def test_a_run_input_outside_the_study_builds_a_job_run_in_the_study(ws_ctx, tmp_path):
    from types import SimpleNamespace as NS

    from myrmidon.engines.gromacs.run import build_job
    from myrmidon.engines.registry import Layout
    from myrmidon.execution.backend import Resources

    tpr = _outside(tmp_path, "md.tpr", "original input")
    job = build_job(ws_ctx, NS(kind="molecular_dynamics", name="md"),
                    {"tpr": tpr}, Layout(ntasks=1),
                    NS(resources=Resources, extend_ps=None))
    submitted = job.spec.cwd / job.spec.argv[job.spec.argv.index("-s") + 1]
    assert submitted.parent == job.spec.cwd
    assert submitted.is_relative_to(ws_ctx.workspace.root)
    assert job.spec.receipt_inputs == [str(submitted)]
    tpr.unlink()
    assert submitted.read_text() == "original input"


@pytest.mark.parametrize("threads", [1, 64])
def test_classical_job_sets_thread_environment_from_layout(ws_ctx, tmp_path, threads):
    from types import SimpleNamespace as NS

    from myrmidon.engines.gromacs.run import build_job
    from myrmidon.engines.registry import Layout
    from myrmidon.execution.backend import Resources

    job = build_job(ws_ctx, NS(kind="molecular_dynamics", name="md"),
                    {"tpr": _outside(tmp_path, "md.tpr")},
                    Layout(ntasks=2, cpus_per_task=threads),
                    NS(resources=Resources, extend_ps=None))
    assert job.spec.env["OMP_NUM_THREADS"] == str(threads)
    assert job.spec.argv[4:] == ["-deffnm", "md"] + (
        ["-ntomp", str(threads)] if threads > 1 else [])


# (the frames a minimising stage's scan names): each is minimised once, by one batch job
@pytest.mark.parametrize("frames", [[0], [0, 2, 5]])
def test_a_scan_over_frames_minimises_each_frame_once_in_one_job(ws_ctx, tmp_path, frames):
    from types import SimpleNamespace as NS

    from myrmidon.engines.gromacs.run import build_job
    from myrmidon.engines.registry import Layout
    from myrmidon.execution.backend import Resources

    stage = NS(kind="energy_minimization", name="frames",
               scan=NS(parameter="frames", values=frames))
    inputs = {name: _outside(tmp_path, name) for name in
              ("topol.top", "em.mdp", "conf.gro", "traj.trr")}
    job = build_job(ws_ctx, stage, {"topology": inputs["topol.top"], "mdp": inputs["em.mdp"],
                                    "structure": inputs["conf.gro"],
                                    "trajectory": inputs["traj.trr"]},
                    Layout(ntasks=1, cpus_per_task=4), NS(resources=Resources, extend_ps=None))
    driver = json.loads(Path(job.spec.argv[-1]).read_text())
    assert (job.kind, job.spec.argv[1:3], driver["frames"], driver["trajectory"]) == (
        "minimize_frames", ["-m", "myrmidon.engines.gromacs.batch"], frames,
        str(inputs["traj.trr"]))


def test_a_single_point_reruns_every_frame_of_its_trajectory(ws_ctx, tmp_path):
    from types import SimpleNamespace as NS

    from myrmidon.engines.gromacs.run import build_job
    from myrmidon.engines.registry import Layout
    from myrmidon.execution.backend import Resources

    tpr, trajectory = _outside(tmp_path, "sp.tpr"), _outside(tmp_path, "traj.trr")
    job = build_job(ws_ctx, NS(kind="single_point_calculation", name="sp", scan=None),
                    {"tpr": tpr, "trajectory": trajectory}, Layout(ntasks=1),
                    NS(resources=Resources, extend_ps=None))
    argv = job.spec.argv
    submitted = job.spec.cwd / argv[argv.index("-s") + 1]
    assert (job.kind, argv[1], submitted.parent, argv[argv.index("-rerun") + 1]) == (
        "gromacs", "mdrun", job.spec.cwd, str(trajectory))
    assert submitted.read_bytes() == tpr.read_bytes()
    assert set(job.spec.receipt_inputs) == {str(submitted), str(trajectory)}


def test_unread_frame_count_reaches_classical_scan_findings(ws_ctx):
    from types import SimpleNamespace

    from myrmidon.core.observation import Observation, model_view
    from myrmidon.engines.gromacs.run import _frames_in, job_findings

    structure = ws_ctx.workspace.root / "missing.gro"
    trajectory = ws_ctx.workspace.root / "missing.trr"
    reading = _frames_in(structure, trajectory)
    assert reading.value is None
    assert reading.unread[0].section == "trajectory frames"
    stage = SimpleNamespace(name="scan", kind="energy_minimization",
                            scan=SimpleNamespace(parameter="frames", values=[0]))
    findings = job_findings(ws_ctx, stage, {"structure": structure, "trajectory": trajectory}, 10)
    view = model_view(Observation(ok=True, summary="checked", findings=findings))
    assert view["findings"][0]["details"]["file"] == "missing.trr"
    assert str(structure) in view["findings"][0]["details"]["first_row"]


def test_unread_minimisation_size_is_not_a_zero_sized_run(ws_ctx, monkeypatch):
    from types import SimpleNamespace

    from myrmidon.engines.gromacs import run

    fields = {"integrator": "steep", "nsteps": "bad", "natoms": "12"}
    reading = run._minimisation_size(fields)
    assert reading.value is None
    assert reading.unread[0].first_row == "nsteps = bad"
    monkeypatch.setattr(run, "tpr_facts", lambda *args: Reading(fields))
    stage = SimpleNamespace(name="min", kind="energy_minimization", scan=None)
    found = run.job_findings(ws_ctx, stage, {"tpr": ws_ctx.workspace.root / "run.tpr"}, 10)
    assert found[0].details["section"] == "minimisation size"
    assert found[0].details["file"] == "run.tpr"


@pytest.mark.parametrize("text", ["{", "[]"])
def test_sidecar_update_preserves_unread_existing_bytes(tmp_path, text):
    tpr = tmp_path / "run.tpr"
    side = tpr.with_name(tpr.name + ".myrmidon.json")
    side.write_text(text)
    with pytest.raises(ValueError, match="run.tpr.myrmidon.json") as error:
        write_sidecar(tpr, run_input={"nsteps": "10"})
    assert text in str(error.value)
    assert side.read_text() == text


def test_sidecar_update_creates_missing_and_merges_readable_records(tmp_path):
    tpr = tmp_path / "run.tpr"
    side = write_sidecar(tpr, first="held")
    assert json.loads(side.read_text()) == {"first": "held"}
    assert write_sidecar(tpr, second="new") == side
    assert json.loads(side.read_text()) == {"first": "held", "second": "new"}


@pytest.mark.parametrize("key,value", [("nsteps", "bad"), ("dt", "bad"),
                                       ("dt", "nan"), ("init-step", "bad")])
def test_unread_run_length_reaches_checks_and_price_explanation(ws_ctx, monkeypatch, key, value):
    from types import SimpleNamespace

    from myrmidon.engines.gromacs import run

    fields = {"integrator": "md", "nsteps": "100", "dt": "0.002", "natoms": "10"}
    fields[key] = value
    monkeypatch.setattr(run, "tpr_facts", lambda *args: Reading(fields))
    tpr = ws_ctx.workspace.root / "run.tpr"
    reading = run.tpr_run_length_ns(ws_ctx, tpr)
    assert reading.value is None
    assert reading.unread[0].section == "run length"
    assert f"{key} = {value}" in reading.unread[0].first_row
    stage = SimpleNamespace(name="run", kind="molecular_dynamics", scan=None)
    findings = run.job_findings(ws_ctx, stage, {"tpr": tpr}, 10)
    assert any(f.details.get("section") == "run length" for f in findings)
    minutes, why = run.mdrun_walltime(ws_ctx, tpr, 1)
    assert minutes is None and f"{key} = {value}" in why


@pytest.mark.parametrize("steps,expected", [(0, 0.0), (-1, None), (100, 0.0002)])
def test_readable_run_length_distinguishes_zero_and_unlimited(ws_ctx, monkeypatch, steps, expected):
    from myrmidon.engines.gromacs import run

    monkeypatch.setattr(run, "tpr_facts",
                        lambda *args: Reading({"nsteps": str(steps), "dt": "0.002"}))
    reading = run.tpr_run_length_ns(ws_ctx, ws_ctx.workspace.root / "run.tpr")
    assert reading.value == expected and not reading.unread


def test_unread_run_atoms_reach_price_and_job_findings(ws_ctx, monkeypatch):
    from types import SimpleNamespace

    from myrmidon.engines.gromacs import run

    fields = {"integrator": "md", "nsteps": "100", "dt": "0.002", "natoms": "bad"}
    reading = run._run_atoms(fields)
    assert reading.value is None
    assert reading.unread[0].first_row == "natoms = bad"
    monkeypatch.setattr(run, "tpr_facts", lambda *args: Reading(fields))
    tpr = ws_ctx.workspace.root / "run.tpr"
    _, why = run.mdrun_walltime(ws_ctx, tpr, 1)
    assert "natoms = bad" in why
    stage = SimpleNamespace(name="run", kind="molecular_dynamics", scan=None)
    findings = run.job_findings(ws_ctx, stage, {"tpr": tpr}, 10)
    assert any(f.details.get("section") == "run atoms" for f in findings)


@pytest.mark.parametrize("text", ["{", "[]", '{"run_input": []}'])
def test_unread_cached_run_input_survives_engine_fallback(tmp_path, engine, text):
    from myrmidon.engines.gromacs.run import run_input_held

    tpr = _compiled(tmp_path)
    side = tpr.with_name(tpr.name + ".myrmidon.json")
    side.write_text(text)
    reading = run_input_held(tpr)
    assert reading.value == {}
    assert reading.findings(str(tpr))[0].details["file"] == str(side)
    engine.answer("gromacs", "dump", stdout=(GMX / "dump_s_acetone.out").read_text())
    facts = tpr_facts(_gmx(engine), tpr)
    assert facts.value["nsteps"] == "500"
    assert facts.unread == reading.unread


def test_cached_run_input_distinguishes_absent_from_stale(tmp_path):
    from myrmidon.engines.gromacs.run import run_input_held

    tpr = tmp_path / "run.tpr"
    tpr.write_bytes(b"first")
    reading = run_input_held(tpr)
    assert reading.value == {} and not reading.unread
    write_sidecar(tpr, run_input={"sha256": "old", "nsteps": "10"})
    reading = run_input_held(tpr)
    assert reading.value == {} and reading.unread


def test_cache_failure_keeps_replacement_length_and_source_in_model_findings(ws_ctx, engine):
    from types import SimpleNamespace

    from myrmidon.core.observation import Observation, model_view
    from myrmidon.engines.gromacs import run

    tpr = _compiled(ws_ctx.workspace.stage("run"))
    side = tpr.with_name(tpr.name + ".myrmidon.json")
    side.write_text("{")
    engine.answer("gromacs", "dump", stdout=(GMX / "dump_s_acetone.out").read_text())
    ctx = replace(ws_ctx, process=engine)
    length = run.tpr_run_length_ns(ctx, tpr)
    assert length.value == 0.001 and length.unread
    _, why = run.mdrun_walltime(ctx, tpr, 1)
    assert str(side) in why
    stage = SimpleNamespace(name="run", kind="single_point_calculation", scan=None)
    findings = run.job_findings(ctx, stage, {"tpr": tpr, "trajectory": tpr}, 10)
    view = model_view(Observation(ok=True, summary="checked", findings=findings))
    assert view["findings"][0]["details"]["file"] == str(side)


@pytest.mark.parametrize("returncode,valid", [(0, True), (1, False)])
def test_compiled_atom_identity_retains_dump_failure_evidence(tmp_path, engine, returncode, valid):
    from myrmidon.core.artifacts import sha256_file
    from myrmidon.engines.gromacs.run import compiled_atom_identity

    tpr = _compiled(tmp_path)
    engine.answer("gromacs", "dump", returncode=returncode,
                  stdout=(GMX / "dump_s_solvated.out").read_text(), stderr="dump diagnostic")
    found = compiled_atom_identity(_gmx(engine), tpr)
    assert (found.value is not None, bool(found.unread)) == (valid, not valid)
    assert (found.value or {}).get("sha256", "") == sha256_file(tpr) * valid


def test_a_stopped_gromacs_programs_error_is_its_fatal_errors_first_paragraph():
    """What pdb2gmx names as the cause, the atom and residue, not its exit status."""
    proc = Completed(args=["gmx", "pdb2gmx"], returncode=1,
                     stdout=(GMX / "pdb2gmx_hydrogen_not_in_rtp.out").read_text(),
                     stderr=(GMX / "pdb2gmx_hydrogen_not_in_rtp.err").read_text())
    assert gmx_error(proc) == ("Atom HB3 in residue ASN 1 was not found in rtp entry NASN "
                               "with 16 atoms while sorting atoms.")


def _held_run_input(where: Path, integrator: str, nsteps: str, natoms: str) -> Path:
    """A run input in the study and the compile facts held beside it."""
    from myrmidon.core.artifacts import sha256_file

    tpr = where / "md.tpr"
    tpr.write_bytes(b"compiled")
    write_sidecar(tpr, run_input={"sha256": sha256_file(tpr), "integrator": integrator,
                                  "nsteps": nsteps, "dt": "0.002", "init-step": "0",
                                  "natoms": natoms})
    return tpr


# (integrator, steps and atoms the run input carries, the walltime booked, what is said of
# it): at the default 1000 ns/day and 410 000 atom-steps/s, a dynamics run too long or a
# minimisation too large for its booking stops at the time limit before the run asked for
BOOKED = [
    ("md", "500000", "1000", 60, "RUN_LENGTH"),
    ("md", "50000000", "1000", 60, "WALLTIME_INSUFFICIENT"),
    ("steep", "5000", "1000", 10, "EM_LENGTH"),
    ("steep", "50000", "100000", 10, "EM_WALLTIME_INSUFFICIENT"),
]


@pytest.mark.parametrize("integrator,nsteps,natoms,walltime,said", BOOKED)
def test_a_booked_walltime_is_held_against_the_run_its_input_carries(
        ws_ctx, integrator, nsteps, natoms, walltime, said):
    from types import SimpleNamespace

    from myrmidon.engines.gromacs.run import job_findings

    tpr = _held_run_input(ws_ctx.workspace.stage("run"), integrator, nsteps, natoms)
    stage = SimpleNamespace(name="md", kind="molecular_dynamics", scan=None)
    assert [f.id for f in job_findings(ws_ctx, stage, {"tpr": tpr}, walltime)] == [said]


# (the stage continuing, what gmx dump -cp answered, what is said of it): mdrun -append
# compares the checkpoint's output names with the run's verbatim, and names it cannot read
# leave that unverified
CONTINUED = [
    ("md", 0, (GMX / "dump_cp_md.out").read_text(), []),
    ("prod", 0, (GMX / "dump_cp_md.out").read_text(), ["CPT_NAME_MISMATCH"]),
    ("md", 1, (GMX / "dump_cp_md.out").read_text(), ["CPT_UNREADABLE"]),
    ("md", 0, "output filename = md.log\noutput filename = md.log\n", ["CPT_UNREADABLE"]),
    ("md", 0, "output filename = ../md.log\n", ["CPT_NAME_MISMATCH"]),
]


@pytest.mark.parametrize("name,returncode,dumped,said", CONTINUED)
def test_a_continuation_names_the_files_its_checkpoint_records(ws_ctx, engine, name,
                                                               returncode, dumped, said):
    from types import SimpleNamespace

    from myrmidon.engines.gromacs.run import job_findings

    where = ws_ctx.workspace.stage("run")
    tpr = _held_run_input(where, "md", "500", "1528")
    (where / "md.cpt").write_bytes(b"checkpoint")
    engine.answer("gromacs", "dump", returncode=returncode, stdout=dumped)
    stage = SimpleNamespace(name=name, kind="molecular_dynamics", scan=None)
    found = job_findings(ws_ctx, stage, {"tpr": tpr, "checkpoint": where / "md.cpt"}, 60)
    assert [(f.id, f.severity) for f in found] == [(code, "block") for code in said]


# (the run input a classical rerun of a trajectory is given, as gmx dump -s read it; what is
# said): a coupled run input rerun classically evaluates the MM side alone, without the QM region's
# electrostatics
RERUN = [("dump_s_solvated.out", ["RERUN_TPR_COUPLED"]), ("dump_s_acetone.out", [])]


@pytest.mark.parametrize("dumped,said", RERUN)
def test_a_coupled_run_input_is_not_rerun_as_classical(ws_ctx, engine, dumped, said):
    from types import SimpleNamespace

    from myrmidon.engines.gromacs.run import job_findings

    where = ws_ctx.workspace.stage("run")
    (where / "source.tpr").write_bytes(b"compiled")
    (where / "source.trr").write_bytes(b"frames")
    engine.answer("gromacs", "dump", stdout=(GMX / dumped).read_text())
    stage = SimpleNamespace(name="rerun", kind="single_point_calculation", scan=None)
    inputs = {"tpr": where / "source.tpr", "trajectory": where / "source.trr"}
    assert [f.id for f in job_findings(ws_ctx, stage, inputs, 60)] == said


def _two_atoms():
    from myrmidon.core.manifest import Component, Manifest, TemplateAtom

    return Manifest(n_atoms=2, templates={"LIG": [
        TemplateAtom(name=n, resname="LIG", resnr=1, charge=0.0) for n in ("C1", "O1")]},
        components=[Component(id="LIG#1", molecule="LIG", kind="ligand", index=1, start=1,
                              atoms_per_copy=2)]).sealed()


def _preprocessed(molecule: str = "LIG", restrained: str = "") -> str:
    """The topology grompp -pp writes for one molecule of two atoms, with its restraint rows."""
    return (f"[ moleculetype ]\n{molecule} 3\n[ atoms ]\n1 C 1 LIG C1 1 0.0 12.01\n"
            f"2 O 1 LIG O1 2 0.0 16.00\n[ bonds ]\n1 2 1\n"
            + (f"[ position_restraints ]\n{restrained}" if restrained else "")
            + f"[ system ]\nx\n[ molecules ]\n{molecule} 1\n")


# (the warnings suppressed, what grompp preprocessed of a stage that restrains nothing, what
# refuses the run input, what is said): suppressed warnings are said; a run input whose
# molecules are not the manifest's, or that restrains atoms the stage does not ask, is not
# the stage asked
COMPILED = [
    (1, _preprocessed(), None, ["GROMPP_MAXWARN"]),
    (0, _preprocessed("OTHER"), "RUN_INPUT_LAYOUT", ["RUN_INPUT_LAYOUT"]),
    (0, _preprocessed(restrained="1 1 1000 1000 1000\n"), "RESTRAINT_COVERAGE",
     ["RESTRAINT_COVERAGE"]),
]
COMPILED_CODES = {"GROMPP_MAXWARN", "RUN_INPUT_LAYOUT", "RESTRAINT_COVERAGE"}


@pytest.mark.parametrize("max_warn,pp,code,said", COMPILED)
def test_a_stages_run_input_is_held_to_its_system(ws_ctx, engine, max_warn, pp, code, said):
    from myrmidon.engines.gromacs.run import compile_stage_run_input

    stage = ws_ctx.workspace.stage("run")
    (stage / "nvt.mdp").write_text("integrator = md\nnsteps = 10\n")
    engine.answer("gromacs", "grompp", writes={"-o": "run input\n", "-pp": pp})
    made = compile_stage_run_input(
        ws_ctx, stage / "nvt.mdp", {"structure": ACETONE / "acetone_equilibrated.gro",
                                    "topology": ACETONE / "acetone_equilibrated.top"},
        stage, "nvt", max_warn, {"manifest": _two_atoms(), "restrained": set()})
    assert (made.error.code if made.error else None,
            [f.id for f in made.findings if f.id in COMPILED_CODES]) == (code, said)


# (the density forces the stage's mdp sets, the axes its map's header names, the restraint
# rows grompp preprocessed; what refuses the run input, what its sidecar states of it):
# a density-guided stage's map is read as GROMACS reads it, and a transposed one refuses
# before grompp; a released stage's run input states it applies neither density forces
# nor restraints and the seed it draws fresh velocities from, and a release restraining
# atoms its stage does not ask is refused
DRAWN = {"generated": True, "seed": 3}
DENSITY_STAGES = [
    ("yes", (3, 1, 2), "", "DENSITY_MAP_AXES", None),
    ("yes", (1, 2, 3), "", None, (True, 0, DRAWN)),
    ("no", (3, 1, 2), "", None, (False, 0, DRAWN)),
    ("", None, "", None, (False, 0, DRAWN)),
    ("", None, "1 1 1000 1000 1000\n", "RESTRAINT_COVERAGE", None),
]


@pytest.mark.parametrize(("active", "axes", "restrained", "code", "stated"), DENSITY_STAGES)
def test_density_guided_stage_refuses_transposed_mrc_axes_and_verifies_off_release(
        ws_ctx, engine, active, axes, restrained, code, stated):
    import numpy as np

    from myrmidon.engines.gromacs.run import compile_stage_run_input

    mrcfile = pytest.importorskip("mrcfile")
    stage = ws_ctx.workspace.stage("fit")
    keys = f"density-guided-simulation-active = {active}\n" if active else ""
    (stage / "fit.mdp").write_text(
        "integrator = md\nnsteps = 10\ngen-vel = yes\ngen-seed = 3\n" + keys
        + "density-guided-simulation-reference-density-filename = map.mrc\n")
    if axes is not None:
        with mrcfile.new(stage / "map.mrc") as mrc:
            mrc.set_data(np.zeros((4, 5, 6), dtype=np.float32))
            mrc.header.mapc, mrc.header.mapr, mrc.header.maps = axes
    engine.answer("gromacs", "grompp", writes={"-o": "run input\n",
                                               "-pp": _preprocessed(restrained=restrained)})
    made = compile_stage_run_input(
        ws_ctx, stage / "fit.mdp", {"structure": ACETONE / "acetone_equilibrated.gro",
                                    "topology": ACETONE / "acetone_equilibrated.top"},
        stage, "fit", 0, {"manifest": _two_atoms(), "restrained": set()})
    sidecar = stage / "fit.tpr.myrmidon.json"
    assert (made.error.code if made.error else None) == code
    assert (tuple(json.loads(sidecar.read_text())[k] for k in ("density_guided",
                                                                "restrained_atoms",
                                                                "velocities"))
            if made.ok else None) == stated


@pytest.mark.parametrize("continuing,ranks,pme,extra", [
    (False, 2, "cpu", []), (True, 2, "cpu", []),
    (False, 1, "gpu", []), (False, 2, "gpu", ["-npme", "1"]),
    (True, 2, "gpu", ["-npme", "1"]),
])
def test_gpu_offload_and_threads_follow_the_allocation(
        ws_ctx, engine, tmp_path, continuing, ranks, pme, extra):
    from types import SimpleNamespace as NS

    from myrmidon.config import GPUProfile
    from myrmidon.engines.gromacs.run import build_job
    from myrmidon.engines.registry import Layout
    from myrmidon.execution.backend import Resources

    profile = GPUProfile(ranks_per_gpu=1, threads_per_rank=3,
                         offload={"nb": "gpu", "pme": pme, "bonded": "gpu", "update": "auto"})
    res = Resources(gpus=ranks, ntasks=ranks, cpus_per_task=3, gpu=profile)
    inputs = {"tpr": _outside(tmp_path, "md.tpr")}
    if continuing:
        inputs["checkpoint"] = _outside(tmp_path, "md.cpt")
        engine.answer("gromacs", "convert-tpr", writes={"-o": "extended"})
    job = build_job(ws_ctx, NS(kind="molecular_dynamics", name="md"), inputs,
                    Layout(ranks, 3), NS(resources=lambda: res, extend_ps=1))
    argv = job.spec.argv
    assert argv[argv.index("-ntomp"):] == [
        "-ntomp", "3", "-nb", "gpu", "-pme", pme, "-bonded", "gpu", "-update", "auto", *extra]
    assert ("-cpi" in job.spec.argv, job.spec.env["OMP_NUM_THREADS"]) == (continuing, "3")


def _compare_parameters(ws_ctx, requested, processed):
    ws = ws_ctx.workspace
    stage = ws.stage("nvt")
    mdp, mdout = stage / "nvt.mdp", stage / "mdout.mdp"
    mdp.write_text(requested)
    mdout.write_text(processed)
    event = ProvenanceEvent(
        tool="stage_prepare", inputs=[ArtifactRef.from_path(mdp, "mdp", root=ws.root)],
        result=StagePreparation(stage="nvt", protocol_digest="",
                                processed_parameters=ArtifactRef.from_path(
                                    mdout, "processed_parameters", root=ws.root)))
    return parameter_comparison(ws_ctx, event)


def test_processed_nvt_parameters_compare_by_value(ws_ctx):
    captured = (GMX / "nvt_2021.6_request.mdp").read_text()
    processed = (GMX / "mdout_2021.6_nvt.mdp").read_text()
    # This grompp version retains the original spellings. Vary only the spelling
    # of the request and compare against the unmodified processed fixture.
    requested = (captured.replace("0.0020", "2e-3").replace("00500", "500")
                 .replace("00250", "250").replace("V-rescale", "v-rescale")
                 .replace("= yes", "= Yes").replace("Other   Water", "Other Water")
                 .replace("1e-1    0.10", "0.1 1e-1"))
    reading = _compare_parameters(ws_ctx, requested, processed)
    assert not reading.unread
    before, after = parse_mdp(requested), parse_mdp(processed)
    assert {key for key in before if before[key] != after[key]} == {
        "dt", "nsteps", "nstxout_compressed", "tcoupl", "continuation", "tc_grps", "tau_t"}
    assert {key: row for key, row in reading.value.items() if row["differs"]} == {}
    for key in before:
        assert reading.value[key] == {
            "requested": before[key], "processed": after[key], "differs": False}
    assert reading.comparison_methods.keys() == reading.value.keys()
    assert {key: reading.comparison_methods[key] for key in (
        "dt", "nsteps", "tcoupl", "continuation", "tc_grps", "tau_t", "define")} == {
            "dt": "number", "nsteps": "integer", "tcoupl": "enumeration",
            "continuation": "enumeration", "tc_grps": "text_list",
            "tau_t": "number_list", "define": "text"}


@pytest.mark.parametrize("key,requested,processed,differs,method", [
    ("dt", "0.00200000000000000001", "0.002", True, "number"),
    ("nsteps", "9007199254740993", "9007199254740992", True, "integer"),
    ("tcoupl", "v-rescale", "nose-hoover", True, "enumeration"),
    ("tau_t", "0.1 0.2", "0.2 0.1", True, "number_list"),
    ("tau_t", "0.1 0.2", "0.1", True, "number_list"),
    ("tc_grps", "Other Water", "other Water", True, "text_list"),
    ("define", "-DPOSRES", "-Dposres", True, "text"),
    ("unknown_key", "1.0", "1", True, "uninterpreted_text"),
    ("unknown_key", "A", "A", False, "uninterpreted_text"),
    ("dt", "invalid", "0.002", True, "uninterpreted_text"),
    ("pull_coord2_k", "1e2", "100.0", False, "number"),
    ("annealing", "SINGLE no", "single NO", False, "enumeration_list"),
    ("annealing_npoints", "02 3", "2 3", False, "integer_list"),
    ("density_guided_simulation_shift_vector", "0, 0.1, 0", "0,1e-1,0", False,
     "comma_number_list"),
])
def test_parameter_comparison_kinds(ws_ctx, key, requested, processed, differs, method):
    reading = _compare_parameters(ws_ctx, f"{key} = {requested}", f"{key} = {processed}")
    assert reading.value[key] == {
        "requested": requested, "processed": processed, "differs": differs}
    assert reading.comparison_methods[key] == method
