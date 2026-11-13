import json
from dataclasses import replace
from pathlib import Path

import pytest

from myrmidon.core.tool import ToolContext
from myrmidon.engines.discovery import EngineInfo
from myrmidon.engines.gromacs.run import (
    TPR_FIELDS,
    compiled_facts,
    grompp,
    grompp_errors,
    grompp_warnings,
    tpr_facts,
    write_sidecar,
)

FIXTURES = Path(__file__).parents[3] / "fixtures"
GMX = FIXTURES / "gromacs"
ACETONE = FIXTURES / "acetone"
#: the troubleshooting text the MPI build of GROMACS 2021.6 ends every fatal error with
FOOTER = (GMX / "grompp_error_mpi_footer.err").read_text()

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


def test_an_mdp_error_is_named_by_its_file_alone():
    first = grompp_warnings("ERROR 1 [file run.mdp]:\n  Invalid T coupling input\n\n" + FOOTER)[0]
    assert first.message == "run.mdp: Invalid T coupling input"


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
    assert (facts, engine.calls) == ({"nsteps": "500", "dt": "0.002", "init-step": "0",
                                      "integrator": "md", "natoms": "1528"}, [])


def test_a_run_input_changed_since_its_compile_is_read_with_gmx_dump(tmp_path, engine):
    tpr = _compiled(tmp_path)
    tpr.write_bytes(b"compiled again elsewhere")
    engine.answer("gromacs", "dump", stdout=(GMX / "dump_s_acetone.out").read_text())
    assert tpr_facts(_gmx(engine), tpr) == {"integrator": "md", "dt": "0.002", "nsteps": "500",
                                            "init-step": "0", "natoms": "10"}


def test_grompp_writes_what_the_run_input_holds_beside_it(ws_ctx, engine):
    stage = ws_ctx.workspace.stage("run")
    (stage / "run.mdp").write_text("integrator = md\n")
    engine.answer("gromacs", "grompp", writes={"-o": GMX / "dump_s_acetone.out",
                                               "-po": GMX / "mdout_2021.6_defaults.mdp"})
    tpr = stage / "run.tpr"
    made = grompp(replace(ws_ctx, process=engine), stage / "run.mdp",
                  ACETONE / "acetone_equilibrated.gro", ACETONE / "acetone_equilibrated.top",
                  None, None, tpr, stage)
    assert made.ok, made.summary
    held = json.loads(tpr.with_name("run.tpr.myrmidon.json").read_text())["run_input"]
    assert ({k: held[k] for k in TPR_FIELDS}, held["structure"]) == (
        {"integrator": "md", "dt": "0.001", "nsteps": "0", "init-step": "0", "natoms": "1528"},
        str(ACETONE / "acetone_equilibrated.gro"))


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


def test_a_simulated_runs_checkpoint_states_its_outputs_without_the_engine(tmp_path, engine):
    from myrmidon.engines.gromacs.run import checkpoint_output_names
    from myrmidon.engines.synthetic import mark

    (tmp_path / "md.cpt").write_bytes(b"checkpoint")
    mark(tmp_path / "md.cpt", step=250, outputs=["md.log", "md.xtc"])
    assert (checkpoint_output_names(_gmx(engine), tmp_path / "md.cpt"), engine.calls) == (
        ["md.log", "md.xtc"], [])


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

    job = build_job(ws_ctx, NS(kind="dynamics", name="md"),
                    {"tpr": _outside(tmp_path, "md.tpr")}, Layout(ntasks=1),
                    NS(resources=Resources, extend_ps=None))
    assert Path(job.spec.cwd).resolve().is_relative_to(ws_ctx.workspace.root.resolve())
