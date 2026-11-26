
from pathlib import Path

import pytest
from tests.unit.findings_catalog import blocking

from myrmidon.core.tool import REGISTRY

FIXTURES = Path(__file__).parents[2] / "fixtures"

TIGHT_CELL_INPUT = """\
&MIMIC
PATHS
1
/tmp/x
BOX
 30 30 30
&END
&CPMD
MIMIC
MAXSTEP
 5
&END
&SYSTEM
CELL
 5.3 1.5 0.8 0.0 0.0 0.0
CHARGE
 0
&END
&ATOMS
*C_MT_BLYP KLEINMAN-BYLANDER
 LMAX=P
 2
 20.98 19.77 21.52
 26.32 27.53 25.79
&END
"""


COUPLED = ("&MIMIC\nPATHS\n1\n/tmp/x\nBOX\n 30 30 30\n&END\n"
           "&CPMD\nMIMIC\nMAXSTEP\n 5\n&END\n&SYSTEM\nCHARGE\n 0\n&END\n")

# (a CPMD input as written, the check that ran, the finding it raises, the group it lands
# in). What CPMD's own reader refuses (MULTIPLICITY without LSD) is CPMD's to say.
CPMD_GATES = [
    # QM atoms with no vacuum around them segfault in the short-range coupling, silently
    (TIGHT_CELL_INPUT, "qm_cell", "QM_CELL_NO_VACUUM", "blocking"),
    # a keyword CPMD does not read is run without; one no owner decides is outside the checks
    (COUPLED.replace("MAXSTEP", "MAXSTPE"), "keywords", "CPMD_KEYWORD_UNKNOWN", "advisory"),
    (COUPLED.replace("&SYSTEM\n", "&SYSTEM\nSTRESS TENSOR\n 1\n"), "keywords",
     "CPMD_KEYWORD_OUT_OF_SCOPE", "advisory"),
    # sulfur under a library of light elements: CPMD would stop with ECPFILE NOT FOUND
    (COUPLED + "&ATOMS\n*S_MT_BLYP.psp KLEINMAN-BYLANDER\n LMAX=P\n 1\n 0.0 0.0 0.0\n&END\n",
     "pseudopotentials", "QM_ELEMENT_NOT_COVERED", "blocking"),
]


@pytest.mark.parametrize("text,check,finding,group", CPMD_GATES)
def test_a_cpmd_input_cpmd_would_reject_is_said_before_it_runs(ws_ctx, monkeypatch, text,
                                                              check, finding, group):
    monkeypatch.setenv("PP_LIBRARY_PATH", str(FIXTURES / "cpmd" / "pp_library"))
    stage = ws_ctx.workspace.stage("qmmm")
    (stage / "run.inp").write_text(text)
    (stage / "run.inp.myrmidon.json").write_text('{"multiplicity": 1}')
    report = REGISTRY.call("file_check", ws_ctx, {"path": "01_qmmm/run.inp"})
    assert (report.file_kind, finding in {w.id for w in report.findings},
            report.ok) == ("cpmd", True, group != "blocking")


def test_a_look_at_a_file_is_checked_and_is_not_a_step(ws_ctx):
    REGISTRY.call(
        "file_write",
        ws_ctx,
        {"path": "01_run/bad.mdp", "content": "integrator = md\nnsteps = 10\ngen_vel = yes\n"},
    )
    report = REGISTRY.call("file_check", ws_ctx, {"path": "01_run/bad.mdp"})
    assert report.ok and not blocking(report)  # what it sees informs, never refuses
    assert any(w.id == "MDP_RANDOM_SEED" for w in report.findings)
    assert report.file_kind == "mdp" and "MDP check" in report.summary
    looks = [ev for ev in ws_ctx.workspace.ledger.events() if ev.tool == "file_check"]
    assert looks and {ev.kind for ev in looks} == {"observe"}


@pytest.fixture
def project(ws_ctx, tmp_path, monkeypatch):
    """A study made from a project directory that holds the researcher's own files, the
    way bare `myrmidon` in that directory makes it — plus the project's hidden files (a
    study made from $HOME has ~/.config/myrmidon/secrets.env inside its project) and a
    file in neither."""
    project = tmp_path / "project"
    (project / "box").mkdir(parents=True)
    (project / "box" / "topol.top").write_text("[ system ]\nbox\n")
    (project / ".config" / "myrmidon").mkdir(parents=True)
    (project / ".config" / "myrmidon" / "secrets.env").write_text("export KEY=hunter2\n")
    (tmp_path / "elsewhere.txt").write_text("not yours")
    monkeypatch.chdir(project)
    assert REGISTRY.call("study_create", ws_ctx, {"name": "nvt", "description": "x"}).ok
    (ws_ctx.workspace.root / "mine.txt").write_text("the study's")
    # an earlier study of this project, and one of another project, beside it
    from myrmidon.core.workspace import Workspace

    for name, origin in (("equil", project), ("theirs", tmp_path / "other")):
        made = Workspace.create(ws_ctx.workspace.root.parent / name, name, origin=origin)
        (made.root / "report.md").write_text("what it found")
        (made.state_dir / "session.txt").write_text("its state")
    return project


# (tool, path with {project}/{tmp} filled in, allowed). What file_read returns goes to the
# model's server: the study and the project, never beyond, never the project's hidden
# files. file_write writes only inside the study, never one of its records.
CONFINEMENT = [
    ("file_read", "mine.txt", True),
    ("file_read", "", True),  # the study's own root lists
    ("file_read", "box/topol.top", True),  # the researcher's path, relative to the project
    ("file_read", "{project}/box/topol.top", True),
    ("file_read", ".config/myrmidon/secrets.env", False),
    ("file_read", "{project}/.config", False),
    ("file_read", "{tmp}/elsewhere.txt", False),
    ("file_read", "../elsewhere.txt", False),
    ("file_read", "/etc/passwd", False),
    ("file_read", "equil/report.md", True),  # an earlier study of the project
    ("file_read", "theirs/report.md", False),  # another project's
    ("file_read", "equil/.myrmidon/session.txt", False),  # its state, not its files
    ("file_read", "/proc/self/environ", False),  # the server's own process, its environment
    ("file_write", "notes.txt", True),
    ("file_write", "../outside.txt", False),
    ("file_write", "a/../../outside.txt", False),
    ("file_write", "/etc/passwd", False),
    ("file_write", "{project}/box/new.txt", False),
    ("file_write", "myrmidon.ledger.jsonl", False),  # the study's records: the harness's
    ("file_write", "myrmidon.workspace.json", False),
    ("file_write", ".myrmidon/jobs/job-1.json", False),
    ("file_write", "workspace/analysis.py", True),
]


@pytest.mark.parametrize("tool,path,allowed", CONFINEMENT)
def test_reads_stay_in_the_study_and_project_and_writes_in_the_study(
        ws_ctx, project, tmp_path, tool, path, allowed):
    path = path.format(project=project, tmp=tmp_path)
    params = {"path": path, "content": "x"} if tool == "file_write" else {"path": path}
    obs = REGISTRY.call(tool, ws_ctx, params)
    assert obs.ok is allowed, (path, obs.summary)
    if not allowed:
        assert "hunter2" not in obs.summary and "not yours" not in obs.summary


def test_a_missing_input_is_refused_with_the_study_file_of_that_name(ws_ctx):
    """A path one directory off is refused with where the study holds that name, so the
    next call needs no search."""
    import pytest

    from myrmidon.engines.inputs import resolve_in_ws
    from myrmidon.errors import MyrmidonError

    nested = ws_ctx.workspace.root / "03_ligand" / "01_LIG" / "LIG.acpype"
    nested.mkdir(parents=True)
    (nested / "LIG_GMX.gro").write_text("x\n")
    with pytest.raises(MyrmidonError, match="03_ligand/01_LIG/LIG.acpype/LIG_GMX.gro"):
        resolve_in_ws(ws_ctx, "03_ligand/01_LIG/LIG_GMX.gro")
    with pytest.raises(MyrmidonError) as nothing:
        resolve_in_ws(ws_ctx, "absent.gro")
    assert "holds a file" not in str(nothing.value)


def test_a_read_outside_the_session_is_refused_by_code(ws_ctx, tmp_path):
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "secret.txt").write_text("not the study's\n")
    obs = REGISTRY.call("file_read", ws_ctx, {"path": str(elsewhere / "secret.txt")})
    assert obs.error.code == "ACCESS_OUTSIDE_SESSION"



# a view of the study the harness derives: the status page, a result's detail file
VIEWS = ["STATUS.md", "observations/observation-1.json"]


@pytest.mark.parametrize("view", VIEWS)
def test_a_view_of_the_study_is_never_a_consumed_input(ws_ctx, view):
    from myrmidon.core.artifacts import consumed_inputs

    root = ws_ctx.workspace.root
    (root / view).parent.mkdir(exist_ok=True)
    (root / view).write_text("derived\n")
    assert consumed_inputs({"path": view}, root) == []


def test_a_log_already_diagnosed_is_not_offered_again_after_a_look_at_its_directory(ws_ctx):
    from myrmidon.execution.tools_files import _parsers_for

    stage = ws_ctx.workspace.stage("qmmm")
    log = stage / "cpmd.out"
    log.write_text((FIXTURES / "cpmd" / "mimic_nve_finished.out").read_text())
    rel = ws_ctx.workspace.relpath(log)
    REGISTRY.call("stage_inspect", ws_ctx, {"log": rel})
    REGISTRY.call("file_read", ws_ctx, {"path": ws_ctx.workspace.relpath(stage)})
    assert _parsers_for([log], ws_ctx.workspace.root.resolve(), ws_ctx.workspace.ledger) == []


# (a text file of a study a researcher would cat, as the study holds it): the report and its
# data as study_report writes them, a stage's stderr, a coupled run's CPMD log, the status page
STUDY_TEXT = ["report.md", "report.json", "01_run/md.stderr", "02_qmmm/cpmd.out", "STATUS.md"]


@pytest.mark.parametrize("path", STUDY_TEXT)
def test_every_text_file_of_a_study_a_researcher_can_read_is_read(ws_ctx, path):
    from tests.conftest import GROMACS_FIXTURES, approved_study, compiles, planted_complex

    files = planted_complex(ws_ctx)
    compiles(ws_ctx.process, GROMACS_FIXTURES / "grompp_pp_complex_none.top")
    approved_study(ws_ctx, files["structure"], files["topology"], [])
    ws = ws_ctx.workspace
    for planted, fixture in (("01_run/md.stderr", GROMACS_FIXTURES / "mdrun_settle_crash.err"),
                             ("02_qmmm/cpmd.out", FIXTURES / "cpmd" / "mimic_nve_finished.out")):
        (ws.root / planted).parent.mkdir(parents=True, exist_ok=True)
        (ws.root / planted).write_text(fixture.read_text())
    report = REGISTRY.call("study_report", ws_ctx, {})
    read = REGISTRY.call("file_read", ws_ctx, {"path": path, "max_chars": 100_000})
    assert (read.ok, read.read_window["total_chars"] > 0, read.read_window["complete"],
            [c["file_read"]["path"] for c in report.next_call]) == (
        True, True, True, ["report.md", "report.json"])
