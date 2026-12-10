import json
from pathlib import Path

import pytest
from tests.conftest import (
    NVT_STAGE,
    approved_study,
    compiles,
    planted_complex,
    prepare_and_run,
    wait_for,
)

import myrmidon.engines.registry  # noqa: F401 — the engines declare a run's roles
from myrmidon.analysis import inspection
from myrmidon.core.artifacts import ArtifactRef
from myrmidon.core.evidence import PreparedForm
from myrmidon.core.provenance import ProvenanceEvent
from myrmidon.core.simulation import Ramp
from myrmidon.core.stage_run import StageRun
from myrmidon.core.validation import Finding
from myrmidon.execution.jobs import JobStatusRequest, job_status_of

GROMACS_PP = "grompp_pp_complex_none.top"


def test_brief_reports_coverage_warnings_predecessor_deltas_without_trajectory_scan(
        ws_ctx, monkeypatch):
    """A stage run after another: the brief names its run, the steps asked and run, the
    warning stream the run left no file for, and the settings that differ from the stage
    it continues; no trajectory is read for it."""
    from tests.conftest import GROMACS_FIXTURES

    files = planted_complex(ws_ctx)
    compiles(ws_ctx.process, GROMACS_FIXTURES / GROMACS_PP)
    approved_study(ws_ctx, files["structure"], files["topology"],
                   [NVT_STAGE, {**NVT_STAGE, "name": "hot", "temperature_k": 310,
                                "steps": 1000}])
    for stage in ("nvt", "hot"):
        _, run = prepare_and_run(ws_ctx, stage, {"structure": files["structure"]})
        wait_for(ws_ctx, run.job_id)
        job_status_of(ws_ctx, JobStatusRequest(job_id=run.job_id))

    def scanned(path):
        raise AssertionError(f"the brief read the trajectory {path}")

    monkeypatch.setattr(inspection, "trajectory_span", scanned)
    brief = inspection.inspect_run(ws_ctx, inspection.RunInspectRequest(stage="hot"))
    assert brief.next_call[0] == {"stage_inspect": {"stage": "hot", "detail": "full"}}
    assert (brief.run_id.startswith("hot@"), brief.md_steps_completed,
            brief.warnings_not_inspected, sorted(brief.settings_delta)) == (
        True, 1000, ["lincs_warnings: WARNING_STREAM_ABSENT"], ["gen_temp", "nsteps", "ref_t"])


# (each run of the stage, its log and whether it ended ok): a rerun that crashed after a run
# collected whole; a stage whose only run crashed, which no measurement can be of
@pytest.mark.parametrize("runs", [
    (("mdrun_npt_completed.log", True), ("mdrun_settle_crash.log", False)),
    (("mdrun_settle_crash.log", False),),
])
def test_the_brief_of_a_stage_whose_latest_run_failed_is_that_runs(ws_ctx, runs):
    """A run that crashed is inspected as itself: its log, its run, its files; a run before
    it, collected whole, is not mixed in."""
    from tests.conftest import GROMACS_FIXTURES

    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.provenance import ProvenanceEvent

    ws = ws_ctx.workspace
    roots = []
    for n, (log, ok) in enumerate(runs):
        path = ws.root / f"md/{n}/md.log"
        path.parent.mkdir(parents=True)
        path.write_text((GROMACS_FIXTURES / log).read_text())
        roots.append(ws.ledger.append(ProvenanceEvent(
            tool="stage_run", params={"stage": "md"}, knowledge_refs=["stage:md"])))
        ws.ledger.append(ProvenanceEvent(
            tool="job_status", ok=ok, outputs=[ArtifactRef.from_path(path, "log", root=ws.root)],
            knowledge_refs=[f"collects:{roots[-1]}"]))
    brief = inspection.inspect_run(ws_ctx, inspection.RunInspectRequest(stage="md"))
    assert (brief.run_id, brief.stage_files) == (f"md@{roots[-1]}",
                                                 {"log": f"md/{len(runs) - 1}/md.log"})


# (the log a run left, the time step its run input records, the requested time the brief
# states): a coupled run's run input is the MM engine's, its log integrates with its own
# step, so the run input's steps are no requested time of it
REQUESTED = [
    ("gromacs/mdrun_npt_completed.log", "0.002", 2.0),
    ("cpmd/mimic_nve_finished.out", "0.001", None),
]


@pytest.mark.parametrize(("log", "dt", "asked"), REQUESTED)
def test_a_requested_time_is_stated_only_where_the_logs_step_is_the_run_inputs(
        ws_ctx, log, dt, asked):
    import json

    from tests.conftest import GROMACS_FIXTURES

    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.provenance import ProvenanceEvent

    ws = ws_ctx.workspace
    (ws.root / "md").mkdir()
    (ws.root / "md/md.tpr").write_text("run input")
    (ws.root / "md/md.tpr.myrmidon.json").write_text(json.dumps(
        {"run_input": {"nsteps": "1000", "dt": dt}}))
    written = ws.root / "md" / Path(log).name
    written.write_text((GROMACS_FIXTURES.parent / log).read_text())
    submitted = ws.ledger.append(ProvenanceEvent(
        tool="stage_run", params={"stage": "md"}, knowledge_refs=["stage:md"],
        inputs=[ArtifactRef.from_path(ws.root / "md/md.tpr", "tpr", root=ws.root)]))
    ws.ledger.append(ProvenanceEvent(
        tool="job_status", outputs=[ArtifactRef.from_path(written, "log", root=ws.root)],
        knowledge_refs=[f"collects:{submitted}"]))
    brief = inspection.inspect_run(ws_ctx, inspection.RunInspectRequest(stage="md"))
    assert brief.coverage.get("requested_ps") == asked


# (the stage before's settings, this stage's, what the brief states changed): a key one
# stage renders and the other does not is a change; a section only one renders (another
# engine's input), and rows of data read as keys, are not compared
CHANGED = [
    ({"define": "-DPOSRES", "nsteps": "50000"}, {"nsteps": "500000"},
     {"define": ["-DPOSRES", None], "nsteps": ["50000", "500000"]}),
    ({"&CPMD/BERENDSEN IONS": "True", "&CPMD/MAXSTEP": "400"},
     {"&CPMD/NOSE IONS": "True", "&CPMD/MAXSTEP": "200"},
     {"&CPMD/BERENDSEN IONS": ["True", None], "&CPMD/MAXSTEP": ["400", "200"],
      "&CPMD/NOSE IONS": [None, "True"]}),
    ({"nsteps": "10000", "tcoupl": "V-rescale"}, {"&CPMD/MAXSTEP": "100", "nsteps": "100"},
     {"nsteps": ["10000", "100"], "tcoupl": ["V-rescale", None]}),
    ({"&ATOMS/1.0 2.0 3.0": "True", "&MIMIC//scratch/run": "True"},
     {"&ATOMS/1.5 2.0 3.0": "True", "&MIMIC/PATHS": "1"}, {"&MIMIC/PATHS": [None, "1"]}),
]


@pytest.mark.parametrize(("before", "after", "changed"), CHANGED)
def test_the_settings_a_stage_changes_are_those_both_render_or_one_drops(before, after,
                                                                         changed):
    from myrmidon.engines.mimic.cpmd_deck import key_section

    sections = {k: key_section(k) for k in {*before, *after}}
    assert inspection.settings_changed(before, after, sections) == changed


def _file(ws, rel: str, text: str, role: str) -> ArtifactRef:
    path = ws.root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return ArtifactRef.from_path(path, role, root=ws.root)


def _prepared(ws, text: str, finding: str) -> ArtifactRef:
    """A ligand parametrised into ``text`` in its neutral form, reporting ``finding``."""
    itp = _file(ws, "lig/lig.itp", text, "itp")
    ws.ledger.append(ProvenanceEvent(
        tool="ligand_parametrize", outputs=[itp],
        findings=[Finding(id=finding, message="the graph was not compared")],
        result=PreparedForm(molecule="LIG", hydrogens=12, net_charge=0, mode="smiles")))
    return itp


def test_run_provenance_binds_to_run_inputs_and_retains_historical_limitations(ws_ctx):
    """The view of a run reads the calls that made what it ran on, and what they reported
    then; a ligand parametrised again later is not this run's."""
    ws = ws_ctx.workspace
    itp = _prepared(ws, "[ moleculetype ]\nLIG 3\n", "LIGAND_GRAPH_NOT_CHECKED")
    tpr = _file(ws, "md/md.tpr", "run input", "tpr")
    (ws.root / "md/md.tpr.myrmidon.json").write_text(json.dumps({"manifest": "f" * 64}))
    ws.ledger.append(ProvenanceEvent(tool="stage_prepare", inputs=[itp], outputs=[tpr],
                                     knowledge_refs=["stage:md"]))
    submission = ws.ledger.append(ProvenanceEvent(
        tool="stage_run", params={"stage": "md"}, inputs=[tpr], knowledge_refs=["stage:md"]))
    ws.ledger.append(ProvenanceEvent(
        tool="job_status", outputs=[_file(ws, "md/md.xtc", "frames", "trajectory"), _file(
            ws, "md/md.log", (Path(__file__).parents[2] / "fixtures/gromacs/mdrun_npt_completed.log"
                              ).read_text(), "log")],
        knowledge_refs=[f"collects:{submission}"]))
    _prepared(ws, "[ moleculetype ]\nLIG 3\n; again\n", "LIGAND_IDENTITY_CHECKED")

    view = inspection.run_provenance(ws, StageRun.resolve(ws, stage="md"))
    assert ([(p["tool"], p["unchecked_domains"]) for p in view.preparation],
            [(s["subject"], s["chosen"], s["by"]) for s in view.intended_states],
            view.run_id, view.manifest_digest) == (
        [("ligand_parametrize", ["LIGAND_GRAPH_NOT_CHECKED"])],
        [("LIG", "12 hydrogens, net charge 0", "model")], f"md@{submission}", "f" * 64)
    brief = inspection.inspect_run(ws_ctx, inspection.RunInspectRequest(stage="md"))
    assert (brief.ok, brief.system["states"]) == (
        True, [{"subject": "LIG", "chosen": "12 hydrogens, net charge 0", "by": "model"}])
    assert (view.availability["simulated"].state,
            view.availability["simulated"].reason_code) == ("unavailable", inspection.NOT_RECORDED)


def test_a_crashed_stage_no_run_of_which_is_recorded_lists_its_files_as_uncollected(ws_ctx):
    import shutil

    from tests.conftest import GROMACS_FIXTURES

    stage = ws_ctx.workspace.stage("md")
    shutil.copy(GROMACS_FIXTURES / "mdrun_settle_crash.log", stage / "crash.log")
    shutil.copy(GROMACS_FIXTURES / "mdrun_settle_crash.err", stage / "crash.stderr")
    brief = inspection.inspect_run(ws_ctx, inspection.RunInspectRequest(stage="md"))
    assert ({f["collected"] for f in brief.stage_files}, brief.ok, brief.error.code) == (
        {False}, False, "GMX_MDRUN_NOT_FINISHED")


def test_an_energy_file_no_engine_here_reads_is_said_unread(ws_ctx):
    """A run's energy file whose terms no engine reads is said, not listed as a file with no
    terms."""
    from tests.conftest import GROMACS_FIXTURES, planted_segments

    planted_segments(ws_ctx, "md", [{
        "log": ("md/0/md.log", (GROMACS_FIXTURES / "mdrun_npt_completed.log").read_text()),
        "energy": ("md/0/md.ene", "energy file")}])
    brief = inspection.inspect_run(ws_ctx, inspection.RunInspectRequest(stage="md"))
    assert [(f.id, f.details["file"]) for f in brief.findings
            if f.id == "ENERGY_TERMS_UNREAD"] == [("ENERGY_TERMS_UNREAD", "md/0/md.ene")]


def test_a_full_brief_lists_a_trajectorys_frames_and_span_and_the_energy_terms(ws_ctx,
                                                                               nvt_system):
    _, run = prepare_and_run(ws_ctx, "nvt", {"structure": nvt_system["structure"]})
    wait_for(ws_ctx, run.job_id)
    job_status_of(ws_ctx, JobStatusRequest(job_id=run.job_id))
    brief = inspection.inspect_run(ws_ctx, inspection.RunInspectRequest(stage="nvt",
                                                                        detail="full"))
    trajectory = next(f for f in brief.stage_files if f["path"].endswith(".xtc"))
    assert (trajectory["frames"], trajectory["time_span_ps"],
            "Density" in brief.available_energy_terms) == (1, [0.0, 0.0], True)


# (the stage; the inspected stage's subsystem temperatures; what is found): a finished
# constant-temperature coupled stage whose QM atoms miss its target holds claims; a ramp, an
# NVE stage, an unfinished run and a classical stage have none
@pytest.mark.parametrize("stage_dict,facts,expected", [
    ({"ensemble": "NVT", "temperature_k": 300.0},
     {"t_qm_tail_mean": 40.0, "qm_atoms": 20},
     [("QM_SUBSYSTEM_UNTHERMALISED", "info", True)]),
    ({"ensemble": "NPT", "temperature_k": 300.0, "pressure_bar": 1.0},
     {"t_qm_tail_mean": 40.0, "qm_atoms": 20},
     [("QM_SUBSYSTEM_UNTHERMALISED", "info", True)]),
    ({"ensemble": "NVT", "temperature_k": 300.0},
     {"t_qm_tail_mean": 290.0, "qm_atoms": 20}, []),
    ({"ensemble": "NVT", "temperature_k": 300.0},
     {"t_qm_tail_mean": 200.0, "finished_normally": False}, []),
    ({"ensemble": "NVT", "temperature_k": Ramp(start_k=10.0, to_k=300.0)},
     {"t_qm_tail_mean": 100.0}, []),
    ({"ensemble": "NVE", "temperature_k": 300.0},
     {"t_qm_tail_mean": 40.0, "qm_atoms": 20}, []),
    ({"ensemble": "NVT", "temperature_k": 300.0, "regime": "mm"},
     {"t_qm_tail_mean": 40.0, "qm_atoms": 20}, []),
])
def test_a_finished_constant_temperature_coupled_stage_whose_qm_subsystem_missed_its_target(
        stage_dict, facts, expected):
    from myrmidon.core.observation import Observation
    from myrmidon.core.simulation import SimulationSpec

    spec = SimulationSpec.model_validate({"stages": [
        {"name": "md", "regime": "qmmm", "qm_region": {"components": ["solute"]},
         "kind": "molecular_dynamics", "steps": 10, **stage_dict}]})
    obs = Observation(ok=True, summary="", **{"finished_normally": True, **facts})
    found = inspection.subsystem_findings(spec, "md", obs)
    assert [(f.id, f.severity, f.holds_claims) for f in found] == expected


def _climbing(text: str, column: int, per_step: float | None) -> str:
    """A CPMD log whose MD table has ``per_step`` added to one column at each step:
    TEMPP (1) or ECLASSIC (3); with ``per_step`` None every row holds one value, whose
    digits leave the fit a drift of rounding size."""
    import re

    def row(m):
        words = m.group(0).split()
        words[column] = ("123.45678" if per_step is None else
                         f"{float(words[column]) + per_step * int(words[0]):.5f}")
        return "  ".join(words)

    return re.sub(r"(?m)^\s*\d+\s+\d+\.\d\s+-\d+\.\d+\s+-\d+\.\d+\s+\S+\s+\S+$", row, text)


_COUPLED = {"regime": "qmmm", "qm_region": {"components": ["solute"]}}
_ANNEAL = {"name": "anneal", "kind": "molecular_dynamics", "annealing_factor": 0.95,
           "steps": 300, **_COUPLED}
_HEAT = {"name": "heat", "kind": "molecular_dynamics", "ensemble": "NVT", "steps": 10,
         "temperature_k": 300.0, **_COUPLED}


# (the stage the real NVE-check log is read as and the stage it starts from, a climb added to
# one column of its table, the findings). The log's temperature climbs from 4 to 83 K and
# then levels off and declines: a rise that has levelled off passes
@pytest.mark.parametrize(("start", "column", "per_step", "expected"), [
    (_ANNEAL, 1, 0.0, []),  # rose early, levelled off
    (_ANNEAL, 1, 0.05, [("NVE_CHECK_RISING", "warn")]),  # 17 K over the last third
    (_ANNEAL, 3, 1e-5, [("NVE_CHECK_RISING", "warn")]),  # 5 mHa over the second half
    (_ANNEAL, 1, None, []),  # a constant temperature does not rise
    (_ANNEAL, 3, None, []),  # a constant conserved energy does not rise, to its last digit
    (_ANNEAL, 1, 0.001, []),  # less than its fluctuation and the downward trend
    (_HEAT, 1, 0.01, []),  # an NVE run from no annealing is no NVE check
    (None, 1, 0.0, [("ANNEALING_NOT_COLD", "warn")]),  # read as the anneal: it ends at 83 K
])
def test_an_nve_check_whose_temperature_or_energy_still_climbs_stops_before_heating(
        start, column, per_step, expected):
    """The walk stops at a warn finding of the inspection, so a check that fails here is
    never followed by the heating it would otherwise submit."""
    from myrmidon.core.observation import Observation
    from myrmidon.core.simulation import SimulationSpec
    from myrmidon.engines.mimic.diagnostics import cpmd_facts, parse_cpmd_output

    text = _climbing((Path(__file__).parents[2] / "fixtures" / "cpmd" / "mimic_nve_test.out")
                     .read_text(), column, per_step)
    check = {"name": "nve_check", "kind": "molecular_dynamics", "ensemble": "NVE",
             "steps": 1000, **_COUPLED, "starts_from": start["name"] if start else ""}
    spec = SimulationSpec.model_validate({"stages": [_ANNEAL, *([start] if start is _HEAT
                                                                else []), check]})
    obs = Observation(ok=True, summary="", **{**parse_cpmd_output(text), **cpmd_facts(text)})
    found = inspection.annealing_findings(spec, "nve_check" if start else "anneal", obs)
    assert [(f.id, f.severity) for f in found] == expected
