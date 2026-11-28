"""The analysis tools: a run inspected, an observable measured, snapshots picked, the viewer
driven.

What a CPMD/MiMiC run's own output says, parsed: the numbers of a run that worked, and,
for one that did not, the engine's own words handed back for the reader. Real logs are
fixtures where we have them; the inline snippets are copied from real runs (the comments say
which kind of run).

viz_open and viz_command on a session that answers each command with the result the tool
reads (analysis/viz/session.py ``CommandResult``): what each tool makes of the answers. How
ChimeraX's own REST replies are read into those results is the session's, not these tools'."""

import shlex
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from tests.conftest import (
    COMPLEX_STAGES,
    GROMACS_FIXTURES,
    approved_study,
    compiles,
    planted_complex,
)

from myrmidon.analysis.selection import index_selection
from myrmidon.analysis.viz.session import CommandResult, VizSession
from myrmidon.core.observable import Extracted
from myrmidon.core.simulation import pinned_selection
from myrmidon.core.tool import REGISTRY
from myrmidon.engines.discovery import EngineInfo
from myrmidon.engines.mimic.diagnostics import parse_cpmd_output
from myrmidon.tools.analysis import MeasureParams

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures"
CPMD = FIXTURES / "cpmd"
SINGLEPOINT = FIXTURES / "cpmd_singlepoint"


def _fixture(path):
    return lambda: path.read_text()


def _text(s):
    return lambda: s


def _inspect(ws_ctx, cpmd_out, err=None, local_error=None, dipole=None):
    stage = Path(ws_ctx.workspace.stage("qmmm"))
    (stage / "cpmd.out").write_text(cpmd_out())
    if dipole:
        (stage / "DIPOLE").write_text(dipole())
    if err:
        (stage / "cpmd.err").write_text(err())
    if local_error:
        (stage / "LocalError-0-0-0.log").write_text(local_error())
    return REGISTRY.call("stage_inspect", ws_ctx, {"stage": "qmmm"})


# (cpmd.out, stderr, LocalError log, the engine's words the reader finds in log_tail,
# CPMD's own error message when it left one). Nothing names the cause: the lines do.
FAILED = [
    (_fixture(CPMD / "multiplicity_without_lsd.out"), None,
     _fixture(CPMD / "multiplicity_without_lsd.LocalError.log"),
     "INCOMPATIBLE WITH LDA", "Multiplicity requires local spin density"),
    (_text(" ATRHO| CHARGE(R-SPACE):   24.0\n"), _fixture(CPMD / "segfault_tight_cell.err"),
     None, "Caught signal 11", "Caught signal 11"),
    # the line CPMD 4.3's RECPNEW writes for a pseudopotential it cannot find, before the
    # MPI abort that follows it
    (_text(" RECPNEW| ECPFILE NOT FOUND S_MT_BLYP.psp\n"),
     _text("application called MPI_Abort(MPI_COMM_WORLD, 999) - process 0\n"), None,
     "ECPFILE NOT FOUND", None),
    # CPMD died in SHAKE before the handshake; GROMACS then reported an MPI failure
    (_text(" PCG DID NOT CONVERGE AFTER SHAKE_CG_ITER ITERATIONS\n"),
     _text("MPI_ABORT was invoked on rank 0 in communicator MPI_COMM_WORLD\n"),
     _text(" error message: NEW_SHAKE| SHAKE failed\n"), "SHAKE_CG_ITER", "SHAKE failed"),
    (_text("       1  0.00050  300.0  -17.123456  -17.120000\n"
           " ! SELF-CONSISTENCY NOT REACHED IN 100 STEPS\n"), None, None,
     "SELF-CONSISTENCY NOT REACHED", None),
]


@pytest.mark.parametrize("cpmd_out,err,local_error,words,error", FAILED)
def test_a_failed_run_returns_the_engines_own_words(ws_ctx, cpmd_out, err, local_error,
                                                     words, error):
    obs = _inspect(ws_ctx, cpmd_out, err, local_error)
    assert (obs.ok, words in obs.log_tail, "--- stderr ---" in obs.log_tail) == (
        False, True, bool(err))


@pytest.mark.parametrize("cpmd_out,err,local_error,words,error",
                         [row for row in FAILED if row[4]])
def test_a_run_cpmd_aborted_says_cpmds_own_message(ws_ctx, cpmd_out, err, local_error, words,
                                                   error):
    obs = _inspect(ws_ctx, cpmd_out, err, local_error)
    assert (error in obs.cpmd_error, obs.diagnosis.startswith("CPMD aborted")) == (True, True)


@pytest.mark.parametrize("cpmd_out,err,local_error,words,error",
                         [row for row in FAILED if not row[4]])
def test_a_run_that_left_no_message_of_its_own_is_not_given_one(ws_ctx, cpmd_out, err,
                                                                local_error, words, error):
    obs = _inspect(ws_ctx, cpmd_out, err, local_error)
    assert (obs.cpmd_error, obs.diagnosis) == (None, None)

FINISHED = _fixture(CPMD / "mimic_nve_finished.out")  # a real 1000-step coupled NVE run
SCF_LINE = " ! SELF-CONSISTENCY NOT REACHED IN 100 STEPS\n"
BANNER = " *                      AVERAGED QUANTITIES"


def _finished_with(line):
    return lambda: FINISHED().replace(BANNER, line + BANNER, 1)


#: four steps of a real coupled production's DIPOLE file, in the cell of FINISHED's log
DIPOLE = _fixture(CPMD / "mimic_production.DIPOLE")

# (cpmd.out, LocalError log, DIPOLE file, ok, diagnosis, the dipole's mean in debye): a run
# that ended normally with every step it asked for is judged by its facts and by CPMD's own
# error file, never by a line of text; the dipole is the file's total times the cell volume
COMPLETED = [
    (FINISHED, None, None, True, None, None),
    (FINISHED, None, DIPOLE, True, None, 8.3668),
    (_finished_with(SCF_LINE), None, None, True, None, None),
    (_finished_with(SCF_LINE), _text(" error message: SCF failed\n"), None, False,
     "CPMD aborted: SCF failed", None),
]


@pytest.mark.parametrize("cpmd_out,local_error,dipole,ok,diagnosis,debye", COMPLETED,
                         ids=["clean", "with_dipole", "a_stray_line",
                              "witnessed_by_local_error"])
def test_a_completed_run_is_judged_by_its_facts_and_cpmds_error_file(
        ws_ctx, cpmd_out, local_error, dipole, ok, diagnosis, debye):
    obs = _inspect(ws_ctx, cpmd_out, local_error=local_error, dipole=dipole)
    assert getattr(obs, "dipole_debye_mean", None) == (
        pytest.approx(debye, abs=1e-3) if debye else None)
    assert obs.mean_temperature_k is not None
    assert obs.ok is ok, obs.summary
    assert obs.diagnosis == diagnosis
    assert obs.md_steps_completed == obs.md_steps_requested == 1000
    assert (obs.log_tail is None) is ok


def test_a_running_bomd_log_reads_its_energies_and_timings():
    facts = parse_cpmd_output((CPMD / "acetone_bomd_running.out").read_text())
    # values hand-checked against the real CPMD 4.3 log
    assert facts["md_steps_completed"] == 2
    assert facts["energy_first"] == pytest.approx(-44.61803)  # EKS, not ECLASSIC
    assert facts["energy_last"] == pytest.approx(-44.61965)
    assert facts["eclassic_last"] == pytest.approx(-44.61750)
    assert facts["scf_last_iterations"] >= 1
    assert facts["t_qm_last"] == pytest.approx(2.81) and facts["t_mm_last"] == pytest.approx(0.42)
    assert not facts["finished_normally"] and "diagnosis" not in facts


def test_a_converged_single_point_reads_as_a_run_that_worked(ws_ctx):
    """A converged single point's numbers, parsed from its log."""
    obs = _inspect(ws_ctx, _fixture(SINGLEPOINT / "converged.out"))
    assert obs.ok, obs.summary
    assert obs.wavefunction_converged is True
    assert obs.scf_iterations == 24
    assert obs.gemax_last == pytest.approx(7.504e-6)
    assert obs.gemax_criterion == pytest.approx(1.0e-5)
    assert obs.energy_total == pytest.approx(-44.93909977)
    assert obs.md_steps_completed is None  # a single point is not dynamics


def test_the_step_cap_is_seen_though_the_run_finished(ws_ctx):
    obs = _inspect(ws_ctx, _fixture(SINGLEPOINT / "unconverged.out"))
    assert obs.finished_normally and not obs.ok  # finishing is not the test
    assert obs.wavefunction_converged is False
    assert obs.scf_iterations == 1 and obs.scf_max_iterations == 1
    assert obs.gemax_last > obs.gemax_criterion


def test_an_md_log_still_parses_as_dynamics(ws_ctx):
    """The wavefunction-optimisation parser must not touch a BO-MD log: its table is
    `NFI TEMPP EKS ...`, not `NFI GEMAX CNORM ETOT DETOT`."""
    obs = _inspect(ws_ctx, _text(
        "     NFI    TEMPP       EKS      ECLASSIC          DIS     TCPU\n"
        "       1   300.00   -36.5177   -44.9391   0.000E+00     1.00\n"
        "       2   299.10   -36.5180   -44.9390   1.000E-04     1.00\n"
        " CPU TIME : 0 HOURS 0 MINUTES 2.00 SECONDS\n PROGRAM CPMD ENDED AT: x\n"))
    assert obs.md_steps_completed == 2
    assert obs.wavefunction_converged is None and obs.scf_iterations is None


def test_a_log_nothing_can_be_read_from_is_not_a_run_that_worked(ws_ctx):
    """A log that ended normally but holds no step table is not a run that worked: a
    verdict of "finished, nothing parsed" would send a person to read the log by hand."""
    obs = _inspect(ws_ctx, _text(
        "PROGRAM CPMD STARTED AT: x\n CPU TIME : 0 HOURS 0 MINUTES 1.00 SECONDS\n"
        " PROGRAM CPMD ENDED AT: x\n"))
    assert not obs.ok


# (real CPMD 4.3 MiMiC log, what controls the ionic temperature, whether a drift is read).
# ECLASSIC is conserved only where the header says the temperature is not controlled.
ION_CONTROL = [
    ("mimic_nve_test.out", None, True),
    ("mimic_heating_berendsen.out", "Berendsen-style thermostat", False),
    ("nose_steps.out", "not stated in the header", False),  # a log cut above its table
]


@pytest.mark.parametrize(("log", "control", "drift"), ION_CONTROL)
def test_the_conserved_energys_drift_is_read_only_where_energy_is_conserved(log, control, drift):
    facts = parse_cpmd_output((CPMD / log).read_text())
    assert facts["ion_temperature_control"] == control
    assert ("eclassic_drift_ha_per_ps" in facts) is drift
    if drift:
        # 1000 steps of 10 a.u.; the slope cross-checked by an independent fit (awk)
        assert facts["md_time_ps"] == pytest.approx(999 * 10 * 2.4188843265857e-5)
        assert facts["eclassic_drift_ha_per_ps"] == pytest.approx(-3.0245e-4, rel=1e-3)
        assert 0 < facts["eclassic_fluctuation_ha"] < 2e-4


def test_a_runs_ionic_temperature_is_what_the_next_stage_starts_from(ws_ctx):
    """A heating run's final and tail-mean ionic temperature, as its log states them: the
    numbers a following stage's ramp starts from."""
    obs = _inspect(ws_ctx, _fixture(CPMD / "mimic_heating_berendsen.out"))
    assert obs.final_temperature_k == pytest.approx(95.5, rel=1e-3)
    assert obs.tail_mean_temperature_k == pytest.approx(95.1667, rel=1e-3)


GMX = FIXTURES / "gromacs"


@pytest.fixture
def nvt_submitted(ws_ctx, nvt_system):
    """A stage of a simulated NVT run, prepared and submitted: the job it booked."""
    REGISTRY.call("stage_prepare", ws_ctx, {"stage": "nvt", "structure": nvt_system["structure"]})
    return REGISTRY.call("stage_run", ws_ctx, {"stage": "nvt"}).job_id


@pytest.fixture
def nvt_inspected(ws_ctx, nvt_submitted):
    from tests.conftest import wait_for

    wait_for(ws_ctx, nvt_submitted)
    REGISTRY.call("job_status", ws_ctx, {"job_id": nvt_submitted})
    return REGISTRY.call("stage_inspect", ws_ctx, {"stage": "nvt", "detail": "full"})


def test_stage_inspect_lists_files_frame_span_and_energy_terms(nvt_inspected):
    trajectory = next(f for f in nvt_inspected.stage_files if f["path"].endswith(".xtc"))
    assert (trajectory["frames"], trajectory["time_span_ps"],
            "Density" in nvt_inspected.available_energy_terms) == (1, [0.0, 0.0], True)


@pytest.fixture
def crashed_unrecorded(ws_ctx):
    """A stage directory holding a crashed mdrun's log and stderr, no run of it recorded."""
    import shutil

    stage = ws_ctx.workspace.stage("md")
    shutil.copy(GMX / "mdrun_settle_crash.log", stage / "crash.log")
    shutil.copy(GMX / "mdrun_settle_crash.err", stage / "crash.stderr")
    return REGISTRY.call("stage_inspect", ws_ctx, {"stage": "md"})


def test_a_failed_stage_lists_its_files_as_uncollected_and_quotes_the_error(crashed_unrecorded):
    assert ({f["collected"] for f in crashed_unrecorded.stage_files},
            crashed_unrecorded.error.code) == ({False}, "GMX_MDRUN_NOT_FINISHED")


def test_a_failed_stage_hands_back_the_engines_last_lines(crashed_unrecorded):
    assert "step 0: One or more water molecules can not be settled." in crashed_unrecorded.log_tail


def test_a_run_whose_failure_was_collected_is_inspected(ws_ctx, nvt_system):
    """A crashed job collected by job_status (its event not ok) is read, never sent back to
    job_status."""
    from tests.conftest import wait_for

    from myrmidon.execution.simulated import Failed

    ws_ctx.backend.outcomes = lambda spec: Failed(GMX / "mdrun_settle_crash.log")
    REGISTRY.call("stage_prepare", ws_ctx, {"stage": "nvt", "structure": nvt_system["structure"]})
    job = REGISTRY.call("stage_run", ws_ctx, {"stage": "nvt"}).job_id
    wait_for(ws_ctx, job)
    assert not REGISTRY.call("job_status", ws_ctx, {"job_id": job}).ok
    obs = REGISTRY.call("stage_inspect", ws_ctx, {"stage": "nvt"})
    assert obs.error.code == "GMX_MDRUN_NOT_FINISHED"


def test_a_running_stage_is_refused_with_its_state(ws_ctx, nvt_submitted):
    obs = REGISTRY.call("stage_inspect", ws_ctx, {"stage": "nvt"})
    assert (obs.ok, obs.error.code) == (False, "INSPECT_RUN_NOT_COLLECTED")


GMX = Path(__file__).parents[2] / "fixtures" / "gromacs"


@pytest.fixture
def energies(ws_ctx, engine):
    """A run's energy file, and what gmx energy wrote for its Potential
    (energy_potential.xvg)."""
    stage = ws_ctx.workspace.stage("run")
    (stage / "md.edr").write_bytes(b"energy file")
    engine.answer("gromacs", "energy", writes={"-o": GMX / "energy_potential.xvg"})
    return replace(ws_ctx, process=engine)


def _measure(ctx):
    return REGISTRY.call("observable_measure", ctx, {"property": "potential_energy",
                                                     "energy_file": "01_run/md.edr"})


def test_a_quantitys_own_term_is_what_gmx_energy_is_given(energies, engine):
    _measure(energies)
    assert [stdin for _, a, stdin in engine.calls if a[1] == "energy"] == ["Potential\n\n"]


ACETONE = GMX.parent / "acetone"


def _acetone_case(tmp_path):
    """Real mimicpy QM region on the acetone fixture; synthetic h5 reference forces in
    CPMD order (reversed, to exercise the mapping); a rerun trajectory whose forces are the
    reference plus a known residual on the carbonyl carbon only."""
    import shutil


    h5py = pytest.importorskip("h5py")
    mda = pytest.importorskip("MDAnalysis")
    pytest.importorskip("mimicpy")
    from mimicpy.force_matching.qm_region import QMRegion
    from mimicpy.utils.constants import kjmolnm_to_au

    work = tmp_path / "case"
    shutil.copytree(ACETONE, work)
    top, gro, sele = (work / "acetone_equilibrated.top", work / "acetone_equilibrated.gro",
                      work / "sele.dat")
    q = QMRegion(str(top), str(gro))
    q.setup_qm_region(sele)
    qm_ids = [int(g) for g in q.qm_atoms.index]  # GROMACS ids, topology order
    n_qm = len(qm_ids)
    ref = np.array([[0.01 * (i + 1), -0.005 * (i + 1), 0.002] for i in range(n_qm)])
    residual = np.zeros((n_qm, 3))
    carbonyl = [i for i, g in enumerate(qm_ids) if q.qm_atoms.loc[g, "type"] == "c"]
    residual[carbonyl[0]] = [0.003, 0.004, 0.0]  # |res| = 0.005 a.u. on the C=O carbon
    dtype = [("id", "i4"), ("region", "i4"), ("coordinate", "f8", (3,)),
             ("electric_potential", "f8"), ("electric_field", "f8", (3,)),
             ("hirshfeld_charge", "f8"), ("force", "f8", (3,))]
    cpmd_of = q.gmx_to_cpmd_map
    order = list(range(n_qm))[::-1]
    h5 = work / "ref.h5"
    with h5py.File(h5, "w") as f:
        for i in range(5):
            data = np.zeros(n_qm + 2, dtype=dtype)
            for row, a in enumerate(order):
                data[row] = (cpmd_of[qm_ids[a]], 1, [0, 0, 0], 0.0, [0, 0, 0], 0.0, ref[a])
            data[n_qm] = (9001, 2, [1, 1, 1], 0.0, [0, 0, 0], 0.0, [0, 0, 0])
            data[n_qm + 1] = (9002, 2, [2, 2, 2], 0.0, [0, 0, 0], 0.0, [0, 0, 0])
            f.create_group(f"config_{i}").create_dataset("atoms", data=data)
    u = mda.Universe(str(gro))
    forces = np.zeros((len(u.atoms), 3))
    for a, g in enumerate(qm_ids):
        forces[g - 1] = (ref[a] + residual[a]) / kjmolnm_to_au / 10.0  # kJ/mol/Å
    rerun = work / "rerun.trr"
    u.trajectory.ts.has_forces = True
    with mda.Writer(str(rerun), n_atoms=len(u.atoms)) as w:
        for k in range(3):
            u.trajectory.ts.forces = forces
            u.trajectory.ts.time = float(k)
            w.write(u.atoms)
    return top, gro, sele, h5, rerun, q


def test_a_topologys_forces_are_compared_with_the_reference_per_atom_type(ws_ctx, tmp_path):
    """The rerun's forces against the dataset's, through the CPMD-order mapping, in atomic
    units: only the atom type carrying the planted residual is off."""
    top, gro, sele, h5, rerun, q = _acetone_case(ws_ctx.workspace.root)
    obs = REGISTRY.call("observable_measure", ws_ctx, {
        "topology": str(top), "structure": str(gro), "forces": str(rerun), "fmdata": str(h5),
        "qm_selection": str(sele), "frames": [0, 2, 4], "label": "cand"})
    assert obs.ok, obs.summary
    n_qm = len(q.qm_atoms)
    data = obs.result.data
    assert (data["n_frames"], data["n_atoms"], data["units"]) == (3, n_qm, "Hartree/Bohr")
    by = {t["type"]: t for t in data["by_type"]}
    assert by["c"]["rmse"] == pytest.approx(0.005, abs=1e-5)
    for t in ("o", "c3", "hc"):
        assert by[t]["rmse"] == pytest.approx(0.0, abs=1e-6)
    assert data["rmse"] == pytest.approx((0.005 ** 2 / n_qm) ** 0.5, abs=1e-5)
    assert [a["type"] for a in data["outliers"]] == ["c"]
    roles = {a.role: a.path for a in obs.artifacts}
    rows = (ws_ctx.workspace.root / roles["force_residuals"]).read_text().splitlines()
    assert rows[0].startswith("frame_index,gmx_id,name,type,resname")
    assert len(rows) == 1 + 3 * n_qm


@pytest.fixture
def complex_system(ws_ctx):
    system = planted_complex(ws_ctx)
    compiles(ws_ctx.process, GROMACS_FIXTURES / "grompp_pp_complex_none.top")
    return system


def _ad_hoc(ctx, system, **observable):
    return MeasureParams(property="rmsd", structure=system["structure"],
                         trajectory=system["structure"], **observable).sized(ctx)


def test_a_pair_deliverable_reads_pinned_atoms_instead_of_call_overrides(ws_ctx, complex_system):
    approved_study(ws_ctx, complex_system["structure"], complex_system["topology"],
        COMPLEX_STAGES[-1:], deliverables=[{"name": "contact", "property": "pair_distance",
            "over": "production", "pairs": {"contact": [
                {"of": "ligand", "name": "C1"}, {"of": "protein", "name": "CA"}]}}])
    sized = MeasureParams(deliverable="contact", pairs={"other": (1, 2)}).sized(ws_ctx)
    assert sized.pairs == {"contact": (3, 1)}


def test_an_ad_hoc_target_is_the_atoms_the_protocol_pins_for_it(ws_ctx, complex_system):
    from myrmidon.core.simulation import read_protocol

    approved_study(ws_ctx, complex_system["structure"], complex_system["topology"],
                   COMPLEX_STAGES, deliverables=[
                       {"name": "fold", "property": "rmsd", "target": "protein",
                        "atoms": "backbone", "over": "production"}])
    pinned = pinned_selection(ws_ctx.workspace, read_protocol(ws_ctx.workspace), "protein")
    sized = _ad_hoc(ws_ctx, complex_system, target="protein", atoms="backbone")
    assert sized.selection == index_selection(pinned.spans, "backbone")


def test_with_no_mandate_a_target_is_read_in_the_manifest_of_the_files_named(
        ws_ctx, complex_system):
    sized = _ad_hoc(ws_ctx, complex_system, target="ligand",
                    topology=complex_system["topology"])
    assert sized.selection == "index 2:3 and not name H*"


def test_a_call_naming_its_target_and_a_selection_is_refused(ws_ctx, complex_system):
    obs = REGISTRY.call("observable_measure", ws_ctx, {
        "property": "rmsd", "target": "ligand", "selection": "all",
        "topology": complex_system["topology"], "structure": complex_system["structure"],
        "trajectory": complex_system["structure"]})
    assert obs.ok is False


def test_an_ad_hoc_target_the_mandate_does_not_name_is_read_in_its_manifest(
        ws_ctx, complex_system):
    approved_study(ws_ctx, complex_system["structure"], complex_system["topology"],
                   COMPLEX_STAGES[-1:], deliverables=[
                       {"name": "fold", "property": "rmsd", "target": "protein",
                        "over": "production"}])
    sized = _ad_hoc(ws_ctx, complex_system, target="ligand")
    assert sized.selection == "index 2:3 and not name H*"


def test_a_deliverable_is_measured_from_its_approved_reference_alone(ws_ctx, complex_system):
    approved_study(ws_ctx, complex_system["structure"], complex_system["topology"],
                   COMPLEX_STAGES[-1:], deliverables=[
                       {"name": "fold", "property": "rmsd", "target": "protein",
                        "over": "production"}])
    sized = MeasureParams(deliverable="fold",
                          reference_structure=complex_system["structure"]).sized(ws_ctx)
    assert sized.reference_structure is None


def test_a_statistic_the_result_lacks_is_a_finding_on_an_adhoc_call(monkeypatch):
    """A radial distribution is a profile: its peak's height and position, no mean."""
    from myrmidon.analysis import measure

    monkeypatch.setattr(measure, "measure_trajectory", lambda ctx, params: Extracted(
        summary="read", profile={"peak_height": 2.0, "peak_position_a": 3.5}))
    params = MeasureParams(property="rdf", structure="s", trajectory="t", statistics=["mean"])
    params._statistics = ["mean"]
    obs = measure.execute_measurement.__wrapped__(None, params)  # no study: the step's body
    assert [f.details["asked"] for f in obs.findings if f.id == "STATISTIC_NOT_HELD"] == [
        ["mean"]]


@pytest.mark.parametrize("params,valid", [
    ({"stage": "md", "time_ps": 1.}, True),
    ({"stage": "md", "frames": [1], "time_ps": 1.}, False),
    ({"stage": "md", "time_ps": 1., "n_frames": 3}, False),
    ({"run": "md@ev-a", "trajectory": "other.trr"}, False),
    ({"segment": "ev-a"}, False),
    ({"coords": "a.gro", "targets_a": [1.], "frames": [0]}, False),
    ({"time_ps": float("nan")}, False),
    ({"prefix": "../frame"}, False),
    ({"prefix": "equil.1"}, True),
    ({"run": "a@event", "inputs": {"tpr": "a.tpr"}}, False),
    ({"qm_trajectory": "TRAJECTORY", "engine": "cpmd",
      "inputs": {"cpmd_input": "a.inp", "tpr": "a.tpr"}}, True),
    ({"qm_trajectory": "TRAJECTORY", "inputs": {"topology": "a.top"}}, False),
    ({"qm_trajectory": "TRAJECTORY", "inputs": {"tpr": "a.tpr"}}, False),
    ({"qm_trajectory": "TRAJECTORY", "inputs": {"cpmd_input": "a.inp"}}, False),
    ({"qm_trajectory": "TRAJECTORY"}, False),
    ({"qm_trajectory": "TRAJECTORY", "structure": "a.gro"}, False),
    ({"qm_trajectory": "TRAJECTORY", "trajectory": "a.trr"}, False),
])
def test_snapshot_selectors_name_one_selection_mode(params, valid):
    from contextlib import nullcontext

    from pydantic import ValidationError

    from myrmidon.tools.analysis import SnapshotSelectParams

    with nullcontext() if valid else pytest.raises(ValidationError):
        SnapshotSelectParams(**params)


def test_snapshot_selection_records_the_pinned_source(ws_ctx):
    from tests.conftest import planted_segments

    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.provenance import ProvenanceEvent

    ws = ws_ctx.workspace
    gro, trr = ws.root / "old.gro", ws.root / "old.trr"
    gro.write_text(MINI_GRO)
    mdp = ws.root / "old.mdp"
    mdp.write_text("integrator = md\n")
    _write_trr(trr, gro)
    submission = ws.ledger.append(ProvenanceEvent(tool="stage_run",
        params={"stage": "md"}, knowledge_refs=["stage:md"],
        inputs=[ArtifactRef.from_path(gro, "inputs.structure", root=ws.root),
                ArtifactRef.from_path(mdp, "inputs.mdp", root=ws.root)]))
    collection = ws.ledger.append(ProvenanceEvent(tool="job_status",
        knowledge_refs=[f"collects:{submission}"],
        outputs=[ArtifactRef.from_path(trr, "trajectory", root=ws.root)]))
    planted_segments(ws_ctx, "md", [{"trajectory": ("new.trr", "new frames")}])
    obs = REGISTRY.call("snapshot_select", ws_ctx, {
        "run": f"md@{submission}", "segment": submission, "time_ps": 19.})
    assert obs.ok, obs.summary
    frame, = obs.frames
    assert (frame["index"], frame["time_ps"], frame["source"]["collection"]) == (
        2, 20., collection)
    event = list(ws.ledger.events())[-1]
    assert {i.sha256 for i in event.inputs} >= {
        ArtifactRef.from_path(gro, "structure").sha256,
        ArtifactRef.from_path(trr, "trajectory").sha256}


def test_historical_selection_does_not_fall_back_when_sizing_fails(ws_ctx, monkeypatch):
    from myrmidon.tools.analysis import SnapshotSelectParams

    def unavailable(self, ctx):
        raise RuntimeError("source unavailable")

    monkeypatch.setattr(SnapshotSelectParams, "sized", unavailable)
    obs = REGISTRY.call("snapshot_select", ws_ctx, {"stage": "md"})
    assert not obs.ok
    assert obs.error.code == "SNAPSHOT_SOURCE_UNRESOLVED"

MINI_GRO = (
    "mini\n    3\n"
    "    1ACT     C1    1   1.000   1.000   1.000\n"
    "    1ACT     O1    2   1.122   1.000   1.000\n"
    "    1SOL     OW    3   2.000   2.000   2.000\n"
    "   3.00000   3.00000   3.00000\n"
)


def test_a_displacement_moves_its_rigid_group(ws_ctx):
    ws = ws_ctx.workspace
    gro = ws.root / "rigid.gro"
    gro.write_text(
        "t\n"
        "4\n"
        "    1MG      MG    1   1.000   1.000   1.000\n"
        "    1AKG     O3    2   1.200   1.000   1.000\n"
        "    1AKG     C2    3   1.300   1.100   1.000\n"
        "    1SOL     OW    4   2.000   2.000   2.000\n"
        "   5.00000   5.00000   5.00000\n")
    obs = REGISTRY.call("snapshot_select", ws_ctx, {
        "coords": "rigid.gro", "pair": [1, 2], "pair_label": "Mg-O3",
        "targets_a": [4.0], "rigid_group": [2, 3], "output_stage": "rg"})
    assert obs.ok, obs.summary
    out = (ws.root / obs.windows[0]["coords"]).read_text().splitlines()
    def xyz(i):
        ln = out[1 + i]
        return [float(ln[20:28]), float(ln[28:36]), float(ln[36:44])]
    o3, c2, ow = xyz(2), xyz(3), xyz(4)
    # mobile at target 4 A = 0.4 nm along +x from anchor
    assert abs(o3[0] - 1.4) < 1e-6 and abs(o3[1] - 1.0) < 1e-6
    # group partner translated by the SAME vector (internal geometry preserved)
    assert abs(c2[0] - 1.5) < 1e-6 and abs(c2[1] - 1.1) < 1e-6
    d_int = sum((a - b) ** 2 for a, b in zip(o3, c2, strict=True)) ** 0.5
    assert abs(d_int - (0.02 ** 0.5)) < 1e-6      # unchanged internal distance
    # non-group atom untouched
    assert ow == [2.0, 2.0, 2.0]


RIGID_GRO = ("t\n4\n"
             "    1MG      MG    1   1.000   1.000   1.000\n"
             "    1AKG     O3    2   1.200   1.000   1.000\n"
             "    1AKG     C2    3   1.300   1.100   1.000\n"
             "    1SOL     OW    4   2.000   2.000   2.000\n"
             "   5.00000   5.00000   5.00000\n")


# a rigid group must move with the atom displaced, and never hold the anchor
@pytest.mark.parametrize("group", [[3], [1, 2]])
def test_a_rigid_group_without_the_mobile_atom_or_with_the_anchor_is_refused(ws_ctx, group):
    (ws_ctx.workspace.root / "rigid.gro").write_text(RIGID_GRO)
    bad = REGISTRY.call("snapshot_select", ws_ctx, {
        "coords": "rigid.gro", "pair": [1, 2], "pair_label": "x",
        "targets_a": [4.0], "rigid_group": group, "output_stage": "rg"})
    assert bad.ok is False


def _write_trr(path, structure, n_frames=5):
    mda = pytest.importorskip("MDAnalysis")
    import numpy as np

    u = mda.Universe(str(structure))
    with mda.Writer(str(path), n_atoms=len(u.atoms)) as w:
        for i in range(n_frames):
            u.atoms.positions = u.atoms.positions + np.array([0.1, 0.0, 0.0])
            u.trajectory.ts.time = 10.0 * i
            w.write(u.atoms)


def test_snapshots_are_picked_evenly_spaced_or_by_index(ws_ctx):
    ws = ws_ctx.workspace
    inputs = ws.stage("inputs")
    (inputs / "ref.gro").write_text(MINI_GRO)
    _write_trr(inputs / "ref.trr", inputs / "ref.gro", n_frames=5)
    obs = REGISTRY.call("snapshot_select", ws_ctx, {
        "structure": "01_inputs/ref.gro", "trajectory": "01_inputs/ref.trr", "n_frames": 3,
    })
    assert obs.ok, obs.summary
    assert obs.n_total == 5 and [f["index"] for f in obs.frames] == [0, 2, 4]
    assert [f["time_ps"] for f in obs.frames] == [0.0, 20.0, 40.0]
    for f in obs.frames:
        assert (ws.root / f["path"]).exists() and f["path"].startswith("02_frames/")
    assert {a.role for a in obs.artifacts} == {"structure", "snapshot"}


def test_a_frame_the_trajectory_does_not_have_is_refused(ws_ctx):
    inputs = ws_ctx.workspace.stage("inputs")
    (inputs / "ref.gro").write_text(MINI_GRO)
    _write_trr(inputs / "ref.trr", inputs / "ref.gro", n_frames=5)
    explicit = REGISTRY.call("snapshot_select", ws_ctx, {
        "structure": "01_inputs/ref.gro", "trajectory": "01_inputs/ref.trr", "frames": [1, 9]})
    assert explicit.ok is False


def test_native_snapshot_dispatch_records_exact_source_inputs(ws_ctx, engine, monkeypatch):
    import shutil
    from dataclasses import replace

    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.provenance import ProvenanceEvent
    from myrmidon.engines.registry import adapter, adapters
    from myrmidon.tools import analysis as analysis_tools

    fixtures = Path(__file__).parents[2] / "fixtures"
    ws = ws_ctx.workspace
    inputs = []
    for role, filename in (("cpmd_input", "native_state.inp"), ("tpr", "native_state.tpr")):
        path = ws.root / filename
        shutil.copyfile(fixtures / "cpmd" / filename, path)
        inputs.append(ArtifactRef.from_path(path, f"inputs.{role}", root=ws.root))
    native = ws.root / "TRAJECTORY"
    shutil.copyfile(fixtures / "cpmd/native_state.TRAJECTORY", native)
    submission = ws.ledger.append(ProvenanceEvent(tool="stage_run", inputs=inputs,
        params={"stage": "stored"}, knowledge_refs=["stage:stored"]))
    native_ref = ArtifactRef.from_path(native, "qm_trajectory", root=ws.root)
    ws.ledger.append(ProvenanceEvent(tool="job_status", outputs=[native_ref],
        knowledge_refs=[f"collects:{submission}"]))
    engine.answer("gromacs", "dump", stdout=(fixtures / "gromacs/dump_s_solvated.out").read_text())
    extra = replace(adapter("cpmd"), name="another_engine")
    monkeypatch.setattr(analysis_tools, "adapters", lambda: (*adapters(), extra))
    obs = REGISTRY.call("snapshot_select", ws_ctx, {"run": f"stored@{submission}", "frames": [1]})
    assert obs.ok, obs.summary
    assert obs.frames[0]["source"]["engine"] == "cpmd"
    assert {"geometry", "structure", "snapshot"} <= {a.role for a in obs.artifacts}
    event = list(ws.ledger.events())[-1]
    assert {a.sha256 for a in event.inputs} == {a.sha256 for a in [*inputs, native_ref]}


class _Session:
    """Answers each command as ``answers`` says by its first words, else as done; a ``save``
    writes the image it names."""

    def __init__(self, answers: dict[str, CommandResult]):
        self.answers = answers

    def run(self, command: str, timeout: float = 120) -> CommandResult:
        if command.startswith("save "):
            Path(shlex.split(command)[1]).write_bytes(b"image")
        found = next((r for head, r in self.answers.items() if command.startswith(head)), None)
        return found or CommandResult(command, True, None, [], [], [])


def _answered(command, values=None, error=None) -> CommandResult:
    return CommandResult(command, error is None, error, [], [], values or [])


@pytest.fixture
def viz(ws_ctx, monkeypatch):
    """A study whose ChimeraX session answers: one model of 304 atoms in chain A of 20
    residues, no ligand; an unknown command refused."""
    ws_ctx.engines["chimerax"] = EngineInfo(name="chimerax", path="chimerax", available=True)
    session = _Session({
        "info models": _answered("info models", [[{"value": 304}]]),
        "info chains": _answered("info chains", [[{"value": "A", "residues": [0] * 20}]]),
        "bogus": _answered("bogus_command_xyz", error="Unknown command: bogus_command_xyz"),
    })
    monkeypatch.setattr(VizSession, "ensure", classmethod(lambda cls, b, d: (session, True)))
    structure = ws_ctx.workspace.stage("fetch") / "1l2y.pdb"
    structure.write_text("ATOM      1  N   ASN A   1\n")
    return ws_ctx


def test_a_stages_frames_are_written_and_the_run_they_came_from_recorded(viz, nvt_system):
    from tests.conftest import wait_for

    REGISTRY.call("stage_prepare", viz, {"stage": "nvt", "structure": nvt_system["structure"]})
    job = REGISTRY.call("stage_run", viz, {"stage": "nvt"}).job_id
    wait_for(viz, job)
    REGISTRY.call("job_status", viz, {"job_id": job})
    obs = REGISTRY.call("viz_open", viz, {"stage": "nvt"})
    assert ({a.role for a in obs.inputs} >= {"structure", "trajectory"},
            [a.role for a in obs.artifacts]) == (True, ["structure", "snapshot"])
