from pathlib import Path

import pytest

from myrmidon.engines.mimic.diagnostics import (
    force_references,
    parse_cpmd_output,
    parse_cpmd_series,
    parse_population_analysis,
)

CPMD = Path(__file__).parents[3] / "fixtures" / "cpmd"


def test_a_real_nose_logs_steps_are_read():
    """Hand-checked against the real log."""
    s2 = next(s for s in parse_cpmd_series((CPMD / "nose_steps.out").read_text())
              if s["nfi"] == 2)
    assert (s2["temp_k"], s2["eks"], s2["eclassic"], s2["scf_iters"] >= 15) == (
        pytest.approx(301.6), pytest.approx(-1524.44666), pytest.approx(-1339.54573), True)


def test_a_step_time_the_build_prints_as_zero_is_read_as_absent():
    s2 = next(s for s in parse_cpmd_series((CPMD / "nose_steps.out").read_text())
              if s["nfi"] == 2)
    assert s2["t_qm"] is None


def test_the_reference_forces_a_run_wrote_are_read_without_their_sidecars(tmp_path):
    for name in ("FMTRAJECTORY.json", "FMTRAJECTORY.json.myrmidon.json", "cpmd.out"):
        (tmp_path / name).write_text("{}")
    assert [p.name for p in force_references(tmp_path)] == ["FMTRAJECTORY.json"]


def test_timing_reader_keeps_valid_steps_and_unread_rows():
    from myrmidon.engines.mimic.diagnostics import seconds_per_step

    reading = seconds_per_step("1 300.0 -10.0 -9.0 0.0 bad\n2 300.0 -10.0 -9.0 0.0 2.0")
    assert reading.value == 2.0
    assert reading.unread[0].section == "MD step timing"
    assert reading.unread[0].first_row.endswith("bad")
    assert seconds_per_step("").value is None
    assert not seconds_per_step("").unread


@pytest.mark.parametrize("bad", ["broken", "1 2 3", "1 0 0 0 nan 0 0"])
def test_dipole_statistics_keep_valid_rows_and_explain_omissions(bad):
    from myrmidon.engines.mimic.diagnostics import dipole_facts

    read = dipole_facts("VOLUME(OMEGA IN BOHR^3): 10", "1 0 0 0 1 0 0\n" + bad,
                        source="DIPOLE", log_source="cpmd.out")
    assert read.value["dipole_steps"] == 1
    assert read.value["dipole_debye_mean"] == pytest.approx(25.41746)
    assert read.unread[0].first_row == bad
    assert read.findings("input")[0].details["file"] == "DIPOLE"


@pytest.mark.parametrize("volume", ["bad", "nan", "-1", "0"])
def test_unread_dipole_volume_produces_no_statistics(volume):
    from myrmidon.engines.mimic.diagnostics import dipole_facts

    read = dipole_facts(f"VOLUME(OMEGA IN BOHR^3): {volume}", "1 0 0 0 1 0 0",
                        log_source="cpmd.out")
    assert read.value == {}
    assert read.findings("input")[0].details["file"] == "cpmd.out"


def test_empty_dipole_is_distinct_from_unread_rows():
    from myrmidon.engines.mimic.diagnostics import dipole_facts

    read = dipole_facts("", "\n")
    assert read.value == {}
    assert not read.unread


def test_a_coupled_log_is_read_as_series_with_segment_starts():
    """A finished coupled run's log (cpmd/README.md) joined after itself, as a continued
    run's segments are: the second segment's steps start afresh, its times run on."""
    from myrmidon.engines.mimic.diagnostics import log_series

    one = (CPMD / "mimic_nve_finished.out").read_text()
    joined = log_series(one + one)["conserved_energy"]
    assert (joined.segments, joined.time_ps[6] > joined.time_ps[5]) == ([0, 6], True)


# (the step numbers of logs joined, the times kept in steps, the segment starts): a count
# begun again from step 1 runs on; one beginning above step 1 carries on the earlier count
JOINED_STEPS = [
    ([1, 2, 3, 4, 1, 2], [1, 2, 3, 4, 5, 6], [0, 4]),
    ([1, 2, 3, 4, 3, 4, 5], [1, 2, 3, 4, 5], [0, 2]),
    ([1, 2, 3, 1, 2, 2, 3], [1, 2, 3, 4, 5, 6], [0, 3, 4]),
]


@pytest.mark.parametrize("steps,times,starts", JOINED_STEPS)
def test_joined_step_counts_are_placed_on_one_clock(steps, times, starts):
    from myrmidon.engines.mimic.diagnostics import _times

    found, segments, kept = _times(steps, 1.0)
    assert (found, segments, len(kept)) == (times, starts, len(times))


def test_a_coupled_log_states_its_kohn_sham_energy_per_step():
    from myrmidon.engines.mimic.diagnostics import log_series

    energy = log_series((CPMD / "mimic_nve_finished.out").read_text())["potential_energy"]
    assert (len(energy.values), energy.values[0]) == (6, -59.172)


def test_subsystem_temperatures_printed_at_one_step_are_no_series():
    """This log prints T(QM) and T(MM) once, before the first step (cpmd/README.md)."""
    from myrmidon.engines.mimic.diagnostics import log_series

    held = log_series((CPMD / "mimic_nve_finished.out").read_text())
    assert {"qm_temperature", "mm_temperature"} & set(held) == set()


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


@pytest.mark.parametrize("temps,expected", [
    ([300.0], {"t_qm_mean": 300.0, "t_qm_last": 300.0}),
    ([10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0],
     {"t_qm_mean": 45.0, "t_qm_sd": 24.4949, "t_qm_last": 80.0}),
])
def test_subsystem_temperatures_are_summarised_over_the_steps_that_state_them(temps, expected):
    from myrmidon.engines.mimic.diagnostics import _subsystem_temperatures

    got = _subsystem_temperatures("t_qm", temps)
    assert got == pytest.approx(expected, abs=1e-3) and ("t_qm_sd" in got) == (len(temps) > 1)


_PS = [float(t) for t in range(1, 41)]
# (each subsystem temperature series, the QM atoms, the tail facts, by hand): over the closing
# quarter of the steps, a QM region alternating about 300 K holds a mean of 300, a sample SD of
# sqrt(10/9), no correlation (inefficiency 1, so SE = SD/sqrt(10)), a slope of 5/82.5 K/ps and
# an equipartition SD of 300 sqrt(2/27) for ten atoms; one value gives a mean and nothing else,
# one QM atom no equipartition SD; no series, no facts
@pytest.mark.parametrize("series,qm_atoms,expected", [
    ({"qm_temperature": ([200.0] * 30 + [299.0, 301.0] * 5),
      "mm_temperature": [300.0] * 40}, 10,
     {"tail_fraction": 0.25, "t_qm_tail_mean": 300.0, "t_qm_tail_sd": (10 / 9) ** 0.5,
      "t_qm_tail_statistical_inefficiency": 1.0, "t_qm_tail_se": 1 / 3,
      "t_qm_tail_drift": 5 / 82.5, "t_qm_equipartition_sd": 300 * (2 / 27) ** 0.5,
      "t_mm_tail_mean": 300.0}),
    ({"qm_temperature": [250.0]}, 1, {"tail_fraction": 0.25, "t_qm_tail_mean": 250.0}),
    ({}, 10, {}),
])
def test_a_coupled_runs_qm_region_is_stated_over_its_tail_as_measurements(series, qm_atoms,
                                                                          expected):
    from myrmidon.core.observable import Series
    from myrmidon.engines.mimic.diagnostics import subsystem_tail

    got = subsystem_tail({name: Series(time_ps=_PS[:len(v)], values=v)
                          for name, v in series.items()}, qm_atoms)
    assert got == pytest.approx(expected)


# The population analysis of a projected wavefunction as CPMD 4.3 lays it out
# (prowfn_utils.mod.F90): a spin-polarized run's MULLIKEN(SPIN) column pair, where one
# unpaired alpha electron prints as a negative population, and a closed-shell run's table.
_TITLE = "\n POPULATION ANALYSIS FROM PROJECTED WAVEFUNCTIONS\n\n"
_BOND_ORDERS = "\n MAYER BOND ORDERS FROM PROJECTED WAVEFUNCTIONS\n"
OPEN_SHELL = (
    _TITLE
    + "       ATOM      MULLIKEN(SPIN)      LOWDIN       VALENCE\n"
    "   1     O     -0.310   -0.842       -0.250        1.105\n"
    "   2     H      0.316   -0.158        0.248        0.972\n"
    " ChkSum(POP_MUL) =   0.32010000E+01\n"
    "  UNASSIGNED CHARGE     0.006        -0.002\n" + _BOND_ORDERS)
OPEN_SHELL_READ = {
    "spin_polarized": True,
    "atoms": [{"index": 1, "element": "O", "mulliken_charge": -0.310, "spin": 0.842,
               "lowdin_charge": -0.250, "valence": 1.105},
              {"index": 2, "element": "H", "mulliken_charge": 0.316, "spin": 0.158,
               "lowdin_charge": 0.248, "valence": 0.972}],
    "unassigned_mulliken": 0.006, "unassigned_lowdin": -0.002,
    "spin_sum": pytest.approx(1.0), "max_abs_spin": 0.842}
_CLOSED_HEADER = "       ATOM          MULLIKEN        LOWDIN       VALENCE\n"
_OXYGEN = "   1     O             -0.632        -0.500         2.011\n"
_HYDROGEN = "   2     H              0.316         0.250         0.972\n"
_OVERFLOWN = "   3     H         **********         0.250         0.972"
_CLOSED_ATOMS = [{"index": 1, "element": "O", "mulliken_charge": -0.632,
                  "lowdin_charge": -0.500, "valence": 2.011},
                 {"index": 2, "element": "H", "mulliken_charge": 0.316,
                  "lowdin_charge": 0.250, "valence": 0.972}]
# (a log, what its last population analysis reads as, the rows it leaves unread): a
# spin population is read as N_alpha - N_beta; a row that is no atom is kept as unread
# beside the atoms that are; a log with no table reads as none, with nothing unread
POPULATIONS = [
    (OPEN_SHELL, OPEN_SHELL_READ, []),
    (_TITLE + _CLOSED_HEADER + _OXYGEN + _HYDROGEN + " ChkSum(POP_MUL) =   0.46810000E+01\n"
     "  UNASSIGNED CHARGE     0.000         0.000\n" + _BOND_ORDERS,
     {"spin_polarized": False, "atoms": _CLOSED_ATOMS, "unassigned_mulliken": 0.0,
      "unassigned_lowdin": 0.0}, []),
    (_TITLE + _CLOSED_HEADER + _OXYGEN + _HYDROGEN + _OVERFLOWN + "\n",
     {"spin_polarized": False, "atoms": _CLOSED_ATOMS, "unassigned_mulliken": None,
      "unassigned_lowdin": None}, [_OVERFLOWN]),
    (" TOTAL INTEGRATED ELECTRONIC DENSITY\n", None, []),
]


@pytest.mark.parametrize("log,read,unread", POPULATIONS,
                         ids=["open_shell", "closed_shell", "malformed_row", "no_table"])
def test_a_population_analysis_reads_as_atomic_charges_and_spin_populations(log, read, unread):
    reading = parse_population_analysis(log, source="cpmd.out")
    assert reading.value == read
    assert [(u.first_row, u.file) for u in reading.unread] == [(row, "cpmd.out")
                                                               for row in unread]


# (the GEOMETRY rows beside the log, a fact, the fact it is read against and by what
# factor, the ensemble whose headline states it): a real NVE log with each step's subsystem
# temperatures stated as T(QM) twice and T(MM) once its TEMPP; without GEOMETRY the drift per
# atom is said to be unread. The stage brief carries each fact and raises no finding on it;
# a thermostatted stage's headline states the QM region over the tail
@pytest.mark.parametrize(("atoms", "key", "of", "factor", "ensemble"), [
    (1528, "qm_temperature_first_k", "temperature_first_k", 2, "NVE"),
    (1528, "qm_temperature_middle_k", "temperature_middle_k", 2, "NVE"),
    (1528, "qm_temperature_last_k", "temperature_last_k", 2, "NVE"),
    (1528, "qm_late_temperature_drift_k_per_ps", "late_temperature_drift_k_per_ps", 2, "NVE"),
    (1528, "mm_temperature_last_k", "temperature_last_k", 1, "NVE"),
    (1528, "eclassic_drift_ha_per_atom_ps", "eclassic_drift_ha_per_ps", 1 / 1528, "NVE"),
    (1528, "eclassic_drift_ha_per_qm_atom_ps", "eclassic_drift_ha_per_ps", 1 / 10, "NVE"),
    (1528, "t_qm_tail_mean", "t_mm_tail_mean", 2, "NVT"),
    (0, "eclassic_drift_per_atom_unread", None, None, "NVE"),
])
def test_an_nve_run_states_each_subsystem_and_the_drift_per_atom(tmp_path, atoms, key, of,
                                                                  factor, ensemble):
    import re

    from myrmidon.engines.facts import headline_values
    from myrmidon.engines.mimic.collect import diagnose_log
    from myrmidon.engines.mimic.diagnostics import RUN_FACTS, log_facts

    step = re.compile(r"(?m)^(\s*\d+\s+(\d+\.\d)\s+-\d+\.\d+\s+-\d+\.\d+\s+\S+\s+\S+)$")
    log = tmp_path / "cpmd.out"
    log.write_text(step.sub(
        lambda m: f"        T(QM) = {2 * float(m.group(2)):.2f}\n        T(MM) = "
                  f"{m.group(2)}\n{m.group(1)}", (CPMD / "mimic_nve_test.out").read_text()))
    if atoms:
        (tmp_path / "GEOMETRY").write_text("  0.0  0.0  0.0  0.0  0.0  0.0\n" * atoms)
    facts = log_facts(log)
    brief = diagnose_log(None, log)
    headline = headline_values(log.read_text(), "molecular_dynamics", ensemble, log=log).value
    assert (facts[key] == pytest.approx(facts[of] * factor) if of else
            "eclassic_drift_ha_per_atom_ps" not in facts and bool(facts[key]))
    assert (brief.model_extra[key], brief.findings) == (facts[key], [])
    assert (RUN_FACTS[key][0], facts[key], RUN_FACTS[key][1]) in headline
