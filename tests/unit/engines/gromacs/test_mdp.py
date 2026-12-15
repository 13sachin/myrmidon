"""MDP parsing and the rules an mdp is checked against before GROMACS sees it."""

import pytest

from myrmidon.engines.gromacs.mdp import parse_mdp, validate_mdp

MD = ("integrator = md\ndt = 0.001\nnsteps = 10\ntcoupl = v-rescale\ntc-grps = System\n"
      "tau_t = 0.1\nref_t = 300\n")
MIMIC_OK = ("integrator = mimic\nnsteps = 1000\ndt = 0.001\ntcoupl = no\n"
            "constraints = none\nQMMM-grps = QMatoms\ncoulombtype = PME\n")


def test_parse_normalizes_keys_and_strips_comments():
    params = parse_mdp(
        """
        ; a comment
        dt = 0.002   ; timestep
        ref-t   = 300
        Tcoupl = v-rescale
        """
    )
    assert params == {"dt": "0.002", "ref_t": "300", "tcoupl": "v-rescale"}


# (the mdp, findings it must raise as id -> severity, ids it must not raise). What grompp
# itself refuses — an unknown key, a ref-t or tau-t count that does not match tc-grps — is
# grompp's to say, and general MD physics (a time step, a thermostat) the agent's: only what
# GROMACS does silently is checked.
RULES = [
    ("integrator = md\ndt = 0.002\nnsteps = 100\ntcoupl = v-rescale\nref_t = 300", {}, set()),
    (MD + "gen_vel = yes\ncontinuation = yes", {"MDP_GEN_VEL_ON_CONTINUATION": "info"}, set()),
    # a dynamics run with no length integrates nothing and ends clean; a minimiser's is its own
    ("integrator = md\ndt = 0.002", {"MDP_NSTEPS_UNSET": "info"}, set()),
    ("integrator = steep\nemtol = 1000", {}, {"MDP_NSTEPS_UNSET"}),
    # an unset seed is surfaced, with what grompp assumes in its place
    (MD + "gen_vel = yes\ncoulombtype = PME", {"MDP_RANDOM_SEED": "info"}, set()),
    (MD + "gen_vel = yes\ngen_seed = 42\ncoulombtype = PME", {}, {"MDP_RANDOM_SEED"}),
    # MiMiC: the coupled run's GROMACS half, which must not thermostat or constrain
    (MIMIC_OK, {}, {"MDP_MIMIC_NO_QMMM_GRPS", "MDP_MIMIC_THERMOSTAT",
                    "MDP_MIMIC_CONSTRAINTS"}),
    ("integrator = mimic\nnsteps = 10\ndt = 0.001\ntcoupl = v-rescale\nref_t = 300\n"
     "constraints = h-bonds\ncoulombtype = PME\n",
     {"MDP_MIMIC_NO_QMMM_GRPS": "info", "MDP_MIMIC_THERMOSTAT": "block",
      "MDP_MIMIC_CONSTRAINTS": "block"}, set()),
    # what mdrun's MiMiC loop refuses before the first step stops the stage
    (MIMIC_OK + "awh = yes\n", {"MDP_MIMIC_UNSUPPORTED": "block"}, set()),
    (MIMIC_OK + "annealing = single\n", {"MDP_MIMIC_UNSUPPORTED": "block"}, set()),
    (MIMIC_OK + "free-energy = expanded\n", {"MDP_MIMIC_UNSUPPORTED": "block"}, set()),
    (MIMIC_OK + "annealing = no no\nawh = no\nfree-energy = no\n", {},
     {"MDP_MIMIC_UNSUPPORTED"}),
    (MD + "awh = yes\n", {}, {"MDP_MIMIC_UNSUPPORTED"}),
    # every key against what grompp reads: an obsolete key is ignored, a renamed one read
    # under its new name, a key no owner decides is outside what the harness checks
    (MD + "nstype = grid", {"MDP_KEY_OBSOLETE": "info"}, set()),
    (MD + "xtcprecision = 100", {"MDP_KEY_RENAMED": "info"}, set()),
    (MD + "free-energy = yes", {"MDP_KEY_OUT_OF_SCOPE": "info"}, set()),
    (MD + "free_energy = no\nnstxout-compressed = 500", {}, {"MDP_KEY_OUT_OF_SCOPE"}),
    (MD, {}, {"MDP_KEY_OUT_OF_SCOPE"}),
]


@pytest.mark.parametrize("mdp,raised,absent,values", [
    *((mdp, raised, absent, {}) for mdp, raised, absent in RULES),
    (MD + "nstxoutcompressed = 500", {}, {"MDP_KEY_UNKNOWN"}, {"nstxout_compressed": "500"}),
])
def test_an_mdp_is_checked_against_the_rules_that_apply_to_it(mdp, raised, absent, values):
    params = parse_mdp(mdp)
    assert values.items() <= params.items()
    warnings, _ = validate_mdp(params)
    found = {w.id: w.severity for w in warnings}
    assert {k: found.get(k) for k in raised} == raised
    assert not (absent & set(found))


# (the GROMACS version this machine runs; the finding a key the 2021.6 catalog lacks raises)
@pytest.mark.parametrize("installed, code", [("2021.6", "MDP_KEY_UNKNOWN"),
                                             ("2023.3", "MDP_KEY_UNVERIFIED"),
                                             (None, "MDP_KEY_UNVERIFIED")])
def test_a_key_the_catalog_lacks_is_unknown_only_to_its_own_version(installed, code):
    from myrmidon.knowledge.catalog import load

    warnings, _ = validate_mdp(parse_mdp(MD + "qmmm-cp2k-active = true\n"), load("gromacs"),
                               installed)
    assert [w.id for w in warnings if w.id.startswith("MDP_KEY_UN")] == [code]


def test_invalid_output_interval_is_unknown_with_evidence():
    from myrmidon.core.contracts import props_of_values

    props, findings = props_of_values("mdp", {"nstenergy": "bad"})
    assert props["energies"] is None
    assert findings[0].details["first_row"] == "bad"
    defaults, clean = props_of_values("mdp", {})
    assert defaults["energies"] is True
    assert not clean


def test_unread_run_length_preserves_valid_step_count():
    from myrmidon.core.contracts import run_length

    length, findings = run_length("mdp", {"nsteps": "100", "dt": "nan"})
    assert length == (None, 100)
    assert findings[0].details["first_row"] == "nan"


def test_integer_reader_does_not_truncate_or_overflow():
    from myrmidon.engines.gromacs.mdp import _int_of

    for value in ["1.5", "nan", "inf", ""]:
        read = _int_of({"nstenergy": value}, "nstenergy", 1000)
        assert read.value is None
        assert read.unread[0].first_row == value
    assert _int_of({}, "nstenergy", 1000).value == 1000


def test_property_file_read_failure_is_not_an_empty_result(tmp_path):
    from myrmidon.core.contracts import props_of_file

    source = tmp_path / "missing.mdp"
    props, findings = props_of_file("mdp", source)
    assert props is None
    assert findings[0].details["file"] == str(source)
    assert findings[0].details["reason"]
