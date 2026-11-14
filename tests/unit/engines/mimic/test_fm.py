from pathlib import Path

import pytest

from myrmidon.engines.mimic.fm import (
    PARAMETER_FINDINGS,
    implausible_parameters,
    parse_fm_log,
    parse_fmcheck_report,
    parse_h5info,
    parse_optimization_results,
    parse_validation_force_residuals,
)

FIXTURES = Path(__file__).parents[3] / "fixtures" / "fm"


@pytest.mark.parametrize("lines,expected", [([], False), (["FORCE_MATCHING"], True)])
def test_reference_output_property_requires_the_engine_keyword(lines, expected):
    from myrmidon.engines.mimic.fm import REFERENCE_OUTPUT

    assert REFERENCE_OUTPUT.holds({"CPMD": lines}) == (expected, [])
FM_CANDIDATES = Path(__file__).parents[3] / "fixtures" / "fm_candidates"


def test_a_real_fit_log_and_its_results_file_agree():
    """Hand-checked against a real acetone/water fit's log; the results file the same
    fit wrote must say the same."""
    log = parse_fm_log((FIXTURES / "fm.log").read_text())
    assert log["n_snapshots"] == 1000
    assert log["n_train"] == 900 and log["n_val"] == 100
    assert log["validation_sdf"] == pytest.approx(0.655820)
    assert log["validation_cost"] == pytest.approx(0.118034)
    assert log["optimizer_success"] is True and "ftol" in log["optimizer_message"]
    assert log["dresp_completed"] and log["completed"]
    assert log["wall_time_s"] == pytest.approx(31.1)
    assert "opt_acetone.itp" in log["itp_files"]

    results = parse_optimization_results((FIXTURES / "optimization_results.txt").read_text())
    for key in ("validation_sdf", "validation_cost", "n_val"):
        assert results[key] == pytest.approx(log[key])
    assert results["n_optimizer_rows"] >= 4


def test_a_real_fmcheck_report_is_read():
    check = parse_fmcheck_report((FIXTURES / "fmcheck_report.txt").read_text())
    assert (check["trr_frames"], check["h5_frames"], check["status"], check["remapped"],
            check["index_aligned"], check["dropped"]) == (2000, 2000, "remapped", 20, False, 0)


def test_a_real_h5info_report_is_read():
    info = parse_h5info((FIXTURES / "h5info_report.txt").read_text())
    assert (info["frames"], info["qm_atoms"]) == (2000, 10)


def test_parse_validation_force_residuals():
    text = (
        "frame_index,gmx_id,name,type,resname,resid,element,is_bound,"
        "res_x,res_y,res_z,ref_x,ref_y,ref_z\n"
        "3,1,C1,c,ACT,1,C,0,3,4,0,2,2,2\n"
        "3,2,O1,o,ACT,1,O,0,0,0,1,2,2,2\n"
        "3,3,H1,hc,ACT,1,H,0,0,0,0,2,2,2\n"
        "9,1,C1,c,ACT,1,C,0,0,0,0,2,2,2\n"
        "9,2,O1,o,ACT,1,O,0,0,0,1,2,2,2\n"
        "9,3,H1,hc,ACT,1,H,0,2,0,0,2,2,2\n"
    )
    f = parse_validation_force_residuals(text).value
    assert f["n_frames"] == 2 and f["n_atoms"] == 3 and f["n_samples"] == 6
    # |res|^2 per sample: 25,1,0,0,1,4 -> rmse sqrt(31/6); ref |.|^2 = 12 every sample
    assert f["rmse"] == pytest.approx((31 / 6) ** 0.5, abs=1e-4)
    assert f["ref_rms"] == pytest.approx(12 ** 0.5, abs=1e-4)
    by = {t["type"]: t for t in f["by_type"]}
    assert by["c"]["rmse"] == pytest.approx(12.5 ** 0.5, abs=1e-4)
    assert by["o"]["rmse"] == 1.0 and by["hc"]["rmse"] == pytest.approx(2 ** 0.5, abs=1e-4)
    assert by["c"]["rel_rmse"] == pytest.approx((12.5 / 12) ** 0.5, abs=1e-4)
    assert [t["type"] for t in f["by_type"]] == ["c", "hc", "o"]
    assert f["worst_atoms"][0]["name"] == "C1" and f["outliers"] == []
    # one atom far above the rest is an outlier
    text2 = text.replace("3,1,C1,c,ACT,1,C,0,3,4,0", "3,1,C1,c,ACT,1,C,0,30,40,0")
    f2 = parse_validation_force_residuals(text2).value
    assert [a["name"] for a in f2["outliers"]] == ["C1"]
    assert parse_validation_force_residuals("frame_index,gmx_id\n").value == {}


def test_parse_real_validation_force_residuals():
    """Fixture written by mimicpy's own compute_validation_sdf on the acetone QM region
    (synthetic frames, real writer); the per-type RMSE it logged alongside:
    o 647.50, hc 517.06, c 415.54, c3 347.06 (Hartree/Bohr; synthetic magnitudes)."""
    f = parse_validation_force_residuals(
        (FIXTURES / "validation_force_residuals.csv").read_text()).value
    assert f["n_frames"] == 2 and f["n_atoms"] == 10 and f["n_samples"] == 20
    by = {t["type"]: t for t in f["by_type"]}
    assert set(by) == {"c", "o", "hc", "c3"}
    assert by["o"]["rmse"] == pytest.approx(647.50, abs=0.01)
    assert by["hc"]["rmse"] == pytest.approx(517.06, abs=0.01)
    assert by["c"]["rmse"] == pytest.approx(415.54, abs=0.01)
    assert by["c3"]["rmse"] == pytest.approx(347.06, abs=0.01)
    assert by["hc"]["n_atoms"] == 6 and by["hc"]["element"] == "H"
    assert f["worst_atoms"][0]["resname"] == "ACT"


def _top(bonds="1 2 1 0.123 300000", angles="1 2 3 1 109.5 400", charge="0.100"):
    return (f"[ atoms ]\n 1 c 1 ACT C1 1 {charge} 12.0\n"
            f"[ bonds ]\n {bonds}\n[ angles ]\n {angles}\n")


def _metal(q):
    return (f"[ atoms ]\n 1 MG 1 MG MG 1 {q} 24.3\n"
            " 2 c 2 ACT C1 2 0.100 12.0\n[ bonds ]\n[ angles ]\n")


def _candidate(name):
    return (FM_CANDIDATES / f"{name}.itp").read_text()


# (fitted topology, the one it was fitted from or None, the findings). One synthetic
# topology per finding, so a threshold cannot quietly stop working; the two that need a
# baseline are skipped rather than guessed without one. A metal at its formal charge is
# not a fit artefact — only a fit that moved it is. And a real pair from an acetone fit:
# a naive fit whose three carbonyl angles collapsed to 0.002 degrees and still scored
# well, beside the regularised fit that did not.
PLAUSIBILITY = [
    (_top(), None, set()),
    (_top(angles="1 2 3 1 0.002 400"), None, {"FM_ANGLE_COLLAPSED"}),
    (_top(angles="1 2 3 1 179.9 400"), None, {"FM_ANGLE_COLLAPSED"}),
    (_top(angles="1 2 3 1 109.5 -9e5"), None, {"FM_UNPHYSICAL_PARAMS"}),
    (_top(bonds="1 2 1 0.9 3e5"), None, {"FM_BOND_LENGTH_IMPLAUSIBLE"}),
    (_top(charge="-3.5"), None, {"FM_CHARGE_IMPLAUSIBLE"}),
    (_top(bonds="1 2 1 0.123 30"), None, set()),
    (_top(bonds="1 2 1 0.123 30"), _top(), {"FM_FORCE_CONSTANT_IMPLAUSIBLE"}),
    (_top(charge="1.900"), _top(), {"FM_NET_CHARGE_DRIFTED"}),
    (_metal("2.000"), _metal("2.000"), set()),
    (_metal("2.010"), _metal("2.000"), set()),
    (_metal("2.800"), _metal("2.000"), {"FM_CHARGE_IMPLAUSIBLE", "FM_NET_CHARGE_DRIFTED"}),
    (_metal("2.800"), None, {"FM_CHARGE_IMPLAUSIBLE"}),
    (_candidate("good_reg"), _candidate("original"), set()),
    (_candidate("bad_naive"), _candidate("original"), {"FM_ANGLE_COLLAPSED"}),
]


@pytest.mark.parametrize("fitted,original,findings", PLAUSIBILITY,
                         ids=[f"{i}-{'+'.join(sorted(c[2])) or 'clean'}"
                              for i, c in enumerate(PLAUSIBILITY)])
def test_a_fitted_parameter_that_is_not_chemistry_is_a_finding(fitted, original, findings):
    assert set(implausible_parameters(fitted, original).value) == findings


@pytest.mark.parametrize("finding", sorted({f for _, _, found in PLAUSIBILITY for f in found}))
def test_every_parameter_finding_has_its_explanation(finding):
    assert finding in PARAMETER_FINDINGS


def test_parameter_checks_report_unread_charge_rows():
    from myrmidon.engines.mimic.fm import implausible_parameters

    result = implausible_parameters(
        "[ moleculetype ]\nPeptide 3\n[ atoms ]\n1 N 1 GLY N 1 bad 14\n")
    assert result.unread[0].section == "atoms"


@pytest.mark.parametrize("row", [
    "0,1,bad,0,0,1,0,0", "0,1,0,0,0,1", "0,invalid,0,0,0,1,0,0",
])
def test_force_residual_reader_reports_unread_samples(row):
    text = "frame_index,gmx_id,res_x,res_y,res_z,ref_x,ref_y,ref_z\n" + row + "\n"
    result = parse_validation_force_residuals(text)
    assert (result.value, [(u.section, u.count) for u in result.unread]) == (
        {}, [("force_residuals", 1)])


@pytest.mark.parametrize("stride", ["[0,10,bad]", "[0,10,0]", "[0,10]"])
def test_unread_fit_stride_is_visible_in_rendered_findings(stride):
    from myrmidon.core.observation import Observation, model_view
    from myrmidon.engines.mimic.fit_adapter import _stage_text
    from myrmidon.engines.mimic.fm import stride_count
    from myrmidon.engines.registry import StageRender

    reading = stride_count({"stride": stride})
    assert reading.value is None
    assert reading.unread[0].section == "stride"
    assert reading.unread[0].first_row == stride
    rendered = _stage_text(StageRender(None, {"stride": stride}, {}, []))
    view = model_view(Observation(ok=True, summary="rendered", findings=rendered.findings))
    assert view["findings"][0]["details"]["first_row"] == stride
    assert view["findings"][0]["id"] == "READER_DATA_UNREAD"


def test_missing_and_empty_fit_strides_are_distinct_from_unread():
    from myrmidon.engines.mimic.fm import stride_count

    missing = stride_count({})
    assert missing.value is None and not missing.unread
    empty = stride_count({"stride": "[0,0,1]"})
    assert empty.value == 0 and not empty.unread
    assert stride_count({"stride": "[0,10,2]"}).value == 5
