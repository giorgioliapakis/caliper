"""The trust report (D500-D510): grading, the checks, a report on a real fit, and
`caliper trust run` / `trust show` / the MCP tool / the API end to end."""

from __future__ import annotations

import json
import math
from datetime import timedelta

import numpy as np
import pytest

from caliper.contracts import TrustReport
from caliper.trust import checks as ck
from caliper.trust import grade as gr
from caliper.trust import recover

TABLE = {
    "version": "test",
    "thresholds": {
        "ensemble_spread": {"caution": 0.2, "fail": 0.5},
        "detectability": {"caution": -0.05, "fail": -0.01},
    },
    "cutoffs": {"A": 0, "B": 1, "C": 2},
    "missing": "caution",
}


# --- grading ------------------------------------------------------------------------------


def test_no_table_grades_nothing_but_shows_every_check() -> None:
    g = gr.grade({"ensemble_spread": 0.9}, None)
    assert g["grade"] is None and g["points"] is None
    assert g["grade_reason"].startswith("Not graded")
    assert {c["name"] for c in g["checks"]} == {m.name for m in gr.METRICS}
    assert not any(c["graded"] for c in g["checks"])


def test_points_cutoffs_and_the_reason() -> None:
    # spread fine, detectability strong: A
    g = gr.grade({"ensemble_spread": 0.1, "detectability": 0.2}, TABLE)
    assert g["grade"] == "A" and g["points"] == 0
    assert g["grade_reason"] == "Graded A: every graded check held up."
    # spread a fail (2 points), detectability a caution (1): D, the fail named first
    g = gr.grade({"ensemble_spread": 0.7, "detectability": 0.03}, TABLE)
    assert g["points"] == 3 and g["grade"] == "D"
    assert g["grade_reason"].startswith("Graded D: its estimate moves by up to 2.0x")
    assert "and its likely effect is small" in g["grade_reason"]
    # only graded metrics count: a wild ungraded value changes nothing
    g2 = gr.grade({"ensemble_spread": 0.1, "detectability": 0.2, "vif": 1e6}, TABLE)
    assert g2["grade"] == "A" and not next(c for c in g2["checks"] if c["name"] == "vif")["graded"]


def test_a_missing_graded_metric_costs_a_point_under_the_caution_policy() -> None:
    g = gr.grade({"ensemble_spread": 0.1}, TABLE)  # detectability unavailable
    det = next(c for c in g["checks"] if c["name"] == "detectability")
    assert det["status"] == "unavailable" and det["points"] == 1 and g["grade"] == "B"


def test_the_neutral_missing_policy_costs_nothing() -> None:
    g = gr.grade({"ensemble_spread": 0.1}, {**TABLE, "missing": "neutral"})
    det = next(c for c in g["checks"] if c["name"] == "detectability")
    assert det["status"] == "unavailable" and det["points"] == 0 and g["grade"] == "A"


def test_a_disagreeing_geo_test_makes_the_claim_d() -> None:
    g = gr.grade({"ensemble_spread": 0.1, "detectability": 0.2}, TABLE, test_z=2.5)
    assert g["grade"] == "D" and "geo test on this channel disagrees" in g["grade_reason"]
    g = gr.grade({"ensemble_spread": 0.1, "detectability": 0.2}, TABLE, test_z=0.4)
    assert g["grade"] == "A"
    assert next(c for c in g["checks"] if c["name"] == "test_agreement")["status"] == "pass"


def test_the_installed_table_is_well_formed() -> None:
    t = gr.load()
    if t is None:
        pytest.skip("no grading table installed")
    assert set(t["thresholds"]) <= {m.name for m in gr.METRICS}
    for th in t["thresholds"].values():
        assert th["caution"] <= th["fail"]
    c = t["cutoffs"]
    assert c["A"] <= c["B"] <= c["C"]
    assert t["missing"] in ("caution", "neutral")


# --- checks -------------------------------------------------------------------------------


def test_seasonal_baseline_uses_last_year_level_adjusted() -> None:
    y = np.concatenate([np.arange(60, dtype=float), 2 * np.arange(60, dtype=float)])[:80]
    b = ck.seasonal_baseline(y, origin=70, horizon=4)
    level = y[66:70].mean() / y[14:18].mean()
    np.testing.assert_allclose(b, y[18:22] * level)
    short = ck.seasonal_baseline(y, origin=20, horizon=4)
    np.testing.assert_allclose(short, np.full(4, y[12:20].mean()))
    assert ck.seasonal_baseline(y, origin=5, horizon=4) is None


def test_khat_threshold_tightens_with_few_draws() -> None:
    assert ck.khat_threshold(4000) == 0.7
    assert ck.khat_threshold(200) == pytest.approx(1 - 1 / math.log10(200))


def test_the_baseline_never_reads_a_gap_as_zero() -> None:
    from test_caliper_engine import _dataset

    data = _dataset(geos=3, weeks=40)
    data.kpi = data.kpi.copy()
    known = np.ones(data.kpi.shape, bool)
    known[1, 22] = False  # a gap in the baseline's last 8 weeks before origin 26
    data.kpi_observed = known
    assert "note" in ck.forecast_errors(None, None, data, 26, 8)


def test_origins_and_shifts() -> None:
    assert ck.origins_for(104, 13, 2, 26) == [78, 91]
    assert ck.origins_for(39, 13, 2, 26) == [26]
    assert ck.origins_for(38, 13, 2, 26) == []
    assert ck.log_shift(2.0, 1.0) == pytest.approx(math.log(2))
    assert ck.log_shift(-1.0, 1.0) is None


def test_agreement_z_combines_both_uncertainties() -> None:
    z = 1.6448536269514722
    a = ck.agreement(2.0, 2.0 - z, 2.0 + z, {"estimate": 4.0, "ci_low": 4 - z, "ci_high": 4 + z})
    assert a["z"] == pytest.approx(2.0 / math.sqrt(2.0), rel=1e-6)


def test_recoverability_falls_back_to_broader_cells() -> None:
    t = recover.table()
    assert t is not None and t["version"] == "recover-1"
    c = recover.lookup("kpi", "dtc", "typical")
    assert c["cell"].startswith("dtc/") and c["arm"] == "kpi"
    assert recover.lookup("kpi", None, "typical")["cell"].startswith("all/")
    assert recover.lookup(None, "no_such_model", "small")["arm"] == "population"
    assert recover.profile_for(200, 60, 8)[0] == "typical"  # large reads as typical


# --- a report on a real fit -----------------------------------------------------------------

pytest.importorskip("_caliper_engine")


@pytest.fixture(scope="module")
def report():
    from test_caliper_engine import _dataset, _spec

    from caliper.engines.caliper_rust import ENGINE
    from caliper.trust.report import Options, build

    data = _dataset(geos=4, weeks=60)
    spec = _spec(warmup=100, draws=100)
    main = ENGINE.fit(spec, data, log_lik=True)
    test = {"estimate": 50.0, "ci_low": 49.0, "ci_high": 51.0, "ci_level": 0.9}
    opt = Options(aux_warmup=60, aux_draws=60, horizon_weeks=8, n_origins=1, min_train_weeks=26)
    return build(
        spec, data, None, main, options=opt, business_model="saas", tests={"meta": test},
        grading=TABLE, fit_checks=True, refit_stability=True, prior_sensitivity=True,
    )  # fmt: skip


def test_the_report_fits_its_contract(report) -> None:
    TrustReport.model_validate(report)
    assert report["status"] == "ok" and report["grading_version"] == "test"
    assert [c["channel"] for c in report["claims"]] == ["meta", "google"]
    for c in report["claims"]:
        assert c["grade"] in "ABCD" and c["grade_reason"].startswith(f"Graded {c['grade']}")
        assert c["ci_low"] <= c["median"] <= c["ci_high"]
        assert isinstance(c["decision_ready"], bool) and c["decision_ready_reason"]


def test_every_component_ran(report) -> None:
    members = {m["name"]: m for m in report["ensemble"]["members"]}
    assert set(members) == {"short_carryover", "smoother_baseline", "other_region_scale"}
    assert all(m["status"] == "ok" for m in members.values())
    assert set(report["ensemble"]["stacking"]["weights"]) == {"fitted", *members}
    o = report["backtest"]["origins"]
    assert len(o) == 1 and o[0]["status"] == "ok" and o[0]["mae_model"] >= 0
    assert report["backtest"]["forecast_ratio"] > 0
    assert report["influence"]["region"]["status"] == "ok"
    assert report["influence"]["weeks"]["n_weeks"] == 60
    vals = {k["name"]: k["value"] for k in report["claims"][0]["checks"]}
    for name in ("ensemble_spread", "forecast_ratio", "roi_drift", "region_shift", "week_shift"):
        assert vals[name] is not None and vals[name] >= 0, name
    assert vals["cell_error"] == report["recoverability"]["cell"]["median_abs_log_error"]


def test_the_fit_checks_ran(report) -> None:
    """D665: in-sample and held-out-weeks fit of the national weekly KPI."""
    fc = report["fit_checks"]
    assert report["trust_report_version"] == "4"
    ins, held = fc["in_sample"], fc["held_out"]
    assert ins["weeks"] == 60 and 0 <= ins["mape"] < 1 and ins["nrmse"] > 0
    assert ins["r_squared"] <= 1
    assert held["weeks"] == 8 and held["origins"] == 1 and held["horizon_weeks"] == 8
    assert set(held["baseline"]) == {"mape", "nrmse", "r_squared"}
    # the pooled ratio is the one origin's, as the grading's forecast_ratio
    assert held["mae_ratio"] == pytest.approx(report["backtest"]["forecast_ratio"])
    codes = {w["code"] for w in fc["warnings"]}
    assert codes <= {"W_FIT_IN_SAMPLE_POOR", "W_FIT_HELD_OUT_WORSE_THAN_BASELINE"}
    assert ("W_FIT_HELD_OUT_WORSE_THAN_BASELINE" in codes) == (held["mae_ratio"] >= 1)


def test_refit_stability_ran(report) -> None:
    """D666: the model refitted without its last 8 weeks, each channel's move."""
    rs = report["refit_stability"]
    assert rs["status"] == "ok" and rs["dropped_weeks"] == 8 and rs["sampler"]["draws"] == 60
    assert [r["channel"] for r in rs["channels"]] == ["meta", "google"]
    for r in rs["channels"]:
        assert r["median_full"] == report["claims"][[c["channel"] for c in report["claims"]].index(
            r["channel"])]["median"]  # fmt: skip
        assert r["factor"] >= 1 and r["shift_sds"] >= 0
    flagged = any(r["unstable"] for r in rs["channels"])
    assert [w["code"] for w in rs["warnings"]] == (["W_REFIT_UNSTABLE"] if flagged else [])


def test_refit_stability_flags_a_big_move_only() -> None:
    from caliper.trust import checks as ck

    full, sd = {"a": 2.0, "b": 2.0, "c": 2.0, "d": 2.0}, {"a": 0.5, "b": 0.5, "c": 0.1, "d": None}
    short = {"a": 2.4, "b": 4.0, "c": 2.3, "d": 9.0}
    rs = ck.refit_stability(full, sd, short, 8)
    by = {r["channel"]: r for r in rs["channels"]}
    # a: 1.2x, 0.36 SDs; b: 2x, 1.39 SDs; c: 1.15x, 1.4 SDs but under 1.25x; d: no SD
    assert [by[c]["unstable"] for c in "abcd"] == [False, True, False, False]
    assert by["b"]["factor"] == pytest.approx(2.0) and by["b"]["shift_sds"] == pytest.approx(
        math.log(2) / 0.5)  # fmt: skip
    assert by["a"]["crosses_break_even"] is False
    assert ck.refit_stability({"a": 1.2}, {"a": 0.1}, {"a": 0.8}, 8)["channels"][0][
        "crosses_break_even"]  # fmt: skip
    (w,) = ck.refit_warnings(rs)
    assert (
        w["code"] == "W_REFIT_UNSTABLE" and "b 2 to 4" in w["message"] and "a " not in w["message"]
    )
    assert ck.refit_warnings({**rs, "channels": [by["a"]]}) == []


def test_one_flagged_channel_reads_as_one() -> None:
    from caliper.trust import checks as ck

    rs = ck.refit_stability({"a": 2.0, "b": 2.0}, {"a": 0.2, "b": 0.2}, {"a": 4.0, "b": 2.0}, 8,
                            refit_rhat=1.2)  # fmt: skip
    (w,) = ck.refit_warnings(rs)
    assert "weeks, one channel's median return moved by more than its own" in w["message"]
    assert "its own range" in w["message"] and "didn't settle (R-hat 1.200" in w["message"]
    assert rs["refit_settled"] is False


def test_a_channel_launched_in_the_dropped_weeks_is_flagged_not_refused() -> None:
    """D666 review: a channel with no spend before the last 8 weeks used to make the whole
    refit `refused`; now it is left out of the refit and flagged."""
    from test_caliper_engine import _dataset, _spec

    from caliper.contracts.spec import RoiCalibration
    from caliper.engines.caliper_rust import ENGINE
    from caliper.trust import checks as ck
    from caliper.trust.report import Options, build

    data, spec = _dataset(geos=3, weeks=40), _spec(warmup=60, draws=60)
    data.spend[:, :32, 1] = 0.0  # google starts in week 33
    data.exposure[:, :32, 1] = 0.0
    sp, notes = ck.refit_spec(spec, data.head(32))
    assert notes == {"google": "no_spend"} and [c.name for c in sp.channels] == ["meta"]
    main = ENGINE.fit(spec, data, log_lik=True)
    opt = Options(ensemble=False, backtests=False, region=False)
    rep = build(spec, data, None, main, options=opt, grading=None, fit_checks=True,
                refit_stability=True)  # fmt: skip
    rs = rep["refit_stability"]
    assert rs["status"] == "ok", rs
    by = {r["channel"]: r for r in rs["channels"]}
    assert by["google"]["unstable"] and by["google"]["note"] == "no_spend"
    assert by["meta"]["median_short"] is not None
    (w,) = rs["warnings"]
    assert "google spent nothing before the last 8 weeks" in w["message"]
    # a geo test inside the dropped weeks: its calibration is left off the refit
    d = data.dates[35]
    cal = RoiCalibration.model_validate({
        "periods": [{"start": d, "end": d + timedelta(days=13)}], "roi": 1.0, "roi_se": 0.2,
        "experiments": [{"experiment_id": "t", "period": {"start": d, "end": d}, "roi": 1.0,
                         "roi_se": 0.2, "weight": 1.0}],
    })  # fmt: skip
    ch = [spec.channels[0].model_copy(update={"calibration": cal}), spec.channels[1]]
    spec2 = spec.model_copy(update={"channels": ch})
    data2 = _dataset(geos=3, weeks=40)
    sp, notes = ck.refit_spec(spec2, data2.head(32))
    assert notes == {"meta": "calibration_dropped"} and sp.channels[0].calibration is None
    assert ck.refit_spec(spec2, data2)[1] == {}


def test_prior_sensitivity_ran(report) -> None:
    """D667: the model refitted under a more sceptical ROI prior, each channel's move."""
    ps = report["prior_sensitivity"]
    assert ps["status"] == "ok" and ps["shift_sigmas"] == 1.0 and ps["sampler"]["draws"] == 60
    by = {r["channel"]: r for r in ps["channels"]}
    assert set(by) == {"meta", "google"}
    for r in ps["channels"]:
        assert r["median_default"] == report["claims"][
            [c["channel"] for c in report["claims"]].index(r["channel"])]["median"]  # fmt: skip
        mu, sigma = {"meta": (0.2, 0.9), "google": (0.0, 0.5)}[r["channel"]]  # _spec's priors
        assert r["prior_median"] == pytest.approx(math.exp(mu))
        assert r["prior_median_alt"] == pytest.approx(math.exp(mu - sigma))
        assert r["factor"] >= 1 and r["direction"] in ("up", "down")
        assert r["sensitive"] == (abs(r["pull"]) >= 0.5 or r["variance_ratio"] >= 0.25)
    flagged = any(r["sensitive"] for r in ps["channels"])
    assert [w["code"] for w in ps["warnings"]] == (["W_PRIOR_SENSITIVE"] if flagged else [])


def test_prior_spec_moves_each_prior_down_one_sd() -> None:
    from test_caliper_engine import _spec

    from caliper.contracts.spec import LogNormalPrior, RoiCalibration
    from caliper.trust import checks as ck

    spec = _spec(warmup=60, draws=60)
    d = {"start": "2024-01-01", "end": "2024-01-14"}
    cal = {"periods": [d], "roi": 1.0, "roi_se": 0.2,
           "experiments": [{"experiment_id": "t", "period": d, "roi": 1.0, "roi_se": 0.2,
                            "weight": 1.0}]}  # fmt: skip
    meridian = spec.channels[0].model_copy(update={
        "roi_prior": LogNormalPrior(mu=0.0, sigma=0.2),
        "calibration": RoiCalibration.model_validate(cal)})  # fmt: skip
    sp, info = ck.prior_spec(spec)
    # meta on the default LogNormal(0.2, 0.9); google set its own LogNormal(0, 0.5)
    assert [c.roi_prior.mu for c in sp.channels] == [pytest.approx(-0.7), pytest.approx(-0.5)]
    assert [c.roi_prior.sigma for c in sp.channels] == [0.9, 0.5]
    assert info["meta"]["note"] is None and info["google"]["mu"] == 0.0
    assert spec.channels[0].roi_prior is None  # the fitted spec is untouched
    sp, info = ck.prior_spec(spec.model_copy(update={"channels": [meridian, spec.channels[1]]}))
    assert sp.channels[0] == meridian and info["meta"]["note"] == "test_prior"
    product = meridian.model_copy(update={"calibration": RoiCalibration.model_validate(
        {**cal, "prior_rule": "product"}), "roi_prior": LogNormalPrior(mu=0.2, sigma=0.9)})  # fmt: skip
    sp, info = ck.prior_spec(spec.model_copy(update={"channels": [product]}))
    assert sp.channels[0].roi_prior.mu == pytest.approx(-0.7) and sp.channels[0].calibration
    assert info["meta"]["note"] == "calibrated"


def test_prior_sensitivity_flags_a_channel_that_follows_its_prior() -> None:
    from caliper.trust import checks as ck

    pr = {"mu": 0.2, "sigma": 0.9, "mu_alt": -0.7, "note": None}
    priors = {"a": pr, "b": pr, "c": pr, "d": {**pr, "mu_alt": 0.2, "note": "test_prior"},
              "e": pr}  # fmt: skip
    full = {"a": 2.0, "b": 2.0, "c": 2.0, "d": 2.0, "e": 2.0}
    sd = {"a": 0.2, "b": 0.3, "c": 0.3, "d": 0.8, "e": 0.5}
    alt = {"a": 1.8, "b": 2.0 / math.exp(0.6), "c": 2.0 * math.exp(0.5), "d": 4.0, "e": 1.9}
    ps = ck.prior_sensitivity(full, sd, alt, priors, alt_rhat=1.2)
    by = {r["channel"]: r for r in ps["channels"]}
    # a: a small move; b: two thirds of the prior's 0.9 down; c: 0.56 of it, up; d: not
    # moved; e: barely moved, but its range kept 56% of the prior's width (a ridge)
    assert [by[c]["sensitive"] for c in "abcde"] == [False, True, True, False, True]
    assert by["e"]["reasons"] == ["little_learned"] and by["b"]["reasons"] == ["followed_prior"]
    assert by["e"]["variance_ratio"] == pytest.approx((0.5 / 0.9) ** 2)
    assert by["d"]["variance_ratio"] is None and by["d"]["reasons"] == []
    assert by["b"]["pull"] == pytest.approx(0.6 / 0.9) and by["b"]["direction"] == "down"
    assert by["c"]["pull"] == pytest.approx(-0.5 / 0.9) and by["c"]["direction"] == "up"
    assert by["d"]["pull"] is None and by["d"]["factor"] == pytest.approx(2.0)
    assert by["b"]["shift_sds"] == pytest.approx(2.0)
    assert ps["refit_settled"] is False
    (w,) = ck.prior_warnings(ps)
    msg = w["message"]
    assert w["code"] == "W_PRIOR_SENSITIVE" and "2 channels' median returns" in msg
    assert "b 2 to 1.1 (67% of its prior's move)" in msg
    assert "c 2 to 3.3 (56% of its prior's move, upward: it took credit" in msg
    assert "R-hat 1.200" in msg and "(e 56%)" in msg and "two channels can trade credit" in msg
    assert "by less than half: still at least 50% of the prior's width" in msg
    assert " a 2 to" not in msg and "at least as much on the model's starting" in msg
    one = ck.prior_sensitivity({"b": 2.0}, {"b": 0.3}, {"b": alt["b"]}, {"b": pr})
    (w,) = ck.prior_warnings(one)
    assert "one channel's median return" in w["message"] and "This estimate rests" in w["message"]
    (w,) = ck.prior_warnings({**ps, "channels": [by["e"]]})
    assert "narrowed one channel's range by" in w["message"] and "Refitted" not in w["message"]
    # the width part needs no refit: kept when the sceptical refit is refused
    ref = ck.prior_sensitivity({"e": 2.0, "a": 2.0}, {"e": 0.5, "a": 0.2}, {}, priors)
    assert [r["reasons"] for r in ref["channels"]] == [["little_learned"], []]
    assert all(r["pull"] is None and r["median_alt"] is None for r in ref["channels"])
    assert ck.prior_warnings({**ps, "channels": [by["a"]]}) == []


def test_a_short_history_skips_the_refit() -> None:
    from test_caliper_engine import _dataset, _spec

    from caliper.engines.caliper_rust import ENGINE
    from caliper.trust.report import Options, build

    data, spec = _dataset(geos=3, weeks=30), _spec(warmup=60, draws=60)
    main = ENGINE.fit(spec, data, log_lik=True)
    opt = Options(ensemble=False, backtests=False, region=False)
    rep = build(spec, data, None, main, options=opt, grading=None, fit_checks=True,
                refit_stability=True)  # fmt: skip
    rs = rep["refit_stability"]
    assert rs["status"] == "skipped" and "would leave 22 to fit on" in rs["reason"]
    assert rs["warnings"] == [] and rep["trust_report_version"] == "3"
    v2 = build(spec, data, None, main, options=opt, grading=None, fit_checks=True)
    assert v2["trust_report_version"] == "2" and "refit_stability" not in v2
    with pytest.raises(ValueError):
        build(spec, data, None, main, options=opt, grading=None, refit_stability=True)
    with pytest.raises(ValueError):
        build(spec, data, None, main, options=opt, grading=None, fit_checks=True,
              prior_sensitivity=True)  # fmt: skip
    # a short history still gets the prior refit (it drops no weeks), version 4
    v4 = build(spec, data, None, main, options=opt, grading=None, fit_checks=True,
               refit_stability=True, prior_sensitivity=True)  # fmt: skip
    assert v4["trust_report_version"] == "4" and v4["prior_sensitivity"]["status"] == "ok"
    assert "notes" not in v4["prior_sensitivity"] and "regional" not in v4["fit_checks"][
        "in_sample"]  # fmt: skip
    # version 5 (D687): the recalibrated lines; the skipped refit still has recent spend
    v5 = build(spec, data, None, main, options=opt, grading=None, fit_checks=True,
               refit_stability=True, prior_sensitivity=True, recalibrated=True)  # fmt: skip
    TrustReport.model_validate(v5)
    assert v5["trust_report_version"] == "5"
    reg = v5["fit_checks"]["in_sample"]["regional"]
    assert reg["regions"] == 3 and reg["weeks"] == v5["fit_checks"]["in_sample"]["weeks"]
    assert len(reg["weeks_most_missed"]) == 3 and isinstance(reg["weeks_most_missed"][0], str)
    assert v5["fit_checks"]["held_out"]["comparison"]["ratio"] is None  # no backtests
    assert v5["fit_checks"]["adopted"] == ck.ADOPTED
    rsp = v5["refit_stability"]["recent_spend"]
    assert v5["refit_stability"]["status"] == "skipped" and set(rsp["shares"]) == {"meta", "google"}
    ps = v5["prior_sensitivity"]
    assert ps["warnings"] == [] and [n["channel"] for n in ps["notes"]] == [
        r["channel"] for r in ps["channels"] if r["sensitive"]]  # fmt: skip
    with pytest.raises(ValueError):
        build(spec, data, None, main, options=opt, grading=None, fit_checks=True,
              refit_stability=True, recalibrated=True)  # fmt: skip


def test_fit_metrics_and_their_warnings() -> None:
    from caliper.trust import checks as ck

    y = np.array([10.0, 20.0, 30.0, 40.0])
    m = ck.fit_metrics(y, y)
    assert m["mape"] == 0 and m["nrmse"] == 0 and m["r_squared"] == 1
    m = ck.fit_metrics(np.full(4, 25.0), y)  # the mean: R-squared 0
    assert m["r_squared"] == pytest.approx(0) and m["mape"] == pytest.approx(
        np.mean([15 / 10, 5 / 20, 5 / 30, 15 / 40])
    )
    assert ck.fit_metrics(y + 3, y, scale=60.0)["nrmse"] == pytest.approx(3 / 60)
    assert ck.fit_metrics(np.zeros(2), np.zeros(2))["mape"] is None  # no positive week
    assert ck.fit_metrics(np.zeros(2), np.ones(2))["r_squared"] is None  # no variation
    poor = ck.fit_warnings({"r_squared": 0.3}, {"mae_ratio": 0.8})
    assert [w["code"] for w in poor] == ["W_FIT_IN_SAMPLE_POOR"] and "30%" in poor[0]["message"]
    worse = ck.fit_warnings({"r_squared": 0.9}, {"mae_ratio": 1.0})
    assert [w["code"] for w in worse] == ["W_FIT_HELD_OUT_WORSE_THAN_BASELINE"]
    assert ck.fit_warnings({"r_squared": None}, {"weeks": 0}) == []


def test_a_far_off_test_makes_its_channel_d(report) -> None:
    meta = report["claims"][0]
    assert meta["grade"] == "D" and "disagrees" in meta["grade_reason"]


def test_expected_kpi_matches_the_fit_where_it_saw_the_data() -> None:
    from test_caliper_engine import _dataset, _spec

    from caliper.engines.caliper_rust import ENGINE

    data = _dataset(geos=3, weeks=40)
    spec = _spec(warmup=150, draws=150)
    f = ENGINE.fit(spec, data)
    mu = ck.expected_kpi(f, spec, data)
    assert mu.shape == data.kpi.shape and np.isfinite(mu).all()
    # on the KPI's scale: each region's mean matches the data's (the exact likelihood
    # relation is checked in the core's tests, engine/core/tests/log_lik.rs)
    np.testing.assert_allclose(mu.mean(axis=1), data.kpi.mean(axis=1), rtol=0.01)
    # and it tracks the weeks (the data's own noise is 10% of the level)
    for g in range(3):
        assert np.corrcoef(mu[g], data.kpi[g])[0, 1] > 0.3


def test_week_influence_counts_only_the_cells_the_fit_conditioned_on() -> None:
    from types import SimpleNamespace

    rng = np.random.default_rng(0)
    s, g, t = 400, 2, 10
    roi = rng.lognormal(0.0, 0.3, size=(1, s, 1))
    ll = rng.normal(-1.0, 0.01, size=(1, s, g, t))
    # week 5 is held out: its predictive density is finite and tied to the ROI, so
    # counting it would move the ROI a lot; it never conditioned the posterior
    ll[0, :, :, 5] = 40.0 * roi[0, :, :]
    cond = np.ones((g, t), bool)
    cond[:, 5] = False
    fit = SimpleNamespace(draws={"log_lik": ll, "roi": roi}, extra={"log_lik_observed": cond})
    out = ck.week_influence(fit, ["meta"])
    assert out["n_weeks"] == 9 and out["worst_week"]["meta"] != 5
    assert out["shift"]["meta"] < 0.05 and out["khat_bad_weeks"] == 0
    # with week 5 conditioned on, it's the influential one: the mask is what kept it out
    fit.extra["log_lik_observed"] = np.ones((g, t), bool)
    out = ck.week_influence(fit, ["meta"])
    assert out["n_weeks"] == 10 and (out["khat_bad_weeks"] >= 1 or out["shift"]["meta"] > 0.05)
    # and a fit that doesn't say which cells it conditioned on isn't guessed at
    fit.extra = {}
    with pytest.raises(ValueError, match="log_lik_observed"):
        ck.week_influence(fit, ["meta"])


# --- `caliper trust run` / `trust show` / MCP / API, end to end -----------------------------


@pytest.mark.db
def test_cli_trust_run_records_a_replayable_report(tmp_path, db_engine, monkeypatch):  # noqa: ANN001
    import uuid

    from fastapi.testclient import TestClient
    from service_testkit import agent_token
    from sqlalchemy import func, select
    from typer.testing import CliRunner

    from caliper import mcp
    from caliper.cli.main import app
    from caliper.config import SafetyCaps
    from caliper.db import session_scope
    from caliper.db.models import Run
    from caliper.workspaces import ensure_workspace
    from caliper_sim.serve import main as sim

    ws = f"ws_trust_{uuid.uuid4().hex[:6]}"
    with session_scope() as s:
        ensure_workspace(s, ws, "trust tests", SafetyCaps())
    monkeypatch.setenv("CALIPER_STORAGE_URL", f"file://{tmp_path / 'objects'}")
    demo = tmp_path / "demo"
    assert (
        sim(["export", "--world", "us_dtc", "--n-days", "420", "--out", str(demo), "--clean"]) == 0
    )
    runner = CliRunner()

    def cli(*args: str) -> tuple[int, dict]:
        res = runner.invoke(app, [*args, "--json"])
        return res.exit_code, json.loads(res.stdout)

    code, env = cli("data", "load", "-w", ws, str(demo))
    assert code == 0 and env["ok"], env["errors"]
    snap = env["data"]["snapshot_id"]
    chans = ["meta", "google_search", "tiktok", "pinterest"]
    spec = {
        "kpi": "revenue",
        "channels": [{"name": c, "spend_column": f"{c}_spend"} for c in chans],
        "sampler": {"chains": 2, "warmup": 80, "draws": 80, "seed": 3},
    }
    (tmp_path / "spec.json").write_text(json.dumps(spec))
    tok = agent_token(ws)
    code, fit = cli("fit", "-w", ws, "--spec", str(tmp_path / "spec.json"), "--snapshot", snap,
                    "--token", tok)  # fmt: skip
    assert code == 0 and fit["ok"], fit["errors"]
    fit_id = fit["data"]["run_id"]

    def n_runs() -> int:
        with session_scope() as s:
            return s.scalar(select(func.count()).select_from(Run).where(Run.workspace_id == ws))

    # before any report: the MCP tool and the API say there is none, and say how
    monkeypatch.setenv("CALIPER_TOKEN", tok)
    env = mcp.trust_report(workspace=ws)
    assert env["ok"] is False and env["errors"][0]["code"] == "E_TRUST_NO_REPORT"
    assert f"caliper trust run {fit_id}" in env["errors"][0]["hint"]
    code, shown = cli("runs", "show", fit_id)
    assert shown["data"]["summary"]["trust_grade"] is None

    code, env = cli("trust", "run", fit_id, "-w", ws, "--business-model", "dtc")
    assert code == 0 and env["ok"], env["errors"]
    rid = env["data"]["report_run_id"]
    assert env["data"]["fit_run_id"] == fit_id and len(env["data"]["claims"]) == 4
    assert env["data"]["trust_report_version"] == "5"  # the recalibrated checks (D687)
    assert len(env["data"]["refit_stability"]["channels"]) == 4
    assert len(env["data"]["prior_sensitivity"]["channels"]) == 4
    code, rep = cli("replay", rid)
    assert code == 0 and rep["data"]["match"] is True, rep

    # show (by report or by fit), the MCP tool and the API read the stored report
    code, full = cli("trust", "show", rid, "-w", ws, "--full")
    assert code == 0 and full["ok"]
    TrustReport.model_validate(full["data"])
    assert full["data"]["recoverability"]["business_model"] == "dtc"
    code, by_fit = cli("trust", "show", fit_id, "-w", ws)
    assert by_fit["data"]["report_run_id"] == rid
    before = n_runs()
    env = mcp.trust_report(workspace=ws)
    assert env["ok"] and env["data"]["report_run_id"] == rid
    assert n_runs() == before  # read-only
    monkeypatch.setenv("CALIPER_TOKEN", "")
    assert mcp.trust_report(workspace=ws)["errors"][0]["code"] == "E_UNAUTHENTICATED"
    from caliper.api import app as api

    r = TestClient(api).get(
        f"/api/workspaces/{ws}/trust", headers={"Authorization": f"Bearer {tok}"}
    )
    assert r.status_code == 200 and r.json()["data"]["report_run_id"] == rid

    # the fit's answers carry the grades now (when a table is installed)
    grades = {c["channel"]: c["grade"] for c in full["data"]["claims"]}
    code, shown = cli("runs", "show", fit_id)
    if any(grades.values()):
        assert shown["data"]["summary"]["trust_grade"] == {
            k: v for k, v in grades.items() if v is not None
        }

    code, bad = cli("trust", "run", fit_id, "-w", ws, "--business-model", "bakery")
    assert code != 0 and bad["errors"][0]["code"] == "E_TRUST_OPTION"
    code, bad = cli("trust", "run", "no_such_run", "-w", ws)
    assert code != 0 and bad["errors"][0]["code"] == "E_RUN_NOT_FOUND"

    # a snapshot gone from the store: the envelope, nothing recorded (D515)
    before = n_runs()
    (tmp_path / "objects" / "snapshots" / f"{snap}.npz").unlink()
    code, bad = cli("trust", "run", fit_id, "-w", ws)
    assert code != 0 and bad["ok"] is False and bad["errors"][0]["code"] == "E_TRUST_DATA"
    assert n_runs() == before
    # the newest report gone from the store: an error, not an older report (D515)
    (tmp_path / "objects" / "reports" / "trust" / f"{rid}.json").unlink()
    code, bad = cli("trust", "show", fit_id, "-w", ws)
    assert code != 0 and bad["errors"][0]["code"] == "E_TRUST_NOT_STORED"


# --- the service's reads: lift studies, snapshots, stored reports (D515) -------------------


def _weekly():
    from test_caliper_engine import _dataset, _spec

    return _dataset(geos=3, weeks=30), _spec()


def _lift(**kw):
    row = {
        "experiment_id": "lift_meta_1", "channel_id": "meta", "kind": "platform_lift",
        "start_date": "2025-03-03", "end_date": "2025-03-30", "geo_ids": None,
        "kpi_name": "revenue", "estimate": 1200.0, "ci_low": 600.0, "ci_high": 2000.0,
        "ci_level": 0.9, "unit": "incremental_kpi",
    }  # fmt: skip
    return {**row, **kw}


def test_an_imported_lift_study_is_converted_to_roi_as_calibration_does(monkeypatch) -> None:
    from datetime import date
    from types import SimpleNamespace

    import caliper.datasets as datasets
    import caliper.experiments.store as store
    from caliper.trust import service as sv

    data, spec = _weekly()
    kpi = {"name": "revenue", "is_revenue": True}
    monkeypatch.setattr(datasets, "load_snapshot", lambda s, sid: data)
    monkeypatch.setattr(store, "kpi_of", lambda s, sid, ws: kpi)
    # its spend: meta, every region, the weeks starting in the test's days
    idx = [t for t, d in enumerate(data.dates) if date(2025, 3, 3) <= d <= date(2025, 3, 30)]
    spent = float(data.spend[:, idx, 0].sum())
    got, why = sv._as_roi(None, "ws", _lift(), spec, "snap", {})
    assert why is None and got["converted_from"] == "incremental_kpi"
    assert got["estimate"] == pytest.approx(1200.0 / spent)
    assert got["ci_low"] == pytest.approx(600.0 / spent)
    assert got["ci_high"] == pytest.approx(2000.0 / spent)  # an uneven interval stays uneven
    # a count KPI is valued at its revenue per unit
    kpi.update(name="signups", is_revenue=False, revenue_per_kpi=40.0)
    got, _ = sv._as_roi(None, "ws", _lift(kpi_name="signups"), spec, "snap", {})
    assert got["estimate"] == pytest.approx(40.0 * 1200.0 / spent)
    # where calibration skips it, so does the report, and says why
    got, why = sv._as_roi(None, "ws", _lift(kpi_name="revenue"), spec, "snap", {})
    assert got is None and "signups" in why
    kpi.update(revenue_per_kpi=None)
    got, why = sv._as_roi(None, "ws", _lift(kpi_name="signups"), spec, "snap", {})
    assert got is None and "revenue_per_kpi" in why

    # and `_tests` uses it next to ROI readouts (before, only unit roi was read)
    kpi.update(name="revenue", is_revenue=True)
    rows = {
        "r1": [_lift()],
        "r2": [{**_lift(experiment_id="geo_g", channel_id="google"), "unit": "roi",
                "estimate": 2.0, "ci_low": 1.0, "ci_high": 3.0}],
    }  # fmt: skip
    monkeypatch.setattr(store, "readout_rows", lambda s, ws, ids: rows[ids[0]])

    class Session:
        def scalars(self, q):
            return SimpleNamespace(all=lambda: [SimpleNamespace(id="r1"), SimpleNamespace(id="r2")])

    tests, skipped = sv._tests(Session(), "ws", ["meta", "google"], spec, "snap")
    assert set(tests) == {"meta", "google"} and skipped == []
    assert tests["meta"]["estimate"] == pytest.approx(1200.0 / spent)
    assert tests["meta"]["readout_run_id"] == "r1" and tests["google"]["estimate"] == 2.0


def test_a_snapshot_that_cant_be_read_is_an_error_in_the_envelope(monkeypatch) -> None:
    from types import SimpleNamespace

    import caliper.datasets as datasets
    import caliper.engines.caliper_rust as rust
    from caliper.trust import service as sv
    from caliper.trust.report import Options

    man = SimpleNamespace(data_snapshot_id="snap_1", spec=None, seeds={})
    monkeypatch.setattr(sv, "_fit_run", lambda s, rid, ws: (None, man, None))
    monkeypatch.setattr(sv, "_row_ws", lambda s, rid: "ws")

    def gone(*a, **k):
        raise FileNotFoundError("snapshots/snap_1.npz")

    # the weekly read, and the daily one after it, each fail as an error, not a traceback
    monkeypatch.setattr(rust, "load_fit_data", gone)
    with pytest.raises(sv.TrustError) as e:
        sv.compute(None, "fit_1", Options(), None, None, {}, "ws")
    assert e.value.code == "E_TRUST_DATA" and "snap_1" in str(e.value)
    monkeypatch.setattr(rust, "load_fit_data", lambda s, m: object())
    monkeypatch.setattr(datasets, "load_snapshot", gone)
    with pytest.raises(sv.TrustError) as e:
        sv.compute(None, "fit_1", Options(), None, None, {}, "ws")
    assert e.value.code == "E_TRUST_DATA"

    # data that isn't what was fitted is still a refused report, as before
    def changed(*a, **k):
        raise ValueError("dataset changed since the run")

    monkeypatch.setattr(datasets, "load_snapshot", changed)
    rep = sv.compute(None, "fit_1", Options(), None, None, {}, "ws")
    assert rep["status"] == "refused" and "changed" in rep["refusal"]


def test_an_unreadable_newest_report_is_an_error_not_an_older_report(monkeypatch) -> None:
    from types import SimpleNamespace

    import caliper.storage as storage
    from caliper.trust import service as sv

    new = SimpleNamespace(id="rep_new")

    class Session:
        def scalars(self, q):
            return SimpleNamespace(first=lambda: new)

    stored = {"rep_old": {"status": "ok", "claims": []}}

    def broken(run_id):
        if run_id in stored:
            return stored[run_id]
        raise sv.TrustError("E_TRUST_STORE", f"{run_id}: store unreachable")

    monkeypatch.setattr(sv, "_get", broken)
    with pytest.raises(sv.TrustError) as e:
        sv.latest_report(Session(), "ws", "fit_1")
    assert e.value.code == "E_TRUST_STORE"
    monkeypatch.setattr(sv, "_get", lambda run_id: stored.get(run_id))
    with pytest.raises(sv.TrustError) as e:
        sv.latest_report(Session(), "ws", "fit_1")
    assert e.value.code == "E_TRUST_NOT_STORED" and "rep_new" in str(e.value)
    new.id = "rep_old"  # a readable newest report is returned
    assert sv.latest_report(Session(), "ws", "fit_1")["report_run_id"] == "rep_old"

    # `_get`: a missing object is None, any other store failure an error
    def down():
        raise OSError("connection refused")

    monkeypatch.undo()
    monkeypatch.setattr(storage, "get_store", down)
    with pytest.raises(sv.TrustError) as e:
        sv._get("rep_x")
    assert e.value.code == "E_TRUST_STORE"


def test_a_missing_report_object_reads_as_none(tmp_path, monkeypatch) -> None:
    from caliper.trust import service as sv

    monkeypatch.setenv("CALIPER_STORAGE_URL", f"file://{tmp_path}")
    assert sv._get("rep_none") is None
    (tmp_path / "reports" / "trust").mkdir(parents=True)
    (tmp_path / "reports" / "trust" / "rep_bad.json").write_text("{not json")
    with pytest.raises(sv.TrustError) as e:
        sv._get("rep_bad")
    assert e.value.code == "E_TRUST_STORE"


def test_business_models_are_read_from_intake_words() -> None:
    from caliper.trust.service import business_model_of

    assert business_model_of("DTC ecommerce") == "dtc"
    assert business_model_of("subscription app") == "mobile_app"
    assert business_model_of("retail + online") == "omnichannel"
    assert business_model_of("B2B lead gen") == "b2b"
    assert business_model_of("quick-service restaurant") == "qsr"
    assert business_model_of("PLG") == "plg"
    assert business_model_of("artisan bakery") is None
    assert business_model_of(None) is None


# --- recalibrated lines (D686, item 5e; in the report from version 5, D687) ----------------------


def test_regional_misses_tell_shared_from_independent() -> None:
    rng = np.random.default_rng(1)
    G, T = 12, 80
    mu = np.full((G, T), 100.0)
    own = rng.normal(0, 5, (G, T))
    alone = ck.regional_misses(mu + own, mu)
    assert alone["regions"] == G and alone["weeks"] == T
    assert alone["shared"] == pytest.approx(1, abs=0.5) and not alone["fires"]
    promo = np.zeros(T)
    promo[::5] = 20.0  # every region misses the same weeks
    hit = ck.regional_misses(mu + own + promo, mu)
    assert hit["fires"] and hit["shared"] > 5
    assert (
        set(hit["weeks_most_missed"]) <= set(range(0, T, 5)) and len(hit["weeks_most_missed"]) == 3
    )
    gap = mu + own
    gap[3, 7] = np.nan  # a week unknown in one region is left out
    assert ck.regional_misses(gap, mu)["weeks"] == T - 1
    assert ck.regional_misses((mu + own)[:1], mu[:1])["fires"] is False  # one region: no answer


def test_held_out_comparison_needs_clearly_worse() -> None:
    rng = np.random.default_rng(2)
    a = 100 + rng.normal(0, 10, 13)
    base = a + rng.normal(0, 5, 13)
    better = a - 0.9 * (base - a)  # every week 0.9x the guess's error
    far = a + 2 * (base - a)  # every week 2x
    lucky = better.copy()
    lucky[4] = a[4] + 40  # one bad week: worse on the whole, not clearly
    b = ck.held_out_comparison([(better, a, base), (better, a, base)])
    assert b["origins"] == 2 and b["weeks"] == 26 and not b["fires"]
    assert b["ratio"] == pytest.approx(0.9)
    w = ck.held_out_comparison([(far, a, base), (far, a, base)])
    assert w["fires"] and w["ratio_low"] == pytest.approx(2)
    one = ck.held_out_comparison([(lucky, a, base)])
    assert one["ratio"] > 1 and one["ratio_low"] < 1 and not one["fires"]
    assert one == ck.held_out_comparison([(lucky, a, base)])  # fixed seed
    assert ck.held_out_comparison([])["fires"] is False


def test_recent_spend_share() -> None:
    from types import SimpleNamespace

    spend = np.zeros((2, 20, 3))
    spend[:, :, 0] = 1.0  # all along: 8 of 20 weeks
    spend[:, 14:, 1] = 1.0  # launched 6 weeks before the end: all of it recent
    ds = SimpleNamespace(spend=spend, channels=["a", "b", "c"])
    s = ck.recent_spend_share(ds, 8)
    assert s["a"] == pytest.approx(0.4) and s["b"] == pytest.approx(1.0) and s["c"] is None


ALL = {"in_sample": True, "held_out": True, "refit_recent": True, "prior_validity": True}
NONE = dict.fromkeys(ALL, False)


def test_version_5_fit_warnings_follow_what_was_adopted() -> None:
    reg = {"regions": 5, "weeks": 90, "shared": 3.1, "limit": 2.0, "fires": True,
           "weeks_most_missed": ["2025-03-03", "2025-06-02", "2025-09-01"]}  # fmt: skip
    cmp_ = {"origins": 2, "weeks": 26, "ratio": 1.4, "ratio_low": 1.1, "fires": True}
    ins = {"r_squared": 0.9, "regional": reg}
    held = {"mae_ratio": 1.4, "comparison": cmp_}
    new = ck.fit_warnings_v5(ins, held, ALL)
    assert [w["code"] for w in new] == ["W_FIT_IN_SAMPLE_MISSES",
                                         "W_FIT_HELD_OUT_WORSE_THAN_BASELINE"]  # fmt: skip
    assert "3.1x" in new[0]["message"] and "2025-06-02" in new[0]["message"]
    assert "at least 1.10x at the low end" in new[1]["message"]
    # quiet when the new lines don't fire, whatever the old ones would say
    q = ck.fit_warnings_v5({"r_squared": 0.2, "regional": {**reg, "fires": False}},
                           {"mae_ratio": 1.2, "comparison": {**cmp_, "fires": False}}, ALL)  # fmt: skip
    assert q == []
    # a line not adopted keeps the old warning
    old = ck.fit_warnings_v5({"r_squared": 0.2, "regional": reg}, held, NONE)
    assert [w["code"] for w in old] == ["W_FIT_IN_SAMPLE_POOR",
                                         "W_FIT_HELD_OUT_WORSE_THAN_BASELINE"]  # fmt: skip
    assert old == ck.fit_warnings({"r_squared": 0.2}, held)


def test_version_5_refit_flags_recent_spend_even_without_a_refit() -> None:
    from types import SimpleNamespace

    spend = np.zeros((2, 20, 2))
    spend[:, :, 0] = 1.0
    spend[:, 9:, 1] = 1.0  # 8 of its 11 weeks in the last 8
    ds = SimpleNamespace(spend=spend, channels=["a", "b"])
    rsp = ck.recent_spend(ds, 8, ["a", "b"], ALL)
    assert rsp["flagged"] == ["b"] and rsp["shares"]["b"] == pytest.approx(8 / 11)
    assert ck.recent_spend(ds, 8, ["a", "b"], NONE)["flagged"] == []
    rs = ck.refit_stability({"a": 2.0, "b": 2.0}, {"a": 0.5, "b": 0.5},
                            {"a": 2.1, "b": 2.0}, 8)  # fmt: skip
    (w,) = ck.refit_warnings({**rs, "recent_spend": rsp})
    assert w["code"] == "W_REFIT_UNSTABLE" and "One channel spent at least 50%" in w["message"]
    assert "b 73%" in w["message"]
    assert ck.refit_warnings(rs) == []
    skipped = {"dropped_weeks": 8, "status": "skipped", "channels": [], "recent_spend": rsp}
    assert [x["code"] for x in ck.refit_warnings(skipped)] == ["W_REFIT_UNSTABLE"]
    # a channel with no spend before the dropped weeks is said once, as before
    late = {**rs, "channels": [{**rs["channels"][1], "note": "no_spend", "unstable": True}],
            "recent_spend": rsp}  # fmt: skip
    (w,) = ck.refit_warnings(late)
    assert "spent nothing before" in w["message"] and "at least 50%" not in w["message"]
    # a channel that moved and spent mostly recently is named once, by its move
    both = {**rs, "channels": [rs["channels"][0], {**rs["channels"][1], "unstable": True,
            "shift_sds": 1.5, "median_short": 4.0}], "recent_spend": rsp}  # fmt: skip
    (w,) = ck.refit_warnings(both)
    assert w["message"].count("b ") == 1 and "at least 50%" not in w["message"]


def test_version_5_prior_check_is_a_note() -> None:
    ps = ck.prior_sensitivity({"a": 2.0, "b": 2.0}, {"a": 0.2, "b": 0.8}, {"a": 1.9, "b": 1.0},
                              {c: {"mu": 0.2, "sigma": 0.9, "mu_alt": -0.7} for c in "ab"})  # fmt: skip
    (n,) = ck.prior_notes(ps, ALL)
    assert n["code"] == "N_PRIOR_MOSTLY_ASSUMPTION" and n["channel"] == "b"
    assert "further from the truth" in n["message"]
    assert "further from the truth" not in ck.prior_notes(ps, NONE)[0]["message"]
