"""Experiments become ROI priors with calibration periods (caliper.calibration, D202)."""

from __future__ import annotations

import math
from datetime import date, timedelta

import numpy as np
import pytest

from caliper.calibration import (
    CARRYOVER,
    DEFAULT_ROI_PRIOR,
    INCOMPLETE,
    NOT_USED,
    _truncated_moments,
    calibrate,
    calibration_mask,
    lognormal_from_mean_std,
    prior_from_experiment,
    product_moments,
)
from caliper.contracts import ModelSpec
from caliper.contracts.data import KpiDefinition
from caliper.contracts.spec import LogNormalPrior
from caliper.engines import MMMDataset

START = date(2025, 1, 6)  # a Monday
KPI = KpiDefinition(name="revenue", is_revenue=True)


def _data(days: int = 364, geos: int = 3) -> MMMDataset:
    rng = np.random.default_rng(1)
    dates = [START + timedelta(days=i) for i in range(days)]
    spend = rng.uniform(50, 150, (geos, days, 2))
    return MMMDataset(
        dates=dates,
        geos=[f"g{i}" for i in range(geos)],
        channels=["meta", "tv"],
        kpi=rng.uniform(1e4, 2e4, (geos, days)),
        spend=spend,
        population=np.array([1e6, 2e6, 5e5][:geos]),
    )


def _spec(**kw) -> ModelSpec:
    return ModelSpec.model_validate(
        {
            "kpi": "revenue",
            "time_grain": "week",
            "channels": [
                {"name": "meta", "spend_column": "meta"},
                {"name": "tv", "spend_column": "tv"},
            ],
            **kw,
        }
    )


def _exp(eid: str, **kw) -> dict:
    base = {
        "experiment_id": eid,
        "channel_id": "meta",
        "kind": "geo_holdout",
        "start_date": "2025-03-03",
        "end_date": "2025-03-30",
        "kpi_name": "revenue",
        "estimate": 2.0,
        "ci_low": 1.5,
        "ci_high": 2.5,
        "ci_level": 0.9,
        "unit": "roi",
    }
    return {**base, **kw}


Z90 = 1.6448536269514722


def test_prior_is_meridians_recipe_far_from_zero() -> None:
    p = prior_from_experiment(2.0, 0.25)
    mu, sigma = lognormal_from_mean_std(2.0, 0.25)
    assert p.mu == pytest.approx(mu, abs=1e-12)
    assert p.sigma == pytest.approx(sigma, abs=1e-12)
    # Log-normal mean and sd are the experiment's.
    assert math.exp(p.mu + p.sigma**2 / 2) == pytest.approx(2.0, rel=1e-12)
    # Near zero: the positive part of the test's distribution, not a refusal.
    q = prior_from_experiment(0.1, 0.5)
    assert math.exp(q.mu + q.sigma**2 / 2) > 0.1 and q.sigma > 0


def test_one_experiment_shapes_one_prior_with_its_record() -> None:
    spec, rep = calibrate(_spec(), _data(), [_exp("e1")], KPI)
    meta, tv = spec.channels
    assert tv.calibration is None and tv.roi_prior is None
    cal = meta.calibration
    assert cal is not None and [s.experiment_id for s in cal.experiments] == ["e1"]
    assert cal.roi == 2.0 and cal.roi_se == pytest.approx(0.5 / Z90, rel=1e-9)
    assert cal.periods[0].start == date(2025, 3, 3) and cal.periods[0].end == date(2025, 3, 30)
    # Product rule (D258): the prior stays the default; the calibration carries the test
    assert meta.roi_prior == DEFAULT_ROI_PRIOR and cal.prior_rule == "product"
    mean, sd, _ = product_moments(DEFAULT_ROI_PRIOR, 2.0, 0.5 / Z90)
    assert (rep.channels[0].roi_mean, rep.channels[0].roi_sd) == pytest.approx((mean, sd))
    assert [c.channel for c in rep.channels] == ["meta"] and rep.skipped == []
    # Meridian's recipe is an explicit mode
    m_spec, _ = calibrate(_spec(), _data(), [_exp("e1")], KPI, prior="meridian")
    mer = prior_from_experiment(2.0, 0.5 / Z90)
    got = m_spec.channels[0].roi_prior
    assert (got.mu, got.sigma) == pytest.approx((mer.mu, mer.sigma), rel=1e-12)
    m_cal = m_spec.channels[0].calibration
    assert m_cal.prior_rule is None and m_cal == cal.model_copy(update={"prior_rule": None})
    assert "prior_rule" not in m_spec.canonical_json()  # Meridian-rule specs keep their hash
    with pytest.raises(ValueError):
        calibrate(_spec(), _data(), [_exp("e1")], KPI, prior="other")


def _bayes(mu: float, sigma: float, roi: float, se: float):
    """The exact product LogNormal(mu, sigma) x N(roi; x, se) on a fine grid in log x:
    (mean, sd, P(x < 1)) of x."""
    z = np.linspace(mu - 16 * sigma, mu + 16 * sigma, 800_001)
    x = np.exp(z)
    lw = -0.5 * ((z - mu) / sigma) ** 2 - 0.5 * ((roi - x) / se) ** 2
    w = np.exp(lw - lw.max())
    w /= w.sum()
    m = float(np.sum(w * x))
    return m, float(np.sqrt(np.sum(w * x * x) - m * m)), float(w[x < 1].sum())


def _lognormal(p):
    from statistics import NormalDist

    mean = math.exp(p.mu + p.sigma**2 / 2)
    sd = mean * math.sqrt(math.expm1(p.sigma**2))
    return mean, sd, NormalDist(p.mu, p.sigma).cdf(0.0)


@pytest.mark.parametrize(
    ("roi", "se"),
    [(-2.9, 9.3), (-0.5, 1.0), (0.1, 0.5), (1.26, 0.2), (2.0, 0.25), (4.0, 1.5), (25.0, 5.5)],
)
def test_product_moments_are_the_bayes_update(roi, se) -> None:
    """D258: the calibrated prior is the default prior times the test's likelihood; its
    reported moments are the exact product's (a much finer grid here)."""
    d = DEFAULT_ROI_PRIOR
    want = _bayes(d.mu, d.sigma, roi, se)
    assert product_moments(d, roi, se) == pytest.approx(want, rel=1e-4, abs=1e-6)


def test_a_negative_or_noisy_test_no_longer_inflates_the_prior() -> None:
    """The reviewer's case, -2.9 +/- 9.3: the update's mean is about 1.59 (sd about 1.48),
    below the default prior's 1.83, and the chance of ROI < 1 rises from the default's
    41%; Meridian's recipe made it a prior with mean 6.5 and P(ROI < 1) of 1%."""
    d = DEFAULT_ROI_PRIOR
    base_mean, _, base_below = _lognormal(d)
    mean, sd, below = product_moments(d, -2.9, 9.3)
    assert mean == pytest.approx(1.59, abs=0.02) and sd == pytest.approx(1.48, abs=0.02)
    assert mean < base_mean and below > base_below
    m_mean, _, m_below = _lognormal(prior_from_experiment(-2.9, 9.3))
    assert m_mean > 6 and m_below < 0.02
    # any test below zero moves the prior's mass towards zero, however noisy
    for se in (0.5, 2.0, 10.0, 100.0):
        assert product_moments(d, -1.0, se)[2] >= base_below - 1e-6, se
    # a sharp positive test still dominates
    assert product_moments(d, 3.0, 0.01)[0] == pytest.approx(3.0, rel=1e-3)


def test_a_negative_test_reaches_the_engine_as_the_exact_likelihood() -> None:
    """Truth test of the core path (D258): the spec `calibrate` returns maps to the core's
    prior-times-likelihood term with the test's own numbers, and that density's
    normalised moments (the core's lpdf, through the extension when it is built) are
    the Bayes update's, not an inflated replacement."""
    from caliper.engines.caliper_rust import model_config

    data = _data()
    neg = _exp("neg", estimate=-2.9, ci_low=-2.9 - 9.3 * Z90, ci_high=-2.9 + 9.3 * Z90)
    spec, _ = calibrate(_spec(), data, [neg], KPI)
    cal = spec.channels[0].calibration
    assert cal.roi == pytest.approx(-2.9) and cal.roi_se == pytest.approx(9.3)
    d = model_config(spec)["priors"]["roi_m"][0]
    assert d == {
        "dist": "log_normal_with_observation",
        "mu": DEFAULT_ROI_PRIOR.mu,
        "sigma": DEFAULT_ROI_PRIOR.sigma,
        "obs": pytest.approx(-2.9),
        "obs_se": pytest.approx(9.3),
    }
    # Uncalibrated channel: the plain default
    assert model_config(spec)["priors"]["roi_m"][1]["dist"] == "log_normal"
    # The density the core adds, written out: its moments are the update's
    x = np.linspace(1e-6, 200.0, 2_000_001)
    lp = (
        -np.log(x)
        - 0.5 * ((np.log(x) - d["mu"]) / d["sigma"]) ** 2
        - 0.5 * ((x - d["obs"]) / d["obs_se"]) ** 2
    )
    w = np.exp(lp - lp.max())
    w /= w.sum()
    mean = float((w * x).sum())
    assert mean == pytest.approx(1.59, abs=0.02)
    # Meridian's rule on the same test: a log-normal replacement with mean ~6.5
    m_spec, _ = calibrate(_spec(), data, [neg], KPI, prior="meridian")
    m = model_config(m_spec)["priors"]["roi_m"][0]
    assert m["dist"] == "log_normal" and math.exp(m["mu"] + m["sigma"] ** 2 / 2) > 6


def test_product_prior_updates_the_channels_own_prior() -> None:
    spec = _spec()
    own = LogNormalPrior(mu=1.0, sigma=0.3)
    spec = spec.model_copy(
        update={
            "channels": [spec.channels[0].model_copy(update={"roi_prior": own}), spec.channels[1]]
        }
    )
    out, rep = calibrate(spec, _data(), [_exp("e1")], KPI)
    assert out.channels[0].roi_prior == own
    want = product_moments(own, 2.0, 0.5 / Z90)[0]
    assert rep.channels[0].roi_mean == pytest.approx(want)
    assert want != pytest.approx(product_moments(DEFAULT_ROI_PRIOR, 2.0, 0.5 / Z90)[0])


def test_experiments_on_another_kpi_or_unusable_are_skipped_with_reasons() -> None:
    exps = [
        _exp("orders", kpi_name="orders"),
        _exp("lift", unit="relative_lift", estimate=0.1, ci_low=0.05, ci_high=0.15),
        _exp("noci", ci_low=None, ci_high=None),
        _exp("outside", start_date="2024-06-01", end_date="2024-06-30"),
        _exp("mostly_out", start_date="2024-12-01", end_date="2025-01-10"),
        _exp("nochan", channel_id="radio"),
        _exp("badgeo", geo_ids="g0;nowhere"),
    ]
    spec, rep = calibrate(_spec(), _data(), exps, KPI)
    reasons = {k.experiment_id: k.reason for k in rep.skipped}
    assert set(reasons) == {e["experiment_id"] for e in exps}
    assert "'orders'" in reasons["orders"] and "relative lift" in reasons["lift"]
    assert "interval" in reasons["noci"] and "half" in reasons["outside"]
    assert "half" in reasons["mostly_out"] and "unknown geos" in reasons["badgeo"]
    assert all(c.calibration is None for c in spec.channels)
    # No KPI definition: nothing can be checked, nothing is used.
    _, rep = calibrate(_spec(), _data(), [_exp("e1")], None)
    assert rep.channels == [] and "unknown" in rep.skipped[0].reason


def test_partial_window_is_clipped_with_a_note() -> None:
    d = _data(days=90)  # 2025-01-06 .. 2025-04-05
    spec, rep = calibrate(_spec(), d, [_exp("e1", end_date="2025-04-10")], KPI)
    cal = spec.channels[0].calibration
    assert cal.periods[0].end == date(2025, 4, 5)
    assert any("outside the fitted dates" in n for n in rep.notes)


def test_incremental_kpi_becomes_roi_over_treated_spend() -> None:
    d = _data()
    t = [i for i, x in enumerate(d.dates) if date(2025, 3, 3) <= x <= date(2025, 3, 30)]
    treated = d.spend[[0, 2]][:, t, 0].sum()
    exp = _exp("inc", unit="incremental_kpi", estimate=3000.0, ci_low=1000.0, ci_high=5000.0)
    exp["geo_ids"] = "g0;g2"
    spec, _ = calibrate(_spec(), d, [exp], KPI)
    cal = spec.channels[0].calibration
    assert cal.roi == pytest.approx(3000.0 / treated, rel=1e-12)
    assert cal.roi_se == pytest.approx(4000.0 / (2 * Z90) / treated, rel=1e-9)
    # Non-revenue KPI: needs revenue per KPI.
    orders = KpiDefinition(name="revenue", is_revenue=False, revenue_per_kpi=None)
    _, rep = calibrate(_spec(kpi_is_revenue=False), d, [exp], orders)
    assert "revenue_per_kpi" in rep.skipped[0].reason
    orders = KpiDefinition(name="revenue", is_revenue=False, revenue_per_kpi=40.0)
    spec, _ = calibrate(_spec(kpi_is_revenue=False), d, [exp], orders)
    assert spec.channels[0].calibration.roi == pytest.approx(40 * 3000.0 / treated, rel=1e-12)


def test_several_experiments_combine_by_spend_and_overlaps_keep_the_most_precise() -> None:
    d = _data()
    a = _exp("a", estimate=2.0, ci_low=1.0, ci_high=3.0)
    b = _exp("b", start_date="2025-06-02", end_date="2025-06-29", estimate=1.0)
    b.update(ci_low=0.8, ci_high=1.2)
    c = _exp("c", start_date="2025-03-10", end_date="2025-03-23", estimate=5.0)
    c.update(ci_low=0.0, ci_high=10.0)  # overlaps a, less precise
    spec, rep = calibrate(_spec(), d, [a, b, c], KPI)
    cal = spec.channels[0].calibration
    assert [s.experiment_id for s in cal.experiments] == ["a", "b"]
    assert [k.experiment_id for k in rep.skipped] == ["c"] and "overlap" in rep.skipped[0].reason
    assert rep.skipped[0].code == NOT_USED

    def spend(lo: str, hi: str) -> float:
        lo_d, hi_d = date.fromisoformat(lo), date.fromisoformat(hi)
        t = [i for i, x in enumerate(d.dates) if lo_d <= x <= hi_d]
        return float(d.spend[:, t, 0].sum())

    sa, sb = spend("2025-03-03", "2025-03-30"), spend("2025-06-02", "2025-06-29")
    wa, wb = sa / (sa + sb), sb / (sa + sb)
    assert cal.roi == pytest.approx(wa * 2.0 + wb * 1.0, rel=1e-12)
    se_a, se_b = 1.0 / Z90, 0.2 / Z90
    assert cal.roi_se == pytest.approx(math.hypot(wa * se_a, wb * se_b), rel=1e-9)
    assert len(cal.periods) == 2


def test_incremental_kpi_partly_outside_the_fitted_dates_is_skipped() -> None:
    # A 28-day test whose last 10 days are after the snapshot: its lift is over all 28,
    # but only 18 days of spend are known. Dividing one by the other made a true ROI of
    # 1.0 a prior ROI of about 28/18; the test is skipped with its own warning instead.
    d = _data(days=90)  # 2025-01-06 .. 2025-04-05
    lo, hi = date(2025, 3, 19), date(2025, 4, 15)
    days = [lo + timedelta(days=i) for i in range((hi - lo).days + 1)]
    known = [i for i, x in enumerate(d.dates) if lo <= x <= hi]
    full_spend = d.spend[:, known, 0].sum() * len(days) / len(known)  # as if all known
    lift = 1.0 * full_spend
    exp = _exp("inc", start_date=lo.isoformat(), end_date=hi.isoformat(), unit="incremental_kpi")
    exp.update(estimate=lift, ci_low=0.8 * lift, ci_high=1.2 * lift)
    spec, rep = calibrate(_spec(), d, [exp], KPI)
    assert spec.channels[0].calibration is None
    [k] = rep.skipped
    assert k.code == INCOMPLETE and "outside the fitted dates" in k.reason
    # An ROI-unit test is a rate: the same window is clipped and used.
    spec, rep = calibrate(
        _spec(), d, [_exp("r", start_date=lo.isoformat(), end_date=hi.isoformat())], KPI
    )
    assert spec.channels[0].calibration is not None and rep.skipped == []


def _union_roi(spend: np.ndarray, on: np.ndarray, lag: int, alpha: float = 0.6) -> float:
    """The core's ROI of one channel over the periods `on` (Meridian's definition):
    the outcome lost by zeroing the spend in them, carryover included, over that spend.
    Geometric adstock over `lag` periods and a Hill curve, per geo; spend (G, T)."""
    w = alpha ** np.arange(lag + 1)
    w /= w.sum()

    def outcome(x: np.ndarray) -> float:
        a = np.zeros_like(x)
        for k, wk in enumerate(w):
            a[:, k:] += wk * x[:, : x.shape[1] - k]
        return float((3.0 * a / (a + 25.0)).sum())  # saturated: typical spend is ~100

    cf = spend.copy()
    cf[:, on] = 0.0
    return (outcome(spend) - outcome(cf)) / float(spend[:, on].sum())


def test_tests_combine_only_when_their_carryover_does_not_meet() -> None:
    d = _data()
    lag = _spec().channels[0].adstock.max_lag  # 8 periods (days here)
    x = d.spend[:, :, 0]

    def period(lo: str, hi: str) -> np.ndarray:
        a, b = date.fromisoformat(lo), date.fromisoformat(hi)
        return np.array([a <= t <= b for t in d.dates])

    def experiment(eid: str, lo: str, hi: str) -> dict:
        roi = _union_roi(x, period(lo, hi), lag)  # each test reads its true ROI
        e = _exp(eid, start_date=lo, end_date=hi, estimate=roi)
        return {**e, "ci_low": roi - 0.1, "ci_high": roi + 0.1}

    # Apart by more than the carryover: the effects are additive, so the spend-weighted
    # mean of the tests' ROIs is exactly the ROI over their union, which the core fits.
    a = experiment("a", "2025-03-03", "2025-03-16")
    b = experiment("b", "2025-03-26", "2025-04-08")  # 9 days after a ends
    spec, rep = calibrate(_spec(), d, [a, b], KPI)
    cal = spec.channels[0].calibration
    assert [s.experiment_id for s in cal.experiments] == ["a", "b"] and rep.skipped == []
    assert cal.roi == pytest.approx(_union_roi(x, mask_of(spec, d), lag), rel=1e-12)

    # Closer than the carryover: saturation couples them and the weighted mean isn't
    # the union's ROI, so only the more precise test is kept.
    c = experiment("c", "2025-03-18", "2025-03-31")  # 1 day after a ends
    c.update(ci_low=c["estimate"] - 0.2, ci_high=c["estimate"] + 0.2)
    both = period("2025-03-03", "2025-03-16") | period("2025-03-18", "2025-03-31")
    sa, sc = (
        x[:, period("2025-03-03", "2025-03-16")].sum(),
        x[:, period("2025-03-18", "2025-03-31")].sum(),
    )
    naive = (sa * a["estimate"] + sc * c["estimate"]) / (sa + sc)
    assert abs(naive / _union_roi(x, both, lag) - 1) > 0.01  # what combining would get wrong
    spec, rep = calibrate(_spec(), d, [a, c], KPI)
    cal = spec.channels[0].calibration
    assert [s.experiment_id for s in cal.experiments] == ["a"]
    [k] = rep.skipped
    assert k.experiment_id == "c" and k.code == CARRYOVER and "carryover" in k.reason
    assert cal.roi == pytest.approx(_union_roi(x, mask_of(spec, d), lag), rel=1e-12)


def mask_of(spec: ModelSpec, d: MMMDataset) -> np.ndarray:
    return np.array(calibration_mask(spec, d.dates)).reshape(len(d.dates), 2)[:, 0]


def test_truncated_moments_are_accurate_far_below_zero() -> None:
    mp = pytest.importorskip("mpmath")
    mp.mp.dps = 50

    def want(a: float) -> tuple[float, float]:
        a = mp.mpf(a)
        q = mp.erfc(a / mp.sqrt(2)) / 2
        lam = mp.npdf(a) / q
        return float(lam - a), float(mp.sqrt(1 + a * lam - lam * lam))

    for a in [-6.0, -1.0, 0.0, 0.5, 3.0, 7.9, 8.0, 9.0, 9.99, 10.0, 12.0, 40.0, 1e3, 1e6]:
        mean, sd = _truncated_moments(-a * 0.3, 0.3)
        dm, ds = want(a)
        assert mean == pytest.approx(0.3 * dm, rel=1e-11), a
        assert sd == pytest.approx(0.3 * ds, rel=1e-11), a
    # A test 9 se below zero is a prior near zero with the right shape, not an error;
    # at 8 se it is not a point mass.
    for k in (8.0, 9.0, 40.0):
        p = prior_from_experiment(-k * 0.5, 0.5)
        assert math.isfinite(p.mu) and 0.5 < p.sigma < 1.0, (k, p)


def test_calibration_mask_counts_periods_with_most_of_their_days_in_the_test() -> None:
    spec, _ = calibrate(_spec(), _data(), [_exp("e1", start_date="2025-03-05")], KPI)
    weeks = [START + timedelta(weeks=i) for i in range(52)]
    mask = np.array(calibration_mask(spec, weeks)).reshape(52, 2)
    # Test: Wed 5 March .. Sun 30 March. The week of 3 March has 5 of 7 days in it.
    on = [w for w, m in zip(weeks, mask[:, 0], strict=True) if m]
    assert on == [date(2025, 3, 3), date(2025, 3, 10), date(2025, 3, 17), date(2025, 3, 24)]
    assert mask[:, 1].all()  # an uncalibrated channel: every period
    assert calibration_mask(_spec(), weeks) is None


def test_uncalibrated_spec_hash_is_unchanged() -> None:
    spec = _spec()
    assert "calibration" not in spec.canonical_json()
    calibrated, _ = calibrate(spec, _data(), [_exp("e1")], KPI)
    assert calibrated.spec_hash() != spec.spec_hash()
    assert ModelSpec.model_validate_json(calibrated.model_dump_json()) == calibrated


def test_reference_adapters_refuse_calibrated_specs() -> None:
    from caliper.engines.errors import UnsupportedSpecError
    from caliper_adapters.meridian import MeridianEngine

    spec, _ = calibrate(_spec(), _data(), [_exp("e1")], KPI)
    with pytest.raises(UnsupportedSpecError, match="calibration"):
        MeridianEngine().validate(spec, _data())


def test_the_rust_engine_fits_a_calibrated_spec() -> None:
    pytest.importorskip("_caliper_engine")
    from caliper.engines.caliper_rust import CaliperRustEngine, calibrated_config
    from caliper.engines.checks import conform

    d = _data(days=7 * 40)
    spec = _spec(sampler={"chains": 2, "warmup": 100, "draws": 50}, seasonality="none")
    spec, _ = calibrate(spec, d, [_exp("e1")], KPI)
    weekly, _ = conform(spec, d)
    cfg = calibrated_config(spec, weekly)
    mask = np.array(cfg["roi_calibration_period"]).reshape(-1, 2)
    assert mask[:, 0].sum() == 4 and mask[:, 1].all()
    out = CaliperRustEngine().fit(spec, weekly)
    assert np.isfinite(out.draws["roi"]).all()


# --- scope window (D640): a test's ROI taken as the fitted window's -------------------


def _window(data: MMMDataset) -> tuple[date, date]:
    return data.dates[0], data.dates[-1]


def test_scope_window_is_the_validated_harness_reading() -> None:
    """`scope="window"` gives exactly the spec D636/D639's harness made: the same row
    dated to the whole fitted window, calibrated on its own dates (D250)."""
    data = _data()
    first, last = _window(data)
    after = _exp("e1", start_date="2026-02-02", end_date="2026-03-01")  # after the history
    win, rep = calibrate(_spec(), data, [after], KPI, scope="window")
    dated = _exp("e1", start_date=first.isoformat(), end_date=last.isoformat())
    ref, _ = calibrate(_spec(), data, [dated], KPI)
    assert rep.scope == "window" and not rep.skipped
    assert win.model_dump() == ref.model_dump()
    cal = win.channels[0].calibration
    assert [(p.start, p.end) for p in cal.periods] == [(first, last)]
    assert any("D640" in n for n in rep.notes)
    # the product's interval rule sees it as tested (D639)
    from caliper import interval_calibration as ic

    assert ic.tested_channels(win.model_dump(mode="json"), len(data.dates)) == ["meta"]


def test_scope_test_skips_a_test_after_the_history_and_is_not_tested() -> None:
    data = _data()
    after = _exp("e1", start_date="2026-02-02", end_date="2026-03-01")
    spec, rep = calibrate(_spec(), data, [after], KPI)
    assert rep.scope == "test" and not rep.channels
    assert "inside the fitted dates" in rep.skipped[0].reason
    inside, rep2 = calibrate(_spec(), data, [_exp("e1")], KPI)  # its own four weeks
    from caliper import interval_calibration as ic

    assert rep2.channels and ic.tested_channels(inside.model_dump(mode="json"), 364) == []


def test_scope_window_keeps_the_most_precise_test_per_channel() -> None:
    from caliper.calibration import SAME_WINDOW

    exps = [
        _exp("wide", ci_low=0.5, ci_high=3.5),
        _exp(
            "sharp",
            start_date="2025-09-01",
            end_date="2025-09-28",
            estimate=1.5,
            ci_low=1.3,
            ci_high=1.7,
        ),  # fmt: skip
        _exp("tv1", channel_id="tv"),
    ]
    spec, rep = calibrate(_spec(), _data(), exps, KPI, scope="window")
    by = {c.channel: c.calibration for c in rep.channels}
    assert [s.experiment_id for s in by["meta"].experiments] == ["sharp"]
    assert by["meta"].roi == pytest.approx(1.5)
    assert [s.experiment_id for s in by["tv"].experiments] == ["tv1"]
    assert [(k.experiment_id, k.code) for k in rep.skipped] == [("wide", SAME_WINDOW)]


def test_scope_window_incremental_kpi_still_needs_its_spend() -> None:
    data = _data()
    out = _exp("e1", unit="incremental_kpi", estimate=5000.0, ci_low=3000.0, ci_high=7000.0,
               start_date="2026-02-02", end_date="2026-03-01")  # fmt: skip
    _, rep = calibrate(_spec(), data, [out], KPI, scope="window")
    assert not rep.channels and rep.skipped[0].code == INCOMPLETE
    inside = {**out, "start_date": "2025-03-03", "end_date": "2025-03-30"}
    win, rep = calibrate(_spec(), data, [inside], KPI, scope="window")
    own, _ = calibrate(_spec(), data, [inside], KPI)
    # the ROI is over the test's own spend either way; only its period differs
    assert rep.channels[0].calibration.roi == pytest.approx(
        own.channels[0].calibration.roi, rel=1e-12
    )
    assert [(p.start, p.end) for p in win.channels[0].calibration.periods] == [_window(data)]


def test_scope_must_be_known() -> None:
    with pytest.raises(ValueError, match="scope"):
        calibrate(_spec(), _data(), [_exp("e1")], KPI, scope="history")  # type: ignore[arg-type]


def test_scope_window_takes_only_geo_tests_and_ignores_an_roi_tests_geos() -> None:
    from caliper.calibration import KIND

    exps = [
        _exp("lift", kind="platform_lift"),
        _exp("scale", channel_id="tv", kind="geo_scale"),
    ]
    _, rep = calibrate(_spec(), _data(), exps, KPI, scope="window")
    assert not rep.channels and {k.code for k in rep.skipped} == {KIND}
    _, own = calibrate(_spec(), _data(), exps, KPI)  # the default scope still takes them
    assert {c.channel for c in own.channels} == {"meta", "tv"}
    # a readout's geos from another geo layout: unused by an ROI taken as the window's
    elsewhere = _exp("e1", geo_ids="dma_501;dma_502")
    _, rep = calibrate(_spec(), _data(), [elsewhere], KPI, scope="window")
    assert [c.channel for c in rep.channels] == ["meta"] and not rep.skipped
    _, rep = calibrate(_spec(), _data(), [elsewhere], KPI)
    assert "unknown geos" in rep.skipped[0].reason
