"""Carrying a test from its window to the long run (D240) with one shared, uncertain
loop estimate (D241)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from caliper.contracts import Intervention, WorldConfig
from caliper_sim.lab import longrun
from caliper_sim.worlds import simulate
from caliper_sim.worlds.business import sample

TAIL = 1500


def _go_dark(k: float, lag: float, days: int) -> tuple[float, float, WorldConfig]:
    """(all-time units, window units) a channel going dark for `days` loses, from the
    generator, in a plg world with loop gain k and referral lag `lag`. Carryover and
    halos are switched off so the channel's direct effect sits inside the window (what
    the factor assumes); the loop is the generator's."""
    d = sample("plg", "small", 0, viral_k=k, loop_lag_days=lag).config.model_dump()
    for c in d["channels"]:
        c["adstock"] = {"family": "geometric", "params": {"decay": 0.0}, "max_lag": 0}
    d["halos"] = []
    start = d["n_days"]
    d["n_days"] = start + days + TAIL
    cfg = WorldConfig.model_validate(d)
    geos = [g.geo_id for g in cfg.geos]
    dark = Intervention(
        channel_id="paid_social",
        geo_ids=geos,
        start_day=start,
        end_day=start + days,
        spend_multiplier=0.0,
    )

    def by_day(w):
        x = w.kpi.to_pandas()
        x["day"] = (pd.to_datetime(x["date"]) - pd.Timestamp(cfg.start_date)).dt.days
        return x.groupby("day")["true_value"].sum()

    lost = by_day(simulate(cfg)) - by_day(simulate(cfg, [dark]))
    return float(lost.loc[start:].sum()), float(lost.loc[start : start + days - 1].sum()), cfg


@pytest.mark.parametrize("k", [0.2, 0.5, 0.7])
@pytest.mark.parametrize("lag", [20, 60])
@pytest.mark.parametrize("days", [28, 56])
def test_the_window_factor_matches_intervention_truth(k, lag, days) -> None:
    total, window, cfg = _go_dark(k, lag, days)
    est = longrun.LoopEstimate(k=k, k_hat=k, kernel=longrun.loop_kernel(cfg))
    assert est.multiplier(days) * window == pytest.approx(total, rel=0.015)


def test_the_long_run_multiplier_double_counts_the_loop_inside_the_window() -> None:
    total, window, _ = _go_dark(0.7, 20, 56)
    naive = window / (1 - 0.7)
    assert naive / total > 1.4  # about +60%: the review's example


def test_the_kernel_is_the_generators_delay() -> None:
    cfg = sample("plg", "small", 0, viral_k=0.5, loop_lag_days=30).config
    g = longrun.loop_kernel(cfg)
    assert g.sum() == pytest.approx(1.0) and g[0] == 0.0
    act = cfg.funnel.stages[1].lag.mean_days
    assert np.dot(np.arange(len(g)), g) == pytest.approx(30 + act, rel=1e-6)
    assert longrun.window_multiplier(0.5, g, 1) == pytest.approx(2.0)  # nothing seen yet
    assert longrun.window_multiplier(0.5, g, 3000) == pytest.approx(1.0, abs=0.02)


def _est(k_hat: float = 0.5) -> longrun.LoopEstimate:
    cfg = sample("plg", "small", 0, viral_k=0.5, loop_lag_days=30).config
    return longrun.LoopEstimate(k=0.5, k_hat=k_hat, kernel=longrun.loop_kernel(cfg))


def test_carried_tests_share_the_error_in_k() -> None:
    est = _est()
    chans, obs, cov = longrun.carry_tests([("a", 1.0, 0.2, 28), ("b", 2.0, 0.4, 56)], est)
    m = [est.multiplier(28), est.multiplier(56)]
    s = [est.sd_log(28), est.sd_log(56)]
    assert chans == ["a", "b"]
    assert obs == pytest.approx([m[0], 2 * m[1]])
    assert cov[0, 1] == pytest.approx(obs[0] * obs[1] * s[0] * s[1])
    assert cov[0, 1] / math.sqrt(cov[0, 0] * cov[1, 1]) > 0.1  # correlated, not independent
    assert cov[1, 1] == pytest.approx((0.4 * m[1]) ** 2 + (obs[1] * s[1]) ** 2)
    # without a loop: the readouts as they are, independent
    _, o0, c0 = longrun.carry_tests([("a", 1.0, 0.2, 28)], None)
    assert o0.tolist() == [1.0] and c0[0, 0] == pytest.approx(0.04)


def test_pooling_integrates_one_shared_k_out_of_all_tests() -> None:
    rng = np.random.default_rng(3)
    n = 40000
    roi = rng.normal(1.5, 0.6, size=(n, 2))
    mroi = roi * 0.5
    est = _est()
    tests = [("a", 1.0, 0.15, 28), ("b", 1.2, 0.15, 56)]
    arm, info = longrun.pooled(["a", "b"], roi, mroi, tests, est, 50)
    assert info["method"] == "reweight"
    # by hand: one k for both tests, integrated over the brand's belief
    ks = longrun.k_grid(est)
    like = np.zeros(n)
    for k in ks:
        m = np.array([est.multiplier(28, k), est.multiplier(56, k)])
        y = np.array([1.0, 1.2])
        like += np.exp(-0.5 * (((roi - m * y) / (m * 0.15)) ** 2).sum(axis=1))
    w = like / like.sum()
    assert arm["a"]["roi"] == pytest.approx(float(np.sum(w * roi[:, 0])), rel=1e-6)
    # a separate k per test (independent errors) would understate the joint
    # uncertainty: the total's posterior sd is larger with the shared k
    indep = np.ones(n)
    for j, (_, y, se, d) in enumerate(tests):
        lj = np.zeros(n)
        for k in ks:
            m = est.multiplier(d, k)
            lj += np.exp(-0.5 * ((roi[:, j] - m * y) / (m * se)) ** 2)
        indep *= lj
    wi = indep / indep.sum()
    tot = roi.sum(axis=1)

    def sd(v):
        mu = np.sum(v * tot)
        return math.sqrt(float(np.sum(v * (tot - mu) ** 2)))

    assert sd(w) > 1.1 * sd(wi)
    # with k known exactly, it is pooling the tests carried at m(k_hat)
    sharp = longrun.LoopEstimate(k=0.5, k_hat=0.5, kernel=est.kernel, sd_log_k=1e-9)
    a2, _ = longrun.pooled(["a", "b"], roi, mroi, tests, sharp, 50)
    m = np.array([sharp.multiplier(28), sharp.multiplier(56)])
    w2 = np.exp(-0.5 * (((roi - m * np.array([1.0, 1.2])) / (m * 0.15)) ** 2).sum(axis=1))
    w2 /= w2.sum()
    assert a2["b"]["roi"] == pytest.approx(float(np.sum(w2 * roi[:, 1])), rel=1e-6)


def test_the_gaussian_fallback_uses_the_covariance_too() -> None:
    rng = np.random.default_rng(4)
    roi = rng.normal(1.0, 0.5, size=(20000, 3))
    mroi = roi.copy()
    est = _est()
    tests = [("a", 1.0, 0.2, 28), ("b", 1.0, 0.2, 28)]
    _, obs, cov = longrun.carry_tests(tests, est)
    arm, info = longrun.pooled(["a", "b", "c"], roi, mroi, tests, est, 1e9)
    assert info["method"] == "gaussian"
    # exact for a Gaussian prior and likelihood: posterior mean of a
    p0 = np.diag([0.25, 0.25])
    gain = p0 @ np.linalg.inv(p0 + cov)
    want = np.array([1.0, 1.0]) + gain @ (obs - 1.0)
    assert arm["a"]["roi"] == pytest.approx(want[0], abs=0.02)
    assert arm["c"]["roi"] == pytest.approx(1.0, abs=0.02)  # uncorrelated: unmoved


def test_the_estimate_is_seeded_and_matches_the_rejected_scaling() -> None:
    cfg = sample("plg", "small", 0, viral_k=0.4).config
    a, b = longrun.loop_estimate(cfg, 7), longrun.loop_estimate(cfg, 7)
    assert a.k_hat == b.k_hat == longrun.loop_multiplier(cfg, 7)["k_hat"]
    rec = a.record()
    assert rec["long_run_multiplier"] == pytest.approx(1 / (1 - a.k_hat))
    assert all(1 < v < rec["long_run_multiplier"] for v in rec["window_multiplier"].values())
