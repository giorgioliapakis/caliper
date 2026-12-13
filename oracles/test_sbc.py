"""SBC's rank statistics (engine/sbc) against scipy: chi-square, the bias and
dispersion z-tests, the ECDF band's binomial edges and tails, Wilson coverage
intervals, and Holm's adjustment (D333)."""

from __future__ import annotations

import json

import numpy as np
import pytest
from scipy import stats

import _caliper_engine as engine
from oracles.harness import assert_matches

N_VALUES = 100


def _report(ranks, bins=None):
    opts = {"alpha": 0.05, "ecdf_sims": 2000, "seed": 3}
    if bins:
        opts["bins"] = bins
    q = [{"name": "theta", "ranks": [int(r) for r in ranks]}]
    return json.loads(engine.sbc_analyze(json.dumps(q), N_VALUES, json.dumps(opts)))


CASES = {
    "uniform": lambda rng: rng.integers(0, N_VALUES, 300),
    "u_shape": lambda rng: np.clip((rng.beta(0.6, 0.6, 300) * N_VALUES).astype(int), 0, 99),
    "shifted": lambda rng: np.clip((rng.beta(2.0, 1.4, 300) * N_VALUES).astype(int), 0, 99),
}


@pytest.mark.parametrize("case", CASES)
def test_rank_tests_match_scipy(case):
    ranks = CASES[case](np.random.default_rng(11))
    n = len(ranks)
    rep = _report(ranks, bins=20)
    q = rep["quantities"][0]

    # chi-square on 20 equal bins of 5 rank values
    counts = np.bincount(ranks, minlength=N_VALUES).reshape(20, 5).sum(1)
    chi = stats.chisquare(counts, np.full(20, n / 20))
    assert_matches("sbc_stats", [q["chi_square"]["statistic"], q["chi_square"]["p_value"]],
                   [chi.statistic, chi.pvalue])  # fmt: skip

    # moments: exact discrete uniform moments of u = r / L
    L = N_VALUES - 1
    u_all = np.arange(N_VALUES) / L
    v = np.mean((u_all - 0.5) ** 2)
    vd = np.mean((u_all - 0.5) ** 4) - v**2
    u = ranks / L
    bz = (u.mean() - 0.5) / np.sqrt(v / n)
    dz = (np.mean((u - 0.5) ** 2) - v) / np.sqrt(vd / n)
    m = q["moments"]
    assert_matches("sbc_stats", [m["bias_z"], m["bias_p"], m["dispersion_z"], m["dispersion_p"]],
                   [bz, 2 * stats.norm.sf(abs(bz)), dz, 2 * stats.norm.sf(abs(dz))])  # fmt: skip

    # ECDF band: edges are the counts whose two-sided binomial tail is at least gamma
    band = rep["bands"][0]
    g = band["gamma"]
    lo, hi, tails = [], [], []
    cum = np.cumsum(np.bincount(ranks, minlength=N_VALUES))
    for j, p in zip(band["thresholds"], band["expected"], strict=True):
        s = np.arange(n + 1)
        t = np.minimum(1, 2 * np.minimum(stats.binom.cdf(s, n, p), stats.binom.sf(s - 1, n, p)))
        # gamma is itself one of these tail values (and mirror thresholds share tails up
        # to rounding), so a count whose tail ties gamma may fall either side: accept both.
        wide, tight = s[t >= g * (1 - 1e-9)], s[t >= g * (1 + 1e-9)]
        k = len(lo)
        lo.append(
            min((wide.min() / n - p, tight.min() / n - p), key=lambda x: abs(x - band["lower"][k]))
        )
        hi.append(
            min((wide.max() / n - p, tight.max() / n - p), key=lambda x: abs(x - band["upper"][k]))
        )
        tails.append(t[cum[j - 1]])
    assert_matches("sbc_stats", band["lower"], lo)
    assert_matches("sbc_stats", band["upper"], hi)
    assert_matches("sbc_stats", q["ecdf"]["min_tail"], min(tails))

    # Wilson 95% interval for the 90% coverage
    c = next(c for c in q["coverage"] if abs(c["level"] - 0.9) < 1e-9)
    k = int(np.sum((u >= 0.05 - 1e-12) & (u <= 0.95 + 1e-12)))
    ci = stats.binomtest(k, n).proportion_ci(0.95, method="wilson")
    assert_matches("sbc_stats", [c["observed"], c["low"], c["high"]], [k / n, ci.low, ci.high])


def test_verdicts_follow_the_shape():
    assert (
        _report(CASES["uniform"](np.random.default_rng(2)))["quantities"][0]["verdict"]
        == "calibrated"
    )
    assert (
        _report(CASES["u_shape"](np.random.default_rng(2)))["quantities"][0]["verdict"]
        == "too_narrow"
    )
    assert (
        _report(CASES["shifted"](np.random.default_rng(2)))["quantities"][0]["verdict"]
        == "biased_low"
    )


def test_holm_matches_hand_computation():
    # three quantities in one (headline) family: Holm over their combined p-values
    rng = np.random.default_rng(5)
    qs = [{"name": f"roi_m.{i + 1}", "ranks": [int(x) for x in CASES[c](rng)]}
          for i, c in enumerate(["uniform", "shifted", "u_shape"])]  # fmt: skip
    rep = json.loads(engine.sbc_analyze(json.dumps(qs), N_VALUES, json.dumps({"ecdf_sims": 2000})))
    p = np.array([q["p_combined"] for q in rep["quantities"]])
    order = np.argsort(p)
    adj = np.empty(3)
    run = 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (3 - k) * p[i]))
        adj[i] = run
    assert_matches("sbc_stats", [q["p_adjusted"] for q in rep["quantities"]], adj)
