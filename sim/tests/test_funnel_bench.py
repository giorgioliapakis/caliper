"""Item 5a's step-1 diagnostic (`bench/funnel/spend_eq.py`, D669): the spend equation's
pieces, on synthetic panels with a known halo, no simulator."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

BENCH = Path(__file__).resolve().parents[2] / "bench" / "funnel"


def _se():
    name = "funnel_spend_eq"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, BENCH / "spend_eq.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_adstock_and_spline():
    se = _se()
    x = np.array([[1.0, 0.0, 0.0, 2.0]])
    np.testing.assert_allclose(se.adstock(x, 0.5), [[1.0, 0.5, 0.25, 2.125]])
    b = se.spline_basis(10, 4)
    np.testing.assert_allclose(b.sum(axis=1), 1.0)  # partition of unity
    assert b.shape[0] == 10 and (b >= 0).all()


def _panel(h_true: float, shared_shock: float, seed: int = 0):
    """Capture spend = budget shock shared with the creation channel (national) x halo
    from the creation channel's geo-varying exposure."""
    rng = np.random.default_rng(seed)
    g, t = 12, 104
    nat = rng.normal(0, 0.3, t)  # national budget shocks, shared by both channels
    cre = np.exp(shared_shock * nat[None, :] + rng.normal(0, 0.4, (g, t)))
    rel = cre / cre.mean(axis=1, keepdims=True)
    geo = rng.normal(0, 0.5, g)
    y = (
        geo[:, None]
        + shared_shock * nat[None, :]
        + np.log1p(h_true * rel)
        + rng.normal(0, 0.05, (g, t))
    )
    return y, rel[None]


def test_week_baseline_recovers_halo_and_ignores_shared_budgets():
    se = _se()
    y, rel = _panel(0.6, 1.0)
    r = se.fit_capture(y, rel, "week")
    assert abs(r["h_sum"] - 0.6) < 0.1
    y0, rel0 = _panel(0.0, 1.0, seed=1)
    assert se.fit_capture(y0, rel0, "week")["h_sum"] < 0.05


def test_smooth_baseline_reads_shared_budgets_as_a_halo():
    """The failure step 1 found: budgets that move together look like a halo when the
    baseline can't follow week-to-week national moves."""
    se = _se()
    y0, rel0 = _panel(0.0, 1.0, seed=1)
    assert se.fit_capture(y0, rel0, "shared")["h_sum"] > 0.1


def test_committed_results_summaries():
    """The committed dev results re-summarise to what DESIGN.md reports."""
    se = _se()
    week = json.loads((BENCH / "spend_eq_dev_week.json").read_text())
    s = se.summarise(week)
    assert [round(s[k]["h_sum_median"], 2) for k in "012"] == [0.10, 0.56, 0.97]
    shared = json.loads((BENCH / "spend_eq_dev_shared.json").read_text())
    s = se.summarise(shared)
    assert [round(s[k]["h_sum_median"], 2) for k in "012"] == [0.12, 0.57, 1.68]
    assert round(s["0"]["share_within_2se_of_truth"] * 28) == 14


# --- step 2, the prototype (`spend_model.py`, `prototype.py`, D670) ----------------------------


def _load(name: str, file: str):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, BENCH / file)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_rel_uses_the_active_window_and_carries_over():
    sm = _load("spend_model", "spend_model.py")
    media = np.zeros((1, 2, 12))
    media[0, 0, 2:6] = 1.0  # starts late, stops early
    media[0, 1, :] = 2.0
    act = sm.active_mask(media)
    assert act[0, 0].tolist() == [False] * 2 + [True] * 4 + [False] * 6
    rel = sm.rel_numpy(media, np.array([0.0]))
    np.testing.assert_allclose(rel[0, 0, 2:6], 1.0)  # mean over its active weeks only
    assert (rel[0, 0, :2] == 0).all() and (rel[0, 0, 6:] == 0).all()
    np.testing.assert_allclose(rel[0, 1], 1.0)
    # with carryover, the adstock is normalised and the mean of rel over active weeks is 1
    r5 = sm.rel_numpy(media, np.array([0.5]))
    np.testing.assert_allclose(r5[0, 0, 2:6].mean(), 1.0)
    assert r5[0, 0, 3] > r5[0, 0, 2]


def test_adstock_n_matches_the_lab_and_zero_halo_has_no_effect():
    pt = _load("funnel_prototype", "prototype.py")
    from caliper_sim.lab import scaleup

    rng = np.random.default_rng(0)
    n, g, t, m = 5, 3, 20, 2
    x = rng.gamma(2.0, 1.0, (g, t))
    alpha = rng.uniform(0, 0.9, n)
    np.testing.assert_allclose(
        pt.adstock_n(np.broadcast_to(x, (n, g, t)).copy(), alpha, 6), scaleup.adstock(x, alpha, 6)
    )
    k = {
        "alpha": rng.uniform(0, 0.8, (n, m)),
        "ec": rng.uniform(0.5, 2.0, (n, m)),
        "slope": np.array([1.0, 2.0]),
        "beta": rng.uniform(0.1, 1.0, (n, g, m)),
        "value": np.ones(g),
        "scale": np.ones((g, m)),
        "window": np.array(6),
        "hist_media": rng.gamma(2.0, 1.0, (g, m, t)),
        "hist_spend": rng.gamma(2.0, 1.0, (g, m, t)),
    }
    media = rng.gamma(2.0, 1.0, (1, g, t))
    zero = {"h": np.zeros((2, 3, 1)), "theta": np.full((2, 3, 1), 0.3)}
    tc = pt.through_capture(k, ["cap", "cre"], "cap", ["cre"], zero, media, rng)
    np.testing.assert_allclose(tc["cre"], 0.0, atol=1e-12)
    some = {"h": np.full((2, 3, 1), 0.5), "theta": np.full((2, 3, 1), 0.3)}
    tc = pt.through_capture(k, ["cap", "cre"], "cap", ["cre"], some, media, rng)
    own = pt.channel_revenue(k, 0, pt.scaled_media(k, 0))
    assert (tc["cre"] > 0).all() and (tc["cre"] < own).all()


def test_committed_prototype_results():
    """The numbers D670 and DESIGN.md quote, from the committed result files."""
    r = json.loads((BENCH / "prototype_dev_zs.json").read_text())
    se = r["spend_equation"]
    med = [round(se[lv]["h_sum_median_of_medians"], 2) for lv in ("0", "1", "2", "4")]
    assert med == [0.60, 0.91, 1.17, 1.19]
    assert sum(se[lv]["h_sum_rhat_over_1.05"] for lv in se) == 75
    assert se["0"]["lower_above_0.05"] == 19
    b = json.loads((BENCH / "prototype_dev_zs_boot.json").read_text())
    assert round(b["converge L0"]["abs_err_change"][0], 2) == 0.11
    assert b["converge L0"]["abs_err_change"][1] > 0  # harm at L0, interval above zero
    assert b["converge L4"]["abs_err_change"][2] < 0  # gain at L4, interval below zero
    m = r["metrics"]["converge"]
    assert m["base"]["0"]["n_creation"] == 39


def _cz():
    name = "funnel_collapsed"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, BENCH / "collapsed.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_collapsed_projection_removes_two_way_levels_with_missing_cells():
    cz = _cz()
    rng = np.random.default_rng(3)
    g, t = 5, 9
    spend = np.exp(rng.normal(0, 1, g)[:, None] + rng.normal(0, 1, t)[None, :])
    spend[1, 2] = spend[3, 0] = 0.0  # unobserved cells
    m = cz.Collapsed(spend, np.ones((1, g, t)), 0)
    assert m.n == g * t - 2 and m.r == g + t - 1
    np.testing.assert_allclose(m.resid(m.y[:, None]), 0.0, atol=1e-10)  # pure levels


def test_collapsed_gate_and_spike_and_slab(monkeypatch):
    cz = _cz()
    monkeypatch.setitem(cz.SAMPLER, "warmup", 800)
    monkeypatch.setitem(cz.SAMPLER, "draws", 800)
    y, rel = _panel(0.6, 1.0, seed=4)
    m = cz.Collapsed(np.exp(y), rel, 0)
    assert m.variance_ratio()[0] < cz.GATE_RATIO  # regional exposure: identified
    nat = np.broadcast_to(rel.mean(axis=1, keepdims=True), rel.shape).copy()
    assert cz.Collapsed(np.exp(y), nat, 0).variance_ratio()[0] > 0.99  # one national split
    r = cz.sample(m, np.array([True]), spike=True, seed=1)
    eff = (r["h"] * r["gamma"])[..., 0]
    assert abs(np.median(eff) - 0.6) < 0.05 and r["gamma"].mean() > 0.99
    y0, rel0 = _panel(0.0, 1.0, seed=5)
    r0 = cz.sample(cz.Collapsed(np.exp(y0), rel0, 0), np.array([True]), spike=True, seed=1)
    assert r0["gamma"].mean() < 0.1  # most mass on "no halo"
    rf = cz.sample(m, np.array([False]), spike=True, seed=1)
    assert ((rf["h"] * rf["gamma"]) == 0).all()  # not identified: fixed at 0


def test_committed_collapsed_results():
    """The numbers D671 and DESIGN.md quote, from the committed result files."""
    b = {
        v: json.loads((BENCH / f"collapsed_dev_{v}_boot.json").read_text())
        for v in ("cz", "cz-gate", "cz-ss")
    }
    ss = b["cz-ss"]["converge L0"]["abs_err_change"]
    assert round(ss[0], 2) == 0.01 and ss[2] < 0.025  # no harm at L0, to within +0.02
    assert b["cz-ss"]["converge L4"]["abs_err_change"][2] < 0  # gain at L4
    assert b["cz"]["converge L0"]["abs_err_change"][1] > 0  # ungated: harm at L0
    g = json.loads((BENCH / "collapsed_dev_cz-ss.json").read_text())["gate"]
    assert [g[lv]["kept"] for lv in ("0", "1", "2", "4")] == [50] * 4
    assert round(g["1"]["kept_edge_coverage90"], 2) == 0.62  # too narrow, stated


def _media_panel(h_true, theta_true, seed: int):
    """Spend from two creation channels' media through the collapsed model's own form."""
    cz = _cz()
    rng = np.random.default_rng(seed)
    g, t = 10, 80
    media = np.exp(rng.normal(0, 0.5, (len(h_true), g, t)))
    rel = cz.pt().sm().rel_numpy(media, np.asarray(theta_true, float))
    y = (
        rng.normal(0, 0.5, g)[:, None]
        + rng.normal(0, 0.3, t)[None, :]
        + np.log1p(np.einsum("c,cgt->gt", np.asarray(h_true, float), rel))
        + rng.normal(0, 0.03, (g, t))
    )
    return np.exp(y), media


def test_sample2_chains_agree_on_inclusion_and_recover_halo_and_decay(monkeypatch):
    """D672: per-channel steps and the joint on/off move; every chain finds the halo that is
    there, drops the one that isn't, and (decays sampled) reads the decay from the data."""
    cz = _cz()
    monkeypatch.setitem(cz.SAMPLER, "warmup", 600)
    monkeypatch.setitem(cz.SAMPLER, "draws", 600)
    spend, media = _media_panel([0.5, 0.0], [0.6, 0.3], seed=11)
    theta0 = np.array([0.2, 0.2])  # off on purpose: the uniform prior lets the data move it
    rel = cz.pt().sm().rel_numpy(media, theta0)
    m = cz.Collapsed(spend, rel, 0)
    obs = np.nonzero(spend > 0)
    r = cz.sample2(m, media, obs, np.array([True, True]), theta0, [(1.0, 1.0)] * 2, seed=3)
    by_chain = r["gamma"].mean(axis=1)  # (chain, C)
    assert (by_chain[:, 0] > 0.95).all()  # every chain includes the real halo
    assert (by_chain[:, 1] < 0.3).all()  # and mostly drops the absent one
    eff = (r["h"] * r["gamma"])[..., 0].ravel()
    assert abs(np.median(eff) - 0.5) < 0.06
    assert abs(np.median(r["theta"][..., 0]) - 0.6) < 0.1
    rf = cz.sample2(m, media, obs, np.array([True, False]), theta0, None, seed=3)
    assert (rf["gamma"][..., 1] == 0).all() and (rf["theta"] == theta0).all()  # fixed stays fixed


def test_beta_from_draws_matches_moments():
    cz = _cz()
    x = np.random.default_rng(0).beta(6.0, 4.0, 20000)
    a, b = cz.beta_from_draws(x)
    assert abs(a - 6.0) < 0.3 and abs(b - 4.0) < 0.2
    assert cz.beta_from_draws(np.full(10, 0.5)) == (100.0, 100.0)  # capped concentration


def test_committed_step4_results():
    """The numbers D672 and DESIGN.md (step 4) quote, from the committed result files."""
    r = {v: json.loads((BENCH / f"collapsed_dev_{v}.json").read_text()) for v in ("ss2", "ss2-th")}
    for v in ("ss2", "ss2-th"):  # the joint on/off move: no stuck inclusion chains
        assert sum(m["stuck"] for m in r[v]["mixing"].values()) == 0
    assert sum(m["rhat_over_1.05"] for m in r["ss2"]["mixing"].values()) == 0
    cov = {v: [round(r[v]["gate"][lv]["kept_edge_coverage90"], 2) for lv in "124"] for v in r}
    assert cov["ss2"] == [0.64, 0.62, 0.62]  # mixing fixed, coverage not: not the sampler
    assert cov["ss2-th"] == [0.8, 0.8, 0.72]  # decays sampled: wider, closer to 0.90
    b = json.loads((BENCH / "collapsed_dev_ss2-th_boot.json").read_text())
    assert b["converge L0"]["abs_err_change"][2] < 0.025  # L0 harm as small as cz-ss's
    assert b["converge L4"]["abs_err_change"][2] < 0
    s = {
        t: json.loads((BENCH / f"collapsed_selfcheck_ss2_{t}.json").read_text())
        for t in ("kept", "all")
    }
    assert s["kept"]["all"]["kept_edge_fits"] == 150
    assert round(s["kept"]["all"]["coverage90"], 2) == 0.75  # short of 0.90 even when right
    assert round(s["all"]["all"]["coverage90"], 2) == 0.68


def test_sample2_with_a_flat_likelihood_returns_the_prior(monkeypatch):
    """With the likelihood switched off, `sample2` must draw from the prior: P(gamma) = 0.5,
    E[h] = sqrt(2/pi) for a HalfNormal(1), and the Beta(3, 2) decay's mean and variance.
    A wrong flip ratio or decay Jacobian shows up here."""
    cz = _cz()
    monkeypatch.setitem(cz.SAMPLER, "warmup", 1000)
    monkeypatch.setitem(cz.SAMPLER, "draws", 6000)
    monkeypatch.setitem(cz.SAMPLER, "thin", 2)
    monkeypatch.setattr(cz.Chains, "loglik", lambda self, hg, rel=None: np.zeros(hg.shape[0]))
    spend, media = _media_panel([0.5], [0.5], seed=2)
    m = cz.Collapsed(spend, cz.pt().sm().rel_numpy(media, np.array([0.5])), 0)
    r = cz.sample2(
        m, media, np.nonzero(spend > 0), np.array([True]), np.array([0.5]), [(3.0, 2.0)], seed=7
    )
    assert abs(r["gamma"].mean() - 0.5) < 0.04
    assert abs(r["h"].mean() - np.sqrt(2 / np.pi)) < 0.05
    t = r["theta"].ravel()
    assert abs(t.mean() - 0.6) < 0.03 and abs(t.var() - 0.04) < 0.008


def test_committed_step4_supporting_numbers():
    ex = json.loads((BENCH / "collapsed_extras.json").read_text())
    assert ex["joint_gate"] == {
        "edges": 68,
        "per_channel": 50,
        "joint_var1": 50,
        "joint_var036": 46,
    }
    g = ex["selfcheck_gaps"]
    assert (g["draws_with_a_miss"], g["beyond_chi2_90"]) == (25, 10)  # of 78 draws
    d = ex["decays"]
    assert [round(d[lv]["sampled"], 2) for lv in "0124"] == [0.52, 0.49, 0.46, 0.42]
    assert round(d["2"]["planted"], 2) == 0.18
    ac = json.loads((BENCH / "collapsed_autocorr.json").read_text())
    assert ac["fits"] == 56 and abs(ac["r1_median"]) < 0.01
    r = {v: json.loads((BENCH / f"collapsed_dev_{v}.json").read_text()) for v in ("ss2", "ss2-th")}
    ks = {v: [round(r[v]["gate"][lv]["kept_sum_coverage90"], 2) for lv in "124"] for v in r}
    assert ks == {"ss2": [0.77, 0.69, 0.58], "ss2-th": [0.77, 0.85, 0.77]}


def test_sbc_summary_on_calibrated_and_narrow_intervals():
    """D673: with truths drawn from the same distribution as the 'posterior' the summary reads
    coverage 0.90 and uniform ranks; with intervals half as wide it reads under-coverage."""
    cz = _cz()
    rng = np.random.default_rng(0)

    def edges(shrink):
        out = []
        for i in range(2000):
            draws = np.abs(rng.normal(0, 1, 400))
            t = abs(rng.normal(0, 1))
            lo, md, hi = np.quantile(draws, [0.05, 0.5, 0.95])
            lo, hi = md - (md - lo) * shrink, md + (hi - md) * shrink
            out.append(
                {
                    "key": f"k{i % 20}",
                    "truth": t,
                    "q05": lo,
                    "median": md,
                    "q95": hi,
                    "p_include": 1.0,
                    "rank": float(np.mean(draws < t)),
                    "covered": bool(lo <= t <= hi),
                }
            )
        return out

    ok = cz.sbc_summary(edges(1.0), [])
    assert abs(ok["edges"]["coverage90"] - 0.90) < 0.03 and ok["edges"]["rank_chi2_p"] > 0.001
    assert ok["sum_per_capture"] is None and ok["channels"] == 20
    narrow = cz.sbc_summary(edges(0.5), [])
    assert narrow["edges"]["coverage90"] < 0.7


def test_fit_one_takes_the_gate_mask_from_the_payload():
    """D673: `fit_one` takes the gate's mask from the payload when one is given (the SBC holds
    the real data's mask fixed so the fitted equation is exactly the generating one)."""
    cz = _cz()
    spend, media = _media_panel([0.5, 0.0], [0.5, 0.5], seed=3)
    pl = {
        "media": media,
        "theta": np.array([0.5, 0.5]),
        "spend": spend,
        "start": 0,
        "seed": 1,
        "free": [True, False],
    }
    old = dict(cz.SAMPLER)
    try:
        cz.SAMPLER.update(warmup=200, draws=200)
        r = cz.fit_one(pl, "ss2")
    finally:
        cz.SAMPLER.clear()
        cz.SAMPLER.update(old)
    assert r["identified"].tolist() == [True, False]
    assert (r["h_eff"][..., 1] == 0).all()


def test_committed_step5_sbc_numbers():
    """The numbers D673 and DESIGN.md quote, from the committed SBC result."""
    s = json.loads((BENCH / "collapsed_sbc_ss2.json").read_text())["summary"]
    assert s["channels"] == 26 and s["edges"]["n"] == 500 and s["sum_per_capture"]["n"] == 260
    assert round(s["edges"]["coverage90"], 2) == 0.94
    assert round(s["sum_per_capture"]["coverage90"], 2) == 0.95
    b = s["by_truth"]
    assert [round(b[k]["coverage90"], 2) for k in b] == [1.0, 0.84, 0.96, 0.94, 0.8]
    assert [b[k]["n"] for k in b] == [218, 51, 54, 95, 82]
    assert round(b["(1, inf]"]["median_error"], 2) == -0.16
    cal = s["inclusion_calibration"]
    assert [round(c["share_truly_on"], 2) for c in cal] == [0.03, 0.35, 0.83, 1.0]


def test_sbc_rank_breaks_ties_at_the_atom_uniformly():
    """D673 review: a truth of 0 under a posterior with an atom at 0 gets a rank uniform over
    the atom's share; a truth drawn from the mixture gets a uniform rank overall."""
    cz = _cz()
    rng = np.random.default_rng(1)
    draws = np.where(rng.uniform(size=4000) < 0.4, 0.0, np.abs(rng.normal(0, 1, 4000)))
    r0 = np.array([cz.sbc_rank(draws, 0.0, rng) for _ in range(2000)])
    assert r0.max() <= 0.41 and abs(r0.mean() - 0.2) < 0.01
    truths = np.where(rng.uniform(size=3000) < 0.4, 0.0, np.abs(rng.normal(0, 1, 3000)))
    ranks = np.array([cz.sbc_rank(draws, t, rng) for t in truths])
    hist = np.histogram(ranks, bins=10, range=(0, 1))[0]
    assert hist.min() > 240 and hist.max() < 360


def test_exact_posterior_matches_sample2(monkeypatch):
    """D673 review: the quadrature posterior and `sample2` agree on a two-edge panel."""
    cz = _cz()
    monkeypatch.setitem(cz.SAMPLER, "warmup", 1500)
    monkeypatch.setitem(cz.SAMPLER, "draws", 3000)
    spend, media = _media_panel([0.3, 0.0], [0.5, 0.5], seed=21)
    theta = np.array([0.5, 0.5])
    m = cz.Collapsed(spend, cz.pt().sm().rel_numpy(media, theta), 0)
    kept = np.array([True, True])
    post = cz.exact_posterior(m, kept)
    r = cz.sample2(m, media, np.nonzero(spend > 0), kept, theta, None, seed=3)
    eff = (r["h"] * r["gamma"]).reshape(-1, 2)
    for j in range(2):
        assert abs(post[j]["p_on"] - r["gamma"].reshape(-1, 2)[:, j].mean()) < 0.05
        q = cz.mixture_quantiles(
            post[j]["p_on"], post[j]["grid"], post[j]["mass"], (0.05, 0.5, 0.95)
        )
        np.testing.assert_allclose(q, np.quantile(eff[:, j], [0.05, 0.5, 0.95]), atol=0.03)


def test_committed_exact_check():
    """D673 review: `sample2` against the exact posterior on D672's self-check draws."""
    s = json.loads((BENCH / "collapsed_exact_ss2.json").read_text())["summary"]
    assert (s["edges"], s["draws"], s["coverage_disagree"]) == (84, 57, 0)
    assert round(s["coverage90_exact"], 2) == 0.79
    assert max(s["median_abs_diff"].values()) < 0.01
    two = {}
    for arm in ("ss2", "noSpike", "wideSlab", "flat"):
        a = json.loads((BENCH / f"collapsed_exact_{arm}.json").read_text())["summary"]
        assert round(a["by_kept"]["1"]["coverage90_exact"], 2) == 0.93
        two[arm] = round(a["by_kept"]["2"]["coverage90_exact"], 2)
    assert two == {"ss2": 0.7, "noSpike": 0.78, "wideSlab": 0.61, "flat": 0.59}


def _cal():
    name = "funnel_calibrate"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, BENCH / "calibrate.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_side_ratio_widening_and_widened_draws():
    """D674: the ratio is 1 at either end of the 90% interval, the stretch is the 0.9
    quantile of the ratios (never under 1, capped), and stretching draws by `k` scales each
    side's distance from the median by `k` (floored at 0)."""
    cal = _cal()
    x = np.random.default_rng(2).normal(1.0, 0.2, 20001)
    lo, md, hi = np.quantile(x, [0.05, 0.5, 0.95])
    assert abs(cal.side_ratio(x, hi) - 1) < 1e-9 and abs(cal.side_ratio(x, lo) - 1) < 1e-9
    assert cal.side_ratio(x, md) == 0.0
    assert abs(cal.side_ratio(x, md + 2 * (hi - md)) - 2) < 1e-9
    assert cal.widening([]) == 1.0 and cal.widening([0.1] * 10) == 1.0
    assert abs(cal.widening(list(np.linspace(0, 2, 101))) - 1.8) < 1e-9
    assert cal.widening([1e9] * 5) == cal.K_MAX
    w = cal.widen_draws(x, 2.0)
    lo2, md2, hi2 = np.quantile(w, [0.05, 0.5, 0.95])
    assert abs(md2 - md) < 1e-9 and abs((hi2 - md2) - 2 * (hi - md)) < 1e-9
    assert abs((md2 - lo2) - 2 * (md - lo)) < 1e-9
    atom = np.where(np.arange(1000) < 300, 0.0, np.linspace(0.1, 1, 1000))
    assert cal.widen_draws(atom, 3.0).min() == 0.0  # never negative


def test_calibrate_widens_an_overconfident_sampler(monkeypatch):
    """D674: refits at the plug-in (the main fit's posterior mean) whose intervals miss it get
    k > 1, honest ones k = 1; the main sampler's settings are restored afterwards."""
    cal = _cal()
    cz = cal.cz()
    before = dict(cz.SAMPLER)
    spend, media = _media_panel([0.4, 0.4], [0.5, 0.5], seed=31)
    pl = {"media": media, "theta": np.array([0.5, 0.5]), "start": 0, "spend": spend}
    rng = np.random.default_rng(0)
    main = {"h_eff": np.abs(rng.normal(0.4, 0.05, (4, 200, 2)))}
    seen = []

    def fake(sd, shift):
        def fit_one(payload, variant):
            seen.append((dict(cz.SAMPLER), variant, payload["free"].tolist()))
            return {"h_eff": rng.normal(0.4 + shift, sd, (4, 300, 2))}

        return fit_one

    monkeypatch.setattr(cz, "fit_one", fake(0.001, 0.05))  # sure and wrong
    out = cal.calibrate(pl, spend, np.array([True, True]), main, 3, seed=5)
    assert abs(out["h_hat"][0] - main["h_eff"][..., 0].mean()) < 1e-12
    assert out["k_edge"] == cal.K_MAX and out["boot_edge_coverage90"] == 0.0
    assert len(out["ratios_edge"]) == 6 and len(out["ratios_sum"]) == 3
    assert seen[0][0]["warmup"] == cal.BOOT_SAMPLER["warmup"] and seen[0][1] == "ss2"
    assert before == cz.SAMPLER
    monkeypatch.setattr(cz, "fit_one", fake(0.5, 0.0))  # honest and wide
    out = cal.calibrate(pl, spend, np.array([True, True]), main, 3, seed=5)
    assert out["k_edge"] == 1.0 and out["boot_edge_coverage90"] == 1.0


def test_committed_step6_calibration_check():
    """The numbers D674 and DESIGN.md quote, from the committed self-check."""
    d = json.loads((BENCH / "calibrate_selfcheck_ss2.json").read_text())
    s = d["summary"]
    assert (d["reps"], d["boot"], len(d["fits"])) == (4, 16, 104)
    assert len({(e["key"], e["rep"]) for e in d["sums"]}) == 104  # no draw counted twice
    e = s["edges"]
    assert [e[k]["n"] for k in ("1", "2", "3+", "all")] == [40, 72, 88, 200]
    assert [round(e[k]["coverage90"], 3) for k in ("1", "2", "3+", "all")] == [
        0.875,
        0.944,
        0.864,
        0.895,
    ]
    assert round(e["all"]["cal_coverage90"], 3) == 0.915
    assert e["all"]["raw_below_above"] == [7, 14]
    assert round(s["sum_per_capture"]["all"]["coverage90"], 3) == 0.913
    assert sum(f["k_edge"] > 1.0001 for f in d["fits"]) == 38
    assert max(f["k_edge"] for f in d["fits"]) < 10  # the cap never bound


def test_calibrate_restores_the_sampler_when_a_refit_fails(monkeypatch):
    import pytest

    cal = _cal()
    cz = cal.cz()
    before = dict(cz.SAMPLER)
    spend, media = _media_panel([0.4, 0.0], [0.5, 0.5], seed=32)
    pl = {"media": media, "theta": np.array([0.5, 0.5]), "start": 0, "spend": spend}

    def boom(payload, variant):
        raise RuntimeError("refit failed")

    monkeypatch.setattr(cz, "fit_one", boom)
    main = {"h_eff": np.full((2, 10, 2), 0.4)}
    with pytest.raises(RuntimeError, match="refit failed"):
        cal.calibrate(pl, spend, np.array([True, False]), main, 2, seed=1)
    assert before == cz.SAMPLER


def test_plug_in_and_simulate_recover_levels_and_noise():
    """D674: data simulated at a known halo, levels and noise give back those levels (on the
    observed cells) and about that noise scale at the same halo."""
    cal = _cal()
    cz = cal.cz()
    spend, media = _media_panel([0.5, 0.2], [0.5, 0.5], seed=33)
    m = cz.Collapsed(spend, cz.pt().sm().rel_numpy(media, np.array([0.5, 0.5])), 0)
    h = np.array([0.5, 0.2])
    lev, _f, s = cal.plug_in(m, h)
    gi, ti = np.nonzero(spend > 0)
    sp = cal.simulate(m, h, lev, 0.05, spend.shape, gi, ti, np.random.default_rng(0))
    m2 = cz.Collapsed(sp, cz.pt().sm().rel_numpy(media, np.array([0.5, 0.5])), 0)
    lev2, _f2, s2 = cal.plug_in(m2, h)
    assert abs(s2 - 0.05) < 0.005
    # refitted levels carry the noise's estimation error (week levels: 0.05 / sqrt(10))
    assert np.mean(np.abs(lev2 - lev)) < 0.02 and np.max(np.abs(lev2 - lev)) < 0.08
    assert (sp[spend == 0] == 0).all()


def test_merge_refuses_overlapping_or_different_runs(tmp_path):
    import argparse

    import pytest

    cal = _cal()
    base = {
        "decision": "D674",
        "variant": "ss2",
        "level": 2,
        "reps": 1,
        "boot": 2,
        "boot_sampler": cal.BOOT_SAMPLER,
        "fits": [],
    }
    e = {"key": "w|L2|brand_search", "rep": 0, "kept_edges": 1, "truth": 0.3, "q05": 0.1}
    e |= {"median": 0.3, "q95": 0.5, "cal_q05": 0.1, "cal_q95": 0.5, "k": 1.0}
    e |= {"covered": True, "cal_covered": True}
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    a.write_text(json.dumps({**base, "edges": [e], "sums": [e]}))
    b.write_text(json.dumps({**base, "edges": [e], "sums": [e]}))
    with pytest.raises(AssertionError, match="overlapping"):
        cal.cmd_merge(argparse.Namespace(parts=[a, b], out=tmp_path / "o.json"))
    b.write_text(json.dumps({**base, "boot": 3, "edges": [], "sums": []}))
    with pytest.raises(AssertionError, match="differ"):
        cal.cmd_merge(argparse.Namespace(parts=[a, b], out=tmp_path / "o.json"))


def test_calcheck_seeds_differ_between_capture_channels():
    """D673's review: a world's capture channels must not share draws; `calcheck` seeds by
    the channel's crc32, so the dev worlds' capture names must hash apart."""
    import zlib

    names = ("brand_search", "generic_search", "retail_media", "delivery_app_ads")
    cs = [zlib.crc32(n.encode()) % 1000 for n in names]
    assert len(set(cs)) == len(cs)
    first = [np.random.default_rng([300, 400_000, 0, c]).normal() for c in cs]
    assert len(set(first)) == len(first)


def test_committed_step6_quoted_numbers():
    """Further numbers D674 and DESIGN.md quote (D674 review)."""
    d = json.loads((BENCH / "calibrate_selfcheck_ss2.json").read_text())
    s, E = d["summary"], d["edges"]
    e = s["edges"]
    assert [round(e[k]["cal_coverage90"], 3) for k in ("1", "2", "3+")] == [0.9, 0.958, 0.886]
    assert round(s["sum_per_capture"]["all"]["cal_coverage90"], 3) == 0.923
    assert s["sum_per_capture"]["all"]["raw_below_above"] == [2, 7]
    assert round(s["sum_per_capture"]["3+"]["coverage90"], 2) == 0.93
    fixed = [x for x in E if not x["covered"] and x["cal_covered"]]
    left = [x for x in E if not x["covered"] and not x["cal_covered"]]
    assert (len(fixed), len(left)) == (4, 17)
    assert sum(x["truth"] > x["q95"] and x["p_include"] < 0.5 for x in left) == 6
    assert sum(x["truth"] < x["q05"] for x in left) == 7
    assert sum(x["truth"] > x["q95"] and x["p_include"] >= 0.5 for x in left) == 4
    w = [(x["cal_q95"] - x["cal_q05"]) / (x["q95"] - x["q05"]) for x in E if x["k"] > 1.0001]
    assert round(float(np.median(w)), 2) == 1.15
    cov = {}
    for t in (0.2, 0.33, 0.5, 1.0):
        sel = [x["covered"] for x in E if round(x["truth"], 2) == t]
        cov[t] = (len(sel), round(float(np.mean(sel)), 2))
    assert cov == {0.2: (16, 0.88), 0.33: (124, 0.89), 0.5: (48, 0.96), 1.0: (12, 0.75)}
    fits = {(f["key"], f["rep"]): f for f in d["fits"]}
    b = [fits[(x["key"], x["rep"])]["boot_edge_coverage90"] for x in left]
    assert round(float(np.median(b)), 2) == 0.91
    for v, want in (("ss2", [0.74, 0.69, 0.74, 0.72]), ("ss2-th", [0.74, 0.69, 0.74, 0.72])):
        m = json.loads((BENCH / f"collapsed_dev_{v}.json").read_text())["metrics"]["converge"]
        got = [round(m["funnel"][lv]["creation_coverage90_halo_inclusive"], 2) for lv in "0124"]
        assert got == want
        base = [round(m["base"][lv]["creation_coverage90_halo_inclusive"], 2) for lv in "0124"]
        assert base == [0.74, 0.69, 0.79, 0.74]


# --- step 8's holdout (D675): the wrong-form level and the registered criteria --------------------


def _bench_mod(name: str, path: Path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _cbw():
    return _bench_mod("cb_worlds_test", BENCH.parent / "channel-bias" / "worlds.py")


def _hold():
    return _bench_mod("funnel_holdout_test", BENCH / "holdout.py")


def test_halo_sources_are_a_seeded_half_only_at_the_funnel_level():
    W = _cbw()
    cre = ["a", "b", "c", "d", "e"]
    assert W.halo_sources(cre, 7, 2) == cre  # every earlier level: all of them
    got = W.halo_sources(cre, 7, 5)
    assert got == W.halo_sources(cre, 7, 5) and len(got) == 3 and set(got) <= set(cre)
    assert got == [c for c in cre if c in got]  # in the world's order
    assert W.halo_sources(["x"], 7, 5) == ["x"]
    assert len({tuple(W.halo_sources(cre, s, 5)) for s in range(20)}) > 1


def test_funnel_level_world_and_unchanged_earlier_levels():
    W = _cbw()
    rec = json.loads(
        (
            BENCH.parent / "channel-bias" / "records" / "dev" / "dtc.small.300" / "world.json"
        ).read_text()
    )
    sys.path.insert(0, str(BENCH.parent / "channel-bias"))
    cb = _bench_mod("chanbias_for_holdout_test", BENCH.parent / "channel-bias" / "chanbias.py")
    for lv in ("2", "4"):  # the new level leaves the committed worlds' identity alone
        cfg = cb.level_inputs("dtc", "small", 300, int(lv), "drifting")[0]
        assert cfg.portable_hash() == rec["levels"][lv]["world_hash_portable"]
    cfg, types = W.build("dtc", "small", 300, 5, "frozen")
    cre = [c.channel_id for c in cfg.channels if types[c.channel_id] in W.CREATION]
    cap = [c.channel_id for c in cfg.channels if types[c.channel_id] in W.CAPTURE]
    src = W.halo_sources(cre, 300, 5)
    assert {h.source for h in cfg.halos} == set(src) and len(src) == (len(cre) + 1) // 2
    for k in cap:
        assert abs(sum(h.strength for h in cfg.halos if h.target == k) - 1.0) < 1e-12


def _unit(wid, lv, cre_b, cre_f, cap_b=1.5, cap_f=None, cover=(True, True)):
    """A scored unit: one creation channel (halo-inclusive truth 1, business 0.8) and one
    capture channel (business truth 1)."""

    def est(r, cov):
        return {"roi": r, "roi_lo": 0.5 if cov else 1.5, "roi_hi": 2.0}

    return {
        "world_id": wid,
        "level": lv,
        "classes": {"tv": "creation", "bs": "capture"},
        "base": {"tv": est(cre_b, cover[0]), "bs": est(cap_b, True)},
        "funnel": {"tv": est(cre_f, cover[1]), "bs": est(cap_f or cap_b, True)},
        "truth": {"halo_inclusive": {"tv": 1.0, "bs": 1.0}, "business": {"tv": 0.8, "bs": 1.0}},
    }


def test_holdout_criteria():
    H = _hold()
    ws = [f"w{i}" for i in range(12)]
    # the funnel moves creation from 0.6 to 0.9 of its truth where halos exist, nothing at L0;
    # capture untouched, as the spend equation leaves it
    units = [_unit(w, lv, 0.6, 0.9 if lv else 0.6) for w in ws for lv in H.LEVELS]
    v = H.evaluate(units, n_boot=200)
    c = v["criteria"]
    assert c["C1_creation_error_falls"] and c["C3_coverage_holds"] and c["C4_no_harm_L0"]
    assert c["C5_no_harm_wrong_form_L5"]
    assert not c["C2_capture_over_credit_falls"]  # unchanged capture can't pass C2
    assert v["halo_arm_confirmed"] and not v["item_5a_pass"]
    assert v["by_group"]["halo"]["capture_signed_change"] == [0.0, 0.0, 0.0]
    # a false halo at L0 (creation pushed from its truth to 1.3x) fails C4
    bad = [_unit(w, lv, 1.0, 1.3 if lv == 0 else 1.0) for w in ws for lv in H.LEVELS]
    assert not H.evaluate(bad, n_boot=200)["criteria"]["C4_no_harm_L0"]
    # losing coverage everywhere fails C3
    lose = [_unit(w, lv, 0.6, 0.9, cover=(True, False)) for w in ws for lv in H.LEVELS]
    assert not H.evaluate(lose, n_boot=200)["criteria"]["C3_coverage_holds"]
    # capture's over-credit falling passes C2
    cap = [
        _unit(w, lv, 0.6, 0.9 if lv else 0.6, cap_b=2.0, cap_f=1.2) for w in ws for lv in H.LEVELS
    ]
    assert H.evaluate(cap, n_boot=200)["item_5a_pass"]


def test_holdout_spend_seeds_differ_per_capture_channel():
    H = _hold()
    s = {H.spend_seed("w", 2, k) for k in ("brand_search", "generic_search")}
    s |= {H.spend_seed("w", 1, "brand_search")}
    assert len(s) == 3 and all(0 <= x < 2**31 for x in s)
